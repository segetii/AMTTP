"""
Standalone Colab script: Y* directional-friction family vs Adam.

Upload this one file and run:

    !python run_ystar_family_colab.py

Plant is a native adaptive-metric force (not torch.optim.Adam):

    m_t = beta1 m_(t-1) + (1-beta1) grad L
    v_t = beta2 v_(t-1) + (1-beta2) (grad L)^2
    P_b = [1 / (sqrt(vhat_t) + eps)] / active_block_mean
    F_b = -P_b mhat_t

Control is Ext VII (not canonical -g_X):

    F_eff = F - u <F, g_X>_+ / ||g_X||^2 * g_X
    u in [0, 1], |du| <= u_max

ext7 is the HJB feedback from CGS_Ext7_ControlInverse_FIXED, dormant
unless the idle trial is in the stress regime (E_trial 10x, nonfinite, or
||Δ|| > ||X||). On the unit collapse direction used by the projector:

    u* = clip_U( (2/rho) cos_+ / (2 kappa) )
    rho = 2 kappa0^2 / (theta + E_bar), kappa <= c_Sigma / rho

Other modes only change how u is formed. Same plant, same direction.
C* is blockwise in the mean-normalized adaptive metric:

    lr_eff[b] = min(lr, 2 * 0.9 / lambda_b)

lambda_b probes M_b^(1/2) H_bb M_b^(1/2) along the block gradient.
It replaces warmup. No loss-trial gate, no one-way handover.
No Adam inside, no clip(||g||), no global (1-gamma).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

MODES = ("E", "unified", "robust", "adversarial", "friction", "ext7")


class YStarFamily:
    def __init__(
        self,
        params,
        lr=0.2,
        mode="E",
        u_rate=1.0,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        cal_steps=16,
        warm_scale=1.0,
        warm_ramp=1,
        roll_rho=0.99,
        recal_start=30,
        recal_win=30,
        beta=0.08,
        m_adv=0.1,
        xi_base=1.0,
        theta_u=0.5,
        theta_q=0.95,
        rel_dead=0.02,
        rel_scale=0.08,
        edot_rho=0.9,
        z0=4.0,
        kappa0=1.0,
        L_J=1.0,
        u_max=1.0,
        cstar=True,
        c_safety=0.9,
        probe_eps=1e-3,
        lam_smooth=0.7,
        lam_interval=10,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown Y* mode: {mode}")
        self.params = [p for p in params if p.requires_grad]
        if not self.params:
            raise ValueError("YStarFamily requires at least one trainable parameter")
        self.device = self.params[0].device
        if any(p.device != self.device for p in self.params):
            raise ValueError("all YStarFamily parameters must share one device")
        self.state_dtype = torch.float32
        self.lr = float(lr)
        self.mode = mode
        self.u_rate = float(u_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.cal_steps = int(cal_steps)
        self.warm_scale = float(warm_scale)
        self.warm_ramp = int(warm_ramp)
        self.roll_rho = float(roll_rho)
        self.recal_start = int(recal_start)
        self.recal_win = int(recal_win)
        self.beta = float(beta)
        self.m_adv = float(m_adv)
        self.xi_base = float(xi_base)
        self.theta_u = float(theta_u)
        self.theta_q = float(theta_q)
        self.rel_dead = float(rel_dead)
        self.rel_scale = float(rel_scale)
        self.edot_rho = float(edot_rho)
        self.z0 = float(z0)
        self.kappa0 = float(kappa0)
        self.L_J = float(L_J)
        self.u_max = float(max(u_max, self.u_rate))
        self.cstar = bool(cstar)
        self.c_safety = float(c_safety)
        self.probe_eps = float(probe_eps)
        self.lam_smooth = float(lam_smooth)
        self.lam_interval = int(lam_interval)
        self._closure = None
        self._blocks = []
        offset = 0
        for p in self.params:
            self._blocks.append(slice(offset, offset + p.numel()))
            offset += p.numel()
        self._lam = [None] * len(self._blocks)
        self._lam_hi = [None] * len(self._blocks)
        self._probe_cursor = 0

        self.theta = 1.0
        self.E_bar = 1.0
        self.rho = 1.0
        self.kappa = 1.0
        self.c_Sigma = 1.0
        self.V_slope = 2.0
        self._F_max = 1.0
        self._g = 0.0
        self.step_n = 0
        self._cal = []
        self._ready = False
        self._mu0 = None
        self._Sinv = None
        self._mu_r = None
        self._var_r = None
        self._m1 = None
        self._v2 = None
        self._probe = []
        self._recal = False
        self._lmh = 1.0
        self._E_prev = None
        self._rel_s = 0.0
        self._dE_abs = []

        self.active = False
        self.brake = 0.0
        self.proj = 0.0
        self.orthogonal_error = 0.0
        self.growth_gate = 0.0
        self.lambda_hat = 0.0
        self.lr_eff = float(lr)
        self.lr_eff_max = float(lr)

        self._set_control_constants(1.0, 1.0, 4.0, 0.1, 100.0)

    def _flat(self):
        return torch.cat(
            [
                p.detach()
                .reshape(-1)
                .to(device=self.device, dtype=self.state_dtype)
                for p in self.params
            ]
        )

    def _flat_grad(self):
        return torch.cat(
            [
                p.grad.detach()
                .reshape(-1)
                .to(device=self.device, dtype=self.state_dtype)
                if p.grad is not None
                else torch.zeros(
                    p.numel(), device=self.device, dtype=self.state_dtype
                )
                for p in self.params
            ]
        )

    def _apply(self, delta):
        i = 0
        for p in self.params:
            n = p.numel()
            update = delta[i : i + n].reshape(p.shape).to(
                device=p.device, dtype=p.dtype, non_blocking=True
            )
            p.data.add_(update)
            i += n

    def set_closure(self, fn):
        """fn() -> loss tensor. Enables the C* curvature probe."""
        self._closure = fn

    def _save_grads(self):
        return [
            p.grad.detach().clone() if p.grad is not None else None
            for p in self.params
        ]

    def _restore_grads(self, saved):
        for p, g in zip(self.params, saved):
            if g is None:
                p.grad = None
            elif p.grad is None:
                p.grad = g.to(device=p.device, dtype=p.dtype)
            else:
                p.grad.copy_(g)

    def _adaptive_force(self, grad, t):
        """Native relative conditioning with unit active mean in each block.

        The mean is weighted by |mhat|. Near-zero coordinates can have an
        enormous inverse-RMS metric but contribute no force; an arithmetic
        mean would let those inactive entries crush every active coordinate.
        The weighted mean removes Adam's absolute rescaling while preserving
        useful relative conditioning and the momentum-SGD force scale.
        """
        if self._m1 is None:
            self._m1 = torch.zeros_like(grad)
            self._v2 = torch.zeros_like(grad)
        self._m1 = self.beta1 * self._m1 + (1.0 - self.beta1) * grad
        self._v2 = self.beta2 * self._v2 + (1.0 - self.beta2) * grad.square()
        mhat = self._m1 / (1.0 - self.beta1 ** t)
        vhat = self._v2 / (1.0 - self.beta2 ** t)
        metric = 1.0 / (vhat.sqrt() + self.eps)
        for sl in self._blocks:
            weights = mhat[sl].abs()
            weight_sum = weights.sum()
            active_scale = (metric[sl] * weights).sum() / weight_sum.clamp_min(
                1e-16
            )
            scale = torch.where(
                weight_sum > 1e-16, active_scale, metric[sl].mean()
            )
            metric[sl].div_(scale.clamp_min(1e-16))
        return -(metric * mhat), metric

    def _probe_block_lambda(self, grad, metric, block):
        """Probe M^(1/2) H_bb M^(1/2) for one parameter tensor.

        Only this block is perturbed, so the estimate is independent of the
        controlled trajectory and does not confuse damping with curvature.
        """
        if self._closure is None:
            return None
        sl = self._blocks[block]
        mh = metric[sl].clamp(min=1e-16, max=1e16).sqrt()
        u = mh * grad[sl]
        nu = float(u.norm())
        if nu < 1e-12:
            return None
        u = u / nu
        direction = mh * u
        nd = float(direction.norm())
        if nd < 1e-12:
            return None
        coefficient = self.probe_eps / nd
        delta = torch.zeros_like(grad)
        delta[sl] = direction * coefficient
        saved = self._save_grads()
        self._apply(delta)
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        grad2 = None
        try:
            loss = self._closure()
            if torch.is_tensor(loss) and torch.isfinite(loss).all():
                loss.backward()
                grad2 = self._flat_grad()
        except Exception:
            grad2 = None
        finally:
            self._apply(-delta)
            self._restore_grads(saved)
        if grad2 is None:
            return None
        lam = float((mh * (grad2[sl] - grad[sl])).norm()) / coefficient
        if math.isfinite(lam) and lam > 0.0:
            return lam
        return None

    def _update_lam(self, grad, metric):
        if not self.cstar:
            return
        first_pass = any(v is None for v in self._lam)
        if not first_pass and self.step_n >= 50 and (
            self.step_n % self.lam_interval
        ):
            return
        if first_pass:
            blocks = [i for i, value in enumerate(self._lam) if value is None]
        else:
            blocks = [self._probe_cursor % len(self._blocks)]
            self._probe_cursor += 1
        for block in blocks:
            lam = self._probe_block_lambda(grad, metric, block)
            if lam is None:
                continue
            old = self._lam[block]
            s = self.lam_smooth
            self._lam[block] = lam if old is None else s * old + (1.0 - s) * lam
            old_hi = self._lam_hi[block]
            self._lam_hi[block] = (
                lam if old_hi is None else max(0.98 * old_hi, lam)
            )

    def _lr_cstar(self, lr, n):
        """Per-block C*: lr_b * lambda_b < 2. Replaces warmup."""
        lr_vec = torch.full(
            (n,), float(lr), device=self.device, dtype=self.state_dtype
        )
        if not self.cstar:
            return lr_vec
        known = [
            hi if hi is not None else avg
            for hi, avg in zip(self._lam_hi, self._lam)
            if hi is not None or avg is not None
        ]
        fallback = max(known) if known else None
        for block, sl in enumerate(self._blocks):
            lam = self._lam_hi[block] or self._lam[block] or fallback
            if lam is not None and lam > 0.0:
                lr_vec[sl] = min(lr, 2.0 * self.c_safety / lam)
        return lr_vec

    def _trial_explodes(self, x, energy, delta):
        """Chart-level idle trial. Ext VII stress alarm."""
        if not torch.isfinite(delta).all():
            return True
        trial = x + delta
        if (not torch.isfinite(trial).all()) or float(trial.abs().max()) > 1e4:
            return True
        if float(delta.norm()) > float(x.norm()) + 1.0:
            return True
        energy_trial = self._energy_of(trial)[0]
        if not math.isfinite(energy_trial):
            return True
        if energy_trial > 10.0 * max(energy, self.theta):
            return True
        return False

    def _set_control_constants(self, theta, E_bar, G_norm, rho_min, M_F):
        theta = max(float(theta), 1e-12)
        E_bar = max(float(E_bar), theta, 1e-12)
        rho_min = max(float(rho_min), 1e-12)
        G_norm = max(float(G_norm), rho_min)
        M_F = max(float(M_F), 1.0)
        rho = 2.0 * (self.kappa0 ** 2) / (theta + E_bar)
        c_Sigma = 2.0 * (self.L_J ** 2) * G_norm * (M_F ** 2) / rho_min
        kappa_max = c_Sigma / max(rho, 1e-12)
        kappa = min(1.0, max(1e-6, kappa_max))
        self.theta = theta
        self.E_bar = E_bar
        self.rho = rho
        self.kappa = kappa
        self.c_Sigma = c_Sigma
        self.V_slope = 2.0 / max(rho, 1e-12)

    def _calibrate(self):
        samples = torch.stack(self._cal)
        mu0 = samples[: min(5, samples.shape[0])].mean(0)
        var = ((samples - mu0) ** 2).sum(0) / max(samples.shape[0] - 1, 1)
        lmax = float(var.max().clamp(min=1e-8))
        diag = var.clamp(min=lmax * 0.01) + lmax * 0.001
        self._mu0 = mu0
        self._Sinv = 1.0 / diag
        self._lmh = 2.0 / float(diag.min())
        energies = ((samples - mu0) ** 2 * self._Sinv).sum(1)
        theta = max(float(energies.median()), 1.0)
        E_bar = max(float(torch.quantile(energies, 0.95)), theta)
        G_norm = float(self._Sinv.max())
        rho_min = float(self._Sinv.min().clamp(min=1e-12))
        self._set_control_constants(
            theta, E_bar, G_norm, rho_min, max(self._F_max, 1.0)
        )
        self._ready = True

    def _roll(self, x):
        rho = self.roll_rho
        if self._mu_r is None:
            self._mu_r = x.clone()
            self._var_r = torch.ones_like(x) * x.var().clamp(min=1e-8)
            return
        d = x - self._mu_r
        self._mu_r = self._mu_r + (1.0 - rho) * d
        self._var_r = rho * self._var_r + (1.0 - rho) * d * d

    def _energy_of(self, x):
        if self._mu_r is None:
            return 0.0, torch.zeros_like(x)
        floor = self._var_r.max() * 1e-3 + 1e-12
        lam = self._var_r.clamp(min=floor)
        s = x - self._mu_r
        gs = s / lam
        return float(s @ gs), 2.0 * gs

    @staticmethod
    def _directional_force(force, gx, brake):
        f = force.double()
        g = gx.double()
        g2 = float(torch.dot(g, g))
        if g2 <= 1e-18:
            return force, 0.0, 0.0
        fg = float(torch.dot(f, g))
        fg_pos = max(fg, 0.0)
        force_eff = f - brake * (fg_pos / g2) * g
        gdir = g / math.sqrt(g2)
        projection = float(torch.dot(f, gdir))
        f_perp = f - projection * gdir
        eff_projection = float(torch.dot(force_eff, gdir))
        fe_perp = force_eff - eff_projection * gdir
        orthogonal_error = float((fe_perp - f_perp).norm())
        return force_eff.to(dtype=force.dtype), projection, orthogonal_error

    def _hjb_u(self, force, gx, energy, force_alarm=False):
        """Ext VII HJB (Prop 4.3) in the unit collapse frame, stress regime only.

        Theorem 4.4 applies for E >= alarm. Below theta the controller is dormant
        unless the idle trial already exploded (scale jump / left chart).
        On unit g_X, u* = a cos_+ / (2 kappa) with a = 2/rho.
        """
        if not math.isfinite(energy):
            return 1.0
        if energy < self.theta and not force_alarm:
            return 0.0
        g2 = float(torch.dot(gx, gx))
        f2 = float(torch.dot(force, force))
        if g2 < 1e-18 or f2 < 1e-18:
            return 0.0
        cos_pos = max(float(torch.dot(force, gx)), 0.0) / math.sqrt(g2 * f2)
        return (self.V_slope * cos_pos) / (2.0 * max(self.kappa, 1e-12))

    def _clip_u(self, v):
        du = self.u_max
        lo = max(0.0, self._g - du)
        hi = min(1.0, self._g + du)
        return min(hi, max(lo, float(v)))

    def _mode_u(self, force, gx, energy):
        if self.mode == "ext7":
            return self._hjb_u(force, gx, energy)

        g2 = float(torch.dot(gx, gx))
        fg_pos = max(float(torch.dot(force, gx)), 0.0) if g2 > 1e-18 else 0.0
        if fg_pos <= 0.0:
            return 0.0

        magnitude = math.sqrt(max(g2, 0.0)) + 1e-12
        if self.mode == "E":
            return energy / (energy + self.theta + 1e-12)
        if self.mode in ("unified", "friction"):
            a = magnitude / math.sqrt(max(energy, 1e-12))
            kappa_n = math.tanh(self.beta * (self._lmh / (a * a + 1e-12)))
            energy_u = energy * (1.0 + kappa_n)
            return energy_u / (energy_u + self.theta + 1e-12)
        if self.mode in ("robust", "adversarial"):
            q = energy + self.m_adv * magnitude
            return q / (q + self.theta + 1e-12)
        raise ValueError(self.mode)

    def _commit(self, x, delta):
        trial = x + delta
        if (
            torch.isfinite(delta).all()
            and torch.isfinite(trial).all()
            and float(delta.norm()) > 0.0
        ):
            self._apply(delta)
        self._roll(x)
        self.step_n += 1

    def step(self):
        x = self._flat()
        grad = self._flat_grad()
        t = self.step_n + 1
        force, metric = self._adaptive_force(grad, t)
        self._F_max = max(self._F_max, float(force.norm()))
        if self._mu_r is None:
            self._roll(x)

        self._update_lam(grad, metric)
        lr = self._lr_cstar(self.lr, len(x))
        known = [
            hi if hi is not None else avg
            for hi, avg in zip(self._lam_hi, self._lam)
            if hi is not None or avg is not None
        ]
        self.lambda_hat = float(max(known)) if known else 0.0
        self.lr_eff = min(self.lr, float(lr.min()))
        self.lr_eff_max = min(self.lr, float(lr.max()))

        if not self._ready:
            self._cal.append(x.clone())
            if len(self._cal) >= self.cal_steps:
                self._calibrate()
            delta = lr * force
            self.brake = 0.0
            self.proj = 0.0
            self.active = False
            self.orthogonal_error = 0.0
            self.growth_gate = 0.0
            self._commit(x, delta)
            return

        energy, gx = self._energy_of(x)
        if self.mode == "adversarial":
            g2 = float(torch.dot(gx, gx))
            if g2 > 1e-18:
                force = force + self.m_adv * (gx / math.sqrt(g2))

        force_idle, _, _ = self._directional_force(force, gx, 0.0)
        delta_idle = lr * force_idle
        idle_explodes = self._trial_explodes(x, energy, delta_idle)
        if torch.isfinite(delta_idle).all():
            energy_trial = self._energy_of(x + delta_idle)[0]
        else:
            energy_trial = float("inf")

        if self.mode == "ext7":
            if idle_explodes:
                target = self._hjb_u(
                    force, gx, energy_trial, force_alarm=True
                )
            else:
                target = 0.0
        else:
            target = self._mode_u(force, gx, energy)
        u = self._clip_u(target)
        brake = u
        if self.mode == "friction":
            brake = min(1.0, self.xi_base * (1.0 + u) * u)

        force_eff, projection, orth_error = self._directional_force(
            force, gx, brake
        )
        delta = lr * force_eff

        self._g = u
        self.brake = brake
        self.proj = projection
        self.active = brake > 1e-3 and projection > 0.0
        self.orthogonal_error = orth_error
        self.growth_gate = 1.0 if self.active else 0.0

        if self._E_prev is not None:
            self._dE_abs.append(abs(energy - self._E_prev))
            if len(self._dE_abs) > 200:
                self._dE_abs.pop(0)
        self._E_prev = energy
        self._commit(x, delta)

    def zero_grad(self, set_to_none=False):
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @property
    def gamma(self):
        return self._g


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (0, 1, 2)
LRS = (0.01, 0.05, 0.2, 0.5)
EPOCHS = 14


def make_data(seed, n=1800, d=30):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    w = torch.randn(d, 1, generator=gen)
    y = (x @ w).squeeze(-1) + 0.3 * torch.randn(n, generator=gen)
    return x, y


def make_model(kind, d=30):
    if kind == "linear":
        return nn.Linear(d, 1)
    return nn.Sequential(
        nn.Linear(d, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name in MODES:
        return YStarFamily(params, lr=lr, mode=name)
    raise KeyError(name)


def failed(loss, initial, grad_norm):
    return (
        not math.isfinite(loss)
        or not math.isfinite(grad_norm)
        or grad_norm > 1e7
        or (initial > 1e-6 and loss > 10.0 * initial)
    )


def run(name, lr, seed, kind):
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x[:split], y[:split]),
        batch_size=128,
        shuffle=True,
        pin_memory=DEVICE.type == "cuda",
    )
    model = make_model(kind).to(DEVICE)
    optimizer = make_optimizer(name, model, lr)
    criterion = nn.MSELoss()
    initial = None
    gamma = []
    active = []
    ortherr = []
    lamhat = []
    lrmins = []
    lrmaxs = []

    for _ in range(EPOCHS):
        for xb, yb in train:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            value = float(loss.detach())
            loss.backward()
            grads = [
                p.grad.detach().reshape(-1)
                for p in model.parameters()
                if p.grad is not None
            ]
            grad_norm = float(torch.cat(grads).norm()) if grads else 0.0
            if initial is None and math.isfinite(value):
                initial = value
            if failed(value, initial or value, grad_norm):
                return None
            if isinstance(optimizer, YStarFamily):
                xb_b, yb_b = xb, yb
                optimizer.set_closure(
                    lambda: criterion(model(xb_b).squeeze(-1), yb_b)
                )
            optimizer.step()

            if isinstance(optimizer, YStarFamily):
                gamma.append(float(optimizer.gamma))
                active.append(float(optimizer.active))
                ortherr.append(float(optimizer.orthogonal_error))
                lamhat.append(float(optimizer.lambda_hat))
                lrmins.append(float(optimizer.lr_eff))
                lrmaxs.append(float(optimizer.lr_eff_max))

    model.eval()
    with torch.no_grad():
        pred = model(x[split:].to(DEVICE)).squeeze(-1)
        target = y[split:].to(DEVICE)
        if not torch.isfinite(pred).all():
            return None
        loss = float(criterion(pred, target))
        r2 = 1.0 - float(((target - pred) ** 2).sum()) / max(
            float(((target - target.mean()) ** 2).sum()),
            1e-12,
        )

    return {
        "loss": loss,
        "r2": r2,
        "active": float(np.mean(active)) if active else 0.0,
        "gamma": float(np.median(gamma)) if gamma else 0.0,
        "gmax": float(np.max(gamma)) if gamma else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
        "lam": float(np.median(lamhat)) if lamhat else 0.0,
        "lrmin": float(np.median(lrmins)) if lrmins else 0.0,
        "lrmax": float(np.median(lrmaxs)) if lrmaxs else 0.0,
    }


METHODS = ("Adam", "AdamW") + MODES


def sweep(kind):
    print(f"\n{'=' * 124}")
    print(f"{kind} | device={DEVICE} | seeds={SEEDS} | Adam is independent")
    print(f"{'=' * 124}")
    print(
        f"{'method':<12}{'lr':>8}{'fail':>8}{'loss':>12}{'R2':>10}"
        f"{'active':>10}{'gamma':>10}{'gmax':>10}{'ortherr':>14}{'lam':>10}"
        f"{'lrmin':>10}{'lrmax':>10}"
    )
    for lr in LRS:
        for method in METHODS:
            results = [run(method, lr, seed, kind) for seed in SEEDS]
            good = [r for r in results if r is not None]
            failures = len(results) - len(good)
            if not good:
                print(
                    f"{method:<12}{lr:>8g}{failures:>5}/{len(SEEDS)}"
                    f"{'n/a':>12}{'n/a':>10}{'n/a':>10}{'n/a':>10}"
                    f"{'n/a':>10}{'n/a':>14}{'n/a':>10}{'n/a':>10}{'n/a':>10}"
                )
                continue
            print(
                f"{method:<12}{lr:>8g}{failures:>5}/{len(SEEDS)}"
                f"{np.median([r['loss'] for r in good]):>12.4f}"
                f"{np.median([r['r2'] for r in good]):>10.4f}"
                f"{np.median([r['active'] for r in good]):>10.3f}"
                f"{np.median([r['gamma'] for r in good]):>10.3f}"
                f"{np.max([r['gmax'] for r in good]):>10.3f}"
                f"{np.max([r['ortherr'] for r in good]):>14.3e}"
                f"{np.median([r['lam'] for r in good]):>10.2f}"
                f"{np.median([r['lrmin'] for r in good]):>10.4f}"
                f"{np.median([r['lrmax'] for r in good]):>10.4f}"
            )


if __name__ == "__main__":
    print("Y* family: normalized adaptive plant + directional Ext VII control")
    print("blockwise C* uses relative conditioning; Adam remains independent")
    print(f"device: {DEVICE}")
    sweep("linear")
    sweep("mlp")
    print("\nRequired invariant: every Y* ortherr remains near floating-point zero.")
