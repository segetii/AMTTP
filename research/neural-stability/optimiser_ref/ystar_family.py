"""
Y* directional-friction family.

The E baseline and five designed variants share one intervention:

    p+ = max(<F, g_hat>, 0)
    F_eff = F - b * p+ * g_hat

Only the force component driving the detected collapse direction is damped.
The orthogonal component and motion away from collapse are unchanged.
There is no global (1-gamma) gate and no global /(1+gamma) step reduction.

Modes
-----
E            gamma = E/(E+theta)                         [baseline]
unified      E_u = E*(1+beta*kappa_n); gamma=E_u/(E_u+theta)
robust       gamma=(E+m*||g_X||)/(E+m*||g_X||+theta)
adversarial  robust gain plus worst-case +m*g_hat probe
friction     unified gain; xi=xi0*(1+gamma) strengthens only b
ext7         bounded directional gain from alignment and E/theta
"""
import math

import numpy as np
import torch

__all__ = ["YStarFamily", "MODES"]

MODES = ("E", "unified", "robust", "adversarial", "friction", "ext7")


class YStarFamily:
    def __init__(
        self,
        params,
        lr=0.2,
        mode="E",
        u_rate=0.1,
        beta1=0.9,
        cal_steps=20,
        warm_scale=0.02,
        warm_ramp=100,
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
    ):
        if mode not in MODES:
            raise ValueError(f"unknown Y* mode: {mode}")
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.mode = mode
        self.u_rate = float(u_rate)
        self.beta1 = float(beta1)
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

        self.theta = 1.0
        self._g = 0.0
        self.step_n = 0
        self._cal = []
        self._ready = False
        self._mu0 = None
        self._Sinv = None
        self._mu_r = None
        self._var_r = None
        self._v1 = None
        self._probe = []
        self._recal = False
        self._lmh = 1.0
        self._E_prev = None
        self._rel_s = 0.0

        self.active = False
        self.brake = 0.0
        self.proj = 0.0
        self.orthogonal_error = 0.0
        self.growth_gate = 0.0

    def _flat(self):
        return torch.cat(
            [p.data.reshape(-1) for p in self.params]
        ).detach().cpu().float()

    def _flat_grad(self):
        return torch.cat(
            [
                p.grad.detach().reshape(-1).cpu().float()
                if p.grad is not None
                else torch.zeros(p.numel())
                for p in self.params
            ]
        )

    def _apply(self, delta):
        i = 0
        for p in self.params:
            n = p.numel()
            p.data.add_(delta[i : i + n].reshape(p.shape).to(p.device))
            i += n

    def _lr_now(self):
        if self.step_n < self.cal_steps:
            return self.lr * self.warm_scale
        t = (self.step_n - self.cal_steps + 1) / max(self.warm_ramp, 1)
        return self.lr * min(1.0, self.warm_scale + (1.0 - self.warm_scale) * t)

    def _calibrate(self):
        samples = torch.stack(self._cal)
        mu0 = samples[: min(5, samples.shape[0])].mean(0)
        var = ((samples - mu0) ** 2).sum(0) / max(samples.shape[0] - 1, 1)
        lmax = float(var.max().clamp(min=1e-8))
        diag = var.clamp(min=lmax * 0.01) + lmax * 0.001
        self._mu0 = mu0
        self._Sinv = 1.0 / diag
        self._lmh = 2.0 / float(diag.min())
        self.theta = max(
            float((((samples - mu0) ** 2) * self._Sinv).sum(1).median()),
            1e-12,
        )
        self._ready = True

    def _roll(self, x):
        rho = self.roll_rho
        if self._mu_r is None:
            self._mu_r = x.clone()
            self._var_r = torch.ones_like(x) * float(x.var().clamp(min=1e-8))
            return
        d = x - self._mu_r
        self._mu_r = self._mu_r + (1.0 - rho) * d
        self._var_r = rho * self._var_r + (1.0 - rho) * d * d

    def _geo(self, x):
        if self._mu_r is not None:
            lam = self._var_r.clamp(
                min=float(self._var_r.max()) * 1e-3 + 1e-12
            )
            s = x - self._mu_r
            gs = s / lam
        else:
            s = x - self._mu0
            gs = s * self._Sinv
        energy = float(s @ gs)
        gx = 2.0 * gs
        return energy, gx, float(gx.norm()) + 1e-12

    def _gain(self, energy, magnitude):
        theta = self.theta
        if self.mode == "E":
            return energy / (energy + theta + 1e-12)
        if self.mode in ("unified", "friction"):
            a = magnitude / math.sqrt(max(energy, 1e-12))
            kappa_n = math.tanh(self.beta * (self._lmh / (a * a + 1e-12)))
            energy_u = energy * (1.0 + kappa_n)
            return energy_u / (energy_u + theta + 1e-12)
        if self.mode in ("robust", "adversarial"):
            q = energy + self.m_adv * magnitude
            return q / (q + theta + 1e-12)
        if self.mode == "ext7":
            return None
        raise ValueError(self.mode)

    def _growth_gate(self, energy):
        """Idle unless canonical energy is rising."""
        if self._E_prev is None:
            return 0.0
        rel_raw = (energy - self._E_prev) / (abs(self._E_prev) + 1e-12)
        rho = self.edot_rho
        self._rel_s = rho * self._rel_s + (1.0 - rho) * rel_raw
        excess = self._rel_s - self.rel_dead
        if excess <= 0.0:
            return 0.0
        return float(excess / (excess + self.rel_scale))

    @staticmethod
    def _directional_force(force, gdir, brake):
        """Damp only positive collapse alignment; preserve F_perp exactly."""
        projection = float(torch.dot(force, gdir))
        positive_projection = max(projection, 0.0)
        force_eff = force - brake * positive_projection * gdir

        # Numerical invariant: P_perp(F_eff) == P_perp(F).
        f_perp = force - projection * gdir
        eff_projection = float(torch.dot(force_eff, gdir))
        fe_perp = force_eff - eff_projection * gdir
        orthogonal_error = float((fe_perp - f_perp).norm())
        return force_eff, projection, orthogonal_error

    def step(self):
        x = self._flat()
        force = -self._flat_grad()
        lr = self._lr_now()
        if self._v1 is None:
            self._v1 = torch.zeros(len(x))

        if not self._ready:
            self._cal.append(x.clone())
            if len(self._cal) >= self.cal_steps:
                self._calibrate()
            self._apply(lr * force)
            self.step_n += 1
            return

        # Geometry is evaluated against the previous rolling state.
        # The current x enters the reference only after the decision.
        energy, gx, magnitude = self._geo(x)

        if not self._recal and (self.step_n - self.cal_steps) >= self.recal_start:
            self._probe.append(energy)
            if len(self._probe) >= self.recal_win:
                q = float(np.quantile(self._probe, self.theta_q))
                if q > 1e-12:
                    self.theta = q
                self._recal = True

        # Use a genuinely unit direction so the orthogonal projection is exact.
        gx_norm = float(gx.norm())
        gdir = gx / max(gx_norm, 1e-12)
        if self.mode == "adversarial":
            force = force + self.m_adv * gdir
        projection = float(torch.dot(force, gdir))

        if self.mode == "ext7":
            cosine_positive = max(
                projection / (float(force.norm()) + 1e-12),
                0.0,
            )
            c = cosine_positive * (energy / (self.theta + 1e-12))
            mode_gain = c / (c + self.theta_u + 1e-12)
        else:
            mode_gain = self._gain(energy, magnitude)

        self.growth_gate = self._growth_gate(energy)
        target_gain = mode_gain * self.growth_gate

        d_gain = target_gain - self._g
        if d_gain < 0.0:
            d_gain = max(-self.u_rate, d_gain)
        self._g += d_gain

        brake = self._g
        if self.mode == "friction":
            xi = self.xi_base * (1.0 + self._g)
            brake = min(1.0, xi * self._g)

        force_eff, projection, orth_error = self._directional_force(
            force, gdir, brake
        )
        self.proj = projection
        self.brake = brake
        self.active = projection > 0.0 and brake > 1e-3
        self.orthogonal_error = orth_error

        self._v1 = self.beta1 * self._v1 + (1.0 - self.beta1) * force_eff
        t = self.step_n + 1
        delta = lr * (self._v1 / (1.0 - self.beta1**t))
        if torch.isfinite(delta).all():
            self._apply(delta)

        self._E_prev = energy
        self._roll(x)
        self.step_n += 1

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
