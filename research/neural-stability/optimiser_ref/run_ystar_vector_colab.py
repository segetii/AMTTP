"""
Vector Y* Colab benchmark.

Upload this file together with run_ystar_family_colab.py, then run:

    !python run_ystar_vector_colab.py

The scalar family already has a vector-valued adaptive plant and blockwise C*,
but one scalar control u. This counterpart gives every parameter tensor its own
control u_b and its own collapse direction g_b:

    F_eff,b = F_b - u_b <F_b, g_b>_+ / ||g_b||^2 g_b

Each correction remains parallel to its block-local collapse direction. No
global (1-u) gate is introduced, and every within-block orthogonal component
is unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from run_ystar_family_colab import (
    DEVICE,
    EPOCHS,
    LRS,
    SEEDS,
    YStarFamily,
    failed,
    make_data,
    make_model,
    run as run_scalar,
)


VECTOR_MODES = (
    "vE",
    "vunified",
    "vrobust",
    "vadversarial",
    "vfriction",
    "vext7",
)


class YStarVectorFamily(YStarFamily):
    """One Ext VII-compatible directional control per parameter tensor."""

    def __init__(self, params, lr=0.2, mode="vext7", **kwargs):
        if mode not in VECTOR_MODES:
            raise ValueError(f"unknown vector Y* mode: {mode}")
        self.vector_mode = mode
        scalar_mode = mode[1:]
        super().__init__(params, lr=lr, mode=scalar_mode, **kwargs)

        blocks = len(self._blocks)
        tensor_args = {"device": self.device, "dtype": self.state_dtype}
        self._u_vec = torch.zeros(blocks, **tensor_args)
        self._Fmax_b = torch.ones(blocks, **tensor_args)
        self.theta_b = torch.ones(blocks, **tensor_args)
        self.E_bar_b = torch.ones(blocks, **tensor_args)
        self.rho_b = torch.ones(blocks, **tensor_args)
        self.kappa_b = torch.ones(blocks, **tensor_args)
        self.V_slope_b = torch.full((blocks,), 2.0, **tensor_args)
        self.lmh_b = torch.ones(blocks, **tensor_args)

        self.block_active_fraction = 0.0
        self.selective = False
        self.u_spread = 0.0

    def _calibrate(self):
        """Calibrate scalar compatibility state and block-local HJB constants."""
        super()._calibrate()
        samples = torch.stack(self._cal)
        centered = samples - self._mu0
        weighted = centered.square() * self._Sinv

        for block, sl in enumerate(self._blocks):
            energies = weighted[:, sl].sum(1)
            theta = max(float(energies.median()), 1.0)
            e_bar = max(float(torch.quantile(energies, 0.95)), theta)
            g_norm = float(self._Sinv[sl].max())
            rho_min = float(self._Sinv[sl].min().clamp(min=1e-12))
            rho = 2.0 * self.kappa0**2 / max(theta + e_bar, 1e-12)
            c_sigma = (
                2.0
                * self.L_J**2
                * g_norm
                * max(float(self._Fmax_b[block]), 1.0) ** 2
                / rho_min
            )
            kappa_max = c_sigma / max(rho, 1e-12)

            self.theta_b[block] = theta
            self.E_bar_b[block] = e_bar
            self.rho_b[block] = rho
            self.kappa_b[block] = min(1.0, max(1e-6, kappa_max))
            self.V_slope_b[block] = 2.0 / max(rho, 1e-12)
            self.lmh_b[block] = 2.0 * float(self._Sinv[sl].max())

    def _energy_blocks(self, x):
        if self._mu_r is None:
            return torch.zeros(
                len(self._blocks), device=self.device, dtype=self.state_dtype
            ), torch.zeros_like(x)
        floor = self._var_r.max() * 1e-3 + 1e-12
        lam = self._var_r.clamp(min=floor)
        displacement = x - self._mu_r
        scaled = displacement / lam
        energies = torch.stack(
            [(displacement[sl] * scaled[sl]).sum() for sl in self._blocks]
        )
        return energies, 2.0 * scaled

    def _trial_blocks(self, x, energies, delta):
        blocks = len(self._blocks)
        if not torch.isfinite(delta).all():
            return torch.ones(
                blocks, dtype=torch.bool, device=self.device
            ), torch.full(
                (blocks,),
                float("inf"),
                device=self.device,
                dtype=self.state_dtype,
            )

        trial = x + delta
        if not torch.isfinite(trial).all():
            return torch.ones(
                blocks, dtype=torch.bool, device=self.device
            ), torch.full(
                (blocks,),
                float("inf"),
                device=self.device,
                dtype=self.state_dtype,
            )

        trial_energies, _ = self._energy_blocks(trial)
        stressed = torch.zeros(
            blocks, dtype=torch.bool, device=self.device
        )
        for block, sl in enumerate(self._blocks):
            left_chart = trial[sl].abs().max() > 1e4
            scale_jump = delta[sl].norm() > x[sl].norm() + 1.0
            energy_jump = (
                ~torch.isfinite(trial_energies[block])
                | (
                    trial_energies[block]
                    > 10.0
                    * torch.maximum(energies[block], self.theta_b[block])
                )
            )
            stressed[block] = left_chart | scale_jump | energy_jump
        return stressed, trial_energies

    def _hjb_block(self, force, gx, energy, block, force_alarm=False):
        if not math.isfinite(energy):
            return 1.0
        if energy < float(self.theta_b[block]) and not force_alarm:
            return 0.0
        g2 = float(torch.dot(gx, gx))
        f2 = float(torch.dot(force, force))
        if g2 < 1e-18 or f2 < 1e-18:
            return 0.0
        cos_pos = max(float(torch.dot(force, gx)), 0.0) / math.sqrt(g2 * f2)
        return (
            float(self.V_slope_b[block])
            * cos_pos
            / (2.0 * max(float(self.kappa_b[block]), 1e-12))
        )

    def _mode_targets(self, force, gx, energies, stressed, trial_energies):
        dots = torch.stack(
            [torch.dot(force[sl], gx[sl]) for sl in self._blocks]
        )
        g2 = torch.stack(
            [torch.dot(gx[sl], gx[sl]) for sl in self._blocks]
        )
        positive = (dots > 0.0) & (g2 > 1e-18)
        magnitude = g2.clamp_min(0.0).sqrt() + 1e-12

        if self.vector_mode == "vext7":
            f2 = torch.stack(
                [torch.dot(force[sl], force[sl]) for sl in self._blocks]
            )
            denom = (g2 * f2).clamp_min(1e-36).sqrt()
            cos_pos = dots.clamp_min(0.0) / denom
            raw = self.V_slope_b * cos_pos / (
                2.0 * self.kappa_b.clamp_min(1e-12)
            )
            raw = torch.where(
                torch.isfinite(trial_energies), raw, torch.ones_like(raw)
            )
            return torch.where(stressed & positive, raw, torch.zeros_like(raw))

        if self.vector_mode == "vE":
            raw = energies / (energies + self.theta_b + 1e-12)
        elif self.vector_mode in ("vunified", "vfriction"):
            a = magnitude / energies.clamp_min(1e-12).sqrt()
            kappa_n = torch.tanh(
                self.beta * (self.lmh_b / (a.square() + 1e-12))
            )
            energy_u = energies * (1.0 + kappa_n)
            raw = energy_u / (energy_u + self.theta_b + 1e-12)
        elif self.vector_mode in ("vrobust", "vadversarial"):
            q = energies + self.m_adv * magnitude
            raw = q / (q + self.theta_b + 1e-12)
        else:
            raise ValueError(self.vector_mode)
        return torch.where(positive, raw, torch.zeros_like(raw))

    def _clip_u_vec(self, target):
        target = target.clamp(0.0, 1.0)
        du = self.u_max
        lo = (self._u_vec - du).clamp(0.0, 1.0)
        hi = (self._u_vec + du).clamp(0.0, 1.0)
        return torch.maximum(lo, torch.minimum(hi, target))

    def _directional_force_blocks(self, force, gx, brakes):
        force_eff = force.double().clone()
        projections = torch.zeros(
            len(self._blocks), device=self.device, dtype=self.state_dtype
        )
        active = torch.zeros(
            len(self._blocks), dtype=torch.bool, device=self.device
        )
        max_orthogonal_error = 0.0
        errors = []

        for block, sl in enumerate(self._blocks):
            f_b = force[sl].double()
            g_b = gx[sl].double()
            g2 = torch.dot(g_b, g_b)
            valid = g2 > 1e-18
            fg = torch.dot(f_b, g_b)
            fg_pos = fg.clamp_min(0.0)
            brake = brakes[block].double()
            coefficient = (
                brake
                * fg_pos
                / g2.clamp_min(1e-18)
                * valid.to(dtype=torch.float64)
            )
            controlled = f_b - coefficient * g_b
            force_eff[sl] = controlled

            gdir = (
                g_b
                / g2.clamp_min(1e-18).sqrt()
                * valid.to(dtype=torch.float64)
            )
            projection = torch.dot(f_b, gdir)
            f_perp = f_b - projection * gdir
            controlled_projection = torch.dot(controlled, gdir)
            controlled_perp = controlled - controlled_projection * gdir
            error = (controlled_perp - f_perp).norm()

            projections[block] = projection.to(dtype=self.state_dtype)
            active[block] = valid & (brakes[block] > 1e-3) & (projection > 0.0)
            errors.append(error)

        if errors:
            max_orthogonal_error = float(torch.stack(errors).max())

        return (
            force_eff.to(dtype=force.dtype),
            projections,
            active,
            max_orthogonal_error,
        )

    def step(self):
        x = self._flat()
        grad = self._flat_grad()
        t = self.step_n + 1
        force, metric = self._adaptive_force(grad, t)

        self._F_max = max(self._F_max, float(force.norm()))
        block_force_norms = torch.stack(
            [force[sl].norm() for sl in self._blocks]
        )
        self._Fmax_b = torch.maximum(self._Fmax_b, block_force_norms)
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
            self._u_vec.zero_()
            self._g = 0.0
            self.active = False
            self.block_active_fraction = 0.0
            self.selective = False
            self.u_spread = 0.0
            self.brake = 0.0
            self.proj = 0.0
            self.orthogonal_error = 0.0
            self.growth_gate = 0.0
            self._commit(x, lr * force)
            return

        energies, gx = self._energy_blocks(x)
        if self.vector_mode == "vadversarial":
            force = force.clone()
            for sl in self._blocks:
                g_b = gx[sl]
                gnorm = g_b.norm()
                force[sl] = force[sl] + (
                    self.m_adv
                    * g_b
                    / gnorm.clamp_min(1e-12)
                    * (gnorm > 1e-12).to(dtype=self.state_dtype)
                )

        # Counterfactual requested-lr trial: C* protects the write, while
        # vext7 can still observe block stress that the cap would otherwise hide.
        delta_uncapped = self.lr * force
        stressed, trial_energies = self._trial_blocks(
            x, energies, delta_uncapped
        )
        targets = self._mode_targets(
            force, gx, energies, stressed, trial_energies
        )
        controls = self._clip_u_vec(targets)
        brakes = controls.clone()
        if self.vector_mode == "vfriction":
            brakes = (
                self.xi_base * (1.0 + controls) * controls
            ).clamp(max=1.0)

        force_eff, projections, active, orth_error = (
            self._directional_force_blocks(force, gx, brakes)
        )
        delta = lr * force_eff

        self._u_vec = controls
        diagnostics = torch.stack(
            (
                controls.median(),
                brakes.max(),
                projections.max(),
                active.float().mean(),
                active.sum().float(),
                controls.max() - controls.min(),
                energies.sum(),
            )
        ).detach().cpu().tolist()
        (
            self._g,
            self.brake,
            self.proj,
            self.block_active_fraction,
            active_count_raw,
            self.u_spread,
            self._E_prev,
        ) = diagnostics
        active_count = int(round(active_count_raw))
        self.active = active_count > 0
        self.selective = 0 < active_count < len(self._blocks)
        self.orthogonal_error = orth_error
        self.growth_gate = self.block_active_fraction
        self._commit(x, delta)

    @property
    def u_vector(self):
        return self._u_vec.clone()

    @property
    def gamma(self):
        return float(self._u_vec.median())


def make_vector_optimizer(name, model, lr):
    if name not in VECTOR_MODES:
        raise KeyError(name)
    return YStarVectorFamily(model.parameters(), lr=lr, mode=name)


def run_vector(name, lr, seed, kind):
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
    optimizer = make_vector_optimizer(name, model, lr)
    criterion = nn.MSELoss()
    initial = None

    controls = []
    active_blocks = []
    selective = []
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

            xb_b, yb_b = xb, yb
            optimizer.set_closure(
                lambda: criterion(model(xb_b).squeeze(-1), yb_b)
            )
            optimizer.step()

            controls.extend(
                optimizer.u_vector.detach().cpu().tolist()
            )
            active_blocks.append(float(optimizer.block_active_fraction))
            selective.append(float(optimizer.selective))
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
            float(((target - target.mean()) ** 2).sum()), 1e-12
        )

    return {
        "loss": loss,
        "r2": r2,
        "actblk": float(np.mean(active_blocks)) if active_blocks else 0.0,
        "u50": float(np.median(controls)) if controls else 0.0,
        "umax": float(np.max(controls)) if controls else 0.0,
        "select": float(np.mean(selective)) if selective else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
        "lam": float(np.median(lamhat)) if lamhat else 0.0,
        "lrmin": float(np.median(lrmins)) if lrmins else 0.0,
        "lrmax": float(np.median(lrmaxs)) if lrmaxs else 0.0,
    }


def run(name, lr, seed, kind):
    if name in VECTOR_MODES:
        return run_vector(name, lr, seed, kind)
    result = run_scalar(name, lr, seed, kind)
    if result is None:
        return None
    return {
        "loss": result["loss"],
        "r2": result["r2"],
        "actblk": result["active"],
        "u50": result["gamma"],
        "umax": result["gmax"],
        "select": 0.0,
        "ortherr": result["ortherr"],
        "lam": result["lam"],
        "lrmin": result["lrmin"],
        "lrmax": result["lrmax"],
    }


METHODS = ("Adam", "AdamW", "ext7") + VECTOR_MODES


def sweep(kind):
    print(f"\n{'=' * 142}")
    print(
        f"{kind} | device={DEVICE} | seeds={SEEDS} | "
        "vector u_b is one control per parameter tensor"
    )
    print(f"{'=' * 142}")
    print(
        f"{'method':<15}{'lr':>7}{'fail':>8}{'loss':>11}{'R2':>9}"
        f"{'actblk':>10}{'u50':>9}{'umax':>9}{'select':>10}"
        f"{'ortherr':>14}{'lam':>10}{'lrmin':>10}{'lrmax':>10}"
    )
    for lr in LRS:
        for method in METHODS:
            results = [run(method, lr, seed, kind) for seed in SEEDS]
            good = [result for result in results if result is not None]
            failures = len(results) - len(good)
            if not good:
                print(
                    f"{method:<15}{lr:>7g}{failures:>5}/{len(SEEDS)}"
                    f"{'n/a':>11}{'n/a':>9}{'n/a':>10}{'n/a':>9}"
                    f"{'n/a':>9}{'n/a':>10}{'n/a':>14}{'n/a':>10}"
                    f"{'n/a':>10}{'n/a':>10}"
                )
                continue
            print(
                f"{method:<15}{lr:>7g}{failures:>5}/{len(SEEDS)}"
                f"{np.median([r['loss'] for r in good]):>11.4f}"
                f"{np.median([r['r2'] for r in good]):>9.4f}"
                f"{np.median([r['actblk'] for r in good]):>10.3f}"
                f"{np.median([r['u50'] for r in good]):>9.3f}"
                f"{np.max([r['umax'] for r in good]):>9.3f}"
                f"{np.median([r['select'] for r in good]):>10.3f}"
                f"{np.max([r['ortherr'] for r in good]):>14.3e}"
                f"{np.median([r['lam'] for r in good]):>10.2f}"
                f"{np.median([r['lrmin'] for r in good]):>10.4f}"
                f"{np.median([r['lrmax'] for r in good]):>10.4f}"
            )


if __name__ == "__main__":
    print("Vector Y*: block-local controls on the normalized adaptive plant")
    print("No global gate; C* remains blockwise; scalar ext7 is a reference")
    print(f"device: {DEVICE}")
    sweep("linear")
    sweep("mlp")
    print(
        "\nRequired invariant: every vector Y* block ortherr remains "
        "near floating-point zero."
    )
