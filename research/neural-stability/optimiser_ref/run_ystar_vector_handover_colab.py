"""
Vector Y* handover benchmark: C* protects startup, then leaves the plant.

Upload these three files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py

Then run:

    !python run_ystar_vector_handover_colab.py

For t < cal_steps, blockwise C* bounds the uncalibrated adaptive plant.
For t >= cal_steps, C* neither probes nor caps. The original h* controllers
retain their definitions. hstate7 instead uses only the current state:

    delta_b = lr * [
        F_b - u_b <F_b, g_b>_+ / ||g_b||^2 g_b
    ]

hstate7 combines the current robust collapse state with the Ext VII directional
actuator. It has no trial step, future loss, or Hessian prediction and preserves
the orthogonal component of F_b exactly.

hadaptive fixes the dormancy defect measured by the ablation probe. The frozen
calibration theta_b is an absolute level set while the parameters are still
nearly stationary, so ordinary travel keeps every block above it and the control
never stands down. Here the threshold tracks each block's own recent scale:

    theta_run_b = kappa_theta * scale_b
    r_b         = q_b / theta_run_b
    u_b         = clip((r_b - 1) / (r_b + 1), 0, 1)

scale_b is updated only while the block is dormant, so a live excursion can
never raise the threshold that is supposed to catch it.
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
    failed,
    make_data,
    make_model,
)
from run_ystar_vector_colab import (
    YStarVectorFamily,
    run as run_continuous,
)


HANDOVER_MODES = (
    "hE",
    "hunified",
    "hrobust",
    "hadversarial",
    "hfriction",
    "hext7",
    "hstate7",
    "hadaptive",
)


TRIAL_FREE_MODES = ("hstate7", "hadaptive")


class YStarVectorHandover(YStarVectorFamily):
    """Vector controls with C* confined to the calibration window."""

    def __init__(
        self,
        params,
        lr=0.2,
        mode="hext7",
        kappa_theta=2.0,
        scale_rho_up=0.98,
        scale_rho_down=0.9,
        **kwargs,
    ):
        if mode not in HANDOVER_MODES:
            raise ValueError(f"unknown handover Y* mode: {mode}")
        self.handover_mode = mode
        if mode == "hstate7":
            vector_mode = "vext7"
        elif mode == "hadaptive":
            vector_mode = "vrobust"
        else:
            vector_mode = "v" + mode[1:]
        super().__init__(params, lr=lr, mode=vector_mode, **kwargs)
        self.startup_cstar_active = True
        self.kappa_theta = float(kappa_theta)
        self.scale_rho_up = float(scale_rho_up)
        self.scale_rho_down = float(scale_rho_down)
        self._scale_b = None
        self.dormant_fraction = 1.0

    def _calibrate(self):
        super()._calibrate()
        self._scale_b = self.theta_b.clone()

    def _update_lam(self, grad, metric):
        """Freeze the startup C* estimate once block controls are calibrated."""
        if self._ready:
            return
        super()._update_lam(grad, metric)

    def _lr_cstar(self, lr, n):
        """Use C* before calibration and requested lr after calibration."""
        if self._ready:
            self.startup_cstar_active = False
            return torch.full(
                (n,),
                float(lr),
                device=self.device,
                dtype=self.state_dtype,
            )
        self.startup_cstar_active = True
        return super()._lr_cstar(lr, n)

    def _trial_blocks(self, x, energies, delta):
        """These modes have no counterfactual trial or predictive alarm."""
        if self.handover_mode in TRIAL_FREE_MODES:
            return torch.zeros(
                len(self._blocks), dtype=torch.bool, device=self.device
            ), energies
        return super()._trial_blocks(x, energies, delta)

    def _robust_state(self, force, gx, energies):
        """Shared current-state quantities: q_b and the outward-motion mask."""
        dots = torch.stack(
            [torch.dot(force[sl], gx[sl]) for sl in self._blocks]
        )
        g2 = torch.stack(
            [torch.dot(gx[sl], gx[sl]) for sl in self._blocks]
        )
        positive = (dots > 0.0) & (g2 > 1e-18)
        magnitude = g2.clamp_min(0.0).sqrt() + 1e-12
        return energies + self.m_adv * magnitude, positive

    def _adaptive_targets(self, force, gx, energies):
        """Excursion relative to each block's own tracked energy scale."""
        q, positive = self._robust_state(force, gx, energies)
        if self._scale_b is None:
            self._scale_b = self.theta_b.clone()

        threshold = (self.kappa_theta * self._scale_b).clamp_min(1e-12)
        ratio = q / threshold
        target = ((ratio - 1.0) / (ratio + 1.0)).clamp(0.0, 1.0)
        target = torch.where(
            torch.isfinite(q), target, torch.ones_like(target)
        )
        target = torch.where(positive, target, torch.zeros_like(target))

        # Anti-windup: only a dormant block feeds its own threshold, so an
        # excursion in progress can never raise the level meant to catch it.
        dormant = (target <= 0.0) & torch.isfinite(q)
        rho = torch.where(
            q > self._scale_b,
            torch.full_like(q, self.scale_rho_up),
            torch.full_like(q, self.scale_rho_down),
        )
        tracked = rho * self._scale_b + (1.0 - rho) * q.clamp_min(0.0)
        self._scale_b = torch.where(
            dormant, tracked, self._scale_b
        ).clamp_min(1e-12)
        self.dormant_fraction = float(dormant.float().mean())
        return target

    def _mode_targets(self, force, gx, energies, stressed, trial_energies):
        """Current-state robust risk with the Ext VII directional actuator."""
        if self.handover_mode == "hadaptive":
            return self._adaptive_targets(force, gx, energies)
        if self.handover_mode != "hstate7":
            return super()._mode_targets(
                force, gx, energies, stressed, trial_energies
            )

        dots = torch.stack(
            [torch.dot(force[sl], gx[sl]) for sl in self._blocks]
        )
        g2 = torch.stack(
            [torch.dot(gx[sl], gx[sl]) for sl in self._blocks]
        )
        positive = (dots > 0.0) & (g2 > 1e-18)

        # q is the robust current collapse state already validated by hrobust.
        # It starts acting before a discrete update can jump across a hard
        # boundary, but uses no trial or future-state estimate.
        magnitude = g2.clamp_min(0.0).sqrt() + 1e-12
        q = energies + self.m_adv * magnitude
        risk = q / (q + self.theta_b + 1e-12)

        # The actuator below already scales damping by <F,g>_+. Multiplying u
        # by cosine here would count alignment twice and suppress control as
        # cos^2 in high-dimensional blocks.
        target = risk
        target = torch.where(
            torch.isfinite(energies),
            target,
            torch.ones_like(target),
        )
        return torch.where(positive, target, torch.zeros_like(target))

    def _clip_u_vec(self, target):
        if self.handover_mode not in TRIAL_FREE_MODES:
            return super()._clip_u_vec(target)
        return target.clamp(0.0, 1.0)


def make_optimizer(name, model, lr):
    if name not in HANDOVER_MODES:
        raise KeyError(name)
    return YStarVectorHandover(model.parameters(), lr=lr, mode=name)


def run_handover(name, lr, seed, kind):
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

    controls = []
    active_blocks = []
    selective = []
    cstar_active = []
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
            cstar_active.append(float(optimizer.startup_cstar_active))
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
        "cstar": float(np.mean(cstar_active)) if cstar_active else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
        "lam": float(np.median(lamhat)) if lamhat else 0.0,
        "lrmin": float(np.median(lrmins)) if lrmins else 0.0,
        "lrmax": float(np.median(lrmaxs)) if lrmaxs else 0.0,
    }


def run(name, lr, seed, kind):
    if name in HANDOVER_MODES:
        return run_handover(name, lr, seed, kind)
    result = run_continuous(name, lr, seed, kind)
    if result is None:
        return None
    result = dict(result)
    result["cstar"] = 1.0 if name.startswith("v") else 0.0
    return result


METHODS = ("Adam", "AdamW", "vext7") + HANDOVER_MODES


def sweep(kind):
    print(f"\n{'=' * 150}")
    print(
        f"{kind} | device={DEVICE} | seeds={SEEDS} | "
        "h* = startup C* then vector-control-only handover"
    )
    print(f"{'=' * 150}")
    print(
        f"{'method':<15}{'lr':>7}{'fail':>8}{'loss':>11}{'R2':>9}"
        f"{'actblk':>10}{'u50':>9}{'umax':>9}{'select':>10}"
        f"{'C*frac':>9}{'ortherr':>14}{'lam':>10}{'lrmin':>10}"
        f"{'lrmax':>10}"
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
                    f"{'n/a':>9}{'n/a':>10}{'n/a':>9}{'n/a':>14}"
                    f"{'n/a':>10}{'n/a':>10}{'n/a':>10}"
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
                f"{np.median([r['cstar'] for r in good]):>9.3f}"
                f"{np.max([r['ortherr'] for r in good]):>14.3e}"
                f"{np.median([r['lam'] for r in good]):>10.2f}"
                f"{np.median([r['lrmin'] for r in good]):>10.4f}"
                f"{np.median([r['lrmax'] for r in good]):>10.4f}"
            )


if __name__ == "__main__":
    print("Vector Y* handover: C* startup, then block controllers alone")
    print("vext7 keeps continuous C* as the safety-reference competitor")
    print(f"device: {DEVICE}")
    sweep("linear")
    sweep("mlp")
    print(
        "\nRequired handover: h* C*frac is calibration-only and post-calibration "
        "lrmin=lrmax=requested lr."
    )
