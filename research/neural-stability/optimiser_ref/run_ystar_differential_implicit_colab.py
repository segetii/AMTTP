"""
Differential Implicit Y*: low-rank backward-Euler filtering from secants.

Upload these six files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_production_colab.py
    run_ystar_secant_production_colab.py
    run_ystar_differential_implicit_colab.py

Then run:

    !python run_ystar_differential_implicit_colab.py

The blockwise C* variants scale an entire tensor when one direction is sharp.
This variant instead builds a rank-2 curvature subspace from accepted
differentials and applies a linearly implicit update only in that subspace.

In transformed coordinates x=M^(-1/2) theta:

    p_i = M^(-1/2) s_i
    q_i = M^( 1/2) y_i  ~= A p_i
    A   = M^(1/2) G M^(1/2)

For P=[p_i]=Q Sigma V^T and Y=[q_i]:

    A Q ~= Y V Sigma^(-1)
    T    = PSD( sym(Q^T A Q) )

The filtered update is

    a       = Q^T g_tilde
    a_safe  = (I + lr T)^(-1) a
    dx      = -lr [g_tilde - Q a + Q a_safe]
    dtheta  = M^(1/2) dx

Flat/unmodelled directions retain the full raw adaptive gain. Sharp represented
directions receive the backward-Euler factor 1/(1+lr*lambda). The secant norm
guard remains available for unmodelled emergencies. The hadaptive Extension VII
projector is applied after this plant filter.

Two raw bfloat16 differential pairs are retained per block. The s/y history
costs two FP32 parameter copies, plus the current metric and temporary rank-2
workspaces. No HVP is used. Every fourth step performs one additional backward
on the same minibatch after the write, producing a true local gradient secant
for subsequent steps rather than comparing unrelated shuffled minibatches.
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
    YStarFamily,
    failed,
    make_data,
    make_model,
)
from run_ystar_production_colab import (
    SEEDS8,
    YStarProduction,
    wilson,
)
from run_ystar_secant_production_colab import YStarSecantProduction
from run_ystar_vector_handover_colab import YStarVectorHandover


METHODS = (
    "Adam",
    "AdamW",
    "hadaptive",
    "norm_production",
    "secant_production",
    "implicit_production",
)


class YStarDifferentialImplicit(YStarSecantProduction):
    """Raw adaptive plant with a low-rank PSD backward-Euler filter."""

    def __init__(
        self,
        params,
        lr=0.05,
        implicit_history=2,
        history_dtype=torch.bfloat16,
        differential_interval=4,
        **kwargs,
    ):
        kwargs["emergency_ratio"] = min(
            float(kwargs.get("emergency_ratio", 1.0)), 1.0
        )
        super().__init__(params, lr=lr, **kwargs)
        self.implicit_history = int(max(1, implicit_history))
        self.history_dtype = history_dtype
        self.differential_interval = int(max(1, differential_interval))
        self._implicit_s = [[] for _ in self._blocks]
        self._implicit_y = [[] for _ in self._blocks]
        self._implicit_rank_b = torch.zeros(
            len(self._blocks), device=self.device, dtype=self.state_dtype
        )

        self.implicit_rank = 0.0
        self.implicit_shrink = 1.0
        self.implicit_covered_fraction = 0.0

    def _update_alpha(self):
        # The implicit spectral filter replaces scalar metric normalization.
        # Unknown startup blocks remain normalized until an exact probe exists.
        self._alpha_b = (~self._exact_seen).to(dtype=self.state_dtype)
        target, criticality = self._alpha_target()
        self._criticality_b = criticality
        self.alpha_median = 0.0
        self.alpha_min = 0.0
        self.alpha_max = 0.0
        self.criticality_max = float(criticality.max())

    def _store_implicit_pair(self, block, s, y):
        stored_s = s.detach().to(dtype=self.history_dtype)
        stored_y = y.detach().to(dtype=self.history_dtype)
        if not torch.isfinite(stored_s).all() or not torch.isfinite(
            stored_y
        ).all():
            return False
        self._implicit_s[block].append(stored_s)
        self._implicit_y[block].append(stored_y)
        if len(self._implicit_s[block]) > self.implicit_history:
            self._implicit_s[block].pop(0)
            self._implicit_y[block].pop(0)
        return True

    def _accept_secant(self, block, s, y, metric):
        if (
            not torch.isfinite(s).all()
            or not torch.isfinite(y).all()
            or not torch.isfinite(metric).all()
        ):
            return False
        accepted = super()._accept_secant(block, s, y, metric)
        if accepted:
            return self._store_implicit_pair(block, s, y)
        return False

    def _implicit_model(self, block, metric):
        if not self._implicit_s[block]:
            return None
        mh = metric.clamp(1e-16, 1e16).sqrt()
        s_matrix = torch.stack(
            [
                value.to(dtype=self.state_dtype) / mh
                for value in self._implicit_s[block]
            ],
            dim=1,
        )
        y_matrix = torch.stack(
            [
                value.to(dtype=self.state_dtype) * mh
                for value in self._implicit_y[block]
            ],
            dim=1,
        )

        try:
            q_basis, singular, vh = torch.linalg.svd(
                s_matrix, full_matrices=False
            )
        except RuntimeError:
            return None
        if singular.numel() == 0:
            return None
        tolerance = (
            max(s_matrix.shape)
            * torch.finfo(singular.dtype).eps
            * singular.max()
        )
        keep = singular > tolerance
        if not bool(keep.any()):
            return None
        q_basis = q_basis[:, keep]
        singular = singular[keep]
        v_basis = vh[keep, :].T

        # From P=Q Sigma V^T and A P=Y:
        # A Q ~= Y V Sigma^-1.
        aq = (y_matrix @ v_basis) / singular[None, :]
        projected = q_basis.T @ aq
        projected = 0.5 * (projected + projected.T)
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(
                projected.double()
            )
        except RuntimeError:
            return None
        positive = eigenvalues > (
            1e-8 * eigenvalues.abs().max().clamp_min(1.0)
        )
        if not bool(positive.any()):
            return None
        eigenvalues = eigenvalues[positive].to(self.state_dtype)
        eigenvectors = eigenvectors[:, positive].to(self.state_dtype)
        # Rotate Q into the positive-curvature eigendirections. Rank now means
        # actual damping authority, not merely the number of stored vectors.
        positive_basis = q_basis @ eigenvectors
        projected_psd = torch.diag(eigenvalues)
        return positive_basis, projected_psd

    def _apply_implicit_filter(self, force, metric, mhat):
        filtered_force = force.clone()
        ranks = []
        shrinkages = []
        covered = 0
        for block, sl in enumerate(self._blocks):
            model = self._implicit_model(block, metric[sl])
            if model is None:
                self._implicit_rank_b[block] = 0.0
                ranks.append(0.0)
                continue
            basis, curvature = model
            mh = metric[sl].clamp(1e-16, 1e16).sqrt()
            transformed_gradient = mh * mhat[sl]
            coefficients = basis.T @ transformed_gradient
            identity = torch.eye(
                curvature.shape[0],
                device=self.device,
                dtype=self.state_dtype,
            )
            try:
                safe_coefficients = torch.linalg.solve(
                    identity + self.lr * curvature,
                    coefficients,
                )
            except RuntimeError:
                self._implicit_rank_b[block] = 0.0
                ranks.append(0.0)
                continue

            filtered_gradient = (
                transformed_gradient
                - basis @ coefficients
                + basis @ safe_coefficients
            )
            filtered_force[sl] = -mh * filtered_gradient
            rank = float(curvature.shape[0])
            self._implicit_rank_b[block] = rank
            ranks.append(rank)
            covered += 1
            before = transformed_gradient.norm()
            after = filtered_gradient.norm()
            if float(before) > 1e-16:
                shrinkages.append(float(after / before))

        self.implicit_rank = float(np.mean(ranks)) if ranks else 0.0
        self.implicit_shrink = (
            float(np.mean(shrinkages)) if shrinkages else 1.0
        )
        self.implicit_covered_fraction = covered / max(
            len(self._blocks), 1
        )
        return filtered_force

    def _adaptive_force(self, grad, t):
        # Parent updates moments and constructs the raw metric because
        # _update_alpha() above fixes probed blocks at alpha zero.
        force, metric = super()._adaptive_force(grad, t)
        mhat = self._m1 / (1.0 - self.beta1**t)
        force = self._apply_implicit_filter(force, metric, mhat)
        self._last_metric = metric.detach()
        return force, metric

    def _update_lam(self, grad, metric):
        """Exact initialization/recalibration; true secants arrive post-step."""
        t = self.step_n + 1
        signal = self._m1 / (1.0 - self.beta1**t)
        if not bool(self._exact_seen.all()):
            blocks = [
                block
                for block, seen in enumerate(self._exact_seen)
                if not bool(seen)
            ]
        elif self.step_n % self.exact_interval == 0:
            blocks = [self._exact_cursor % len(self._blocks)]
            self._exact_cursor += 1
        else:
            blocks = []

        exact_count = 0
        for block in blocks:
            if self._exact_probe(grad, metric, signal, block) is not None:
                exact_count += 1
        self.exact_probe_fraction = exact_count / max(len(self._blocks), 1)
        self._publish_curvature()
        if self._ready:
            _, self._criticality_b = self._alpha_target()
            self.criticality_max = float(self._criticality_b.max())

    def _post_step_differential(self, x_before, grad_before):
        if self._closure is None or (
            self.step_n % self.differential_interval != 0
        ):
            return
        metric = getattr(self, "_last_metric", None)
        if metric is None:
            return

        saved = self._save_grads()
        for parameter in self.params:
            if parameter.grad is not None:
                parameter.grad.zero_()
        grad_after = None
        try:
            loss_after = self._closure()
            if torch.is_tensor(loss_after) and torch.isfinite(loss_after).all():
                loss_after.backward()
                grad_after = self._flat_grad()
        except Exception:
            grad_after = None
        finally:
            self._restore_grads(saved)
        if grad_after is None:
            return

        s_all = self._flat() - x_before
        y_all = grad_after - grad_before
        attempted = 0
        accepted = 0
        for block, sl in enumerate(self._blocks):
            attempted += 1
            if self._accept_secant(
                block, s_all[sl], y_all[sl], metric[sl]
            ):
                accepted += 1
        self.secant_attempted += attempted
        self.secant_accepted += accepted
        self.secant_accept_fraction = (
            self.secant_accepted / self.secant_attempted
            if self.secant_attempted
            else 0.0
        )
        self._publish_curvature()

    def step(self):
        # The same-batch endpoint differential is collected after the write and
        # becomes available to the next step. The current write remains guarded
        # by the exact/previous residual estimate.
        x_before = self._flat().detach().clone()
        grad_before = self._flat_grad().detach().clone()
        super().step()
        self._post_step_differential(x_before, grad_before)

    def _lr_cstar(self, lr, n):
        """Emergency residual guard; represented directions are implicit."""
        lr_vec = torch.full(
            (n,), float(lr), device=self.device, dtype=self.state_dtype
        )
        boundary = 2.0 * self.c_safety
        capped_blocks = []
        for block, sl in enumerate(self._blocks):
            cap = float(lr)
            if not bool(self._exact_seen[block]):
                # An unknown block is normalized by _update_alpha and held
                # until its same-batch startup probe succeeds.
                cap = 0.0
            # Directional C* remains as the causal one-step guard: a new
            # same-batch secant is only available after the current write.
            if bool(self._dir_seen[block]):
                directional = float(self._dir_curv[block])
                if directional > 0.0:
                    cap = min(cap, boundary / directional)

            if bool(self._guard_seen[block]):
                guard = float(self._guard_curv[block])
                if guard > 0.0:
                    cap = min(
                        cap,
                        boundary * self.emergency_ratio / guard,
                    )
            lr_vec[sl] = cap
            capped_blocks.append(cap < float(lr) * (1.0 - 1e-7))

        self.cstar_cap_fraction = sum(capped_blocks) / max(
            len(capped_blocks), 1
        )
        self.cstar_cap_active = any(capped_blocks)
        return lr_vec


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "hadaptive":
        return YStarVectorHandover(params, lr=lr, mode="hadaptive")
    if name == "norm_production":
        return YStarProduction(params, lr=lr)
    if name == "secant_production":
        return YStarSecantProduction(params, lr=lr)
    if name == "implicit_production":
        return YStarDifferentialImplicit(params, lr=lr)
    raise KeyError(name)


def _flat_params(model):
    return torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).clone()


def run(name, lr, seed):
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x[:split], y[:split]),
        batch_size=128,
        shuffle=True,
        pin_memory=DEVICE.type == "cuda",
    )
    model = make_model("mlp").to(DEVICE)
    optimizer = make_optimizer(name, model, lr)
    ystar = isinstance(optimizer, YStarFamily)
    production = isinstance(optimizer, YStarProduction)
    secant = isinstance(optimizer, YStarSecantProduction)
    implicit = isinstance(optimizer, YStarDifferentialImplicit)
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    controls = []
    active_blocks = []
    alphas = []
    caps = []
    directional = []
    guards = []
    accepts = []
    ranks = []
    shrinkages = []
    coverage = []
    ortherr = []

    for _ in range(EPOCHS):
        for xb, yb in train:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            value = float(loss.detach())
            loss.backward()
            grads = [
                parameter.grad.detach().reshape(-1)
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            grad_norm = float(torch.cat(grads).norm()) if grads else 0.0
            if initial is None and math.isfinite(value):
                initial = value
            if failed(value, initial or value, grad_norm):
                return None

            if ystar:
                xb_b, yb_b = xb, yb
                optimizer.set_closure(
                    lambda: criterion(model(xb_b).squeeze(-1), yb_b)
                )

            before = _flat_params(model)
            optimizer.step()
            after = _flat_params(model)
            moved = float((after - before).norm())
            rel_steps.append(moved / max(float(before.norm()), 1e-12))

            if ystar:
                active_blocks.append(
                    float(getattr(optimizer, "block_active_fraction", 0.0))
                )
                u = getattr(optimizer, "u_vector", None)
                if u is not None:
                    controls.extend(u.detach().cpu().tolist())
                ortherr.append(float(optimizer.orthogonal_error))
            if production:
                alphas.append(float(optimizer.alpha_median))
                caps.append(float(optimizer.cstar_cap_fraction))
            if secant:
                directional.append(float(optimizer.directional_curvature))
                guards.append(float(optimizer.guard_curvature))
                if optimizer.secant_attempted:
                    accepts.append(float(optimizer.secant_accept_fraction))
            if implicit:
                ranks.append(float(optimizer.implicit_rank))
                shrinkages.append(float(optimizer.implicit_shrink))
                coverage.append(float(optimizer.implicit_covered_fraction))

    model.eval()
    with torch.no_grad():
        pred = model(x[split:].to(DEVICE)).squeeze(-1)
        target = y[split:].to(DEVICE)
        if not torch.isfinite(pred).all():
            return None
        loss = float(criterion(pred, target))
        if failed(loss, initial or loss, 0.0):
            return None
        r2 = 1.0 - float(((target - pred) ** 2).sum()) / max(
            float(((target - target.mean()) ** 2).sum()), 1e-12
        )

    return {
        "loss": loss,
        "r2": r2,
        "relstep": float(np.median(rel_steps)) if rel_steps else 0.0,
        "actblk": float(np.mean(active_blocks)) if active_blocks else 0.0,
        "u50": float(np.median(controls)) if controls else 0.0,
        "alpha": float(np.median(alphas)) if alphas else (
            1.0 if ystar else 0.0
        ),
        "capblk": float(np.mean(caps)) if caps else 0.0,
        "dircurv": float(np.median(directional)) if directional else 0.0,
        "guard": float(np.median(guards)) if guards else 0.0,
        "accept": float(np.median(accepts)) if accepts else 0.0,
        "rank": float(np.median(ranks)) if ranks else 0.0,
        "shrink": float(np.median(shrinkages)) if shrinkages else 1.0,
        "coverage": float(np.median(coverage)) if coverage else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
    }


def summarise(results):
    good = [result for result in results if result is not None]
    total = len(results)
    survived = len(good)
    lo, hi = wilson(survived, total)
    if not good:
        return {
            "survived": survived,
            "total": total,
            "lo": lo,
            "hi": hi,
            "loss": None,
        }
    losses = [result["loss"] for result in good]
    row = {
        "survived": survived,
        "total": total,
        "lo": lo,
        "hi": hi,
        "loss": float(np.median(losses)),
        "q1": float(np.percentile(losses, 25)),
        "q3": float(np.percentile(losses, 75)),
        "ortherr": float(np.max([result["ortherr"] for result in good])),
    }
    for key in (
        "r2",
        "relstep",
        "actblk",
        "u50",
        "alpha",
        "capblk",
        "dircurv",
        "guard",
        "accept",
        "rank",
        "shrink",
        "coverage",
    ):
        row[key] = float(np.median([result[key] for result in good]))
    return row


def print_row(method, row):
    survival = f"{row['survived']}/{row['total']}"
    interval = f"[{row['lo']:.2f},{row['hi']:.2f}]"
    if row["loss"] is None:
        print(
            f"{method:<20}{survival:>9}{interval:>14}{'fail':>11}"
            f"{'n/a':>9}{'n/a':>12}{'n/a':>9}{'n/a':>8}"
            f"{'n/a':>9}{'n/a':>8}{'n/a':>10}{'n/a':>13}",
            flush=True,
        )
        return
    print(
        f"{method:<20}{survival:>9}{interval:>14}{row['loss']:>11.4f}"
        f"{row['r2']:>9.4f}{row['relstep']:>12.3e}"
        f"{row['capblk']:>9.3f}{row['rank']:>8.3f}"
        f"{row['shrink']:>9.3f}{row['coverage']:>8.3f}"
        f"{row['accept']:>10.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep():
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 141}")
        print(
            f"mlp | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "rank-2 differential implicit filter"
        )
        print(f"{'=' * 141}")
        print(
            f"{'method':<20}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'capblk':>9}{'rank':>8}"
            f"{'shrink':>9}{'cover':>8}{'accept':>10}{'ortherr':>13}"
        )
        for method in METHODS:
            row = summarise(
                [run(method, lr, seed) for seed in SEEDS8]
            )
            table[(lr, method)] = row
            print_row(method, row)
    return table


def conclusion(table):
    print(f"\n{'=' * 141}")
    print("quality among settings with no observed failure (8/8)")
    print(f"{'=' * 141}")
    print(f"{'method':<20}{'best lr':>10}{'best loss':>12}{'clean lrs':>12}")
    for method in METHODS:
        clean = [
            (lr, table[(lr, method)]["loss"])
            for lr in LRS
            if table[(lr, method)]["loss"] is not None
            and table[(lr, method)]["survived"]
            == table[(lr, method)]["total"]
        ]
        if not clean:
            print(f"{method:<20}{'n/a':>10}{'none':>12}{0:>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{method:<20}{lr:>10g}{loss:>12.4f}{len(clean):>12}")

    print(f"\n{'=' * 141}")
    print("implicit production diagnostics")
    print(f"{'=' * 141}")
    print(
        f"{'lr':>7}{'survive':>10}{'loss':>11}{'capblk':>10}"
        f"{'dircurv':>11}{'guard':>11}{'rank':>9}"
        f"{'shrink':>10}{'cover':>9}{'accept':>10}"
    )
    for lr in LRS:
        row = table[(lr, "implicit_production")]
        survival = f"{row['survived']}/{row['total']}"
        if row["loss"] is None:
            print(f"{lr:>7g}{survival:>10}{'fail':>11}")
            continue
        print(
            f"{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
            f"{row['capblk']:>10.3f}{row['dircurv']:>11.2f}"
            f"{row['guard']:>11.2f}{row['rank']:>9.3f}"
            f"{row['shrink']:>10.3f}{row['coverage']:>9.3f}"
            f"{row['accept']:>10.3f}"
        )


if __name__ == "__main__":
    print("Differential Implicit Y*: low-rank backward-Euler filtering")
    print(f"device: {DEVICE}")
    results = sweep()
    conclusion(results)
    print(
        "\nInterpretation:"
        "\n  rank/cover near zero -> secants did not build an implicit model"
        "\n  shrink near one      -> learned curvature is too small to matter"
        "\n  lower capblk with 8/8 survival -> spectral filtering replaces C*"
        "\n  low-lr loss near Adam with high-lr survival -> target achieved"
        "\n  compare quality only at equal survivor counts"
    )
