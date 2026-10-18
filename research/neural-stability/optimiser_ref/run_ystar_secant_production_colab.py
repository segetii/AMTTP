"""
Multi-secant production Y*: cheap curvature with an emergency hard guard.

Upload these five files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_production_colab.py
    run_ystar_secant_production_colab.py

Then run:

    !python run_ystar_secant_production_colab.py

The norm-C* production baseline survived 8/8 at every tested lr, but capped
20% of blocks even at lr=0.01 and therefore lost quality. This variant separates
the quality and emergency signals:

    s_b = theta_t,b - theta_(t-1),b
    y_b = mhat_t,b  - mhat_(t-1),b
    p_b = M_b^(-1/2) s_b
    q_b = M_b^( 1/2) y_b

    lambda_dir = max(0, p_b^T q_b / p_b^T p_b)
    nu_norm    = ||q_b|| / ||p_b||

lambda_dir drives the adaptive gain and ordinary C* boundary. A four-pair
sketched secant history estimates broader block curvature through the tiny
generalized eigenproblem

    0.5 (S^T Y + Y^T S) v = lambda (S^T S + ridge I) v.

The broader norm/top signal is only an emergency guard and is allowed a wider
margin than the directional signal. One same-batch exact directional probe
initializes every block; after startup only one rotating block is recalibrated
every exact_interval steps. Ordinary steps require no extra backward pass.

Secants use bias-corrected momentum rather than raw minibatch gradients to
reduce batch-to-batch noise. Curvature updates are accepted only when the
secant has positive curvature and sufficient alignment.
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
from run_ystar_vector_handover_colab import YStarVectorHandover


METHODS = (
    "Adam",
    "AdamW",
    "hadaptive",
    "norm_production",
    "secant_production",
)


class YStarSecantProduction(YStarProduction):
    """Dynamic-gain Y* driven by free blockwise multi-secant curvature."""

    def __init__(
        self,
        params,
        lr=0.05,
        history_size=4,
        sketch_size=512,
        secant_beta=0.80,
        guard_decay=0.98,
        min_alignment=0.02,
        emergency_ratio=2.0,
        exact_interval=64,
        **kwargs,
    ):
        super().__init__(params, lr=lr, **kwargs)
        if not 0.0 <= secant_beta < 1.0:
            raise ValueError("secant_beta must be in [0, 1)")
        if not 0.0 <= guard_decay <= 1.0:
            raise ValueError("guard_decay must be in [0, 1]")
        if not 0.0 <= min_alignment <= 1.0:
            raise ValueError("min_alignment must be in [0, 1]")
        self.history_size = int(max(1, history_size))
        self.sketch_size = int(max(8, sketch_size))
        self.secant_beta = float(secant_beta)
        self.guard_decay = float(guard_decay)
        self.min_alignment = float(min_alignment)
        self.emergency_ratio = float(max(1.0, emergency_ratio))
        self.exact_interval = int(max(1, exact_interval))

        blocks = len(self._blocks)
        tensor_args = {"device": self.device, "dtype": self.state_dtype}
        self._dir_curv = torch.zeros(blocks, **tensor_args)
        self._guard_curv = torch.zeros(blocks, **tensor_args)
        self._norm_curv = torch.zeros(blocks, **tensor_args)
        self._dir_seen = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self._guard_seen = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self._exact_seen = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )

        self._prev_x = None
        self._prev_signal = None
        self._secant_s = [[] for _ in self._blocks]
        self._secant_y = [[] for _ in self._blocks]
        self._sketch_indices = [
            self._make_sketch_indices(sl.stop - sl.start)
            for sl in self._blocks
        ]
        self._exact_cursor = 0
        self.secant_accepted = 0
        self.secant_attempted = 0

        self.directional_curvature = 0.0
        self.guard_curvature = 0.0
        self.norm_curvature = 0.0
        self.secant_accept_fraction = 0.0
        self.exact_probe_fraction = 0.0

    def _make_sketch_indices(self, size):
        count = min(size, self.sketch_size)
        if count >= size:
            return torch.arange(size, device=self.device)
        # Deterministic, approximately uniform coordinate sketch. Scaling is
        # unnecessary because it cancels in the generalized Rayleigh quotient.
        return torch.linspace(
            0, size - 1, steps=count, device=self.device
        ).round().long().unique()

    def _lambda_vector(self):
        values = torch.where(
            self._dir_seen,
            self._dir_curv,
            torch.full_like(self._dir_curv, float("nan")),
        )
        return values

    def _update_scalar_ema(self, tensor, seen, block, value):
        value = value.detach().to(dtype=self.state_dtype)
        if bool(seen[block]):
            tensor[block] = (
                self.secant_beta * tensor[block]
                + (1.0 - self.secant_beta) * value
            )
        else:
            tensor[block] = value
            seen[block] = True

    def _append_history(self, block, s, y):
        index = self._sketch_indices[block]
        s_sketch = s[index].detach().to(dtype=self.state_dtype)
        y_sketch = y[index].detach().to(dtype=self.state_dtype)
        self._secant_s[block].append(s_sketch)
        self._secant_y[block].append(y_sketch)
        if len(self._secant_s[block]) > self.history_size:
            self._secant_s[block].pop(0)
            self._secant_y[block].pop(0)

    def _history_top(self, block, metric):
        if not self._secant_s[block]:
            return None
        index = self._sketch_indices[block]
        mh = metric[index].clamp(1e-16, 1e16).sqrt()
        s_matrix = torch.stack(self._secant_s[block], dim=1)
        y_matrix = torch.stack(self._secant_y[block], dim=1)
        # Every historical pair is re-expressed in today's metric. Combining
        # pairs transformed under different alpha values would not represent
        # one projected operator.
        p_matrix = (s_matrix / mh[:, None]).double()
        q_matrix = (y_matrix * mh[:, None]).double()
        gram = p_matrix.T @ p_matrix
        cross = 0.5 * (
            p_matrix.T @ q_matrix + q_matrix.T @ p_matrix
        )
        size = gram.shape[0]
        ridge = 1e-6 * gram.diag().mean().clamp_min(1e-12)
        gram = gram + ridge * torch.eye(
            size, device=gram.device, dtype=gram.dtype
        )
        try:
            chol = torch.linalg.cholesky(gram)
            left = torch.linalg.solve_triangular(
                chol, cross, upper=False
            )
            projected = torch.linalg.solve_triangular(
                chol, left.T, upper=False
            ).T
            projected = 0.5 * (projected + projected.T)
            top = torch.linalg.eigvalsh(projected).max().clamp_min(0.0)
        except RuntimeError:
            return None
        return top.to(dtype=self.state_dtype)

    def _accept_secant(self, block, s, y, metric):
        mh = metric.clamp(1e-16, 1e16).sqrt()
        p = s / mh
        q = mh * y
        p2 = torch.dot(p, p)
        q2 = torch.dot(q, q)
        if float(p2) <= 1e-20 or float(q2) <= 1e-20:
            return False
        pq = torch.dot(p, q)
        alignment = pq / (p2 * q2).sqrt().clamp_min(1e-20)
        if float(pq) <= 0.0 or float(alignment) < self.min_alignment:
            return False

        directional = (pq / p2).clamp_min(0.0)
        norm_response = (q2 / p2).sqrt()
        self._update_scalar_ema(
            self._dir_curv, self._dir_seen, block, directional
        )
        self._norm_curv[block] = torch.maximum(
            self.guard_decay * self._norm_curv[block], norm_response
        )
        self._append_history(block, s, y)
        history_top = self._history_top(block, metric)
        candidates = [norm_response]
        if history_top is not None:
            candidates.append(history_top)
        candidate = torch.stack(candidates).max()
        decayed = self.guard_decay * self._guard_curv[block]
        self._guard_curv[block] = torch.maximum(decayed, candidate)
        self._guard_seen[block] = True
        return True

    def _exact_probe(self, grad, metric, signal, block):
        """One-sided same-batch transformed Rayleigh and norm response."""
        if self._closure is None:
            return None
        sl = self._blocks[block]
        mh = metric[sl].clamp(1e-16, 1e16).sqrt()
        z = mh * signal[sl]
        if float(z.norm()) < 1e-12:
            z = mh * grad[sl]
        z_norm = z.norm()
        if float(z_norm) < 1e-12:
            return None
        z = z / z_norm
        direction = mh * z
        direction_norm = direction.norm()
        if float(direction_norm) < 1e-12:
            return None
        coefficient = self.probe_eps / float(direction_norm)
        delta = torch.zeros_like(grad)
        delta[sl] = direction * coefficient
        saved = self._save_grads()
        self._apply(delta)
        for parameter in self.params:
            if parameter.grad is not None:
                parameter.grad.zero_()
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

        response = mh * (grad2[sl] - grad[sl]) / coefficient
        rayleigh = torch.dot(z, response).clamp_min(0.0)
        norm_response = response.norm()
        if not torch.isfinite(rayleigh) or not torch.isfinite(norm_response):
            return None

        self._update_scalar_ema(
            self._dir_curv, self._dir_seen, block, rayleigh
        )
        self._norm_curv[block] = torch.maximum(
            self.guard_decay * self._norm_curv[block], norm_response
        )
        self._guard_curv[block] = torch.maximum(
            self.guard_decay * self._guard_curv[block], norm_response
        )
        self._guard_seen[block] = True
        self._exact_seen[block] = True
        return rayleigh, norm_response

    def _publish_curvature(self):
        # Parent vector diagnostics read these Python lists after _update_lam.
        self._lam = [
            float(value) if bool(seen) else None
            for value, seen in zip(self._dir_curv, self._dir_seen)
        ]
        self._lam_hi = [
            float(value) if bool(seen) else None
            for value, seen in zip(self._guard_curv, self._guard_seen)
        ]
        seen_dir = self._dir_curv[self._dir_seen]
        seen_guard = self._guard_curv[self._guard_seen]
        seen_norm = self._norm_curv[self._guard_seen]
        self.directional_curvature = (
            float(seen_dir.max()) if seen_dir.numel() else 0.0
        )
        self.guard_curvature = (
            float(seen_guard.max()) if seen_guard.numel() else 0.0
        )
        self.norm_curvature = (
            float(seen_norm.max()) if seen_norm.numel() else 0.0
        )

    def _update_lam(self, grad, metric):
        """Update free secants and occasionally recalibrate one block."""
        x = self._flat()
        t = self.step_n + 1
        signal = self._m1 / (1.0 - self.beta1**t)
        accepted = 0
        attempted = 0

        if self._prev_x is not None and self._prev_signal is not None:
            s_all = x - self._prev_x
            y_all = signal - self._prev_signal
            for block, sl in enumerate(self._blocks):
                attempted += 1
                if self._accept_secant(
                    block, s_all[sl], y_all[sl], metric[sl]
                ):
                    accepted += 1

        exact_count = 0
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
        for block in blocks:
            if self._exact_probe(grad, metric, signal, block) is not None:
                exact_count += 1

        self._prev_x = x.detach().clone()
        self._prev_signal = signal.detach().clone()
        self.secant_accepted += accepted
        self.secant_attempted += attempted
        self.secant_accept_fraction = (
            self.secant_accepted / self.secant_attempted
            if self.secant_attempted
            else 0.0
        )
        self.exact_probe_fraction = exact_count / max(len(self._blocks), 1)
        self._publish_curvature()

        if self._ready:
            _, self._criticality_b = self._alpha_target()
            self.criticality_max = float(self._criticality_b.max())

    def _lr_cstar(self, lr, n):
        """Directional boundary plus a wider emergency norm/top boundary."""
        lr_vec = torch.full(
            (n,), float(lr), device=self.device, dtype=self.state_dtype
        )
        boundary = 2.0 * self.c_safety
        capped_blocks = []
        for block, sl in enumerate(self._blocks):
            cap = float(lr)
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
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    controls = []
    active_blocks = []
    alphas = []
    caps = []
    criticalities = []
    directional = []
    guards = []
    accepts = []
    exacts = []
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
                criticalities.append(float(optimizer.criticality_max))
            if secant:
                directional.append(float(optimizer.directional_curvature))
                guards.append(float(optimizer.guard_curvature))
                if optimizer.secant_attempted:
                    accepts.append(float(optimizer.secant_accept_fraction))
                exacts.append(float(optimizer.exact_probe_fraction))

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
        "relstep": float(np.median(rel_steps)) if rel_steps else 0.0,
        "actblk": float(np.mean(active_blocks)) if active_blocks else 0.0,
        "u50": float(np.median(controls)) if controls else 0.0,
        "alpha": float(np.median(alphas)) if alphas else (
            1.0 if ystar else 0.0
        ),
        "capblk": float(np.mean(caps)) if caps else 0.0,
        "critmax": (
            float(np.median(criticalities)) if criticalities else 0.0
        ),
        "dircurv": float(np.median(directional)) if directional else 0.0,
        "guard": float(np.median(guards)) if guards else 0.0,
        "accept": float(np.mean(accepts)) if accepts else 0.0,
        "exact": float(np.mean(exacts)) if exacts else 0.0,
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
    keys = (
        "r2",
        "relstep",
        "actblk",
        "u50",
        "alpha",
        "capblk",
        "critmax",
        "dircurv",
        "guard",
        "accept",
        "exact",
    )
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
    for key in keys:
        row[key] = float(np.median([result[key] for result in good]))
    return row


def print_row(method, row):
    survival = f"{row['survived']}/{row['total']}"
    interval = f"[{row['lo']:.2f},{row['hi']:.2f}]"
    if row["loss"] is None:
        print(
            f"{method:<18}{survival:>9}{interval:>14}{'fail':>11}"
            f"{'n/a':>9}{'n/a':>12}{'n/a':>8}{'n/a':>9}"
            f"{'n/a':>9}{'n/a':>10}{'n/a':>10}{'n/a':>9}"
            f"{'n/a':>13}",
            flush=True,
        )
        return
    print(
        f"{method:<18}{survival:>9}{interval:>14}{row['loss']:>11.4f}"
        f"{row['r2']:>9.4f}{row['relstep']:>12.3e}"
        f"{row['alpha']:>8.3f}{row['capblk']:>9.3f}"
        f"{row['critmax']:>9.2f}{row['dircurv']:>10.2f}"
        f"{row['guard']:>10.2f}"
        f"{row['accept']:>9.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep():
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 141}")
        print(
            f"mlp | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "four-pair secants, emergency ratio=2"
        )
        print(f"{'=' * 141}")
        print(
            f"{'method':<18}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'alpha':>8}{'capblk':>9}"
            f"{'critmax':>9}{'dircurv':>10}{'guard':>10}"
            f"{'accept':>9}{'ortherr':>13}"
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
    print(f"{'method':<18}{'best lr':>10}{'best loss':>12}{'clean lrs':>12}")
    for method in METHODS:
        clean = [
            (lr, table[(lr, method)]["loss"])
            for lr in LRS
            if table[(lr, method)]["loss"] is not None
            and table[(lr, method)]["survived"]
            == table[(lr, method)]["total"]
        ]
        if not clean:
            print(f"{method:<18}{'n/a':>10}{'none':>12}{0:>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{method:<18}{lr:>10g}{loss:>12.4f}{len(clean):>12}")

    print(f"\n{'=' * 141}")
    print("secant production diagnostics")
    print(f"{'=' * 141}")
    print(
        f"{'lr':>7}{'survive':>10}{'loss':>11}{'alpha':>9}"
        f"{'capblk':>10}{'dircurv':>11}{'guard':>11}"
        f"{'accept':>10}{'exact':>9}"
    )
    for lr in LRS:
        row = table[(lr, "secant_production")]
        survival = f"{row['survived']}/{row['total']}"
        if row["loss"] is None:
            print(f"{lr:>7g}{survival:>10}{'fail':>11}")
            continue
        print(
            f"{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
            f"{row['alpha']:>9.3f}{row['capblk']:>10.3f}"
            f"{row['dircurv']:>11.2f}{row['guard']:>11.2f}"
            f"{row['accept']:>10.3f}{row['exact']:>9.3f}"
        )


if __name__ == "__main__":
    print("Multi-secant production Y*: directional gain, emergency norm guard")
    print(f"device: {DEVICE}")
    results = sweep()
    conclusion(results)
    print(
        "\nInterpretation:"
        "\n  secant ~= norm survival with lower low-lr capblk -> desired outcome"
        "\n  low accept (<0.1) -> momentum secants are too noisy or misaligned"
        "\n  guard >> dircurv at low lr but capblk=0 -> emergency margin works"
        "\n  survival falls only at high lr -> tune emergency_ratio downward"
        "\n  compare quality only at equal survivor counts"
    )
