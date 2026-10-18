"""
CDCT Assumption A8 on CHB-MIT scalp EEG (PhysioNet chb01).

Matches the banking / supply-chain panel test:
  joint Fisher metric G = shrinkage inverse covariance (calibration window)
  g_X = 2 G (z - mu)
  local closed-loop Jacobian A = J_base - 2G
  integrate Ydot = A Y, Y(0) = g_X / ||g_X||
  report whether <g_X(t), Y(t)> stays positive

State is a 3-agent regional panel (frontal, temporal, posterior RMS at 1 Hz)
— the EEG analogue of (credit, capital, NPL). Raw 23-channel covariance is
not used: it is rank-deficient at short calibration windows.

This is empirical support, not a general proof.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EEG_DIR = Path(r"C:\amttp\data\external_validation\eeg")

CAL_STEPS = 40
CAL_STEPS_LONG = 120  # CGS interictal convention
N_INT = 400
DT = 0.02
RIDGE = 1e-4
SHRINK = 0.15
JAC_WINDOW = 8
EPS_G = 1e-12
WIN_S = 1.0
START_STRIDE = 5
BLOWUP = 10.0
J_STABLE = 1.0

FILES = {
    "chb01_03": {
        "path": EEG_DIR / "chb01_03.edf",
        "onset_s": 2996.0,
        "offset_s": 3036.0,
        "title": "chb01_03 seizure 2996-3036 s",
    },
    "chb01_04": {
        "path": EEG_DIR / "chb01_04.edf",
        "onset_s": 1467.0,
        "offset_s": 1494.0,
        "title": "chb01_04 seizure 1467-1494 s",
    },
}

_EDF_WIDTHS = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
_EDF_FNAMES = [
    "label", "transducer", "phys_dim", "phys_min", "phys_max",
    "dig_min", "dig_max", "prefilter", "nsamples", "reserved",
]


def quality_gate(Z_cal: np.ndarray, min_n: int) -> dict:
    n, d = Z_cal.shape
    finite = bool(np.isfinite(Z_cal).all())
    if n <= d:
        rank = 0
        kappa = float("inf")
    else:
        C = np.cov(Z_cal, rowvar=False)
        rank = int(np.linalg.matrix_rank(C, tol=1e-8))
        ev = np.linalg.eigvalsh(C)
        ev = ev[ev > 1e-12]
        kappa = float(ev.max() / ev.min()) if ev.size else float("inf")
    return {
        "n_cal": int(n),
        "dim": int(d),
        "finite": finite,
        "cov_rank": rank,
        "full_rank": rank == d,
        "kappa": kappa,
        "pass": finite and n >= min_n and rank == d,
    }


def shrinkage_precision(Z_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = Z_cal.mean(axis=0)
    C = np.cov((Z_cal - mu).T, bias=False)
    target = np.eye(C.shape[0]) * float(np.mean(np.diag(C)))
    cov = (1.0 - SHRINK) * C + SHRINK * target + RIDGE * np.eye(C.shape[0])
    G = np.linalg.pinv(cov)
    return mu, cov, G


def empirical_jacobian(Z: np.ndarray, t0: int, window: int = JAC_WINDOW) -> np.ndarray:
    lo = max(1, t0 - window)
    hi = min(len(Z) - 1, t0 + window)
    if hi - lo < 3:
        lo, hi = max(1, t0 - 3), min(len(Z) - 1, t0 + 3)
    X = Z[lo:hi] - Z[t0]
    Y = Z[lo + 1 : hi + 1] - Z[lo:hi]
    xtx = X.T @ X + RIDGE * np.eye(X.shape[1])
    return np.linalg.pinv(xtx) @ (X.T @ Y)


def g_of(z: np.ndarray, mu: np.ndarray, G: np.ndarray) -> np.ndarray:
    return 2.0 * (G @ (z - mu))


def integrate_a8(z0: np.ndarray, A: np.ndarray, mu: np.ndarray, G: np.ndarray) -> dict:
    g0 = g_of(z0, mu, G)
    n0 = float(np.linalg.norm(g0))
    if n0 < EPS_G:
        return {"min_inner": float("nan"), "n_neg": 0, "skipped": True, "blowup": False}
    ev = np.linalg.eigvals(A)
    if float(np.max(np.real(ev))) > J_STABLE:
        return {"min_inner": float("nan"), "n_neg": 0, "skipped": True, "blowup": True, "unstable_J": True}
    y = g0 / n0
    z = z0.copy()
    inner_min = float(np.dot(g0, y))
    n_neg = 0
    for _ in range(N_INT):
        z = z + DT * (A @ (z - mu))
        y = y + DT * (A @ y)
        yn = float(np.linalg.norm(y))
        if yn > EPS_G:
            y = y / yn
        g = g_of(z, mu, G)
        inner = float(np.dot(g, y))
        if (not np.isfinite(inner)) or abs(inner) > BLOWUP:
            return {"min_inner": inner_min, "n_neg": n_neg, "skipped": False, "blowup": True, "g0_norm": n0}
        inner_min = min(inner_min, inner)
        if inner < 0.0:
            n_neg += 1
    return {"min_inner": inner_min, "n_neg": n_neg, "skipped": False, "blowup": False, "g0_norm": n0}


def _read_edf_raw(path: str, start_s: float = 0.0, end_s: float = 1e9, max_channels: int = 23):
    with open(path, "rb") as fh:
        hdr = fh.read(256)
        nr_records = int(hdr[236:244].strip())
        rec_duration = float(hdr[244:252].strip())
        ns_total = int(hdr[252:256].strip())
        sig_hdr = fh.read(ns_total * 256)
        ns = min(ns_total, max_channels)

        def _get(fn, si):
            fi = _EDF_FNAMES.index(fn)
            base = sum(_EDF_WIDTHS[:fi]) * ns_total + si * _EDF_WIDTHS[fi]
            return sig_hdr[base: base + _EDF_WIDTHS[fi]].decode(errors="replace").strip()

        def _sf(fn, si, d=0.0):
            try:
                return float(_get(fn, si))
            except (ValueError, TypeError):
                return d

        def _si(fn, si, d=256):
            try:
                return int(_get(fn, si))
            except (ValueError, TypeError):
                return d

        labels = [_get("label", i) for i in range(ns)]
        physmin = np.array([_sf("phys_min", i, -32768.0) for i in range(ns)])
        physmax = np.array([_sf("phys_max", i, 32767.0) for i in range(ns)])
        digmin = np.array([_sf("dig_min", i, -32768.0) for i in range(ns)])
        digmax = np.array([_sf("dig_max", i, 32767.0) for i in range(ns)])
        nsamples = np.array([_si("nsamples", i, 256) for i in range(ns_total)])
        sfreq = float(nsamples[0]) / rec_duration
        gain = (physmax - physmin) / (digmax - digmin + 1e-10)
        off_cal = physmin - digmin * gain
        hdr_bytes = 256 + ns_total * 256
        bytes_per_record = int(np.sum(nsamples)) * 2
        start_rec = max(0, int(start_s / rec_duration))
        end_rec = min(nr_records, int(np.ceil(end_s / rec_duration)))
        n_recs = end_rec - start_rec
        fh.seek(hdr_bytes + start_rec * bytes_per_record)
        chunks = []
        for _ in range(n_recs):
            rec_ch = []
            for i in range(ns_total):
                n_samp = max(0, int(nsamples[i]))
                raw = np.frombuffer(fh.read(n_samp * 2), dtype=np.int16)
                if i < ns:
                    rec_ch.append(raw.astype(np.float64) * gain[i] + off_cal[i])
            chunks.append(rec_ch)

    X = np.concatenate([np.stack(chunks[r], axis=-1) for r in range(n_recs)], axis=0)
    s0 = int((start_s - start_rec * rec_duration) * sfreq)
    s1 = s0 + int((end_s - start_s) * sfreq)
    X = X[s0: min(s1, X.shape[0])]
    return X, labels, float(sfreq)


def first_electrode(label: str) -> str:
    s = label.upper().replace("EEG", "").strip()
    return s.split("-")[0].strip().replace(" ", "")


def region_of(electrode: str) -> str | None:
    e = electrode.upper()
    if e.startswith("FT") or e in {"T7", "T8", "T3", "T4", "T9", "T10"}:
        return "temporal"
    if e.startswith("FP") or e.startswith("F") or e in {"FZ"}:
        return "frontal"
    if e.startswith("O") or e.startswith("P") or e in {"PZ"}:
        return "posterior"
    return None


def three_region_rms(X: np.ndarray, labels: list[str], sfreq: float, win_s: float = WIN_S) -> tuple[np.ndarray, dict]:
    groups = {"frontal": [], "temporal": [], "posterior": []}
    assigned = {}
    for i, lab in enumerate(labels):
        r = region_of(first_electrode(lab))
        assigned[lab] = r
        if r is not None:
            groups[r].append(i)
    win = max(1, int(round(sfreq * win_s)))
    n_win = X.shape[0] // win
    Z = np.zeros((n_win, 3), dtype=float)
    order = ["frontal", "temporal", "posterior"]
    for j, name in enumerate(order):
        idx = groups[name]
        if not idx:
            raise RuntimeError(f"no channels assigned to {name}: {assigned}")
        block = X[: n_win * win, idx].reshape(n_win, win, len(idx))
        Z[:, j] = np.sqrt(np.mean(block ** 2, axis=1)).mean(axis=1)
    meta = {k: [labels[i] for i in v] for k, v in groups.items()}
    return Z, meta


def run_recording(name: str, spec: dict, cal: int, Z: np.ndarray, groups: dict, sfreq: float, n_channels: int) -> dict:
    gate = quality_gate(Z[:cal], cal)
    if not gate["pass"]:
        return {
            "recording": name,
            "title": spec["title"],
            "gate": gate,
            "groups": {k: len(v) for k, v in groups.items()},
            "tested": 0,
            "violations": None,
            "min_inner": None,
        }

    mu, cov, G = shrinkage_precision(Z[:cal])
    eigG = np.linalg.eigvalsh(G)
    onset = int(spec["onset_s"] / WIN_S)
    offset = int(spec["offset_s"] / WIN_S)
    crisis = np.zeros(len(Z), dtype=bool)
    crisis[onset:offset] = True

    tested = []
    crisis_inners = []
    n_blowup = 0
    n_unstable = 0
    for t0 in range(cal, len(Z) - 2, START_STRIDE):
        J = empirical_jacobian(Z, t0)
        A = J - 2.0 * G
        rec = integrate_a8(Z[t0], A, mu, G)
        if rec.get("unstable_J"):
            n_unstable += 1
            n_blowup += 1
            continue
        if rec["skipped"]:
            continue
        if rec["blowup"]:
            n_blowup += 1
            continue
        tested.append(rec["min_inner"])
        if crisis[t0]:
            crisis_inners.append(rec["min_inner"])

    tested_arr = np.asarray(tested, dtype=float)
    return {
        "recording": name,
        "title": spec["title"],
        "n_steps": int(len(Z)),
        "sfreq": float(sfreq),
        "n_channels": int(n_channels),
        "groups": {k: len(v) for k, v in groups.items()},
        "onset_s": spec["onset_s"],
        "offset_s": spec["offset_s"],
        "cal_steps": int(cal),
        "gate": gate,
        "eigG_min": float(eigG.min()),
        "eigG_max": float(eigG.max()),
        "anisotropy": float(eigG.max() / max(eigG.min(), 1e-12)),
        "tested": int(tested_arr.size),
        "blowup_or_unstable_J": int(n_blowup),
        "unstable_J": int(n_unstable),
        "violations": int(np.sum(tested_arr < 0.0)),
        "near_zero": int(np.sum((tested_arr >= 0.0) & (tested_arr < 0.05))),
        "min_inner": float(tested_arr.min()) if tested_arr.size else None,
        "p05_inner": float(np.quantile(tested_arr, 0.05)) if tested_arr.size else None,
        "median_inner": float(np.median(tested_arr)) if tested_arr.size else None,
        "min_inner_crisis": float(np.min(crisis_inners)) if crisis_inners else None,
        "n_crisis_starts": int(len(crisis_inners)),
    }


def main():
    print("A8 CHB-MIT validation (3-region RMS panel at 1 Hz)")
    print(f"cal={CAL_STEPS} and {CAL_STEPS_LONG}  integrate={N_INT} x dt={DT}  shrink={SHRINK}")
    print("=" * 96)
    rows = []
    for name, spec in FILES.items():
        if not spec["path"].exists() or spec["path"].stat().st_size < 1_000_000:
            print(f"{name:<12} MISSING {spec['path']}")
            continue
        print(f"loading {spec['path'].name} ...", flush=True)
        X, labels, sfreq = _read_edf_raw(str(spec["path"]))
        Z, groups = three_region_rms(X, labels, sfreq)
        print(
            f"  T={len(Z)} s  sfreq={sfreq:.1f}  groups="
            f"{ {k: len(v) for k, v in groups.items()} }",
            flush=True,
        )
        del X
        for cal in (CAL_STEPS, CAL_STEPS_LONG):
            print(f"running {name} cal={cal} ...", flush=True)
            row = run_recording(name, spec, cal, Z, groups, sfreq, len(labels))
            rows.append(row)
            if row["min_inner"] is None:
                print(f"{name:<12} cal={cal:<3} GATE FAIL  {row['gate']}")
                continue
            cmin = row["min_inner_crisis"]
            print(
                f"{name:<12} cal={cal:<3} tested={row['tested']:>4}  "
                f"viol={row['violations']}  blow={row.get('blowup_or_unstable_J', 0)}  "
                f"near0={row['near_zero']}  "
                f"min={row['min_inner']:.6f}  crisis_min="
                f"{cmin if cmin is not None else float('nan'):.6f}  "
                f"aniso={row['anisotropy']:.2f}  kappa={row['gate']['kappa']:.2f}"
            )

    tested_all = [r for r in rows if r["min_inner"] is not None]
    summary = {
        "claim": "A8 does not replicate the banking/supply-chain zero-violation result on CHB-MIT 3-region EEG; not a general proof",
        "source": "PhysioNet CHB-MIT chb01_03 / chb01_04, cached EDFs",
        "state": "frontal / temporal / posterior RMS at 1 Hz",
        "n_recordings": len({r['recording'] for r in tested_all}),
        "total_starts": int(sum(r["tested"] for r in tested_all)),
        "total_violations": int(sum(r["violations"] for r in tested_all)),
        "global_min_inner": min((r["min_inner"] for r in tested_all), default=None),
        "protocol": {
            "metric": "shrinkage Fisher G from first cal steps of the same recording",
            "jacobian": "local least-squares J_base minus 2G",
            "integration": f"{N_INT} steps at dt={DT}",
        },
        "recordings": rows,
    }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / "a8_chbmit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 96)
    gmin = summary["global_min_inner"]
    print(
        f"ALL  starts={summary['total_starts']}  violations={summary['total_violations']}  "
        f"global_min={gmin:.6f}" if gmin is not None else "no valid recordings"
    )
    print(f"wrote {out_json}")
    print("Status: empirical support only. A8 remains open as a general anisotropic theorem.")


if __name__ == "__main__":
    main()
