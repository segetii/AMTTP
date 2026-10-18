"""Aggregate JSONL results into publication tables."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .registry import LR_BANDS, Z90
from .runner import load_jsonl


def wilson(successes: int, total: int, z: float = Z90):
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (
        z
        / denom
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    )
    return max(0.0, center - half), min(1.0, center + half)


def _median(xs):
    if not xs:
        return None
    ys = sorted(xs)
    mid = len(ys) // 2
    if len(ys) % 2:
        return ys[mid]
    return 0.5 * (ys[mid - 1] + ys[mid])


def summarise_group(rows: list) -> dict:
    total = len(rows)
    good = [r for r in rows if r.get("survived")]
    survived = len(good)
    lo, hi = wilson(survived, total)
    metrics = [r["metric"] for r in good if r.get("metric") is not None]
    walls = [r.get("wall_s", 0.0) for r in good]
    orth = [r.get("ortherr", 0.0) for r in good]
    higher = True
    if good:
        higher = bool(good[0].get("metric_higher_is_better", True))
    return {
        "survived": survived,
        "total": total,
        "lo": lo,
        "hi": hi,
        "metric_median": _median(metrics),
        "metric_higher_is_better": higher,
        "wall_median": _median(walls),
        "ortherr_max": max(orth) if orth else 0.0,
        "metric_name": good[0].get("metric_name") if good else None,
    }


def group_results(rows: list):
    groups = defaultdict(list)
    for row in rows:
        key = (row["task"], row["method"], float(row["lr"]))
        groups[key].append(row)
    return groups


def lr_band(lr: float) -> str:
    for name, (lo, hi) in LR_BANDS.items():
        if lo - 1e-15 <= lr <= hi + 1e-15:
            return name
    return "other"


def print_tables(rows: list):
    groups = group_results(rows)
    tasks = sorted({k[0] for k in groups})
    for task in tasks:
        print(f"\n{'=' * 110}")
        print(f"task={task}")
        print(f"{'=' * 110}")
        print(
            f"{'method':<18}{'lr':>10}{'band':>12}{'survive':>10}"
            f"{'90% CI':>14}{'metric':>12}{'wall_s':>10}{'ortherr':>12}"
        )
        keys = sorted(
            [k for k in groups if k[0] == task],
            key=lambda k: (k[1], k[2]),
        )
        for key in keys:
            summary = summarise_group(groups[key])
            method, lr = key[1], key[2]
            survival = f"{summary['survived']}/{summary['total']}"
            interval = f"[{summary['lo']:.2f},{summary['hi']:.2f}]"
            metric = summary["metric_median"]
            metric_s = f"{metric:.4f}" if metric is not None else "fail"
            wall = summary["wall_median"]
            wall_s = f"{wall:.1f}" if wall is not None else "n/a"
            print(
                f"{method:<18}{lr:>10g}{lr_band(lr):>12}{survival:>10}"
                f"{interval:>14}{metric_s:>12}{wall_s:>10}"
                f"{summary['ortherr_max']:>12.3e}"
            )

    # Clean (8/8) best-lr summary per task/method
    print(f"\n{'=' * 110}")
    print("best clean lr (full survival only)")
    print(f"{'=' * 110}")
    print(
        f"{'task':<22}{'method':<18}{'best lr':>10}{'metric':>12}{'clean lrs':>12}"
    )
    by_tm = defaultdict(list)
    for key, group in groups.items():
        summary = summarise_group(group)
        if summary["survived"] == summary["total"] and summary["metric_median"] is not None:
            by_tm[(key[0], key[1])].append(
                (key[2], summary["metric_median"], summary["metric_higher_is_better"])
            )
    for (task, method), items in sorted(by_tm.items()):
        higher = items[0][2]
        if higher:
            best = max(items, key=lambda x: x[1])
        else:
            best = min(items, key=lambda x: x[1])
        print(
            f"{task:<22}{method:<18}{best[0]:>10g}{best[1]:>12.4f}{len(items):>12}"
        )


def write_summary_json(rows: list, path: Path):
    groups = group_results(rows)
    out = []
    for key, group in sorted(groups.items()):
        summary = summarise_group(group)
        out.append(
            {
                "task": key[0],
                "method": key[1],
                "lr": key[2],
                "band": lr_band(key[2]),
                **summary,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise pub_bench JSONL")
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "pub_bench.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "summary.json",
    )
    args = parser.parse_args(argv)
    rows = load_jsonl(args.jsonl)
    if not rows:
        print(f"no rows in {args.jsonl}")
        return
    print_tables(rows)
    write_summary_json(rows, args.out)


if __name__ == "__main__":
    main()
