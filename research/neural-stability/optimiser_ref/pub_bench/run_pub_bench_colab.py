"""Y* publication optimiser benchmark — Colab / CLI entry.

Upload to Colab (same folder):

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_geometry_colab.py
    run_ystar_geometry_cdct_colab.py
    run_ystar_production_colab.py
    run_ystar_secant_production_colab.py
    run_ystar_implicit_colab.py
    pub_bench/   (this package)

Then:

    !python -m pub_bench.run_pub_bench_colab --suite main
    !python -m pub_bench.run_pub_bench_colab --suite peers
    !python -m pub_bench.run_pub_bench_colab --suite tabular
    !python -m pub_bench.run_pub_bench_colab --suite ablation

Suites:
  main     — Adam/AdamW/SGD + Lion/AdaBelief/RAdam/NAdam/RMSProp/SGD_Nesterov
             + top 7 Y*: implicit, hadaptive, geo_base, friction,
               hrobust, ext7, production
  peers    — same methods on synthetic_mlp + fashion_cnn only (cheaper)
  tabular  — LightGBM / XGBoost / RF vs Adam/hadaptive/geo_base on flat features
  ablation — Y* appendix variants on Fashion-MNIST
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_REF = _PKG.parent
for path in (_REF, _PKG):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from pub_bench.gpu_util import configure_cuda
    from pub_bench.registry import (
        ABLATION_METHODS,
        ABLATION_TASKS,
        LRS,
        MAIN_METHODS,
        MAIN_TASKS,
        PEER_METHODS,
        PEER_TASKS,
        SEEDS8,
        TABULAR_METHODS,
        TABULAR_TASKS,
        YSTAR_PRODUCTS,
        CORE_BASELINES,
    )
    from pub_bench.runner import append_jsonl, load_jsonl, run_cell
    from pub_bench.summarise import print_tables, write_summary_json
    from pub_bench.tabular_suite import check_tabular_imports, run_tabular_suite
except ImportError:
    # Running as a script inside the pub_bench folder.
    from gpu_util import configure_cuda
    from registry import (
        ABLATION_METHODS,
        ABLATION_TASKS,
        LRS,
        MAIN_METHODS,
        MAIN_TASKS,
        PEER_METHODS,
        PEER_TASKS,
        SEEDS8,
        TABULAR_METHODS,
        TABULAR_TASKS,
        YSTAR_PRODUCTS,
        CORE_BASELINES,
    )
    from runner import append_jsonl, load_jsonl, run_cell
    from summarise import print_tables, write_summary_json
    from tabular_suite import check_tabular_imports, run_tabular_suite


def _parse_list(raw: str | None, default: tuple) -> tuple:
    if not raw:
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_lrs(raw: str | None) -> tuple:
    if not raw:
        return LRS
    return tuple(float(part.strip()) for part in raw.split(",") if part.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Y* publication optimiser bench")
    parser.add_argument(
        "--suite",
        choices=("main", "peers", "tabular", "ablation", "custom"),
        default="main",
        help="main=full neural; peers=cheap peer grid; tabular=trees vs NN",
    )
    parser.add_argument("--tasks", default=None, help="comma list override")
    parser.add_argument("--methods", default=None, help="comma list override")
    parser.add_argument("--lrs", default=None, help="comma list of floats")
    parser.add_argument("--seeds", default=None, help="comma list of ints")
    parser.add_argument("--quick", action="store_true", help="short epoch smoke")
    parser.add_argument(
        "--data-root",
        default=str(_PKG / "data"),
        help="dataset cache directory",
    )
    parser.add_argument(
        "--jsonl",
        default=str(_PKG / "results" / "pub_bench.jsonl"),
        help="append-only JSONL log path",
    )
    parser.add_argument(
        "--summary",
        default=str(_PKG / "results" / "summary.json"),
        help="aggregated summary JSON",
    )
    args = parser.parse_args(argv)

    if args.seeds:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    else:
        seeds = SEEDS8

    jsonl = Path(args.jsonl)
    gpu_info = configure_cuda()
    print(f"device={gpu_info}", flush=True)

    if args.suite == "tabular":
        methods = _parse_list(args.methods, TABULAR_METHODS)
        tasks = _parse_list(args.tasks, TABULAR_TASKS)
        lrs = _parse_lrs(args.lrs) if args.lrs else (0.01, 0.05)
        print("Y* publication benchmark — tabular / tree algorithm-class suite")
        print(f"methods={methods}")
        print(f"tasks={tasks}")
        print(f"nn_lrs={lrs}  (trees ignore lr)")
        print(f"seeds={seeds}")
        # Fail fast with a clear message if Colab packages are missing.
        print(f"tabular imports: {check_tabular_imports(methods)}", flush=True)
        run_tabular_suite(
            methods=methods,
            tasks=tasks,
            seeds=seeds,
            lrs=lrs,
            quick=args.quick,
            data_root=args.data_root,
            jsonl=jsonl,
        )
        all_rows = load_jsonl(jsonl)
        print_tables(all_rows)
        write_summary_json(all_rows, Path(args.summary))
        print("\ndone.")
        return 0

    if args.suite == "main":
        tasks = _parse_list(args.tasks, MAIN_TASKS)
        methods = _parse_list(args.methods, MAIN_METHODS)
    elif args.suite == "peers":
        tasks = _parse_list(args.tasks, PEER_TASKS)
        methods = _parse_list(
            args.methods, CORE_BASELINES + PEER_METHODS + YSTAR_PRODUCTS
        )
    elif args.suite == "ablation":
        tasks = _parse_list(args.tasks, ABLATION_TASKS)
        methods = _parse_list(args.methods, ABLATION_METHODS)
    else:
        tasks = _parse_list(args.tasks, MAIN_TASKS)
        methods = _parse_list(args.methods, MAIN_METHODS)

    lrs = _parse_lrs(args.lrs)
    print("Y* publication optimiser benchmark")
    print(f"suite={args.suite} quick={args.quick}")
    print(f"tasks={tasks}")
    print(f"methods={methods}")
    print(f"lrs={lrs}")
    print(f"seeds={seeds}")
    print(f"jsonl={jsonl}")

    for task in tasks:
        for lr in lrs:
            for method in methods:
                rows = run_cell(
                    method=method,
                    task_name=task,
                    lr=lr,
                    seeds=seeds,
                    quick=args.quick,
                    data_root=args.data_root,
                )
                append_jsonl(jsonl, rows)

    all_rows = load_jsonl(jsonl)
    print_tables(all_rows)
    write_summary_json(all_rows, Path(args.summary))
    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
