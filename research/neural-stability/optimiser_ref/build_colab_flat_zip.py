"""Build a FLAT Colab zip: only .py files at the zip root (no folders)."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

REF = Path(__file__).resolve().parent
OUT = Path(r"C:\Users\Administrator\Downloads\ystar_pub_bench.zip")
STAGE = Path(r"C:\Users\Administrator\Downloads\_ystar_flat_stage")

# Package modules -> flat names
PACKAGE_FILES = [
    "registry.py",
    "gpu_util.py",
    "peer_optimizers.py",
    "optimizers.py",
    "runner.py",
    "summarise.py",
    "tabular_suite.py",
]

TASK_MAP = {
    "tasks/__init__.py": "task_bundle.py",
    "tasks/synthetic.py": "task_synthetic.py",
    "tasks/fashion_cnn.py": "task_fashion_cnn.py",
    "tasks/cifar_resnet18.py": "task_cifar_resnet18.py",
    "tasks/agnews_transformer.py": "task_agnews_transformer.py",
    "tasks/factory.py": "task_factory.py",
}

YSTAR = [
    "run_ystar_family_colab.py",
    "run_ystar_vector_colab.py",
    "run_ystar_vector_handover_colab.py",
    "run_ystar_geometry_colab.py",
    "run_ystar_geometry_cdct_colab.py",
    "run_ystar_production_colab.py",
    "run_ystar_secant_production_colab.py",
    "run_ystar_implicit_colab.py",
]

ENTRY = '''"""Flat Colab entry — all modules live in /content (no pub_bench folder)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_util import configure_cuda
from registry import (
    ABLATION_METHODS,
    ABLATION_TASKS,
    CORE_BASELINES,
    LRS,
    MAIN_METHODS,
    MAIN_TASKS,
    PEER_METHODS,
    PEER_TASKS,
    SEEDS8,
    TABULAR_METHODS,
    TABULAR_TASKS,
    YSTAR_PRODUCTS,
)
from runner import append_jsonl, load_jsonl, run_cell
from summarise import print_tables, write_summary_json
from tabular_suite import check_tabular_imports, run_tabular_suite


def _parse_list(raw, default):
    if not raw:
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_lrs(raw):
    if not raw:
        return LRS
    return tuple(float(part.strip()) for part in raw.split(",") if part.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Y* publication optimiser bench")
    parser.add_argument(
        "--suite",
        choices=("main", "peers", "tabular", "ablation", "custom"),
        default="main",
    )
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--lrs", default=None)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data-root", default=str(HERE / "data"))
    parser.add_argument("--jsonl", default=str(HERE / "pub_bench_results.jsonl"))
    parser.add_argument("--summary", default=str(HERE / "pub_bench_summary.json"))
    args = parser.parse_args(argv)

    if args.seeds:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    else:
        seeds = SEEDS8

    jsonl = Path(args.jsonl)
    print(f"device={configure_cuda()}", flush=True)

    if args.suite == "tabular":
        methods = _parse_list(args.methods, TABULAR_METHODS)
        tasks = _parse_list(args.tasks, TABULAR_TASKS)
        lrs = _parse_lrs(args.lrs) if args.lrs else (0.01, 0.05)
        print("tabular suite", methods, tasks)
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
        rows = load_jsonl(jsonl)
        print_tables(rows)
        write_summary_json(rows, Path(args.summary))
        print("done.")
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
    print("suite", args.suite, "tasks", tasks, "methods", methods, "lrs", lrs)
    for task in tasks:
        for lr in lrs:
            for method in methods:
                append_jsonl(
                    jsonl,
                    run_cell(
                        method=method,
                        task_name=task,
                        lr=lr,
                        seeds=seeds,
                        quick=args.quick,
                        data_root=args.data_root,
                    ),
                )
    rows = load_jsonl(jsonl)
    print_tables(rows)
    write_summary_json(rows, Path(args.summary))
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

# Flat rewrites for modules that use relative imports
FLAT_PATCHES = {
    "optimizers.py": [
    ("from .peer_optimizers import PEER_OPTIMIZER_NAMES, make_peer_optimizer",
     "from peer_optimizers import PEER_OPTIMIZER_NAMES, make_peer_optimizer"),
    ],
    "runner.py": [
        ("from .gpu_util import (", "from gpu_util import ("),
        ("from .optimizers import is_ystar, make_optimizer",
         "from optimizers import is_ystar, make_optimizer"),
        ("from .registry import SEEDS8, TIER_BUDGET, TIER_BUDGET_QUICK",
         "from registry import SEEDS8, TIER_BUDGET, TIER_BUDGET_QUICK"),
        ("from .tasks.factory import build_task", "from task_factory import build_task"),
    ],
    "summarise.py": [
        ("from .registry import LR_BANDS, Z90", "from registry import LR_BANDS, Z90"),
        ("from .runner import load_jsonl", "from runner import load_jsonl"),
    ],
    "tabular_suite.py": [
        ("from .optimizers import is_ystar, make_optimizer",
         "from optimizers import is_ystar, make_optimizer"),
        ("from .registry import SEEDS8", "from registry import SEEDS8"),
    ],
}


def _rewrite(text: str, patches: list[tuple[str, str]]) -> str:
    for old, new in patches:
        text = text.replace(old, new)
    return text


def _flat_task_synthetic(src: str) -> str:
    src = src.replace("from ..gpu_util import make_loader_kwargs\n", "from gpu_util import make_loader_kwargs\n")
    src = src.replace("from . import TaskBundle\n", "from task_bundle import TaskBundle\n")
    return src


def _flat_task_file(src: str) -> str:
    src = src.replace("from ..gpu_util import make_loader_kwargs\n", "from gpu_util import make_loader_kwargs\n")
    src = src.replace("from . import TaskBundle\n", "from task_bundle import TaskBundle\n")
    return src


def _flat_factory(src: str) -> str:
    return (
        "from task_agnews_transformer import build_agnews_transformer\n"
        "from task_cifar_resnet18 import build_cifar_resnet18\n"
        "from task_fashion_cnn import build_fashion_cnn\n"
        "from task_synthetic import build_synthetic\n"
        "\n"
        + src.split("from .agnews_transformer", 1)[-1].split("def build_task", 1)[0]
        + "def build_task"
        + src.split("def build_task", 1)[1]
    )


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    pkg = REF / "pub_bench"
    for name in PACKAGE_FILES:
        text = (pkg / name).read_text(encoding="utf-8")
        text = _rewrite(text, FLAT_PATCHES.get(name, []))
        (STAGE / name).write_text(text, encoding="utf-8")

    # task_bundle from tasks/__init__.py
    (STAGE / "task_bundle.py").write_text(
        (pkg / "tasks" / "__init__.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    syn = (pkg / "tasks" / "synthetic.py").read_text(encoding="utf-8")
    syn = _flat_task_synthetic(syn)
    (STAGE / "task_synthetic.py").write_text(syn, encoding="utf-8")

    for src_name, dst_name in TASK_MAP.items():
        if src_name in ("tasks/__init__.py", "tasks/synthetic.py", "tasks/factory.py"):
            continue
        text = _flat_task_file((pkg / src_name).read_text(encoding="utf-8"))
        (STAGE / dst_name).write_text(text, encoding="utf-8")

    factory_src = (pkg / "tasks" / "factory.py").read_text(encoding="utf-8")
    factory_src = (
        "from task_agnews_transformer import build_agnews_transformer\n"
        "from task_cifar_resnet18 import build_cifar_resnet18\n"
        "from task_fashion_cnn import build_fashion_cnn\n"
        "from task_synthetic import build_synthetic\n\n\n"
        "def build_task(task_name: str, seed: int, batch_size: int, data_root: str = \"./data\", **extra):\n"
        + factory_src.split("def build_task", 1)[1].split("\n", 1)[1]
    )
    # Fix body still referencing old names — rewrite whole factory cleanly
    (STAGE / "task_factory.py").write_text(
        '''from task_agnews_transformer import build_agnews_transformer
from task_cifar_resnet18 import build_cifar_resnet18
from task_fashion_cnn import build_fashion_cnn
from task_synthetic import build_synthetic


def build_task(task_name: str, seed: int, batch_size: int, data_root: str = "./data", **extra):
    if task_name == "synthetic_linear":
        return build_synthetic("linear", seed, batch_size=batch_size)
    if task_name == "synthetic_mlp":
        return build_synthetic("mlp", seed, batch_size=batch_size)
    if task_name == "fashion_cnn":
        return build_fashion_cnn(
            seed,
            batch_size=batch_size,
            data_root=data_root,
            max_train_samples=extra.get("max_train_samples"),
            max_test_samples=extra.get("max_test_samples"),
        )
    if task_name == "cifar_resnet18":
        return build_cifar_resnet18(
            seed,
            batch_size=batch_size,
            data_root=data_root,
            max_train_samples=extra.get("max_train_samples"),
            max_test_samples=extra.get("max_test_samples"),
        )
    if task_name == "agnews_transformer":
        kwargs = {
            "seed": seed,
            "batch_size": batch_size,
            "data_root": data_root,
        }
        if "train_subset" in extra:
            kwargs["train_subset"] = extra["train_subset"]
        if "test_subset" in extra:
            kwargs["test_subset"] = extra["test_subset"]
        return build_agnews_transformer(**kwargs)
    raise KeyError(f"unknown task: {task_name}")
''',
        encoding="utf-8",
    )

    (STAGE / "run_pub_bench_colab.py").write_text(ENTRY, encoding="utf-8")

    for name in YSTAR:
        shutil.copy2(REF / name, STAGE / name)

    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(STAGE.glob("*.py")):
            # Store at zip ROOT — no folder prefix
            zf.write(path, arcname=path.name)

    names = sorted(zipfile.ZipFile(OUT).namelist())
    print("wrote", OUT, "bytes", OUT.stat().st_size)
    print("entries", len(names))
    for n in names:
        print(" ", n)
        if "/" in n or "\\" in n:
            raise SystemExit(f"folder path slipped into zip: {n}")

    shutil.rmtree(STAGE)


if __name__ == "__main__":
    main()
