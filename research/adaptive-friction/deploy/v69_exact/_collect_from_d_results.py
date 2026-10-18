# Collect exact v69 sources from D:\results (+ extras) into this folder.
from __future__ import annotations

import ast
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(r"D:\results")
EXTRAS = [
    Path(r"C:\Users\Administrator\Downloads\files (6)\direction_signals.py"),
    Path(r"C:\amttp\crypto_eigen_direction_patch.py"),
]
CG_SRC = Path(r"C:\amttp\research\adaptive-friction\collapse_geometry")

SEEDS = [
    "v69_deploy_runner.py",
    "v69_deploy_config.json",
    "v63_dual_direction_blend.py",
    "v63_dual_direction_champion.py",
    "v63_engine_b_geometry.py",
    "v64_way_forward.py",
    "v64_shared.py",
    "v62_dual_engine_blend.py",
]


def local_imports(py: Path) -> set[str]:
    tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    pending = [SRC / s for s in SEEDS]
    seen: set[str] = set()
    copied = []

    while pending:
        src = pending.pop()
        if not src.exists() or src.name in seen:
            continue
        seen.add(src.name)
        dst = HERE / src.name
        shutil.copy2(src, dst)
        copied.append(src.name)
        if src.suffix != ".py":
            continue
        for name in local_imports(src):
            cand = SRC / f"{name}.py"
            if cand.exists() and cand.name not in seen:
                pending.append(cand)

    for extra in EXTRAS:
        if extra.exists():
            shutil.copy2(extra, HERE / extra.name)
            copied.append(extra.name)

    cg_dst = HERE / "collapse_geometry"
    if CG_SRC.is_dir():
        if cg_dst.exists():
            shutil.rmtree(cg_dst)
        shutil.copytree(CG_SRC, cg_dst, ignore=shutil.ignore_patterns("__pycache__"))
        copied.append("collapse_geometry/")

    print(f"copied {len(copied)} items -> {HERE}")
    for n in sorted(copied):
        print(" ", n)


if __name__ == "__main__":
    main()
