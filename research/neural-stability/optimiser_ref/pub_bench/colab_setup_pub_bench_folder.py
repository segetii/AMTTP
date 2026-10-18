# Colab cell: after you upload the pub_bench FOLDER via the Files sidebar
# (left panel → Upload to session storage → choose the folder).
# Do NOT use files.upload() — that only accepts files.

from pathlib import Path
import shutil

ROOT = Path("/content")


def find_pub_bench(root: Path) -> Path | None:
    """Find registry.py under an uploaded pub_bench folder (any nesting)."""
    # Exact expected location
    direct = root / "pub_bench" / "registry.py"
    if direct.exists():
        return root / "pub_bench"
    # Sidebar sometimes nests: /content/pub_bench/pub_bench/...
    hits = list(root.rglob("registry.py"))
    for hit in hits:
        if hit.parent.name == "pub_bench" or (hit.parent / "__init__.py").exists():
            # Prefer a folder that looks like our package
            if (hit.parent / "runner.py").exists():
                return hit.parent
    return None


pkg = find_pub_bench(ROOT)
if pkg is None:
    raise SystemExit(
        "pub_bench folder not found under /content.\n"
        "In the left Files panel: Upload → upload the whole pub_bench folder.\n"
        "Then re-run this cell.\n"
        f"Currently in /content: {[p.name for p in ROOT.iterdir()]}"
    )

target = ROOT / "pub_bench"
if pkg.resolve() != target.resolve():
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(pkg), str(target))
    # Clean empty parent leftovers from nested upload
    print(f"Moved {pkg} -> {target}")
else:
    print(f"Found {target}")

# Launcher: prefer one beside pub_bench; else use package entry
launcher = ROOT / "run_pub_bench_colab.py"
pkg_entry = target / "run_pub_bench_colab.py"
if not launcher.exists() and pkg_entry.exists():
    shutil.copy2(pkg_entry, launcher)
    # Rewrite: package-internal entry needs parent on path — root launcher is better.
    # If only package entry exists, create a tiny root launcher.
    launcher.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "HERE = Path(__file__).resolve().parent\n"
        "sys.path.insert(0, str(HERE))\n"
        "from pub_bench.run_pub_bench_colab import main\n"
        "raise SystemExit(main())\n",
        encoding="utf-8",
    )
    print(f"Wrote {launcher}")

print("\npub_bench python files:")
for p in sorted(target.rglob("*.py")):
    print(" ", p.relative_to(ROOT))

ystar = [
    "run_ystar_family_colab.py",
    "run_ystar_vector_colab.py",
    "run_ystar_vector_handover_colab.py",
    "run_ystar_geometry_colab.py",
    "run_ystar_geometry_cdct_colab.py",
    "run_ystar_production_colab.py",
    "run_ystar_secant_production_colab.py",
    "run_ystar_implicit_colab.py",
]
missing = [n for n in ystar if not (ROOT / n).exists()]
if missing:
    print("\nUpload these Y* scripts into /content as well (Files sidebar):")
    for n in missing:
        print(" ", n)
else:
    print("\nY* scripts OK.")

print(
    "\nNext cell:\n"
    "!python /content/run_pub_bench_colab.py --suite peers --quick --seeds 0 --lrs 0.01"
)
