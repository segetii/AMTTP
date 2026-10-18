"""Colab launcher — put this next to the pub_bench/ folder and the Y* scripts.

Upload layout (recommended):

    /content/
      run_pub_bench_colab.py          <-- this file
      run_ystar_family_colab.py
      run_ystar_vector_colab.py
      run_ystar_vector_handover_colab.py
      run_ystar_geometry_colab.py
      run_ystar_geometry_cdct_colab.py
      run_ystar_production_colab.py
      run_ystar_secant_production_colab.py
      run_ystar_implicit_colab.py
      pub_bench/                      <-- whole folder
        __init__.py
        run_pub_bench_colab.py
        registry.py
        ...

Then:

    !python run_pub_bench_colab.py --suite peers --quick --seeds 0 --lrs 0.01
    !python run_pub_bench_colab.py --suite main
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE / "pub_bench"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

if not PKG.is_dir() or not (PKG / "registry.py").exists():
    raise SystemExit(
        "pub_bench package not found.\n\n"
        f"Looked for: {PKG}\n"
        "Fix: upload the whole pub_bench folder (not only its inner .py files)\n"
        "so that /content/pub_bench/registry.py exists next to this launcher.\n\n"
        "Check with:\n"
        "  !ls -la\n"
        "  !ls -la pub_bench\n"
    )

from pub_bench.run_pub_bench_colab import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
