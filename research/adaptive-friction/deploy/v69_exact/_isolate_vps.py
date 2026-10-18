"""Move the paper stack out of the AMTTP app tree and point caches at this VPS."""
from __future__ import annotations

import shutil
from pathlib import Path

SRC = Path("/opt/amttp/v69_exact")
DST = Path("/home/amttp/v69_paper")
OLD = r"C:\amttp\research\adaptive-friction\deploy\v69_exact"


def main() -> None:
    if SRC.exists():
        if DST.exists():
            shutil.rmtree(DST)
        shutil.move(str(SRC), str(DST))
        print("moved tree to", DST)
    root = DST
    data = root / "data"
    data.mkdir(exist_ok=True)
    for p in list(root.rglob("*.pkl")):
        if ".venv" in p.parts or p.parent == data:
            continue
        dest = data / p.name
        if not dest.exists():
            shutil.move(str(p), str(dest))
            print("cache", dest.name)
    new = str(DST)
    for py in root.rglob("*.py"):
        if ".venv" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="replace")
        fixed = text.replace(OLD, new)
        if fixed != text:
            py.write_text(fixed, encoding="utf-8")
            print("path", py.name)
    v34 = root / "run_crypto_pairs_v34_full_combined.py"
    text = v34.read_text(encoding="utf-8")
    old_load = 'raise FileNotFoundError(f"Missing futures OHLCV cache: {path}")'
    new_load = (
        "from run_crypto_godmode_v8_multiasset_shell import fetch_futures_ohlcv_symbol\n"
        "        print(f\"  {symbol} futures OHLCV missing — fetching on this machine\")\n"
        "        return fetch_futures_ohlcv_symbol(symbol, start, end, interval)"
    )
    if old_load not in text:
        raise SystemExit("loader patch point missing")
    v34.write_text(text.replace(old_load, new_load, 1), encoding="utf-8")
    print("data files", len(list(data.glob("*.pkl"))))
    print("READY", DST)


if __name__ == "__main__":
    main()
