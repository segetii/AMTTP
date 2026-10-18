"""Point the VPS loaders at a stale-aware futures refresh. Leaves Linux paths alone."""
from pathlib import Path

ROOT = Path("/home/amttp/v69_paper")

v8 = ROOT / "run_crypto_godmode_v8_multiasset_shell.py"
text = v8.read_text(encoding="utf-8")
old = "    expected_latest = min(end_ts, now_floor) - pd.Timedelta(hours=2)\n"
new = (
    "    step = pd.Timedelta(hours=1 if interval == \"1h\" else 4)\n"
    "    expected_latest = min(end_ts, now_floor) - step\n"
)
if old not in text:
    raise SystemExit("v8 staleness line missing")
v8.write_text(text.replace(old, new, 1), encoding="utf-8")

v34 = ROOT / "run_crypto_pairs_v34_full_combined.py"
text = v34.read_text(encoding="utf-8")
start = text.find("def _load_futures_ohlcv(")
end = text.find("\ndef _load_futures_tbr(")
if start < 0 or end < 0:
    raise SystemExit(f"v34 markers missing {start} {end}")
new_fn = (
    "def _load_futures_ohlcv(symbol: str, start: str, end: str, interval: str = \"1h\") -> pd.DataFrame:\n"
    "    \"\"\"Load continuous USDT-perp OHLCV, refreshing the cache when it lags the requested end.\"\"\"\n"
    "    from run_crypto_godmode_v8_multiasset_shell import fetch_futures_ohlcv_symbol\n"
    "    return fetch_futures_ohlcv_symbol(symbol, start, end, interval)\n\n"
)
v34.write_text(text[:start] + new_fn + text[end + 1 :], encoding="utf-8")
print("patched")
for line in v8.read_text(encoding="utf-8").splitlines():
    if "DATA_DIR" in line and "Path" in line:
        print(line.strip())
