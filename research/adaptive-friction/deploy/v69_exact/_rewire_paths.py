# Point hardcoded C:\amttp paths at this folder so the exact stack is self-contained.
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = r"C:\amttp\research\adaptive-friction"
OLD_DATA = r"C:\amttp\data"

for py in HERE.glob("*.py"):
    if py.name.startswith("_"):
        continue
    t = py.read_text(encoding="utf-8", errors="replace")
    n = t.replace(OLD, str(HERE)).replace(OLD_DATA, str(HERE / "data"))
    n = n.replace(r"C:\amttp\src", str(HERE))
    n = n.replace(r"C:\amttp\research\udl", str(HERE))
    if n != t:
        py.write_text(n, encoding="utf-8")
        print("rewired", py.name)

(HERE / "data").mkdir(exist_ok=True)
print("done")
