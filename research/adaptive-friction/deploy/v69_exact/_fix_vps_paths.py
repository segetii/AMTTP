"""Turn leftover Windows separators into Linux paths under /home/amttp/v69_paper."""
from pathlib import Path

ROOT = Path("/home/amttp/v69_paper")
NEEDLE = "/home/amttp/v69_paper"


def main() -> None:
    n = 0
    for py in ROOT.rglob("*.py"):
        if ".venv" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="replace")
        if NEEDLE not in text or "\\" not in text:
            continue
        lines = []
        changed = False
        for line in text.splitlines(keepends=True):
            if NEEDLE in line and "\\" in line:
                line = line.replace("\\", "/")
                changed = True
            lines.append(line)
        if changed:
            py.write_text("".join(lines), encoding="utf-8")
            print("fixed", py.name)
            n += 1
    v34 = (ROOT / "run_crypto_pairs_v34_full_combined.py").read_text(encoding="utf-8")
    for line in v34.splitlines():
        if "DATA_DIR" in line and "Path" in line:
            print(line.strip())
    print("files", n)


if __name__ == "__main__":
    main()
