"""`python -m tools.totalseg download|unpack|stats --root <folder>` from `infrastructure/anatomy`.

download  fetch the dataset zip into <root>/dl (resumable)
unpack    extract meta.csv and the bone segmentations into <root>/data (resumable)
stats     measure every adult subject and write the derived JSON (default: the human plan's derived/totalseg.json)
"""
import argparse
from pathlib import Path

from . import download

PLAN_OUT = Path(__file__).resolve().parents[2] / "anatomy" / "plans" / "human" / "derived" / "totalseg.json"


def main():
    ap = argparse.ArgumentParser(prog="python -m tools.totalseg")
    ap.add_argument("command", choices=["download", "unpack", "stats"])
    ap.add_argument("--root", type=Path, required=True, help="working folder outside the repository")
    ap.add_argument("--out", type=Path, default=PLAN_OUT)
    ap.add_argument("--limit", type=int, default=0, help="stats: measure at most this many subjects (0 = all)")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    archive = a.root / "dl" / download.ARCHIVE
    if a.command == "download":
        print(download.fetch(archive))
    elif a.command == "unpack":
        print(download.unpack(archive, a.root / "data"), "files unpacked")
    else:
        from . import stats
        stats.run(a.root / "data", a.out, a.root / "cache", archive, limit=a.limit, threads=a.threads)


if __name__ == "__main__":
    main()
