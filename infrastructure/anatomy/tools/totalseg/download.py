"""Fetch the TotalSegmentator v2 dataset archive (Zenodo 10047292, one zip of 23.6 GB) with HTTP range resume, then
unpack only `meta.csv` and the bone segmentations that `stats.py` measures (the CTs themselves are never unpacked)."""
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import zipfile
from pathlib import Path

RECORD = "10047292"
ARCHIVE = "Totalsegmentator_dataset_v201.zip"
URL = f"https://zenodo.org/api/records/{RECORD}/files/{ARCHIVE}/content"
SIZE = 23581218285
CHUNK = 8 << 20

VERTEBRAE = [f"vertebrae_C{i}" for i in range(1, 8)] + [f"vertebrae_T{i}" for i in range(1, 13)] + \
    [f"vertebrae_L{i}" for i in range(1, 6)] + ["vertebrae_S1"]
RIBS = [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
PAIRED = [f"{b}_{s}" for b in ("clavicula", "scapula", "humerus", "femur", "hip") for s in ("left", "right")]
STRUCTURES = VERTEBRAE + RIBS + PAIRED + ["sternum", "sacrum"]


def _segment(url: str, part: Path, lo: int, hi: int, retries: int) -> None:
    """Fill `part` with bytes [lo, hi) of `url`, resuming from what it already holds."""
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if lo + have >= hi:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo + have}-{hi - 1}", "User-Agent": "aistudio-totalseg/1"})
            with urllib.request.urlopen(req, timeout=120) as r, part.open("ab") as f:
                if r.status != 206:
                    raise IOError(f"server ignored the range request (HTTP {r.status})")
                while chunk := r.read(CHUNK):
                    f.write(chunk)
        except (OSError, IOError) as e:
            print(f"{part.name} attempt {attempt + 1}: {e}; resuming in 10 s", flush=True)
            time.sleep(10)
    if not part.exists() or part.stat().st_size != hi - lo:
        raise IOError(f"incomplete segment {part.name}")


def fetch(dest: Path, url: str = URL, size: int = SIZE, connections: int = 6, retries: int = 50) -> Path:
    """Download `url` to `dest` over `connections` parallel byte ranges, each resuming from the bytes already on disk
    (`<dest>.part`, `<dest>.part.1`, ...), then join them; returns the finished file."""
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    step = -(-size // connections)
    spans = [(k * step, min(size, (k + 1) * step)) for k in range(connections)]
    parts = [dest.with_name(dest.name + ".part" + (f".{k}" if k else "")) for k in range(connections)]
    with ThreadPoolExecutor(connections) as pool:
        jobs = [pool.submit(_segment, url, p, lo, hi, retries) for p, (lo, hi) in zip(parts, spans)]
        while not all(j.done() for j in jobs):
            time.sleep(60)
            print(f"{sum(p.stat().st_size for p in parts if p.exists()) / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
        for j in jobs:
            j.result()
    with parts[0].open("ab") as f:
        for p in parts[1:]:
            with p.open("rb") as src:
                while block := src.read(CHUNK):
                    f.write(block)
            p.unlink()
    parts[0].rename(dest)
    return dest


def unpack(archive: Path, out: Path, structures=STRUCTURES) -> int:
    """Extract meta.csv and `<subject>/<structure>.nii.gz` for the wanted structures; files already present at the
    archive's size are skipped, so an interrupted unpack resumes. Returns the number of files written."""
    wanted = {f"{s}.nii.gz" for s in structures}
    written = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            if info.is_dir():
                continue
            if parts[-1] == "meta.csv":
                target = out / "meta.csv"
            elif len(parts) >= 3 and parts[-2] == "segmentations" and parts[-1] in wanted:
                target = out / parts[-3] / parts[-1]
            else:
                continue
            if ".." in target.relative_to(out).parts:
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            with z.open(info) as src, tmp.open("wb") as dst:
                while block := src.read(CHUNK):
                    dst.write(block)
            tmp.rename(target)
            written += 1
    return written
