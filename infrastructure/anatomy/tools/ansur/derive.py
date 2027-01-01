"""Derives plans/human/derived/ansur_cov.json: per sex, the mean vector and covariance matrix of the young (ages 18-25) ANSUR II
public data over stature, mass, the shell's measured columns, the arm girths and the head and face breadths.

    python3 tools/ansur/derive.py <output.json> [<folder holding the two CSVs>]

Without a folder the two public CSVs are downloaded into a temporary folder. numpy only. Lengths stay in millimetres as the file
stores them; `weightkg` is stored in tenths of a kilogram and becomes kilograms."""
from __future__ import annotations

import ast
import csv
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

URLS = {
    "F": "https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv",
    "M": "https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv",
}
SOURCE = (
    "ANSUR II public data (Gordon et al. 2014, 2012 Anthropometric Survey of U.S. Army Personnel: Methods and Summary Statistics, "
    "NATICK/TR-15/007). Data: " + URLS["F"] + " and " + URLS["M"] + " (linked from https://www.openlab.psu.edu/ansur2/); "
    "definitions: https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf"
)
AGES = (18, 25)
EXTRA = ("bicepscircumferenceflexed", "forearmcircumferenceflexed")
HEAD = ("headcircumference", "headbreadth", "headlength", "bizygomaticbreadth", "interpupillarybreadth", "mentonsellionlength",
        "tragiontopofhead")


def measured_columns() -> list[str]:
    """The ANSUR column of every MEASURED target (read from the shell's targets module source, no torch needed, so the two cannot drift)."""
    tree = ast.parse((ROOT / "anatomy" / "plan" / "shell" / "targets.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "MEASURED" for t in node.targets):
            return [v.elts[0].value for v in node.value.values]
    raise SystemExit("MEASURED not found in shell/targets.py")


def read(path: Path) -> tuple[dict[str, int], list[list[str]]]:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with path.open(newline="", encoding=enc) as f:
                rows = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue
    header = {h.strip().lower(): i for i, h in enumerate(rows[0])}
    return header, rows[1:]


def fetch(sex: str, folder: Path) -> Path:
    path = folder / Path(URLS[sex]).name
    if not path.exists():
        req = urllib.request.Request(URLS[sex], headers={"User-Agent": "aistudio-ansur/1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path


def stats(path: Path, wanted: list[str]) -> dict:
    header, rows = read(path)
    columns = ["stature", "weightkg"] + [c for c in dict.fromkeys(wanted) if c not in ("stature", "weightkg")]
    columns = [c for c in columns if c in header]
    age = header["age"]
    data = []
    for r in rows:
        try:
            if not AGES[0] <= int(float(r[age])) <= AGES[1]:
                continue
            data.append([float(r[header[c]]) for c in columns])
        except (ValueError, IndexError):
            continue
    x = np.array(data)
    x[:, columns.index("weightkg")] /= 10.0  # the public file stores mass in tenths of a kilogram
    mean, cov = x.mean(axis=0), np.cov(x, rowvar=False)
    return {"n": len(x), "columns": columns, "mean": mean, "cov": cov}


def round4(a: np.ndarray) -> np.ndarray:
    return np.array([float(f"{v:.4g}") for v in a.ravel()]).reshape(a.shape)


def rounded_cov(cov: np.ndarray) -> np.ndarray:
    """Rounds to 4 significant digits, symmetric; the diagonal is nudged up minimally until it is positive definite."""
    c = round4(cov)
    c = (c + c.T) / 2
    bump = 0.0
    while np.linalg.eigvalsh(c).min() <= 1e-9:
        bump = max(bump * 2, 1e-4 * float(np.diag(c).min()))
        c = c + np.eye(len(c)) * bump
        c = round4(c)
        c = (c + c.T) / 2
    return c


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    out = Path(argv[0])
    tmp = None
    if len(argv) > 1:
        folder = Path(argv[1])
    else:
        tmp = tempfile.TemporaryDirectory(prefix="ansur-")
        folder = Path(tmp.name)
    wanted = measured_columns() + list(EXTRA) + list(HEAD)
    sexes = {}
    for sex in ("F", "M"):
        s = stats(fetch(sex, folder), wanted)
        cov = rounded_cov(s["cov"])
        sexes[sex] = {"n": s["n"], "columns": s["columns"], "mean": [float(f"{v:.4g}") for v in s["mean"]], "cov": cov.tolist()}
    doc = {"schema": "aistudio.ansur-cov/1", "source": SOURCE, "note": "ages 18-25; lengths mm, mass kg", "sexes": sexes}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    for sex, v in sexes.items():
        print(sex, v["n"], len(v["columns"]))
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main(sys.argv[1:])
