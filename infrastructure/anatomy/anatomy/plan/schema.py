"""Body plans as data: loading, side expansion, measures and the unverified ledger (docs/design.md §4, spec/body-plan-schema.md).

A plan is a folder (`anatomy/plans/<species>/`) holding `plan.json` (schema `aistudio.bodyplan/1`: species, sexes, size,
allometry, poses, closure) and one collection per kind, each either `<kind>.json` or a folder `<kind>/` of fragments merged in
file-name order (so builders own separate files). A collection file is `{"schema": "aistudio.bodyplan.<kind>/1", "records": [...]}`
plus any other top-level keys (kept in `Plan.meta[kind]`; two fragments may not set the same key).

Every record has a unique `id` within its kind. A record with `"sides": ["L", "R"]` is authored for the left side and
instantiated as `<id>_L` and `<id>_R` (`base` = id, `side`); all others keep their id (`side` None).

Numbers that are measurements are **Measures**: `{"F": [mean, sd], "M": [mean, sd], "src": "..."}` or `{"both": [mean, sd],
"src": "..."}` (sd 0 for an exact value), optionally `"scale"` (how it follows the identity dials: "L" length ∝ stature, "B"
breadth ∝ stature × robusticity, "M" ∝ mass, "V" volume ∝ stature × mass, "A" never: angles, ratios, counts; default "A"),
`"def"`, `"n"`, `"note"`. A measure without `src` must say `"unverified": true` (its `note` says why); those form the ledger.
A record keeps its measures under `dims` (resolved as `<base id>.<name>`) and may add `derived` expressions (anatomy/plan/expr.py)
resolved after them under the same prefix. Other numbers in a record are design values of its generator; a record whose design
values are not sourced says `"unverified": true` at the record level.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

PLANS = Path(__file__).resolve().parent.parent / "plans"
KINDS = ("bones", "joints", "ligaments", "muscles", "fascia", "volumes", "fat", "skin", "head", "pelvic", "integument",
         "cameras", "seams", "canons", "dials", "poses", "keypoints", "rig", "states")
SIDES = ("L", "R")
SCALES = ("L", "B", "M", "V", "A")
SEXES = ("F", "M")


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    name: str
    folder: Path
    species: dict[str, Any]
    records: dict[str, dict[str, dict[str, Any]]]  # kind → instance id → record (expanded per side, with base/side)
    meta: dict[str, dict[str, Any]]  # kind → merged top-level keys of its files
    sources: dict[str, dict[str, str]] = field(default_factory=dict)  # kind → id → file that defined it

    def kind(self, kind: str) -> dict[str, dict[str, Any]]:
        return self.records.get(kind, {})

    def get(self, kind: str, rid: str) -> dict[str, Any]:
        try:
            return self.records[kind][rid]
        except KeyError:
            raise PlanError(f"The plan {self.name!r} has no {kind} record {rid!r}.") from None

    def bases(self, kind: str) -> dict[str, dict[str, Any]]:
        """One record per base id (the left instance of a sided record): what measures and derived values resolve from."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.kind(kind).values():
            out.setdefault(r["base"], r)
        return out

    @property
    def bones(self):
        return self.kind("bones")

    @property
    def joints(self):
        return self.kind("joints")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise PlanError(f"{path}: not JSON ({e.msg} at line {e.lineno}).") from None


def _files(folder: Path, kind: str) -> list[Path]:
    single, many = folder / f"{kind}.json", folder / kind
    files = [single] if single.is_file() else []
    if many.is_dir():
        files += sorted(p for p in many.glob("*.json") if p.is_file())
    return files


def expand(record: dict[str, Any]) -> list[dict[str, Any]]:
    """A record as its instances: one per side for a sided record, else itself; each with `base` and `side`."""
    sides = record.get("sides")
    if not sides:
        return [{**record, "base": record["id"], "side": None}]
    bad = [s for s in sides if s not in SIDES]
    if bad:
        raise PlanError(f"Record {record['id']!r} has unknown sides {bad}.")
    return [{**record, "id": f"{record['id']}_{s}", "base": record["id"], "side": s} for s in sides]


def load_plan(name_or_path: str | Path = "human") -> Plan:
    """Loads a plan folder by species name (under anatomy/plans) or path; raises PlanError on a malformed or clashing file."""
    folder = Path(name_or_path)
    if not folder.is_dir():
        folder = PLANS / str(name_or_path)
    if not (folder / "plan.json").is_file():
        raise PlanError(f"No plan.json in {folder}.")
    species = _read(folder / "plan.json")
    if species.get("schema") != "aistudio.bodyplan/1":
        raise PlanError(f"{folder / 'plan.json'}: schema must be aistudio.bodyplan/1.")
    records: dict[str, dict[str, dict[str, Any]]] = {}
    meta: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, str]] = {}
    for kind in KINDS:
        for path in _files(folder, kind):
            doc = _read(path)
            if isinstance(doc, list):
                doc = {"records": doc}
            if not isinstance(doc, dict):
                raise PlanError(f"{path}: a collection file holds an object with `records`.")
            for key, v in doc.items():
                if key in ("records", "schema"):
                    continue
                if key in meta.setdefault(kind, {}):
                    raise PlanError(f"{path}: `{key}` is already set by another {kind} file.")
                meta[kind][key] = v
            for rec in doc.get("records", []):
                if not isinstance(rec, dict) or not isinstance(rec.get("id"), str) or not rec["id"]:
                    raise PlanError(f"{path}: every record needs a string id.")
                base = rec["id"]
                bucket = records.setdefault(kind, {})
                src = sources.setdefault(kind, {})
                if base in src:
                    raise PlanError(f"{path}: {kind} record {base!r} is also defined in {src[base]}.")
                src[base] = str(path.relative_to(folder))
                for inst in expand(rec):
                    if inst["id"] in bucket:
                        raise PlanError(f"{path}: {kind} instance {inst['id']!r} clashes with another record.")
                    bucket[inst["id"]] = inst
    return Plan(name=str(species.get("id", folder.name)), folder=folder, species=species, records=records, meta=meta, sources=sources)


# ---------------------------------------------------------------------------------------------------------------- measures


def is_measure(v: Any) -> bool:
    return isinstance(v, dict) and ("both" in v or "F" in v or "M" in v) and all(
        isinstance(v.get(k), (list, tuple)) for k in ("both", "F", "M") if k in v)


def measure_issues(v: Any, where: str) -> list[str]:
    """What is wrong with a measure, in words (empty when it is well formed)."""
    if not is_measure(v):
        return [f"{where}: a measure is {{'F': [mean, sd], 'M': [mean, sd]}} or {{'both': [mean, sd]}}."]
    issues = []
    keys = [k for k in ("both", "F", "M") if k in v]
    if "both" in keys and len(keys) > 1:
        issues.append(f"{where}: use either `both` or `F`/`M`.")
    if "both" not in keys and set(keys) != {"F", "M"}:
        issues.append(f"{where}: give both `F` and `M` (or `both`).")
    for k in keys:
        pair = v[k]
        if len(pair) not in (1, 2) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pair):
            issues.append(f"{where}.{k}: [mean, sd] numbers.")
        elif len(pair) == 2 and pair[1] < 0:
            issues.append(f"{where}.{k}: sd is negative.")
    if not v.get("src") and v.get("unverified") is not True:
        issues.append(f"{where}: no `src`; mark `unverified: true` with a `note` until a source is found.")
    if v.get("scale", "A") not in SCALES:
        issues.append(f"{where}: scale must be one of {', '.join(SCALES)}.")
    return issues


def mean_sd(v: dict[str, Any], sex: str) -> tuple[float, float]:
    pair = v["both"] if "both" in v else v[sex]
    return float(pair[0]), float(pair[1]) if len(pair) > 1 else 0.0


def iter_measures(plan: Plan) -> Iterator[tuple[str, str, str, dict[str, Any]]]:
    """(kind, base id, dim name, measure) for every measure under a record's `dims` (one per base record)."""
    for kind in plan.records:
        for base, rec in plan.bases(kind).items():
            for name, v in (rec.get("dims") or {}).items():
                yield kind, base, name, v


def ledger(plan: Plan) -> list[dict[str, str]]:
    """Every unverified number and record: kind, id, field and note, sorted. The phase-0 work list."""
    rows: list[dict[str, str]] = []
    for kind, base, name, v in iter_measures(plan):
        if isinstance(v, dict) and v.get("unverified") is True:
            rows.append({"kind": kind, "id": base, "field": f"dims.{name}", "note": str(v.get("note", ""))})
    for kind in plan.records:
        for base, rec in plan.bases(kind).items():
            if rec.get("unverified") is True:
                rows.append({"kind": kind, "id": base, "field": "*", "note": str(rec.get("note", ""))})
    return sorted(rows, key=lambda r: (r["kind"], r["id"], r["field"]))
