"""Dials → numbers: every measure of a plan resolved for one body (docs/design.md §5, §6 step 1).

`resolve(plan, dials, seed)` returns a `Resolved`: the sex and a flat namespace of float64 torch scalars that every expression,
generator and later layer reads:

- identity: `stature` (mm), `mass` (kg), `bodyfat` (%), `age` (years), `robusticity`, `sex.F` / `sex.M` (1 or 0),
  `stature_ratio` and `mass_ratio` (against the plan's mean for that sex), `variation`;
- flexibility: `flex.<key>` from the class chosen (plan.json `flexibility.<class>`: ligament slack, muscle maximal length,
  per-group multipliers);
- every dial as `dial.<id>` (choices as their index, booleans 0/1; an `auto` dial with no value is absent, `res.get` answers None);
- every measure as `<base id>.<dim>`: mean for the sex × the identity factor of its `scale` (L: stature_ratio; B:
  stature_ratio^½ · mass_ratio^¼ · robusticity; M: mass_ratio; V: stature_ratio · mass_ratio; A: 1), plus sd × z × `variation`
  with z drawn from a generator seeded by (seed, kind, id, dim) so a body never depends on evaluation order;
- then dial applications (dials.json `applies`: `multiply` / `add` a list of fnmatch patterns over measure names, `set` a name);
- then every record's `derived` expressions, in dependency order (a cycle is an error);
- `closure.stature`, a factor the skeleton solves so the built body stands exactly at `stature` (expressions of the spine
  multiply by it); 1 until then.

Dial values may be tensors that require grad: the mold differentiates through this module.
"""
from __future__ import annotations

import fnmatch
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from . import expr
from .schema import Plan, PlanError, SEXES, iter_measures, mean_sd

Tensor = torch.Tensor
DTYPE = torch.float64
IDENTITY = ("sex", "stature", "mass", "bodyfat", "age", "robusticity", "flexibility", "variation", "nsfw")


def _f(x) -> Tensor:
    return x.to(DTYPE) if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=DTYPE)


@dataclass
class Resolved:
    sex: str
    ns: dict[str, Tensor]
    dials: dict[str, Any]
    seed: int
    plan: Plan = field(repr=False, default=None)

    def __getitem__(self, name: str) -> Tensor:
        try:
            return self.ns[name]
        except KeyError:
            raise PlanError(f"{name!r} is not resolved for this body.") from None

    def get(self, name: str, default=None):
        return self.ns.get(name, default)

    def value(self, v: Any) -> Tensor:
        """A plan value (number, expression or list) evaluated over this namespace."""
        return expr.value(v, self.ns)

    def f(self, name: str) -> float:
        return float(self[name])

    def rederive(self) -> None:
        """Re-evaluates every `derived` expression (after `closure.stature` or another namespace value changed)."""
        _derive(self.plan, self.ns)


def dial_specs(plan: Plan) -> dict[str, dict[str, Any]]:
    """The plan's dials by id (dials.json records), identity dials included."""
    return {rid: rec for rid, rec in plan.kind("dials").items()}


def _z(seed: int, *key: str) -> float:
    h = hashlib.sha256(("|".join([str(seed), *key])).encode()).digest()
    g = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") & ((1 << 63) - 1))
    return float(torch.randn((), generator=g, dtype=DTYPE))


def _choice_index(spec: dict[str, Any], v: Any) -> int:
    options = spec.get("options") or []
    if v not in options:
        raise PlanError(f"Dial {spec['id']!r} must be one of {options}, not {v!r}.")
    return options.index(v)


def defaults(plan: Plan, sex: str) -> dict[str, Any]:
    """Every dial at its default for a sex (`"mean"` defaults read the plan's size distributions)."""
    size = plan.species.get("size", {})
    out: dict[str, Any] = {}
    for rid, spec in dial_specs(plan).items():
        d = spec.get("default")
        if d == "mean":
            table = size.get(spec.get("mean_of", rid), {})
            pair = table.get(sex) or table.get("both")
            if not pair:
                raise PlanError(f"Dial {rid!r} defaults to the mean but plan.json size has no {spec.get('mean_of', rid)!r} for {sex}.")
            d = pair[0]
        elif isinstance(d, dict):
            d = d.get(sex, d.get("both"))
        out[rid] = d
    return out


def check_dial(spec: dict[str, Any], v: Any) -> Any:
    kind = spec.get("kind", "number")
    if kind == "choice":
        _choice_index(spec, v)
        return v
    if kind == "bool":
        if not isinstance(v, bool):
            raise PlanError(f"Dial {spec['id']!r} is on or off (true or false), not {v!r}.")
        return v
    x = v if isinstance(v, Tensor) else float(v)
    fx = float(x.detach()) if isinstance(x, Tensor) else x
    if not math.isfinite(fx):
        raise PlanError(f"Dial {spec['id']!r} must be a finite number.")
    lo, hi = spec.get("min"), spec.get("max")
    if (lo is not None and fx < lo - 1e-9) or (hi is not None and fx > hi + 1e-9):
        raise PlanError(f"Dial {spec['id']!r} must lie in [{lo}, {hi}], not {fx:g}.")
    return x


def resolve(plan: Plan, dials: Mapping[str, Any] | None = None, seed: int = 0) -> Resolved:
    dials = dict(dials or {})
    specs = dial_specs(plan)
    sex = dials.get("sex", "F")
    if sex not in SEXES:
        raise PlanError(f"sex must be F or M, not {sex!r}.")
    values = defaults(plan, sex)
    unknown = sorted(set(dials) - set(specs) - set(IDENTITY))
    if unknown:
        raise PlanError(f"Unknown dials: {', '.join(unknown)}.")
    for k, v in dials.items():
        if k in specs:
            values[k] = check_dial(specs[k], v)
        elif k in IDENTITY and k != "sex":
            # identity dials are core: honoured even where a plan does not list them as dials
            if k in ("flexibility",) or isinstance(v, bool):
                values[k] = v
            else:
                x = float(v.detach()) if isinstance(v, Tensor) else float(v)
                if not math.isfinite(x):
                    raise PlanError(f"Dial {k!r} must be a finite number.")
                values[k] = v
    values["sex"] = sex

    size = plan.species.get("size", {})

    def mean_of(key: str) -> float:
        table = size.get(key, {})
        pair = table.get(sex) or table.get("both")
        if not pair:
            raise PlanError(f"plan.json size has no {key!r} for {sex}.")
        return float(pair[0])

    ns: dict[str, Tensor] = {}
    ns["sex.F"], ns["sex.M"] = _f(sex == "F"), _f(sex == "M")
    ns["stature"] = _f(values.get("stature", mean_of("stature_mm")))
    ns["mass"] = _f(values.get("mass", mean_of("mass_kg")))
    ns["bodyfat"] = _f(values.get("bodyfat", 25.0))
    ns["age"] = _f(values.get("age", 30.0))
    ns["robusticity"] = _f(values.get("robusticity", 1.0))
    ns["variation"] = _f(values.get("variation", 0.0))
    ns["stature_ratio"] = ns["stature"] / mean_of("stature_mm")
    ns["mass_ratio"] = ns["mass"] / mean_of("mass_kg")
    ns["closure.stature"] = _f(1.0)
    for rid, spec in specs.items():
        v = values.get(rid)
        if v is None:
            continue
        kind = spec.get("kind", "number")
        ns[f"dial.{rid}"] = _f(_choice_index(spec, v)) if kind == "choice" else _f(bool(v)) if kind == "bool" else _f(v)
    flex = plan.species.get("flexibility", {})
    cls = values.get("flexibility", "average")
    for key, v in (flex.get(cls) or {}).items():
        ns[f"flex.{key}"] = _f(v)

    sr, mr, rb = ns["stature_ratio"], ns["mass_ratio"], ns["robusticity"]
    factor = {"L": sr, "B": sr ** 0.5 * mr ** 0.25 * rb, "M": mr, "V": sr * mr, "A": _f(1.0)}
    for kind, base, name, m in iter_measures(plan):
        if not isinstance(m, dict) or not ("both" in m or sex in m):
            continue
        mean, sd = mean_sd(m, sex)
        z = _z(seed, kind, base, name) if sd > 0 else 0.0
        ns[f"{base}.{name}"] = mean * factor[m.get("scale", "A")] + sd * z * ns["variation"]

    for rid, spec in specs.items():
        if f"dial.{rid}" not in ns:
            continue
        v = ns[f"dial.{rid}"]
        for app in spec.get("applies") or []:
            if "set" in app:
                ns[app["set"]] = v
                continue
            for op in ("multiply", "add"):
                for pattern in app.get(op, []):
                    hits = [n for n in ns if fnmatch.fnmatchcase(n, pattern) and not n.startswith("dial.")]
                    for n in hits:
                        ns[n] = ns[n] * v if op == "multiply" else ns[n] + v

    _derive(plan, ns)
    return Resolved(sex=sex, ns=ns, dials=values, seed=seed, plan=plan)


def _derive(plan: Plan, ns: dict[str, Tensor]) -> None:
    """Every record's `derived` expressions into the namespace, in dependency order."""
    pending: dict[str, str] = {}
    for kind in plan.records:
        for base, rec in plan.bases(kind).items():
            for name, text in (rec.get("derived") or {}).items():
                key = f"{base}.{name}"
                if key in pending:
                    raise PlanError(f"{key} is derived twice.")
                pending[key] = text
    for key, text in plan.species.get("derived", {}).items():
        pending[key] = text
    while pending:
        progress = False
        for key in list(pending):
            needs = expr.names_in(pending[key])
            if any(n in pending and n != key for n in needs):
                continue
            ns[key] = expr.value(pending.pop(key), ns)
            progress = True
        if not progress:
            raise PlanError(f"Derived values depend on each other in a cycle: {', '.join(sorted(pending))}.")
