"""Shaping volumes: tissue that is neither bone nor muscle (the visceral mass, the breasts; later the pelvic organs, genital
structures and canals, eyes and cartilage), each a field built by a generator from a `volumes` record (docs/design.md §4,
§6 step 5, spec/geometry.md §1, spec/soft-tissue.md §2–§3).

A record: `{id, sides, generator, tags, at: <point spec (anatomy/plan/body.py)>, dims: {Measures}, shape: {design values}}`.
A generator is registered with `@generator("<name>")` in any module of this package (modules are discovered; no central
list) and called as `fn(ctx) -> list[Volume]` per record instance; it builds in WORLD coordinates from the record's `at`
(a segment spec also gives a frame: axis, anterior, lateral) and the inner tissue (`ctx.inner`, bone ∪ muscle) where it
must sit on a surface. A shape value may be `{"L": …, "R": …}` to differ by side. Sizes come from `ctx.dim()` / `ctx.param()`
so a volume follows its dials. An empty list builds nothing (a breast of 0 mL).
"""
from __future__ import annotations

import importlib
import pkgutil
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch

from .. import expr, field as F
from ..body import frame_at, point_spec_issues, points_at
from ..resolve import Resolved
from ..schema import Plan, PlanError
from ..skeleton import Skeleton

Tensor = torch.Tensor


@dataclass
class Volume:
    id: str
    node: F.Node  # world
    tags: tuple[str, ...] = ()
    side: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # generator facts: density (g/cm³), curves, placement
    # a volume whose skin must land at measured depths re-tunes itself against the composed body: called with the soft
    # tissue (skin over fat over everything under it), it adjusts its own fields in place and returns the largest
    # remaining error in mm (anatomy/plan/body.py `calibrate_volumes`)
    calibrate: Callable[[F.Node], float] | None = None
    # a volume refined once the calibration is done (the face's faired envelope): called after it, it replaces its own field
    # in place (its node a `field.Proxy`) (anatomy/plan/body.py `finalize_volumes`)
    finalize: Callable[[], None] | None = None


@dataclass
class VolumeContext:
    plan: Plan
    res: Resolved
    skel: Skeleton
    inner: F.Node | None
    record: dict[str, Any]
    dtype: torch.dtype = torch.float32

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def base(self) -> str:
        return self.record["base"]

    @property
    def side(self) -> str | None:
        return self.record.get("side")

    @property
    def lateral(self) -> float:
        """+1 on the left and the midline, −1 on the right (world x of the lateral direction)."""
        return -1.0 if self.side == "R" else 1.0

    def dim(self, name: str) -> Tensor:
        return self.res[f"{self.base}.{name}"]

    def get(self, name: str) -> Tensor:
        return self.res[name]

    def value(self, v: Any) -> Tensor:
        return expr.value(v, self.res.ns)

    def _spec(self, name: str, default: Any = None) -> Any:
        spec = (self.record.get("shape") or {}).get(name, default)
        if isinstance(spec, Mapping) and spec and set(spec) <= {"L", "R"}:
            spec = spec.get(self.side or "L")
        return spec

    def param(self, name: str, default: Any = None) -> Tensor:
        """A design value from `shape` (numbers or expressions, per side when given as {L, R})."""
        spec = self._spec(name, default)
        if spec is None:
            raise PlanError(f"Volume {self.id!r} has no shape parameter {name!r}.")
        return self.value(spec)

    def option(self, name: str) -> Tensor | None:
        spec = self._spec(name)
        return None if spec is None else self.value(spec)

    def raw(self, name: str) -> Any:
        """A `shape` entry as authored (a point spec, a station list)."""
        spec = self._spec(name)
        if spec is None:
            raise PlanError(f"Volume {self.id!r} has no shape entry {name!r}.")
        return spec

    def point(self, spec: Any) -> Tensor:
        return points_at(self.skel, self.inner, [(spec, self.side)])[0]

    def points(self, specs: list[Any]) -> Tensor:
        return points_at(self.skel, self.inner, [(s, self.side) for s in specs])

    def frame(self, spec: Any = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """(point, axis, anterior, lateral) of a spec (the record's `at` by default)."""
        spec = self.record.get("at") if spec is None else spec
        if spec is None:
            raise PlanError(f"Volume {self.id!r} needs `at`.")
        return frame_at(self.skel, spec, self.side)

    def make(self, node: F.Node, name: str | None = None, tags: tuple[str, ...] = (), **meta) -> Volume:
        """A Volume of this record (`name` makes a second part: `<name>_<side>`), tagged with the record's tags too."""
        vid = self.id if name is None else (f"{name}_{self.side}" if self.side else name)
        all_tags = tuple(dict.fromkeys([*(self.record.get("tags") or []), *tags]))
        return Volume(vid, node.named(vid, layer="volume", volume=vid), all_tags, self.side, meta)


GENERATORS: dict[str, Callable[[VolumeContext], list[Volume]]] = {}


def generator(name: str):
    def register(fn: Callable[[VolumeContext], list[Volume]]):
        if name in GENERATORS and GENERATORS[name] is not fn:
            raise RuntimeError(f"Volume generator {name!r} is defined twice.")
        GENERATORS[name] = fn
        return fn
    return register


_loaded = False


def discover() -> dict[str, Callable[[VolumeContext], list[Volume]]]:
    global _loaded
    if not _loaded:
        for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
            if info.name.startswith("_"):
                continue
            try:
                importlib.import_module(f"{__name__}.{info.name}")
            except Exception:
                print(f"anatomy: volume generator module {info.name!r} failed to import", flush=True)
                traceback.print_exc()
        _loaded = True
    return GENERATORS


def build_volumes(plan: Plan, res: Resolved, skel: Skeleton, inner: F.Node | None = None,
                  dtype: torch.dtype = torch.float32, generators: Sequence[str] | None = None,
                  made: Callable[[Volume], None] | None = None) -> dict[str, Volume]:
    """Every volume of the plan for this body, by id (a generator may return none, one or several); with `generators`, only
    the records those generators make. `made(volume)` hears each one the moment it is built (the live view shows it)."""
    gens = discover()
    out: dict[str, Volume] = {}
    for vid, rec in plan.kind("volumes").items():
        name = rec.get("generator")
        if generators is not None and name not in generators:
            continue
        if name not in gens:
            raise PlanError(f"Volume {vid!r}: no generator {name!r} (have {', '.join(sorted(gens)) or 'none'}).")
        for vol in gens[name](VolumeContext(plan, res, skel, inner, rec, dtype)) or []:
            if vol.id in out:
                raise PlanError(f"Volume {vol.id!r} is built twice.")
            out[vol.id] = vol
            if made is not None:
                made(vol)
    return out


def validate_records(plan: Plan) -> list[str]:
    """What is wrong with the volume records, in words."""
    gens = discover()
    issues = []
    for base, rec in plan.bases("volumes").items():
        if rec.get("generator") not in gens:
            issues.append(f"volumes {base}: no generator {rec.get('generator')!r} (have {', '.join(sorted(gens))}).")
        if "at" in rec:
            issues += point_spec_issues(rec["at"], f"volumes {base}.at")
    return issues
