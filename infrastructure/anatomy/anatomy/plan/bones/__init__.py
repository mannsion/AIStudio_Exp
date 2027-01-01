"""Bone generators: one function per grammar class or bone family, turning a resolved bone record into a field and landmarks.

A generator is registered with `@generator("<name>")` in any module of this package (modules are discovered; no central list)
and called as `fn(ctx) -> BoneShape` for each bone instance whose record says `"generator": "<name>"`. It builds the bone in
the bone's LOCAL frame as authored for the LEFT side (frames.py: +X lateral, +Y proximal/superior, +Z anterior, origin at the
bone's frame joint); `make_bone` mirrors it for a right-side instance and places it in world. Everything is torch (field.py
rules): sizes come from `ctx.dim(...)` / `ctx.value(...)` so the bone is differentiable in the dials and moves with them.

`BoneShape.landmarks` are named points (local, mm) that muscles, ligaments, keypoints and measurements bind to; `curves` are
named local polylines (linea aspera, iliac crest, suture lines); `meta` holds generator facts (articular radii, contact
spheres) that joints and range-of-motion read.
"""
from __future__ import annotations

import importlib
import pkgutil
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .. import expr, field as F, frames
from ..resolve import Resolved
from ..schema import Plan, PlanError
from ..skeleton import Skeleton, anchor_local, bone_local, joint_local

Tensor = torch.Tensor


@dataclass
class BoneShape:
    node: F.Node
    landmarks: dict[str, Tensor] = field(default_factory=dict)
    curves: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenContext:
    plan: Plan
    res: Resolved
    skel: Skeleton
    bone: str  # instance id (femur_L)
    record: dict[str, Any]
    dtype: torch.dtype = torch.float32

    @property
    def base(self) -> str:
        return self.record["base"]

    @property
    def side(self) -> str | None:
        return self.record.get("side")

    def dim(self, name: str) -> Tensor:
        """This bone's resolved measure or derived value `name` (`<base>.<name>`), as the field dtype."""
        return self.res[f"{self.base}.{name}"].to(self.dtype)

    def get(self, name: str) -> Tensor:
        """Any resolved name (`tibia.max_length`, `stature`, `dial.legs`)."""
        return self.res[name].to(self.dtype)

    def value(self, v: Any) -> Tensor:
        """A plan value (number, expression or list) as the field dtype."""
        return expr.value(v, self.res.ns).to(self.dtype)

    def param(self, name: str, default: Any = None) -> Any:
        """A generator design value from the record's `shape` block (numbers or expressions), or `default`."""
        spec = (self.record.get("shape") or {}).get(name, default)
        if spec is None:
            raise PlanError(f"Bone {self.bone!r} has no shape parameter {name!r}.")
        return self.value(spec) if isinstance(spec, (int, float, str, list)) else spec

    def joint(self, joint: str) -> Tensor:
        """A joint instance's frame (4×4, rest) in this bone's left-authored local frame. Sided joints of this bone's side
        are named with the side (`knee_L`); pass the base name to mean this bone's own side."""
        jid = joint if joint in self.plan.joints else (f"{joint}_{self.side}" if self.side and f"{joint}_{self.side}" in self.plan.joints else joint)
        return joint_local(self.skel, self.bone, jid).to(self.dtype)

    def joint_center(self, joint: str) -> Tensor:
        return self.joint(joint)[:3, 3]

    def anchor(self, name: str) -> Tensor:
        """One of this bone's anchors (4×4, local, left-authored)."""
        M = anchor_local(self.plan, self.res, self.bone, name)
        return (frames.mirror(M) if self.side == "R" else M).to(self.dtype)

    def anchor_of(self, bone: str, name: str) -> Tensor:
        """Another bone instance's anchor (4×4) in this bone's left-authored local frame (rest): a face bone reading the
        skull's nasion, a rib reading the sternum's costal notch."""
        return (self.other(bone) @ anchor_local(self.plan, self.res, bone, name).to(self.dtype))

    def other(self, bone: str) -> Tensor:
        """Another bone instance's frame in this bone's left-authored local frame (rest)."""
        return bone_local(self.skel, self.bone, bone).to(self.dtype)

    def vec(self, *xyz) -> Tensor:
        return torch.stack([self.value(v) if not isinstance(v, Tensor) else v.to(self.dtype) for v in xyz])


def hollow_diaphysis(ctx: GenContext, node: F.Node, axis: Tensor, rx: Tensor, ry: Tensor | None = None, up: Tensor | None = None,
                     power: float = 2.0, span: tuple[float, float] = (0.2, 0.8)) -> F.Node:
    """A long bone with its medullary canal carved: the shaft's centerline `axis` (K, 3) between the fractions `span` of its points,
    with the shaft's section radii `rx`, `ry` less the dial `cortical_thickness` (the cortex that remains), never below a quarter of
    the radius. The dial at 0 (or absent) leaves the shaft solid."""
    t = ctx.res.get("dial.cortical_thickness")
    if t is None or float(t.detach()) <= 0.0:
        return node
    k = axis.shape[0]
    i0, i1 = int(round(span[0] * (k - 1))), int(round(span[1] * (k - 1)))
    sl = slice(i0, i1 + 1)
    t = t.to(axis.dtype)
    inner = lambda r: torch.maximum(r[sl] - t, 0.25 * r[sl])  # noqa: E731
    ry = rx if ry is None else ry
    canal = F.Tube(axis[sl], inner(rx), inner(ry), up=up[sl] if up is not None and up.dim() == 2 else up, power=power, cap=0.5)
    return F.Subtract(node, canal, k=0.5)


GENERATORS: dict[str, Callable[[GenContext], BoneShape]] = {}


def generator(name: str):
    def register(fn: Callable[[GenContext], BoneShape]):
        if name in GENERATORS and GENERATORS[name] is not fn:
            raise RuntimeError(f"Bone generator {name!r} is defined twice.")
        GENERATORS[name] = fn
        return fn
    return register


_loaded = False


def discover() -> dict[str, Callable[[GenContext], BoneShape]]:
    global _loaded
    if not _loaded:
        for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
            if info.name.startswith("_"):
                continue
            try:
                importlib.import_module(f"{__name__}.{info.name}")
            except Exception:
                print(f"anatomy: bone generator module {info.name!r} failed to import", flush=True)
                traceback.print_exc()
        _loaded = True
    return GENERATORS


@dataclass
class Bone:
    id: str
    shape: BoneShape  # local, left-authored
    world: F.Node  # placed (mirrored for the right side), posed
    M: Tensor  # world 4×4 (posed)


def make_bone(plan: Plan, res: Resolved, skel: Skeleton, bone: str, dtype=torch.float32) -> Bone | None:
    """The bone instance generated and placed in world (None for a segment)."""
    rec = plan.get("bones", bone)
    if rec.get("class") in ("segment", "measures"):
        return None
    name = rec.get("generator")
    gens = discover()
    if name not in gens:
        raise PlanError(f"Bone {bone!r}: no generator {name!r} (have {', '.join(sorted(gens)) or 'none'}).")
    shape = gens[name](GenContext(plan, res, skel, bone, rec, dtype))
    node = F.Mirror(shape.node) if rec.get("side") == "R" else shape.node
    M = skel.bones[bone].to(dtype)
    world = F.Transform(node, M).named(bone, layer="bone", bone=bone)
    skel.landmarks[bone] = {k: (frames.mirror_point(v) if rec.get("side") == "R" else v).to(frames.DTYPE)
                            for k, v in shape.landmarks.items()}
    return Bone(id=bone, shape=shape, world=world, M=M)


def make_bones(plan: Plan, res: Resolved, skel: Skeleton, dtype=torch.float32, only: list[str] | None = None) -> dict[str, Bone]:
    out = {}
    for bone in plan.bones:
        if only is not None and bone not in only and plan.get("bones", bone)["base"] not in only:
            continue
        b = make_bone(plan, res, skel, bone, dtype)
        if b is not None:
            out[bone] = b
    return out
