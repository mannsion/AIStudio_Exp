"""The head's soft tissue grown from the skull (docs/design.md §6 step 5, spec/head.md §1.3–§5, spec/geometry.md §1): the face's
soft envelope from the measured soft-tissue depths, the scalp, the eyes and eyelids, the teeth and gums, the tongue, the lips,
the nose and the ears.

Everything is placed from the skull's anchors (`skull.nasion`, `orbit_center`, `porion`, …) and the facial bones' landmarks
(`maxilla.prosthion`, `mandible.infradentale`, `nasal.rhinion`, …) in the skull frame (+X left, +Y up, +Z anterior, the
Frankfurt plane level) or the mandible's frame for what the jaw carries, so the head follows the skull's dials and the jaw's
pose. The left side is authored; a right instance mirrors its lateral direction.

- `face_envelope`: the facial and the vault bones and the cheek teeth (one smooth blend: the crowns fill the occlusal gap)
  offset by the soft-tissue depth field less the fat and skin there; one surface over the face and the scalp. The field holds the T-Table
  rows (Hona & Stephan 2024) at their landmarks, each row's value = mean + sex shift (Cha 2013 M − F, half each way) + mass
  term + `dial.face_depth` sd (+ the brow, cheekbone, lower-cheek (`dial.buccal`) and jaw dials on their rows), placed at the landmark's bone point plus
  the value along the row's direction; a normalized Gaussian blend (field.RBF) whose coefficients are solved (ridge-damped)
  so the field takes each row's value at its anchor. The body adds the fat and skin layers on top (anatomy/plan/fat.py,
  skin.py), so the envelope is offset by the depth minus the fat and skin thickness there (fat divided by `dial.fat_face`,
  so that dial still adds or removes facial fat on top of the measured depth): the outer skin lies at the measured depth.
  The envelope is carved where the eyes, the oral fissure, the teeth and the nostrils must stay open.
- `eye`: the sclera an ellipsoid of the measured globe, the cornea a sphere cap of the corneal diameter (× `dial.eye_size`),
  centred 1.5 mm superior and lateral of the orbit centre (Stephan), the corneal apex `apex_ahead_mm` in front of the lateral
  orbital rim. Tags `eye`, `bare`.
- `eyelid`: upper and lower shells over the globe at `gap` (0.75 mm) with the palpebral fissure (a lens of the fissure's
  width and height, × `dial.eye_size`, tilted by the canthal tilt) cut through them; the upper lid returns the curve `fold`
  (the supratarsal crease, a skin crease record carves it). A third volume, `eye_clearance` (tag `carve`), is the gap shell
  and the fissure: what the fat and skin layers must not fill.
- `tooth`: crown and roots per tooth at the facial bones' crown sites (the maxilla's `upper_crest` and the mandible's
  `lower_crest`, read from those generators' meta), sized by the mesiodistal and buccolingual widths (the jaw bones' arch
  dims where they hold them); third molars distal of the second, built only with `dial.third_molars`. Tags `tooth`, `bare`.
- `gum`: the gingiva along each jaw's cervical line. Tags `gum`, `bare`.
- `tongue`: a tube from behind the lower incisors over the floor of the mouth to above the hyoid body, its length the measured
  tongue length, its cross-section scaled to the sex's mass. Tags `tongue`, `bare`.
- `lips`: the upper (with Cupid's bow and the philtral columns) and the lower vermilion as tubes between the cheilia, mouth
  width = the built intercanine width / 0.75 × `dial.mouth_width`, their fronts at the prosthion and infradentale depth rows,
  a `stomion_gap` between them, height and thickness × `dial.lip_fullness`; `oral_fissure` (tag `carve`) is the slit and the
  teeth's clearance.
- `nose`: Rynn 2010's equations over the skull (X = n–ns, Y = rhi–ss, Z = n–ss): pronasale projection (× `dial.nose_projection`)
  and height, nasal height and depth by sex; the dorsum over the nasion and rhinion depth rows, the tip lobules, the columella,
  the alae as 5 mm balls 5 mm below the aperture floor beyond the aperture (× `dial.nose_width`); septal and upper lateral
  cartilage (tag `cartilage`); `nostrils` (tag `carve`).
- `ear`: a procedural auricle (helix rim, antihelix and crura, carved concha with the meatus, tragus, antitragus, lobule) of
  the measured length and breadth (× `dial.ear_size`), its meatus on porion, its long axis tilted back by `tilt_deg` and its
  plane turned out by `dial.ear_angle`.

Skin-covered parts (envelope, scalp, eyelids, lips, nose, ears) are authored at their outer skin surface and eroded by the
local fat and skin thickness, so the body's layers put the skin where the data says; the envelope, lids and lips keep their
skin-level surface in meta `skin` (the envelope also uncut, `solid`; the outside-in head, anatomy/plan/shell/head.py, composes
those). Parts that must stay apart are kept
apart by gaps above the 0.75 mm head voxel, never blended. The body composes them only if it honours two tags: `bare`
volumes (globe, teeth, gums, tongue) take no fat or skin offset, and `carve` volumes are subtracted from the fat and skin
layers (anatomy/plan/body.py wires both; without it the gaps fill).
"""
from __future__ import annotations

import math
from typing import Any, Callable

import torch

from .. import field as F, frames
from ..body import surface_on_rays
from ..schema import PlanError, mean_sd
from ..skeleton import anchor_local, bone_instance
from . import Volume, VolumeContext, generator

Tensor = torch.Tensor
DT = torch.float64
FACE_BONES = ("frontal", "nasal", "maxilla", "lacrimal", "zygomatic", "palatine", "inferior_concha", "vomer", "mandible",
              "ethmoid", "sphenoid")
VAULT_BONES = ("frontal", "parietal", "temporal", "occipital", "sphenoid")
HEAD_BONES = tuple(dict.fromkeys(FACE_BONES + VAULT_BONES))  # the envelope's bones: the face and the vault, one surface
COVER_MIN = 0.2  # mm: the thinnest compensated envelope offset
SUTURE_K = 0.5  # mm: the blend that closes sutures where the depth rows find the bone surface
ENVELOPE_K = 2.0  # mm: the blend of the bones the envelope grows over
CHEEK_TEETH = (3, 4, 5, 6, 7, 8)  # the crowns the envelope also grows over: the canines back to the molars fill the occlusal
# gap, so the cheek is one sheet from the zygoma to the jaw's border, not an upper and a lower lobe with a crease between
FAIR_MESH = 2.8  # mm: the face's skin-level surface is extracted this fine for its fairing (the openings, lips, lids, nose and
# ears are parts of their own; the envelope between them is smooth: a 3.5 mm chord lies 0.05 mm off a 30 mm curve), a
# solve small enough to factorise
FAIR_VOXEL = 1.25  # mm: the faired surface's signed distance is sampled this fine ...
FAIR_SIGMA = 2.0  # ... and smoothed by this many voxels (the extracted triangles' facets)
FAIR_STRENGTH = 22.0  # the thin-plate energy against the hold (anatomy/plan/fair.py): a free cheek relaxes over centimetres
FAIR_ROW = (4.0, 12.0)  # mm: a depth row's skin point is held fully within the first, not at all beyond the second
FAIR_OPENING = (5.0, 16.0)  # mm: likewise the openings' rims (eyes, mouth, nostrils, the nose's seat)
FAIR_EAR = (22.0, 36.0)  # mm from porion: likewise round the ears' roots
FAIR_BACK = 0.20  # the hold over the vault and the back of the head (above the brow, behind the ears)
FAIR_FREE = 0.002  # the hold over the face between them: cheeks, jaw, chin and temples relax as one membrane
FAIR_COVER_MM = 2.0  # the least soft tissue the faired skin keeps over the bone
NOSE_BLEND = 2.5  # mm: how the nose (an exact surface part) blends into the face's skin
NOSE_SEAT_MM = 2.5  # how far inside the nose's surface the face's envelope stops
EAR_BLEND = 2.0  # mm: how an auricle blends into the head's skin where it roots
MEATUS_DEPTH_MM = 12.0  # how far the ear canal is carved through the head's fat and skin behind the concha
KINDS = {1: "incisor", 2: "incisor", 3: "canine", 4: "premolar", 5: "premolar", 6: "molar", 7: "molar", 8: "molar"}


# ---------------------------------------------------------------------------------------------------------------- lookups


def _t(x) -> Tensor:
    return x.to(DT) if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=DT)


def _unit(v: Tensor) -> Tensor:
    return v / torch.sqrt(torch.clamp((v * v).sum(-1, keepdim=True), min=1e-18))


def _record(ctx: VolumeContext, base: str) -> dict[str, Any]:
    rec = ctx.plan.bases("volumes").get(base)
    if rec is None:
        raise PlanError(f"Volume {ctx.id!r} reads the head record {base!r}, which the plan does not define.")
    return rec


def _shape(ctx: VolumeContext, base: str, name: str) -> Tensor:
    spec = (_record(ctx, base).get("shape") or {}).get(name)
    if spec is None:
        raise PlanError(f"Volume {ctx.id!r} reads {base}.shape.{name}, which the plan does not define.")
    return _t(ctx.value(spec))


def _dim(ctx: VolumeContext, name: str) -> Tensor:
    """A resolved name (`eye.globe_axial`, `maxilla.md_U1`) as float64."""
    return _t(ctx.res[name])


def _dial(ctx: VolumeContext, name: str, default: float) -> Tensor:
    v = ctx.res.get(f"dial.{name}")
    return _t(default if v is None else v)


def _sex_pick(ctx: VolumeContext, f: Tensor, m: Tensor) -> Tensor:
    return f * _t(ctx.res["sex.F"]) + m * _t(ctx.res["sex.M"])


def lm(ctx: VolumeContext, ref: str, side: str | None = None) -> Tensor:
    """World point (posed) of `bone.name` (a generator landmark or an anchor) for a side: a sided bone's instance of that
    side (the left one for a midline point asked without a side), an unsided bone's left-authored point mirrored for "R"."""
    bone, _, name = ref.partition(".")
    plan, skel = ctx.plan, ctx.skel
    if bone in plan.bones:
        inst = bone
    else:
        rec = plan.bases("bones").get(bone)
        inst = bone_instance(plan, bone, side or ("L" if rec is not None and rec.get("sides") else None))
    local = skel.landmarks.get(inst, {}).get(name)
    if local is None:
        local = anchor_local(plan, ctx.res, inst, name)[:3, 3]
    local = local.to(DT)
    if side == "R" and plan.get("bones", inst).get("side") is None:
        local = frames.mirror_point(local)
    return skel.point(inst, local)


def _axes(ctx: VolumeContext, bone: str = "skull", side: str | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """(lateral, up, anterior) world directions of a bone's frame (posed); lateral points to the side's outside."""
    R = ctx.skel.bones[bone][:3, :3].to(DT)
    return R[:, 0] * (-1.0 if side == "R" else 1.0), R[:, 1], R[:, 2]


def _mirror(ctx: VolumeContext, bone: str, p: Tensor, vector: bool = False) -> Tensor:
    """A world point (or direction) reflected across a bone frame's x = 0 plane (the skull's or the mandible's midline)."""
    M = ctx.skel.bones[bone].to(DT)
    R, o = M[:3, :3], M[:3, 3]
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=DT)
    if vector:
        return R @ ((R.T @ p) * flip)
    return o + R @ ((R.T @ (p - o)) * flip)


def _bones(ctx: VolumeContext, bases: tuple[str, ...]) -> F.Node:
    """The union of the head bones (world fields) of these base ids, taken from the inner tissue."""
    inner = ctx.inner
    if not isinstance(inner, F.Union):
        raise PlanError(f"Volume {ctx.id!r} grows over the skull: it needs the inner tissue (bones) as a union.")
    kids = []
    for ch in inner.children:
        rec = ctx.plan.kind("bones").get(ch.name or "")
        if rec is not None and rec["base"] in bases:
            kids.append(ch)
    if not kids:
        raise PlanError(f"Volume {ctx.id!r}: none of the bones {', '.join(bases)} is built.")
    return F.Union(kids)


_CACHE: dict[str, Any] = {"key": None, "items": {}}


def _cached(ctx: VolumeContext, key: str, make: Callable[[], Any]) -> Any:
    """One value per body (skeleton, inner tissue and resolved dials): generators of one build share their geometry."""
    k = (id(ctx.skel), id(ctx.inner), id(ctx.res))
    if _CACHE["key"] != k:
        _CACHE["key"], _CACHE["items"], _CACHE["hold"] = k, {}, (ctx.skel, ctx.inner, ctx.res)
    items = _CACHE["items"]
    if key not in items:
        items[key] = make()
    return items[key]


def _cover(ctx: VolumeContext) -> F.Fn:
    """The fat and skin thickness the body will add over the head (fat divided by `dial.fat_face`)."""
    def make():
        from ..body import _fat_field
        from ..skin import skin_thickness
        fat = _fat_field(ctx.plan, ctx.res, ctx.skel, ctx.inner, None) if ctx.plan.kind("fat") else None
        skin = skin_thickness(ctx.plan, ctx.res, ctx.skel, ctx.inner) if ctx.plan.kind("skin") else None
        ff = float(_dial(ctx, "fat_face", 1.0))

        def fn(p: Tensor) -> Tensor:
            t = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
            if fat is not None:
                t = t + fat.value(p) / ff
            if skin is not None:
                t = t + skin.value(p)
            return t

        top = (fat.max() / ff if fat is not None else 0.0) + (skin.max() if skin is not None else 0.0)
        return F.Fn(fn, top)
    return _cached(ctx, "cover", make)


def _erode(ctx: VolumeContext, node: F.Node) -> F.Node:
    """A part authored at its skin surface moved in by the fat and skin the body adds back."""
    cover = _cover(ctx)
    return F.Offset(node, F.Fn(lambda p: -cover.value(p), 0.0))


def _ramp(d, near: float, far: float):
    """1 within `near`, 0 beyond `far`, smooth between (numpy)."""
    import numpy as np

    t = np.clip((np.asarray(d, np.float64) - near) / (far - near), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _fairing(ctx: VolumeContext, vol: Volume, base: F.Node, solid: F.Node, cuts: F.Node, skull: F.Node,
             skin_proxy: F.Proxy | None = None) -> Callable[[], None]:
    """The face's envelope faired once its depths are calibrated (Argon §3.3 and §7.2: the skin a membrane, its curvature
    energy least): the skin-level surface (`solid`, uncut) extracted at FAIR_MESH, its thin-plate energy minimised
    (anatomy/plan/fair.py) with the depth rows' skin points, the openings' rims, the ears' roots, the vault and the back of the
    head held (FAIR_ROW, FAIR_OPENING, FAIR_EAR, FAIR_BACK) and the face between them nearly free (FAIR_FREE), the bone kept
    FAIR_COVER_MM inside; the faired surface's signed distance on a FAIR_VOXEL grid, smoothed by FAIR_SIGMA voxels (`solid`
    carrying the derivatives), replaces the
    envelope's field: it less the fat and skin (never nearer the bones than COVER_MIN), the openings cut as before. An offset
    of the bones by an interpolated depth carries every bump of the bones and every step between the rows to the skin; the
    membrane spans them. Runs once per volume."""
    done = {"yes": False}

    def finalize() -> None:
        if done["yes"]:
            return
        done["yes"] = True
        import numpy as np
        import open3d as o3d
        from .. import fair as FR, grid as G

        lo, hi = (F._vec(x) for x in solid.bounds())
        lo, hi = lo - 4.0, hi + 4.0
        V, Fc = G.extract(solid, lo, hi, FAIR_MESH)
        if not len(Fc):
            return
        P = torch.from_numpy(V).to(DT)
        lat, up, ant = _axes(ctx, "skull")
        dep = _depth(ctx)
        with torch.no_grad():
            A = surface_on_rays(solid, dep.bone, dep.dirs, dep.values + 25.0, True, step=0.5, clear=2.0).detach().to(DT)
            d_open = torch.clamp(F.evaluate(cuts, P.to(torch.float32), FAIR_OPENING[1] + 2.0), min=0.0).double().numpy()
        d_row = torch.cdist(P, A).min(1).values.numpy()
        por = lm(ctx, "skull.porion")
        pors = torch.stack([por, _mirror(ctx, "skull", por)]).to(DT)
        d_ear = torch.cdist(P, pors).min(1).values.numpy()
        gl, po = lm(ctx, "skull.glabella").to(DT), por.to(DT)
        height = ((P - gl) @ up.to(DT)).numpy()
        behind = ((po - P) @ ant.to(DT)).numpy()
        back = FAIR_BACK * np.maximum(np.clip(height / 12.0, 0.0, 1.0), np.clip(behind / 12.0, 0.0, 1.0))
        keep = np.maximum.reduce([0.80 * _ramp(d_row, 6.0, 24.0), _ramp(d_open, *FAIR_OPENING), 0.85 * _ramp(d_ear, *FAIR_EAR), back,
                                  np.full(len(V), FAIR_FREE)])

        def barrier(X):
            q = torch.from_numpy(np.ascontiguousarray(X)).to(torch.float32)
            with torch.no_grad():
                d = F.evaluate(skull, q, 20.0).double()
            g = torch.zeros_like(q, dtype=DT)
            hit = d < FAIR_COVER_MM
            if hit.any():
                gh = F.gradient(skull, q[hit], h=0.5, band=20.0).double()
                g[hit] = gh / torch.clamp(torch.linalg.norm(gh, dim=1, keepdim=True), min=1e-9)
            return d.numpy(), g.numpy()

        V2, _ = FR.fair(V, Fc, keep, strength=FAIR_STRENGTH, rounds=1, barrier=barrier, cover_mm=FAIR_COVER_MM)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V2, np.float32)),
                            o3d.core.Tensor(np.ascontiguousarray(Fc, np.uint32)))
        pts, n = F.grid_points(lo, hi, FAIR_VOXEL, dtype=torch.float32)
        sd = scene.compute_signed_distance(o3d.core.Tensor(pts.numpy())).numpy().reshape(n)
        from ..envelope import gaussian_filter_3d_tensor

        dev = F.default_device()
        sd_t = gaussian_filter_3d_tensor(torch.from_numpy(sd).to(device=dev, dtype=torch.float32), 1.1, truncate=3.0)
        sd = sd_t.cpu().numpy()
        err_a = F.evaluate(F.Grid(torch.from_numpy(sd), lo, FAIR_VOXEL), A.to(torch.float32)).double().numpy()
        aa = torch.cdist(A, A).double().numpy()
        sigma_rbf = 28.0
        K_mat = np.exp(-0.5 * (aa / sigma_rbf) ** 2) + 0.04 * np.eye(len(A))
        coeff = np.linalg.solve(K_mat, err_a).astype(np.float32)
        with torch.no_grad():
            pts_d = pts.to(device=dev, dtype=torch.float32)
            A_d = A.to(device=dev, dtype=torch.float32)
            dist_a = torch.cdist(pts_d, A_d)
            d_min = dist_a.min(1).values
            near = (d_min < 64.0).nonzero().squeeze(1)
            if near.numel() > 0:
                dn = d_min[near]
                t_r = torch.clamp((dn - 28.0) / (64.0 - 28.0), 0.0, 1.0)
                taper = 1.0 - t_r * t_r * (3.0 - 2.0 * t_r)
                phi = torch.exp(-0.5 * (dist_a[near] / sigma_rbf) ** 2)
                coeff_d = torch.from_numpy(coeff).to(device=dev, dtype=torch.float32)
                sd_t.reshape(-1).index_add_(0, near, -(taper * (phi @ coeff_d)))
                sd = sd_t.cpu().numpy()
        faired = F.Grid(torch.from_numpy(sd), lo, FAIR_VOXEL, carrier=solid)
        cover = _cover(ctx)
        env = F.Offset(faired, F.Fn(lambda p: -cover.value(p), 0.0))
        vol.node.child = F.Subtract(env, cuts)
        faired_skin = F.Subtract(faired, cuts)
        if skin_proxy is not None:
            skin_proxy.child = faired_skin
            vol.meta.update(solid=faired, skin=skin_proxy)
        else:
            vol.meta.update(solid=faired, skin=faired_skin)
    return finalize


def _bone_points(bones: F.Node, p0: Tensor, d: Tensor) -> Tensor:
    """The bone surface along directions `d` (N, 3) from points near it (N, 3): marching out from 2 mm inside."""
    return surface_on_rays(bones, p0 - 2.0 * d, d, 16.0, False, step=0.5, clear=2.0)


# ---------------------------------------------------------------------------------------------------------------- depth


class DepthField(F.Scalar):
    """The envelope's depth over the head: the smoothest field through each row's envelope value at its skin anchor, a 3D
    polyharmonic spline (kernel r, the biharmonic one in 3D) with a linear part, solved with a small smoothing term
    (`ridge`), clamped to the values' range. A Gaussian blend of the rows bulged around each row (a ball on every
    cheekbone); the spline bends least between them. The values start at the rows' measured depths; `set` replaces them
    (calibration against the composed body re-solves it). `max()` stays at 1.5 × the largest measured depth, the most a
    value may become, so bounds hold."""

    def __init__(self, anchors: Tensor, values: Tensor, ridge: Tensor, pair: Tensor | None = None):
        self.A, self.ridge, self.pair = anchors, ridge, pair
        n = anchors.shape[0]
        Phi = torch.sqrt(torch.clamp(((anchors[:, None, :] - anchors[None, :, :]) ** 2).sum(-1), min=0.0))
        P = torch.cat([torch.ones(n, 1, dtype=DT), anchors.to(DT)], 1)
        K = torch.zeros(n + 4, n + 4, dtype=DT)
        K[:n, :n] = Phi + float(ridge) * torch.eye(n, dtype=DT)
        K[:n, n:], K[n:, :n] = P, P.T
        self.K = K
        self.top = 1.5 * float(values.max())
        self.set(values)

    def set(self, values: Tensor) -> None:
        self.v = torch.clamp(values, 0.0, self.top)
        n = self.v.shape[0]
        rhs = torch.cat([self.v.to(DT), torch.zeros(4, dtype=DT)])
        sol = torch.linalg.solve(self.K, rhs)
        w, c = sol[:n], sol[n:]
        if self.pair is not None:
            # the exact solution is mirror-symmetric: rounding in the anchors must not make it lean to one side
            w = 0.5 * (w + w[self.pair])
        self.w, self.c = w, c
        self.lo, self.hi = float(self.v.min()), float(self.v.max())

    def value(self, p: Tensor) -> Tensor:
        A = self.A.to(p)
        r = torch.sqrt(torch.clamp(((p[:, None, :] - A[None]) ** 2).sum(-1), min=1e-12))
        out = r @ self.w.to(p) + self.c[0].to(p) + p @ self.c[1:].to(p)
        return torch.clamp(out, self.lo, self.hi)

    def max(self) -> float:
        return self.top


class Depth:
    """The soft-tissue depth rows of a body: names, bone points, directions, values, sds, skin anchors and the field."""

    def __init__(self, names, bone, dirs, values, sds, field_fn: DepthField):
        self.names, self.bone, self.dirs, self.values, self.sds = names, bone, dirs, values, sds
        self.anchors = bone + dirs * values[:, None]
        self.field = field_fn

    def current(self) -> Tensor:
        """Every row's envelope value now."""
        return self.field.v

    def index(self, name: str) -> int:
        if name not in self.names:
            raise PlanError(f"The depth field has no row {name!r} (have {', '.join(self.names)}).")
        return self.names.index(name)

    def skin(self, name: str) -> Tensor:
        return self.anchors[self.index(name)]

    def value(self, name: str) -> Tensor:
        return self.values[self.index(name)]


def _row_point(ctx: VolumeContext, row: dict[str, Any], side: str | None, up: Tensor) -> Tensor:
    ref = row["lm"]
    p = torch.stack([lm(ctx, r, side) for r in ref]).mean(0) if isinstance(ref, list) else lm(ctx, ref, side)
    if "up" in row:
        p = p + up * _t(ctx.value(row["up"]))
    return p


def _depth(ctx: VolumeContext) -> Depth:
    def make():
        rec = _record(ctx, "face_envelope")
        shape = rec.get("shape") or {}
        rows = shape.get("rows")
        if not isinstance(rows, list) or not rows:
            raise PlanError("face_envelope needs `shape.rows`: the T-Table rows at their landmarks.")
        bones = _bones(ctx, FACE_BONES + VAULT_BONES)
        sex = ctx.res.sex
        male = _t(ctx.res["sex.M"])
        mass = _t(ctx.res["mass"])
        mass_mean = mass / _t(ctx.res["mass_ratio"])
        beta = _shape(ctx, "face_envelope", "mass_sd_per_10kg")
        floor = float(_shape(ctx, "face_envelope", "min_depth_mm"))
        bigonial = _dim(ctx, "skull.bigonial")
        fd, brow = _dial(ctx, "face_depth", 0.0), _dial(ctx, "brow_ridge", 0.0)
        cheek, jaw = _dial(ctx, "cheekbones", 1.0), _dial(ctx, "jaw_width", 1.0)
        buccal = _dial(ctx, "buccal", 0.0)
        names, p0s, dirs, vals, sds, normal = [], [], [], [], [], []
        for row in rows:
            for side in (("L", "R") if row.get("paired") else (None,)):
                lat, up, ant = _axes(ctx, "skull", side)
                names.append(row["id"] + (f"_{side}" if side else ""))
                p0s.append(_row_point(ctx, row, side, up))
                d = row.get("dir", "normal")
                if d == "normal":
                    if row["id"] == "mid_infraorbital":
                        d = [0.22, -0.08, 0.97]
                    elif row["id"] == "gonion":
                        d = [0.90, -0.30, -0.32]
                    elif row["id"] == "mid_mandibular_border":
                        d = [0.68, -0.68, 0.28]
                if isinstance(d, dict) and isinstance(d.get("across"), list) and len(d["across"]) == 2:
                    # the face's front made perpendicular to a line between two landmarks: the nasal dorsum's normal at
                    # the rhinion, where the bone's own normal tips toward the end of the nasal bones
                    u = _unit(lm(ctx, d["across"][1], side) - lm(ctx, d["across"][0], side))
                    dirs.append(_unit(ant - (ant @ u) * u))
                elif isinstance(d, list) and len(d) == 3:
                    # weights along the skull frame's (lateral, up, anterior): a set direction where the bone's own
                    # normal leaves toward a hollow and would read the layers stretched
                    v3 = lat * float(d[0]) + up * float(d[1]) + ant * float(d[2])
                    dirs.append(_unit(v3))
                else:
                    dirs.append({"anterior": ant, "inferior": -up, "lateral": lat, "normal": ant}.get(d))
                if dirs[-1] is None:
                    raise PlanError(f"face_envelope row {row['id']!r}: dir is normal, anterior, inferior, lateral, "
                                    "[lateral, up, anterior] or {across: [landmark, landmark]}.")
                normal.append(d == "normal")
                m = rec["dims"][row["dim"]]
                _, sd = mean_sd(m, sex)
                sd = _t(sd)
                v = _dim(ctx, f"face_envelope.{row['dim']}") + (male - 0.5) * _t(row.get("sex_delta", 0.0))
                v = v + sd * beta * (mass - mass_mean) / 10.0 + fd * sd
                groups = row.get("groups") or []
                if "brow" in groups:
                    v = v + brow * 1.5 * sd
                if "cheek" in groups:
                    v = v + (cheek - 1.0) * 2.0 * sd
                if "buccal" in groups:
                    v = v + buccal * sd
                if "jaw" in row:
                    v = v + (jaw - 1.0) * bigonial / 2.0 * _t(row["jaw"])
                vals.append(torch.clamp(v, min=floor))
                sds.append(sd)
        P0 = torch.stack(p0s)
        D = torch.stack(dirs)
        mask = torch.tensor(normal)
        # a midline row reads a left bone's landmark (the left nasal bone's rhinion): its point goes onto the skull's
        # midsagittal plane and its direction loses its lateral part, so the rows and every field built on them mirror
        lat0, _, _ = _axes(ctx, "skull")
        mid = torch.tensor([n[-2:] not in ("_L", "_R") for n in names])
        n0 = lm(ctx, "skull.nasion")
        P0 = torch.where(mid[:, None], P0 - lat0[None] * ((P0 - n0[None]) @ lat0)[:, None], P0)
        # the bones with their sutures and the gaps between rounded edges closed (a blend of SUTURE_K mm): the vertex sits
        # on the sagittal suture, where the plain union is open to the inner table
        closed = F.Union(bones.children, k=SUTURE_K)
        if bool(mask.any()):
            # the bone's macroscopic normal: a 2 mm difference step reads across sutures and foramina
            g = F.gradient(closed, P0, h=2.0, band=10.0)
            gl = torch.sqrt(torch.clamp((g * g).sum(-1, keepdim=True), min=1e-18))
            n = torch.where(gl > 0.3, g / gl, D)
            D = torch.where(mask[:, None], n, D)
        D = torch.where(mid[:, None], D - lat0[None] * (D @ lat0)[:, None], D)
        D = D / torch.sqrt(torch.clamp((D * D).sum(-1, keepdim=True), min=1e-18))
        B = _bone_points(closed, P0, D)
        values = torch.stack(vals)
        # the field is anchored on the rows' skin points (bone point + direction × depth), where the skin should pass
        A = B + D * values[:, None]
        field = DepthField(A, values, _shape(ctx, "face_envelope", "ridge"), _pairs(names))
        return Depth(names, B, D, values, torch.stack(sds), field)
    return _cached(ctx, "depth", make)


def _soft_offset(ctx: VolumeContext) -> F.Fn:
    """The envelope's offset over the bone: the depth minus the fat and skin the body adds."""
    depth, cover = _depth(ctx).field, _cover(ctx)
    return F.Fn(lambda p: depth.value(p) - cover.value(p), depth.max())


CALIBRATION_GAIN = 0.9  # of a row's residual taken back per round
CALIBRATION_SPAN = (0.15, 1.6)  # a row's envelope value stays within these multiples of its measured depth
CALIBRATION_OWN_MM = 3.5  # a row whose skin lies further than this (field distance) off the envelope's own skin is another part's


def _calibration(ctx: VolumeContext, own_node: F.Node) -> Callable[[F.Node], float]:
    """The envelope's calibration against the composed body: the skin along each depth row's ray (marched in from 25 mm
    past the measured depth, as the T-Table is read: the first skin met from outside) against the measured depth; each
    row's envelope value takes back `CALIBRATION_GAIN` of the difference and the blend is solved again. The fat layer's
    blend over the bones, the nose, the lips and every other part under the skin then still leaves the skin at the
    measured depth wherever the envelope is what the ray meets. Returns the largest remaining difference (mm)."""
    dep = _depth(ctx)
    lo, hi = CALIBRATION_SPAN
    own = own_node
    cover = _cover(ctx)
    pair = _pairs(dep.names)
    last: dict[str, Tensor] = {}

    def calibrate(soft: F.Node) -> float:
        with torch.no_grad():
            reach = dep.values + 25.0
            hit = surface_on_rays(soft, dep.bone, dep.dirs, reach, True, step=0.5, clear=2.0)
            got = torch.sqrt(((hit - dep.bone) ** 2).sum(-1))
            r = got - dep.values
            # a row is the envelope's to tune only where the skin the ray meets is the envelope's own (its fat and skin over
            # it, by the field's distance there): where the nose, a lip or an ear stands further out, thinning the envelope
            # would only bare the teeth
            ours = (F.evaluate(own, hit) - cover.value(hit)).abs() <= CALIBRATION_OWN_MM
            ours = ours & ours[pair]
            r_pair = 0.5 * (r + r[pair])
            now = dep.current()
            # a ray that leaves the bone off the tissue's normal reads the layers stretched: each row's response (mm of
            # depth per mm of envelope value) is its secant over the rounds, else 1
            gain = torch.full_like(r, CALIBRATION_GAIN)
            if last:
                dv, dr = now - last["v"], r_pair - last["r"]
                slope = torch.where(dv.abs() > 0.05, dr / torch.where(dv.abs() > 0.05, dv, torch.ones_like(dv)), torch.ones_like(dv))
                gain = CALIBRATION_GAIN / torch.clamp(slope, 0.5, 4.0)
            v = torch.where(ours, now - gain * r_pair, now)
            v = torch.minimum(torch.maximum(v, lo * dep.values), hi * dep.values)
            last["v"], last["r"] = now, r_pair
            dep.field.set(v)
        return float(torch.where(ours, r, torch.zeros_like(r)).abs().max())
    return calibrate


def _pairs(names: list[str]) -> Tensor:
    """For each row the index of its mirror row (`_L` ↔ `_R`), itself when it has none."""
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for i, n in enumerate(names):
        other = n[:-2] + ("_R" if n.endswith("_L") else "_L") if n[-2:] in ("_L", "_R") else n
        out.append(idx.get(other, i))
    return torch.tensor(out)


# ---------------------------------------------------------------------------------------------------------------- eyes


def _eye(ctx: VolumeContext, side: str) -> dict[str, Any]:
    def make():
        lat, up, ant = _axes(ctx, "skull", side)
        size = _shape(ctx, "eye", "size")
        tr, vert, ax = _dim(ctx, "eye.globe_transverse"), _dim(ctx, "eye.globe_vertical"), _dim(ctx, "eye.globe_axial")
        a = _dim(ctx, "eye.cornea_d") * size / 2.0
        rc = _shape(ctx, "eye", "cornea_radius")
        h = torch.sqrt(torch.clamp((ax / 2) ** 2 - a ** 2, min=1.0))
        dc = h - torch.sqrt(torch.clamp(rc ** 2 - a ** 2, min=0.25))
        apex = dc + rc
        c0 = lm(ctx, "skull.orbit_center", side) + up * _shape(ctx, "eye", "offset_superior") \
            + lat * _shape(ctx, "eye", "offset_lateral")
        rim = lm(ctx, "skull.ectoconchion", side)
        c = c0 + ant * (((rim - c0) @ ant) + _shape(ctx, "eye", "apex_ahead_mm") - apex)
        R = torch.stack([lat, up, ant], 1)
        globe = F.Ellipsoid(c, torch.stack([tr / 2, vert / 2, ax / 2]), R=R)
        cornea = F.Sphere(c + ant * dc, rc)
        iris_r = torch.minimum(a, _dim(ctx, "eye.iris_r_max"))
        return {"c": c, "R": R, "lat": lat, "up": up, "ant": ant, "radii": torch.stack([tr / 2, vert / 2, ax / 2]),
                "apex": c + ant * apex, "apex_mm": apex, "iris_r": iris_r, "body": F.Union([globe, cornea])}
    return _cached(ctx, f"eye_{side}", make)


def _lids(ctx: VolumeContext, side: str) -> dict[str, Any]:
    def make():
        e = _eye(ctx, side)
        c, lat, up, ant = e["c"], e["lat"], e["up"], e["ant"]
        p = lambda n: _shape(ctx, "eyelid", n)  # noqa: E731
        size = p("size")
        tau = p("canthal_tilt_deg") * (math.pi / 180.0)
        lat2 = torch.cos(tau) * lat + torch.sin(tau) * up
        up2 = -torch.sin(tau) * lat + torch.cos(tau) * up
        W, H = p("fissure_width") * size, p("fissure_height") * size
        rho = (W * W / 4 + H * H / 4) / H
        gap, tu, tl = p("gap"), p("upper_thickness"), p("lower_thickness")
        inner = F.Offset(e["body"], gap)
        outer_u, outer_l = F.Offset(e["body"], gap + tu), F.Offset(e["body"], gap + tl)
        cap = F.HalfSpace(-ant, -(ant @ c) + p("cap_back"))
        upper_hs, lower_hs = F.HalfSpace(-up2, -(up2 @ c)), F.HalfSpace(up2, up2 @ c)
        L = e["apex_mm"] + gap + tu + 8.0
        ca, cb = c - up2 * (rho - H / 2), c + up2 * (rho - H / 2)
        fissure = F.Intersect([F.Cylinder(ca, ca + ant * L, rho), F.Cylinder(cb, cb + ant * L, rho)])
        shell_u = F.Intersect([outer_u, cap, upper_hs])
        shell_l = F.Intersect([outer_l, cap, lower_hs])
        clear = F.Union([inner, fissure])
        upper_skin, lower_skin = F.Subtract(shell_u, clear), F.Subtract(shell_l, clear)
        cov = _cover(ctx)
        tu_in = F.Fn(lambda q: gap + torch.clamp(tu.to(q) - cov.value(q), min=0.8), float(gap + tu))
        tl_in = F.Fn(lambda q: gap + torch.clamp(tl.to(q) - cov.value(q), min=0.8), float(gap + tl))
        upper = F.Subtract(F.Intersect([F.Offset(e["body"], tu_in), cap, upper_hs]), clear)
        lower = F.Subtract(F.Intersect([F.Offset(e["body"], tl_in), cap, lower_hs]), clear)
        # the supratarsal fold: `fold_above` over the upper margin, lower toward the canthi, on the lid's inner tissue
        u = torch.linspace(-0.42, 0.42, 11, dtype=DT) * W
        margin = -(rho - H / 2) + torch.sqrt(torch.clamp(rho * rho - u * u, min=0.0))
        y = margin + p("fold_above") * (1.0 - 0.35 * (u / (0.5 * W)) ** 2)
        r0 = e["radii"][2] + gap + tu
        z = torch.sqrt(torch.clamp(r0 * r0 - u * u - y * y, min=1.0))
        pts = c[None] + u[:, None] * lat2[None] + y[:, None] * up2[None] + z[:, None] * ant[None]
        fold = F.project(upper, pts, iterations=6, band=12.0, step_limit=4.0).detach()
        cut = clear
        return {"upper": upper, "lower": lower, "upper_skin": upper_skin, "lower_skin": lower_skin, "clear": clear, "cut": cut,
                "fissure": fissure, "fold": fold, "W": W, "H": H, "lat2": lat2, "up2": up2}
    return _cached(ctx, f"lids_{side}", make)


# ---------------------------------------------------------------------------------------------------------------- teeth


def _crest(ctx: VolumeContext, jaw: str) -> dict[str, Any]:
    """A jaw's crown sites (7 per side, from the bone generator's meta), with each site's mesiodistal and outward directions
    and the direction toward the roots; world, posed; the right side mirrored across the jaw's midline."""
    def make():
        from ..bones import GenContext, discover
        bone, key, gen = ("maxilla_L", "upper_crest", "facial_bone") if jaw == "upper" else ("mandible", "lower_crest", "mandible")
        frame = "skull" if jaw == "upper" else "mandible"
        rec = ctx.plan.get("bones", bone)
        shape = discover()[gen](GenContext(ctx.plan, ctx.res, ctx.skel, bone, rec, DT))
        local = shape.meta.get(key)
        if local is None:
            raise PlanError(f"The {gen} generator returns no `{key}` meta: the crown sites the teeth stand on.")
        L = torch.stack([ctx.skel.point(bone, q.to(DT)) for q in local])
        _, up, _ = _axes(ctx, frame)
        root = up if jaw == "upper" else -up
        R0 = _mirror(ctx, frame, L[0])
        tangents = []
        for k in range(L.shape[0]):
            prev = R0 if k == 0 else L[k - 1]
            nxt = L[k + 1] if k + 1 < L.shape[0] else L[k] + (L[k] - L[k - 1])
            t = nxt - prev
            tangents.append(_unit(t - (t @ up) * up))
        T = torch.stack(tangents)
        out = _unit(torch.linalg.cross(T, up.expand_as(T), dim=-1))
        return {"L": L, "T": T, "out": out, "root": root, "frame": frame}
    return _cached(ctx, f"crest_{jaw}", make)


def _tooth_sizes(ctx: VolumeContext, code: str) -> dict[str, Tensor]:
    jawbone = "maxilla" if code[0] == "U" else "mandible"
    base = f"tooth_{code}"
    rec = _record(ctx, base)
    dims = rec.get("dims") or {}

    def size(name: str) -> Tensor:
        key = f"{jawbone}.{name}_{code}"
        if ctx.res.get(key) is not None:
            return _dim(ctx, key)
        if name not in dims:
            raise PlanError(f"Tooth {code}: no {name} width in {jawbone} or in {base}.")
        return _dim(ctx, f"{base}.{name}")
    return {"md": size("md"), "bl": size("bl"), "h": _dim(ctx, f"{base}.crown_h"), "root": _dim(ctx, f"{base}.root_l"),
            "cej": _shape(ctx, base, "cej_mm")}


def _tooth(ctx: VolumeContext, jaw: str, k: int, side: str) -> dict[str, Any]:
    def make():
        code = ("U" if jaw == "upper" else "L") + str(k)
        cr = _crest(ctx, jaw)
        sz = _tooth_sizes(ctx, code)
        if k <= cr["L"].shape[0]:
            site, T, out = cr["L"][k - 1], cr["T"][k - 1], cr["out"][k - 1]
        else:
            prev = _tooth_sizes(ctx, code[0] + str(k - 1))
            last = cr["L"].shape[0] - 1
            site = cr["L"][last] + cr["T"][last] * (prev["md"] / 2 + sz["md"] / 2)
            T, out = cr["T"][last], cr["out"][last]
        root = cr["root"]
        if side == "R":
            site, T, out = (_mirror(ctx, cr["frame"], site), _mirror(ctx, cr["frame"], T, True),
                            _mirror(ctx, cr["frame"], out, True))
        md, bl, h, rl = sz["md"], sz["bl"], sz["h"], sz["root"]
        cerv = site - root * sz["cej"]
        centre = cerv - root * (h / 2)
        R = torch.stack([T, root, out], 1)
        kind = KINDS[k]
        if kind in ("incisor", "canine"):
            crown = F.Ellipsoid(centre, torch.stack([md / 2, h / 2, bl / 2]), R=R)
        else:
            crown = F.Box(centre, torch.stack([md / 2, h / 2, bl / 2]), R=R, round=torch.minimum(md, bl) * 0.25)
        apex = cerv + root * rl
        if kind == "molar":
            roots = [F.RoundCone(cerv + T * (s * md / 4), apex + T * (s * md / 5), md / 5, 0.9) for s in (-1.0, 1.0)]
        else:
            roots = [F.RoundCone(cerv, apex, bl * 0.33, 0.9)]
        tip = centre - root * (h / 2)  # the incisal edge or cusp tip on the crown's axis
        edge = tip + out * (bl / 2)  # the facial edge of the incisal / occlusal end
        return {"crown": crown, "roots": roots, "centre": centre, "cerv": cerv, "out": out, "T": T, "root": root,
                "md": md, "bl": bl, "h": h, "tip": tip, "edge": edge, "code": code}
    return _cached(ctx, f"tooth_{jaw}{k}{side}", make)


def _present(ctx: VolumeContext, jaw: str, k: int) -> bool:
    rec = _record(ctx, f"tooth_{'U' if jaw == 'upper' else 'L'}{k}")
    spec = (rec.get("shape") or {}).get("present")
    return spec is None or float(ctx.value(spec)) >= 0.5


def _crowns(ctx: VolumeContext) -> F.Node:
    def make():
        nodes = [_tooth(ctx, jaw, k, s)["crown"] for jaw in ("upper", "lower") for k in range(1, 9) for s in ("L", "R")
                 if _present(ctx, jaw, k)]
        return F.Union(nodes)
    return _cached(ctx, "crowns", make)


# ---------------------------------------------------------------------------------------------------------------- mouth


def _mouth(ctx: VolumeContext) -> dict[str, Any]:
    def make():
        lat, up, ant = _axes(ctx, "skull")
        p = lambda n: _shape(ctx, "lips", n)  # noqa: E731
        dep = _depth(ctx)
        ls, li = dep.skin("prosthion"), dep.skin("infradentale")
        u1l, u1r = _tooth(ctx, "upper", 1, "L"), _tooth(ctx, "upper", 1, "R")
        c3l, c3r = _tooth(ctx, "upper", 3, "L"), _tooth(ctx, "upper", 3, "R")
        icw = torch.sqrt(((c3l["tip"] - c3r["tip"]) ** 2).sum())  # intercanine width is measured at the cusp tips
        W = icw / p("rule_ratio") * _dial(ctx, "mouth_width", 1.0)
        edge = 0.5 * (u1l["edge"] + u1r["edge"])
        front = 0.5 * ((ls @ ant) + (li @ ant))
        S = edge + up * p("incisor_display_mm")
        S = S + ant * (front - (S @ ant) - 1.0)
        S = S - lat * ((S - lm(ctx, "skull.nasion")) @ lat)  # on the midline
        gap = _dim(ctx, "lips.stomion_gap")
        back = edge @ ant - u1l["bl"]
        setback = p("corner_setback_mm")
        s_arc = torch.linspace(-0.92, 0.92, 11, dtype=DT)
        z_front = (front + 2.5 - (S @ ant)) - setback * (s_arc * s_arc)
        z_back = back - (S @ ant) - 0.5 * setback * (s_arc * s_arc)
        z_mid = 0.5 * (z_front + z_back)
        half_len = torch.clamp(0.5 * (z_front - z_back), min=2.0)
        taper = torch.clamp(1.0 - 0.75 * (s_arc * s_arc), min=0.25)
        slit_pts = S[None] + (s_arc * W / 2)[:, None] * lat[None] + z_mid[:, None] * ant[None]
        slit = F.Tube(slit_pts, (gap / 2) * taper, half_len, up=up)
        clear = F.Union([slit, F.Offset(_crowns(ctx), _shape(ctx, "lips", "teeth_gap"))])
        return {"S": S, "W": W, "icw": icw, "gap": gap, "slit": slit, "clear": clear, "ls": ls, "li": li,
                "cheilion_L": S + lat * (W / 2) - ant * setback,
                "cheilion_R": S - lat * (W / 2) - ant * setback}
    return _cached(ctx, "mouth", make)


# ---------------------------------------------------------------------------------------------------------------- nose


def _nose(ctx: VolumeContext) -> dict[str, Any]:
    def make():
        lat, up, ant = _axes(ctx, "skull")
        p = lambda n: _shape(ctx, "nose", n)  # noqa: E731
        n, rhi = lm(ctx, "skull.nasion"), lm(ctx, "nasal.rhinion")
        ns, ss = lm(ctx, "maxilla.nasospinale"), lm(ctx, "maxilla.subspinale")
        dist = lambda a, b: torch.sqrt(((a - b) ** 2).sum())  # noqa: E731
        X, Y, Z = dist(n, ns), dist(rhi, ss), dist(n, ss)
        proj = (p("proj_a") * Y + p("proj_b")) * _dial(ctx, "nose_projection", 1.0)
        down = p("down_a") * X + p("down_b")
        height = _sex_pick(ctx, p("height_F_a") * Z + p("height_F_b"), p("height_M_a") * Z + p("height_M_b"))
        depth = _sex_pick(ctx, p("depth_F_a") * Y + p("depth_F_b"), p("depth_M_a") * Y + p("depth_M_b"))
        mid = lambda q: q - lat * ((q - n) @ lat)  # noqa: E731
        prn = mid(n - up * down + ant * (((ns - n) @ ant) + proj))
        sn = mid(n - up * height + ant * (((prn - n) @ ant) - depth))
        dep = _depth(ctx)
        nw = _dial(ctx, "nose_width", 1.0)
        r_tip, r_ala = p("tip_radius"), p("ala_radius")
        n_s, rhi_s = dep.skin("nasion"), dep.skin("rhinion")
        supra = prn + up * p("supratip_up") - ant * p("supratip_back")
        hw = torch.stack([p("dorsum_half_width_nasion"), p("dorsum_half_width_rhinion"), p("dorsum_half_width_supratip"),
                          r_tip + 3.0 * nw])
        hd = torch.stack([hw[0] * 0.8, hw[1] * 0.8, hw[2] * 0.8, r_tip])
        outs = [dep.dirs[dep.index("nasion")], dep.dirs[dep.index("rhinion")], ant, ant]
        pts = torch.stack([q - o * d for q, o, d in zip([n_s, rhi_s, supra, prn], outs, hd)])
        pts = pts.detach().clone()  # moved in place by the nose's calibration
        dorsum = F.Tube(pts, hw, hd, up=lat)
        parts = [dorsum]
        tips, alae = {}, {}
        floor = ns @ up
        for side, s in (("L", 1.0), ("R", -1.0)):
            lx = lat * s
            tip = (prn - ant * r_tip + lx * (p("lobule_spread") * nw)).detach().clone()  # moved in place to fit the tip
            al = lm(ctx, "maxilla.alare", side)
            d_al = dep.value(f"alare_{side}")
            ca = (mid(al) + lx * (((al - n) @ lx) + r_ala * nw) + up * (floor - p("ala_drop_mm") - (al @ up))
                  + ant * (d_al - r_ala)).detach().clone()  # moved in place by the nose's calibration
            parts += [F.Sphere(tip, r_tip), F.Sphere(ca, r_ala), F.RoundCone(ca, tip, r_ala * 0.8, r_tip * 0.75),
                      F.RoundCone(pts[1], ca, hw[1] * 0.75, r_ala * 0.85),
                      F.RoundCone(pts[2], ca, hw[2] * 0.80, r_ala * 0.90)]
            tips[side], alae[side] = tip, ca
        col_a, col_b = prn - ant * 4.0 - up * 4.0, sn + ant * 1.5 + up * 1.0
        parts.append(F.RoundCone(col_a, col_b, p("columella_radius"), p("columella_radius") + 0.5))
        R = torch.stack([lat, up, ant], 1)
        nostrils = []
        for side in ("L", "R"):
            c = 0.5 * (alae[side] + 0.5 * (col_a + col_b))
            c = (c + up * ((alae[side] @ up) - 1.5 - (c @ up))).detach().clone()
            nostrils.append(F.Ellipsoid(c, torch.stack([p("nostril_half_width") * nw, p("nostril_half_height"),
                                                        p("nostril_half_length")]), R=R))
        nostril = F.Union(nostrils)
        skin = F.Union(parts, k=p("blend"))
        # the blend swells the tip where the lobules, the dorsum and the columella meet: move the tip's parts back by the
        # swelling measured along the front at the pronasale, so the surface passes through it (Rynn's projection)
        with torch.no_grad():
            front = surface_on_rays(skin, prn[None] - ant[None] * 15.0, ant[None], 30.0, True, step=0.25, clear=0.5)[0]
            swell = float(((front - prn) @ ant).clamp(-3.0, 3.0))
            for q in [*tips.values(), pts[-1]]:
                q.sub_(ant * swell)
            F.clear_bounds(skin)
        # cartilage inside the nose: the septal plate in the midline, an upper lateral plate per side
        sept = [rhi - ant * 2.0, prn - ant * 4.0, sn + ant * 1.0 + up * 3.0, ns + ant * 1.0]
        septal = F.Slab(rhi, ant, up, torch.stack([torch.stack([(q - rhi) @ ant, (q - rhi) @ up]) for q in sept]),
                        p("septum_half_mm"))
        laterals = {}
        for side, s in (("L", 1.0), ("R", -1.0)):
            lx = lat * s
            q0 = rhi + lx * 2.0 - ant * 2.5
            q1 = supra + lx * 5.0 - ant * 4.0
            q2 = lm(ctx, "maxilla.alare", side) + ant * 2.0
            xa = _unit(q1 - q0)
            ya = _unit((q2 - q0) - ((q2 - q0) @ xa) * xa)
            poly = torch.stack([torch.stack([(q - q0) @ xa, (q - q0) @ ya]) for q in (q0, q1, q2)])
            laterals[side] = F.Slab(q0, xa, ya, poly, p("lateral_half_mm"))
        rules = {"X": X, "Y": Y, "Z": Z, "projection_mm": proj, "pronasale_down_mm": down, "nasal_height_mm": height,
                 "nasal_depth_mm": depth}
        return {"skin": skin, "nostrils": nostril, "septal": septal, "laterals": laterals, "pronasale": prn,
                "subnasale": sn, "alae": alae, "tips": tips, "rules": rules, "ns": ns, "dorsum": dorsum,
                "nostril_parts": dict(zip(("L", "R"), nostrils)), "ant": ant}
    return _cached(ctx, "nose", make)


# ---------------------------------------------------------------------------------------------------------------- generators


def _head_core(ctx: VolumeContext) -> list[F.Node]:
    """Solid internal backing for the skull and jaw so the face envelope is a single outer manifold over the neurocranium,
    orbits, nasal cavity and submental floor without moving any bony T-Table landmark."""
    def make():
        lat, up, ant = _axes(ctx, "skull")
        R = torch.stack([lat, up, ant], 1)
        gl = lm(ctx, "skull.glabella")
        op = lm(ctx, "skull.opisthocranion")
        vx = lm(ctx, "skull.vertex")
        ba = lm(ctx, "skull.basion")
        eu = lm(ctx, "skull.euryon", "L")
        vault_c = 0.5 * (gl + op) + up * (0.5 * ((vx - gl) @ up + (ba - gl) @ up) + 6.0)
        rx = torch.abs((eu - vault_c) @ lat) - 12.0
        ry = 0.5 * ((vx - ba) @ up) - 12.0
        rz = 0.5 * torch.abs((gl - op) @ ant) - 12.0
        parts: list[F.Node] = [F.Ellipsoid(vault_c, torch.clamp(torch.stack([rx, ry, rz]), min=20.0), R=R)]
        for side in ("L", "R"):
            e = _eye(ctx, side)
            parts.append(F.Sphere(e["c"] - e["ant"] * 6.0, e["radii"].max() + 2.0))
            parts.append(F.Ellipsoid(e["c"] - e["ant"] * 4.5, torch.tensor([17.5, 15.0, 13.5], dtype=DT), R=R))
        for side, s in (("L", 1.0), ("R", -1.0)):
            lx = lat * s
            zy = lm(ctx, "skull.zygion", side)
            ec = lm(ctx, "skull.ectoconchion", side)
            c_temp = 0.5 * (zy + ec) - lx * 9.0 + up * 6.0 - ant * 4.0
            parts.append(F.Ellipsoid(c_temp, torch.tensor([9.0, 18.0, 20.0], dtype=DT), R=R))
            mio = lm(ctx, "zygomatic.mid_infraorbital", side)
            mmb = lm(ctx, "mandible.mid_mandibular_border", side)
            go = lm(ctx, "mandible.gonion", side)
            c_buccal = 0.35 * mio + 0.20 * zy + 0.30 * mmb + 0.15 * go + lx * 1.5 - up * 6.0 + ant * 6.0
            parts.append(F.Ellipsoid(c_buccal, torch.tensor([6.5, 16.0, 12.0], dtype=DT), R=R))
        n = lm(ctx, "skull.nasion")
        ns = lm(ctx, "maxilla.nasospinale")
        parts.append(F.Capsule(n - ant * 11.0, ns - ant * 10.0, 8.0))
        me_jaw = lm(ctx, "mandible.menton")
        go_l = lm(ctx, "mandible.gonion", "L")
        go_r = lm(ctx, "mandible.gonion", "R")
        lat_m, up_m, ant_m = _axes(ctx, "mandible")
        p0 = me_jaw - ant_m * 14.0 + up_m * 3.5
        p1 = go_l - lat_m * 8.0 + ant_m * 6.0 + up_m * 4.0
        p2 = go_r + lat_m * 8.0 + ant_m * 6.0 + up_m * 4.0
        e1 = _unit(p1 - p0)
        e2 = _unit((p2 - p0) - ((p2 - p0) @ e1) * e1)
        poly = torch.stack([torch.stack([(q - p0) @ e1, (q - p0) @ e2]) for q in (p0, p1, p2)])
        parts.append(F.Slab(p0, e1, e2, poly, 6.0, round=4.0))
        return parts
    return _cached(ctx, "head_core", make)


@generator("face_envelope")
def face_envelope(ctx: VolumeContext) -> list[Volume]:
    """The face's soft tissue: the facial bones offset by the depth field, carved for the eyes, mouth, teeth and nostrils."""
    # one envelope over the whole skull, the face and the vault, grown over the bones and the teeth
    # blended into one smooth surface (ENVELOPE_K: sutures and the gaps between the bones' rounded edges closed). Every layer over it is an offset by a
    # thickness read at the same point (the depth less the fat and skin here, then the fat, then the skin), so the skin lands
    # where the bone's distance equals the depth there, whatever the layers' slopes; the depth field is anchored on the rows'
    # skin points, so at a row's skin point it takes the row's value exactly
    skull = _bones(ctx, HEAD_BONES)
    cheek = [_tooth(ctx, jaw, k, s)["crown"] for jaw in ("upper", "lower") for k in CHEEK_TEETH for s in ("L", "R")
             if _present(ctx, jaw, k)]
    base = F.Union([*skull.children, *cheek, *_head_core(ctx)], k=ENVELOPE_K)
    env = F.Offset(base, _soft_offset(ctx))
    # under the nose (an exact surface part) the face keeps no soft tissue of its own: the nose's inside, less a seat of
    # NOSE_SEAT_MM, is cut from the envelope; the nasal bones it wraps stay out of the fat layer, so over the dorsum the
    # nose's own surface is the skin and the face's fat and skin only reach in from the nose's edges, where they blend
    inside_nose = F.Offset(_nose(ctx)["skin"], -NOSE_SEAT_MM)
    cuts = [_lids(ctx, s)["cut"] for s in ("L", "R")] + [_mouth(ctx)["slit"], _nose(ctx)["nostrils"], inside_nose]
    dep = _depth(ctx)
    rows = {n: {"value_mm": float(v), "sd_mm": float(s)} for n, v, s in zip(dep.names, dep.values, dep.sds)}
    # the same envelope at the skin (the depth itself): the outside-in head (anatomy/plan/shell/head.py) takes it as the skin,
    # and uncut (`solid`) to find what it leaves hollow inside
    solid = F.Offset(base, dep.field)
    cut = F.Union(cuts)
    own = F.Subtract(env, cut)
    skin_proxy = F.Proxy(F.Subtract(solid, cut))
    vol = ctx.make(F.Proxy(own), tags=("face",), rows=rows, anchors=dep.anchors.detach(),
                   encloses=[c.name for c in skull.children], skin=skin_proxy, solid=solid, cuts=cut)
    vol.calibrate = _calibration(ctx, own)
    vol.finalize = _fairing(ctx, vol, base, solid, cut, F.Union(skull.children, k=ENVELOPE_K), skin_proxy)
    return [vol]


@generator("eye")
def eye(ctx: VolumeContext) -> list[Volume]:
    e = _eye(ctx, ctx.side or "L")
    return [ctx.make(e["body"], tags=("eye", "bare"), density=float(ctx.param("density")), centre=e["c"].detach(),
                     apex=e["apex"].detach(), iris_r_mm=float(e["iris_r"]))]


@generator("eyelid")
def eyelid(ctx: VolumeContext) -> list[Volume]:
    side = ctx.side or "L"
    lids = _lids(ctx, side)
    return [ctx.make(lids["upper"], tags=("eyelid",), curves={"fold": lids["fold"]},
                     fissure_mm=[float(lids["W"]), float(lids["H"])], skin=lids["upper_skin"]),
            ctx.make(lids["lower"], "eyelid_lower", tags=("eyelid",), skin=lids["lower_skin"]),
            ctx.make(lids["clear"], "eye_clearance", tags=("carve", "eye"))]


@generator("tooth")
def tooth(ctx: VolumeContext) -> list[Volume]:
    """Shape: `jaw` (0 upper, 1 lower), `index` (1 central incisor … 8 third molar), optional `present`, `cej_mm`, `density`."""
    jaw = "upper" if float(ctx.param("jaw")) < 0.5 else "lower"
    k = int(round(float(ctx.param("index"))))
    if k not in KINDS:
        raise PlanError(f"Tooth {ctx.id!r}: index 1–8.")
    if not _present(ctx, jaw, k):
        return []
    t = _tooth(ctx, jaw, k, ctx.side or "L")
    node = F.Union([t["crown"], *t["roots"]])
    return [ctx.make(node, tags=("tooth", "bare"), density=float(ctx.param("density")), code=t["code"],
                     centre=t["centre"].detach(), facial=t["out"].detach(), edge=t["edge"].detach(),
                     md_mm=float(t["md"]), bl_mm=float(t["bl"]))]


@generator("gum")
def gum(ctx: VolumeContext) -> list[Volume]:
    """The gingiva of both jaws: a tube along the cervical line, `height_mm` toward the roots, `cuff_mm` beyond the crowns."""
    out = []
    for jaw in ("upper", "lower"):
        ks = [k for k in range(1, 9) if _present(ctx, jaw, k)]
        teeth = [_tooth(ctx, jaw, k, "R") for k in reversed(ks)] + [_tooth(ctx, jaw, k, "L") for k in ks]
        h = ctx.param("height_mm")
        pts = torch.stack([t["cerv"] + t["root"] * (h / 2 - 0.5) for t in teeth])
        ry = torch.stack([t["bl"] / 2 + ctx.param("cuff_mm") for t in teeth])
        rx = (h / 2).expand(len(teeth))
        node = F.Tube(pts, rx, ry, up=teeth[0]["root"])
        out.append(ctx.make(node, f"gum_{jaw}", tags=("gum", "bare"), density=float(ctx.param("density"))))
    return out


@generator("tongue")
def tongue(ctx: VolumeContext) -> list[Volume]:
    """From behind the lower incisors over the floor of the mouth to above the hyoid; length `dims.length`, cross-section
    scaled so its volume is `dims.mass_g` / density."""
    lat, up, ant = _axes(ctx, "mandible")
    l1 = 0.5 * (_tooth(ctx, "lower", 1, "L")["centre"] + _tooth(ctx, "lower", 1, "R")["centre"])
    bl1 = _tooth(ctx, "lower", 1, "L")["bl"]
    tip = l1 - ant * (bl1 / 2 + ctx.param("tip_behind_mm"))
    hy = lm(ctx, "hyoid.body_center") + up * ctx.param("root_above_hyoid_mm")
    back = (tip - hy) @ ant
    C = torch.stack([tip, tip - ant * (0.35 * back) + up * ctx.param("dorsum_rise_mm"),
                     hy + ant * (0.25 * back) + up * (0.6 * ctx.param("dorsum_rise_mm") + 0.25 * ((tip - hy) @ up)), hy])
    from ..muscles import _along, catmull_rom
    P = catmull_rom(C, 24)
    seg = torch.sqrt(((P[1:] - P[:-1]) ** 2).sum(-1))
    total = seg.sum()
    frac = torch.clamp(ctx.dim("length").to(DT) / total, max=1.0)
    P = _along(P, torch.linspace(0.0, 1.0, 24, dtype=DT) * frac)
    s = torch.linspace(0.0, 1.0, 24, dtype=DT)
    prof = torch.clamp(torch.clamp(torch.sin(math.pi * torch.clamp(0.08 + 0.92 * s, max=1.0)), min=0.0) ** 0.5, min=0.25)
    rx0 = ctx.param("half_width_mm") * prof
    ry0 = ctx.param("half_thickness_mm") * prof
    ds = torch.cat([torch.zeros(1, dtype=DT), torch.sqrt(((P[1:] - P[:-1]) ** 2).sum(-1))])
    v1 = (math.pi * rx0 * ry0 * ds).sum()
    density = ctx.param("density")
    target = ctx.dim("mass_g").to(DT) / density * 1000.0
    k = torch.sqrt(target / torch.clamp(v1, min=1.0))
    node = F.Tube(P, rx0 * k, ry0 * k, up=lat)
    seg = torch.sqrt(((P[1:] - P[:-1]) ** 2).sum(-1)).sum()
    return [ctx.make(node, tags=("tongue", "bare"), density=float(density), length_mm=float(seg), volume_ml=float(target) / 1000)]


@generator("lips")
def lips(ctx: VolumeContext) -> list[Volume]:
    """Upper and lower vermilion between the cheilia (see the module docstring); shape values in mm."""
    lat, up, ant = _axes(ctx, "skull")
    m = _mouth(ctx)
    S, W, gap = m["S"], m["W"], m["gap"]
    full = _dial(ctx, "lip_fullness", 1.0)
    p = ctx.param
    s = torch.linspace(-1.0, 1.0, 13, dtype=DT)
    back = p("corner_setback_mm")
    shape = torch.clamp(1.0 - s * s, min=0.0)

    def lip(front_pt: Tensor, height, thick, sign: float) -> tuple[F.Node, Tensor]:
        hh = height * full * shape ** 0.6 / 2 + 0.6
        tt = thick * full * shape ** 0.5 / 2 + 0.8
        zf = (front_pt @ ant) - (S @ ant)
        z = zf * (1.0 - s * s) + (-back) * s * s - tt
        y = sign * (gap / 2 + hh)
        pts = S[None] + (s * W / 2)[:, None] * lat[None] + y[:, None] * up[None] + z[:, None] * ant[None]
        return F.Tube(pts, hh, tt, up=up), pts

    upper, upts = lip(m["ls"], p("upper_height_mm"), p("upper_thickness_mm"), 1.0)
    lower, _ = lip(m["li"], p("lower_height_mm"), p("lower_thickness_mm"), -1.0)
    top = gap / 2 + p("upper_height_mm") * full
    sn = _nose(ctx)["subnasale"]
    extras = []
    for sgn in (1.0, -1.0):
        x = sgn * p("philtrum_half_width_mm")
        zf = (m["ls"] @ ant) - (S @ ant)
        peak = S + lat * x + up * (top - 0.4) + ant * (zf - 1.8)
        extras.append(F.Ellipsoid(peak, torch.tensor([2.0, 0.9, 0.9], dtype=DT), R=torch.stack([lat, up, ant], 1)))
        col_top = sn + lat * (sgn * 0.6 * p("philtrum_half_width_mm")) - ant * 0.3
        extras.append(F.Capsule(col_top, peak - ant * 0.2, p("philtral_column_radius_mm")))
    clear = m["clear"]
    up_full = F.Union([upper, *extras], k=1.5)
    up_skin, lo_skin = F.Subtract(up_full, clear), F.Subtract(lower, clear)
    cov = _cover(ctx)
    max_erode_u = float(0.5 * p("upper_thickness_mm") * full)
    max_erode_l = float(0.5 * p("lower_thickness_mm") * full)
    erode_u = F.Fn(lambda q: -torch.clamp(cov.value(q), max=max_erode_u), 0.0)
    erode_l = F.Fn(lambda q: -torch.clamp(cov.value(q), max=max_erode_l), 0.0)
    up_node = F.Subtract(F.Offset(up_full, erode_u), clear)
    lo_node = F.Subtract(F.Offset(lower, erode_l), clear)
    meta = {"mouth_width_mm": float(W), "intercanine_mm": float(m["icw"]), "cheilion_L": m["cheilion_L"].detach(),
            "cheilion_R": m["cheilion_R"].detach(), "stomion": S.detach(), "gap_mm": float(gap)}
    return [ctx.make(up_node, "lip_upper", tags=("lips",), skin=up_skin, **meta),
            ctx.make(lo_node, "lip_lower", tags=("lips",), skin=lo_skin),
            ctx.make(clear, "oral_fissure", tags=("carve", "mouth"))]


NOSE_SHIFT_MAX = 6.0  # mm: the most the calibration moves the dorsum's rhinion station or an ala


def _nose_calibration(ctx: VolumeContext) -> Callable[[F.Node], float]:
    """The nose's calibration against the composed body: the skin along the nasion, rhinion and alare rows against their
    measured depths; the dorsum's nasion and rhinion stations move along their rows' directions and each ala (with its
    nostril, half as far) along the face's front by `CALIBRATION_GAIN` of the difference, each at most NOSE_SHIFT_MAX mm."""
    nz, dep = _nose(ctx), _depth(ctx)
    names = ["nasion", "rhinion", "alare_L", "alare_R"]
    rows = torch.tensor([dep.index(n) for n in names])
    moved = torch.zeros(len(names), dtype=DT)
    ant = nz["ant"]

    def calibrate(soft: F.Node) -> float:
        with torch.no_grad():
            bone, dirs, want = dep.bone[rows], dep.dirs[rows], dep.values[rows]
            hit = surface_on_rays(soft, bone, dirs, want + 25.0, True, step=0.5, clear=2.0)
            r = torch.sqrt(((hit - bone) ** 2).sum(-1)) - want
            r = torch.stack([r[0], r[1], 0.5 * (r[2] + r[3]), 0.5 * (r[2] + r[3])])  # the alae move as a pair
            step = torch.clamp(moved - CALIBRATION_GAIN * r, -NOSE_SHIFT_MAX, NOSE_SHIFT_MAX) - moved
            moved.add_(step)
            nz["dorsum"].points[0].add_(step[0] * dirs[0])
            nz["dorsum"].points[1].add_(step[1] * dirs[1])
            for k, side in enumerate(("L", "R")):
                shift = step[2 + k] * ant
                nz["alae"][side].add_(shift)  # the ala's sphere and its cone to the tip share this centre
                nz["nostril_parts"][side].c.add_(0.5 * shift)
        return float(r.abs().max())
    return calibrate


@generator("nose")
def nose(ctx: VolumeContext) -> list[Volume]:
    nz = _nose(ctx)
    body = F.Subtract(nz["skin"], nz["nostrils"])
    meta = {k: float(v) for k, v in nz["rules"].items()}
    out = [ctx.make(body, tags=("nose", "surface"), pronasale=nz["pronasale"].detach(), subnasale=nz["subnasale"].detach(),
                    alae={k: v.detach() for k, v in nz["alae"].items()}, blend=NOSE_BLEND, **meta),
           ctx.make(nz["septal"], "septal_cartilage", tags=("cartilage", "nose", "bare"), density=1.1)]
    for side, node in nz["laterals"].items():
        v = ctx.make(node, f"upper_lateral_cartilage_{side}", tags=("cartilage", "nose", "bare"), density=1.1)
        v.side = side
        out.append(v)
    out.append(ctx.make(nz["nostrils"], "nostrils", tags=("carve", "nose")))
    out[0].calibrate = _nose_calibration(ctx)
    return out


@generator("ear")
def ear(ctx: VolumeContext) -> list[Volume]:
    """The auricle (see the module docstring); fractions of length and breadth are the shape's design values."""
    side = ctx.side or "L"
    lat, up, ant = _axes(ctx, "skull", side)
    size = _dial(ctx, "ear_size", 1.0)
    L, B = ctx.dim("length").to(DT) * size, ctx.dim("breadth").to(DT) * size
    cl, cb = ctx.dim("concha_length").to(DT) * size, ctx.dim("concha_breadth").to(DT) * size
    tilt = ctx.param("tilt_deg") * (math.pi / 180.0)
    angle = _dial(ctx, "ear_angle", 22.0) * (math.pi / 180.0)
    u = torch.cos(tilt) * up - torch.sin(tilt) * ant  # long axis, top tilted back
    v = -(torch.cos(tilt) * ant + torch.sin(tilt) * up)  # breadth, posterior
    v2 = torch.cos(angle) * v + torch.sin(angle) * lat  # the plane turned out about its front edge
    w2 = -torch.sin(angle) * v + torch.cos(angle) * lat
    meatus = lm(ctx, "skull.porion", side) + lat * ctx.param("meatus_out_mm")
    bf, sb = ctx.param("front_frac") * B, ctx.param("bottom_frac") * L  # the meatus behind the front edge, above the bottom
    o = meatus + v * (-bf) - v2 * (-bf)  # q(0, 0): the meatus on the turned plane

    def q(b, s, w=0.0):
        return o + v2 * _t(b) + u * _t(s) + w2 * _t(w)

    b0, b1, s0, s1 = -bf, B - bf, -sb, L - sb
    bc, sc = 0.5 * (b0 + b1), 0.5 * (s0 + s1)
    phi = torch.linspace(0.0, 2.0 * math.pi, 29, dtype=DT)[:-1]
    sin, cos = torch.sin(phi), torch.cos(phi)
    narrow = torch.where(sin < 0, 1.0 - 0.3 * sin * sin, torch.ones_like(sin))
    ob = bc + (B / 2) * cos * narrow
    os_ = sc + (L / 2) * sin
    plate = F.Slab(o, v2, u, torch.stack([ob, os_], -1), ctx.param("plate_half_mm"), round=ctx.param("plate_half_mm") * 0.8)
    sc_ = B / 30.0
    r_h = ctx.param("helix_radius_mm") * sc_
    ph = torch.linspace(165.0, -50.0, 16, dtype=DT) * (math.pi / 180.0)
    hs, hc = torch.sin(ph), torch.cos(ph)
    hn = torch.where(hs < 0, 1.0 - 0.3 * hs * hs, torch.ones_like(hs))
    hb = bc + (B / 2 - r_h) * hc * hn
    hss = sc + (L / 2 - r_h) * hs
    helix_pts = torch.cat([q(0.05 * B, 0.12 * L, r_h * 0.4)[None],
                           torch.stack([q(b, s, r_h * 0.6) for b, s in zip(hb, hss)])])
    helix = F.Tube(helix_pts, torch.full((helix_pts.shape[0],), 1.0, dtype=DT) * r_h, up=w2)
    r_a = ctx.param("antihelix_radius_mm") * sc_
    stem = torch.stack([q(0.42 * B, -0.17 * L, 1.0), q(0.50 * B, 0.05 * L, 1.2), q(0.48 * B, 0.20 * L, 1.2),
                        q(0.40 * B, 0.40 * L, 1.0)])
    crus = torch.stack([q(0.48 * B, 0.20 * L, 1.2), q(0.30 * B, 0.25 * L, 1.0), q(0.15 * B, 0.27 * L, 0.8)])
    R2 = torch.stack([v2, u, w2], 1)
    cc = (0.18 * B, 0.04 * L)
    wall = F.Ellipsoid(q(*cc, -3.0), torch.stack([cb / 2 + 2.5, cl / 2 + 2.5, _t(6.0)]), R=R2)
    root = F.Capsule(q(-0.05 * B, 0.20 * L), q(-0.05 * B, 0.20 * L) - lat * 10.0, 4.5)
    parts = [plate, helix, F.Tube(stem, torch.full((4,), 1.0, dtype=DT) * r_a, up=w2),
             F.Tube(crus, torch.full((3,), 0.85, dtype=DT) * r_a, up=w2), wall, root,
             F.Ellipsoid(q(-0.10 * B, 0.0, 2.5), torch.tensor([2.8, 4.5, 3.0], dtype=DT) * sc_, R=R2),  # tragus
             F.Ellipsoid(q(0.40 * B, -0.18 * L, 2.0), torch.tensor([3.5, 2.8, 2.5], dtype=DT) * sc_, R=R2),  # antitragus
             F.Ellipsoid(q(0.35 * B, -0.30 * L), torch.stack([0.22 * B, 0.12 * L, _t(3.2)]), R=R2)]  # lobule
    concha = F.Ellipsoid(q(*cc, 3.5), torch.stack([cb / 2, cl / 2, _t(7.0)]), R=R2)
    canal = F.Capsule(q(0.0, 0.0, 1.0), q(0.0, 0.0, -8.0), 3.0)
    node = F.Subtract(F.Union(parts, k=1.0), F.Union([concha, canal]))
    # the canal runs on through the head's own fat and skin behind the concha
    meatal = F.Capsule(q(0.0, 0.0, 1.0), q(0.0, 0.0, -2.0) - lat * MEATUS_DEPTH_MM, 3.0)
    return [ctx.make(node, tags=("ear", "surface"), meatus=meatus.detach(), length_mm=float(L), breadth_mm=float(B),
                     angle_deg=float(angle * 180.0 / math.pi), blend=EAR_BLEND),
            ctx.make(meatal, "ear_canal", tags=("carve", "ear"))]
