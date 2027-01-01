"""What part of the body every skin vertex is (docs/design.md §6; the skin maps of the texture stage read it).

`REGIONS` is the vocabulary; a vertex's label is the index of its region. `vertex_regions(body, V)` labels world points on the
skin (the conformed species mesh) by rules, later ones winning where they overlap, so the most specific part is the label:

1. the segment of the vertex (`body.envelope.segment_at`; without an envelope, the segment of the nearest bone, by the root
   joint of the chain it hangs from as envelope.py does) gives the broad region: head (scalp above nasion + 55 mm or behind the
   porions above their height, else face; where the skull has no landmarks the nasion stands at 55 % of the head's height),
   neck, upper arm (elbow within 40 mm of the humeroulnar joint on its back, armpit within 60 mm below the glenohumeral joint
   on the body's side, also for the trunk), forearm, hand (palm; knuckles within 9 mm of an mcp or pip joint on the back of
   the hand), fingers, thigh (inner thigh where the normal points medially, dot > 0.5; knee within 55 mm of the knee joint,
   in front of it, also for the shank), shank (shin where the normal points forward, z > 0.3, else calf), foot (sole), toes,
   and the trunk: breast (within cover + 2 mm of a breast volume), chest (above the t12_l1 joint), belly (from 60 mm above the
   hips to t12_l1), pubis (front, within 60 mm of the hip joints' height), back (normal z < -0.3 above the lumbosacral joint),
   buttock (normal z < -0.2 from 140 mm below the hips to the lumbosacral joint), perineum (between the thighs, facing down,
   near the hips' height), else skin;
2. pads: palm is the hand where the normal faces the pads' side or lies within 8 mm + cover of a hand `pad` volume; sole is
   the foot facing down (y < -0.5) or within 8 mm + cover of a foot pad (heel, forefoot);
3. navel: within 12 mm of the navel skin record's point on the skin;
4. volumes by tag: a vertex belongs to a volume when its field there is below the local fat + skin thickness + 2 mm (a
   `surface`, `bare` or `nail` volume lies at the skin: skin thickness + 2 mm). In order of precedence from the weakest:
   anus (`anal`), genital_skin (labia majora, clitoral hood, penis, foreskin, scrotum), genital_mucosa (labia minora,
   clitoral glans, hymenal ring, vestibule, urethral meatus, glans), nose (`nose` that is no carve or cartilage), ear, eyelid,
   lips (those that are no `carve`), nail, areola, nipple.

Joint centres come from `body.skel.joints`, normals from the gradient of `body.skin`; both are measured, nothing is judged.
"""
from __future__ import annotations

import re

import numpy as np
import torch

from . import field as F
from .body import Body, named_point, point_at
from .schema import PlanError

REGIONS: tuple[str, ...] = (
    "skin", "scalp", "face", "nose", "lips", "eyelid", "ear", "neck", "chest", "breast", "areola", "nipple", "belly", "navel",
    "back", "buttock", "pubis", "genital_skin", "genital_mucosa", "perineum", "anus", "armpit", "upper_arm", "elbow", "forearm",
    "hand", "palm", "finger", "knuckle", "nail", "thigh", "inner_thigh", "knee", "shin", "calf", "foot", "sole", "toe")
INDEX = {name: i for i, name in enumerate(REGIONS)}

CHUNK = 1 << 15  # points per field evaluation
MARGIN = 2.0  # mm past fat + skin that a volume still claims a vertex
SURFACE_TAGS = {"surface", "bare", "nail"}
MUCOSA = ("labia_minora", "clitoral_glans", "hymenal_ring", "vestibule", "urethral_meatus", "glans")
GENITAL_SKIN = ("labia_majora", "clitoral_hood", "penis", "foreskin", "scrotum")
# volume regions from the weakest to the strongest
VOLUME_ORDER = ("anus", "genital_skin", "genital_mucosa", "nose", "ear", "eyelid", "lips", "nail", "areola", "nipple")
SEGMENT_OF_JOINT = {"c7_t1": "neck", "atlanto_occipital": "head", "glenohumeral": "upper_arm", "humeroulnar": "forearm",
                    "wrist": "hand", "hip": "thigh", "knee": "shank", "ankle": "foot"}


def _np(x) -> np.ndarray:
    return x.detach().to(torch.float64).cpu().numpy()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _volume_region(vol) -> str | None:
    """The region a volume stands for, or None."""
    tags, vid = set(vol.tags), vol.id
    if "nipple" in tags:
        return "nipple"
    if "areola" in tags:
        return "areola"
    if "nail" in tags:
        return "nail"
    carve = "carve" in tags
    if "lips" in tags and not carve:
        return "lips"
    if "eyelid" in tags and not carve:
        return "eyelid"
    if "ear" in tags and not carve:
        return "ear"
    if "nose" in tags and not (carve or "cartilage" in tags):
        return "nose"
    if "anal" in tags:
        return "anus"
    if vid.startswith(MUCOSA):
        return "genital_mucosa"
    if vid.startswith(GENITAL_SKIN):
        return "genital_skin"
    return None


class _Labeler:
    def __init__(self, body: Body, V: np.ndarray):
        self.body, self.V, self.n = body, V, V.shape[0]
        joints = body.skel.joints
        self.dt = next(iter(joints.values())).dtype if joints else torch.float64
        self.node = body.skin if body.skin is not None else body.outer
        self.normals = self._normals()
        self.cover, self.skin_t = self._thickness()
        self.base, self.side = self._segments()
        self.left = np.where(self.side == "L", True, np.where(self.side == "R", False, V[:, 0] >= 0))
        self.out = np.zeros(self.n, np.int16)
        self.volumes = [(v, _volume_region(v)) for v in body.volumes.values()]

    # ---------------------------------------------------------------------------------------------------- measurements

    def _tensor(self, p: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(p, dtype=self.dt, device=F.default_device())

    def _normals(self) -> np.ndarray:
        out = np.empty_like(self.V)
        with torch.no_grad():
            for i in range(0, self.n, CHUNK):
                out[i:i + CHUNK] = _np(F.gradient(self.node, self._tensor(self.V[i:i + CHUNK]), band=10.0))
        return _unit(out)

    def _thickness(self) -> tuple[np.ndarray, np.ndarray]:
        fat, skin = np.zeros(self.n), np.zeros(self.n)
        with torch.no_grad():
            for i in range(0, self.n, CHUNK):
                p = self._tensor(self.V[i:i + CHUNK])
                if self.body.fat_thickness is not None:
                    fat[i:i + CHUNK] = _np(self.body.fat_thickness.value(p))
                if self.body.skin_thickness is not None:
                    skin[i:i + CHUNK] = _np(self.body.skin_thickness.value(p))
        return fat + skin, skin

    def _segments(self) -> tuple[np.ndarray, np.ndarray]:
        """Per vertex the segment's base id and side ('' for none)."""
        env = self.body.envelope
        if env is not None:
            idx = env.segment_at(self.V)
            return np.array([s.base for s in env.segments])[idx], np.array([s.side or "" for s in env.segments])[idx]
        plan, skel = self.body.plan, self.body.skel
        parent = {c: p for p, cs in skel.children.items() for c in cs}
        names = list(self.body.bones)
        info = []
        for bone in names:
            cur, seg = bone, ("trunk", "")
            while cur is not None and cur in skel.parent_joint:
                rec = plan.kind("joints").get(skel.parent_joint[cur], {})
                jb = rec.get("base", "")
                m = re.fullmatch(r"(mcp|mtp)(\d)", jb)
                named = ("finger" if m.group(1) == "mcp" else "toe") + m.group(2) if m else SEGMENT_OF_JOINT.get(jb)
                if named:
                    seg = (named, rec.get("side") or "")
                    break
                cur = parent.get(cur)
            info.append(seg)
        base = np.full(self.n, "trunk", dtype=object)
        side = np.full(self.n, "", dtype=object)
        if names:
            union = F.Union([self.body.bones[b].world for b in names])
            order = F.walk(self._tensor(self.V)).cpu().numpy()
            for i in range(0, self.n, CHUNK):
                idx = order[i:i + CHUNK]
                which, _ = union.nearest(self._tensor(self.V[idx]), NEAR_BAND)
                for k, w in enumerate(which.cpu().numpy()):
                    if w >= 0:
                        base[idx[k]], side[idx[k]] = info[int(w)]
        return base.astype(str), side.astype(str)

    def _hit(self, vol, tier: str, extra: float = 0.0) -> np.ndarray:
        """Vertices whose field of `vol` is below the thickness it sits under (`tier` 'skin' or 'cover') + margin + extra."""
        if {"areola", "nipple"} & set(vol.tags) and "center" in vol.meta and "axis" in vol.meta and "radius" in vol.meta:
            c = _np(vol.meta["center"])
            ax = _unit(_np(vol.meta["axis"]))
            r = float(vol.meta["radius"]) + (1.0 if "nipple" in vol.tags else 0.0)
            dv = self.V - c[None]
            along = dv @ ax
            perp = np.linalg.norm(dv - along[:, None] * ax[None], axis=1)
            return (along >= -6.0) & (along <= self.cover + 12.0) & (perp <= r)
        hit = np.zeros(self.n, bool)
        node = vol.meta.get("skin") if "skin" in vol.meta and hasattr(vol.meta.get("skin"), "sdf") else vol.node
        # `skin` can be a raw field tensor rather than a Node; its volume's node carries the bounds
        bound = node if hasattr(node, "bounds") else vol.node
        if not hasattr(bound, "bounds"):
            raise ValueError(f"the volume {getattr(vol, 'id', '?')} has no field with bounds to search")
        lo, hi = (_np(b) for b in bound.bounds())
        if "skin" in vol.meta:
            base_reach = self.skin_t if vol.id.startswith(MUCOSA + GENITAL_SKIN) else np.zeros(self.n)
        else:
            base_reach = self.skin_t if tier == "skin" else self.cover
        reach = base_reach + MARGIN + extra
        pad = float(reach.max())
        sel = np.flatnonzero(((self.V >= lo - pad) & (self.V <= hi + pad)).all(1))
        with torch.no_grad():
            for i in range(0, sel.size, CHUNK):
                s = sel[i:i + CHUNK]
                d = _np(F.evaluate(node, self._tensor(self.V[s]), float(reach[s].max())))
                hit[s] = d < reach[s]
        return hit

    def _tier(self, vol) -> str:
        return "skin" if (SURFACE_TAGS | {"anal", "eyelid", "lips", "nose", "ear", "areola", "nipple"}) & set(vol.tags) else "cover"

    def _landmark(self, name: str, side: str | None) -> np.ndarray | None:
        try:
            return _np(named_point(self.body.skel, name, side))
        except (PlanError, KeyError, IndexError):
            return None

    def _centre(self, base: str):
        """A joint's centre: (3,) for a midline joint, (n,) rows picked by the vertex's side for a paired one, else None."""
        j = self.body.skel.joints
        if base in j:
            return _np(j[base][:3, 3])
        cl, cr = (_np(j[f"{base}_{s}"][:3, 3]) if f"{base}_{s}" in j else None for s in "LR")
        if cl is None and cr is None:
            return None
        cl, cr = (cl if cl is not None else cr), (cr if cr is not None else cl)
        return np.where(self.left[:, None], cl, cr)

    def _height(self, base: str) -> float | None:
        j = self.body.skel.joints
        ys = [float(j[k][1, 3]) for k in (base, f"{base}_L", f"{base}_R") if k in j]
        return float(np.mean(ys)) if ys else None

    def _palm_dir(self) -> np.ndarray:
        """Per vertex the unit direction the palm faces: from the hand axis (wrist to mcp3) to its pads, else medial."""
        j = self.body.skel.joints
        dirs = {}
        for s in "LR":
            d = np.array([-1.0 if s == "L" else 1.0, 0.0, 0.0])
            pads = [v for v, _ in self.volumes if "pad" in v.tags and v.id.endswith(f"_{s}") and not v.id.startswith(FOOT_PADS)]
            if pads and f"wrist_{s}" in j and f"mcp3_{s}" in j:
                a, b = _np(j[f"wrist_{s}"][:3, 3]), _np(j[f"mcp3_{s}"][:3, 3])
                ax = _unit(b - a)
                c = np.mean([0.5 * sum(_np(t) for t in v.node.bounds()) for v in pads], axis=0)
                r = c - a
                r = r - (r @ ax) * ax
                if np.linalg.norm(r) > 1e-6:
                    d = _unit(r)
            dirs[s] = d
        return np.where(self.left[:, None], dirs["L"], dirs["R"])

    # ---------------------------------------------------------------------------------------------------------- rules

    def run(self) -> np.ndarray:
        V, N, out, base = self.V, self.normals, self.out, self.base
        x, y, z = V[:, 0], V[:, 1], V[:, 2]
        seg = lambda *names: np.isin(base, names)  # noqa: E731
        pre = lambda p: np.char.startswith(base, p)  # noqa: E731
        put = lambda mask, name: out.__setitem__(mask, INDEX[name])  # noqa: E731
        medial = N[:, 0] * np.where(self.left, -1.0, 1.0)

        head = seg("head")
        if head.any():
            nas = self._landmark("skull.nasion", None)
            if nas is not None:
                ny = float(nas[1])
            else:
                ys = y[head]
                ny = float(ys.min() + 0.55 * (ys.max() - ys.min()))
            scalp = y > ny + 55.0
            pl, pr = self._landmark("skull.porion", "L"), self._landmark("skull.porion", "R")
            if pl is not None and pr is not None:
                por = np.where(self.left[:, None], pl, pr)
                scalp |= (z < por[:, 2]) & (y > por[:, 1])
            put(head, "face")
            put(head & scalp, "scalp")
        put(seg("neck"), "neck")
        put(seg("upper_arm"), "upper_arm")
        put(seg("forearm"), "forearm")
        hand, finger, toe = seg("hand"), pre("finger"), pre("toe")
        put(hand, "hand")
        put(finger, "finger")
        put(toe, "toe")
        thigh, shank, foot = seg("thigh"), seg("shank"), seg("foot")
        put(thigh, "thigh")
        put(thigh & (medial > 0.5), "inner_thigh")
        put(shank, "calf")
        put(shank & (N[:, 2] > 0.3), "shin")
        put(foot, "foot")

        trunk = ~(head | seg("neck", "upper_arm", "forearm") | hand | finger | thigh | shank | foot | toe)
        t12, lumbo, hips = self._height("t12_l1"), self._height("lumbosacral"), self._height("hip")
        put(trunk, "skin")
        if t12 is not None and hips is not None:
            front = trunk & (N[:, 2] >= -0.3)
            put(front & (y > t12), "chest")
            put(front & (y <= t12) & (y > hips + 60.0), "belly")
            put(front & (y <= hips + 60.0) & (y > hips - 60.0) & (N[:, 2] >= 0.2), "pubis")
        if lumbo is not None:
            put(trunk & (N[:, 2] < -0.3) & (y > lumbo), "back")
            if hips is not None:
                put(trunk & (N[:, 2] < -0.2) & (y <= lumbo) & (y > hips - 140.0), "buttock")
        if hips is not None:
            put((trunk | thigh) & (np.abs(x) < 50.0) & (N[:, 1] < -0.4) & (y > hips - 120.0) & (y < hips + 20.0), "perineum")
        for vol, region in self.volumes:
            if "breast" in vol.tags and region is None:
                put((trunk & self._hit(vol, "cover", 6.0)) | seg("breast"), "breast")

        c = self._centre("humeroulnar")
        if c is not None:
            put(seg("upper_arm", "forearm") & (np.linalg.norm(V - c, axis=1) < 40.0) & (N[:, 2] < -0.2), "elbow")
        c = self._centre("glenohumeral")
        if c is not None:
            near = (np.linalg.norm(V - c, axis=1) < 60.0) & (y < c[..., 1])
            put(near & (trunk | (seg("upper_arm") & (medial > 0.0))), "armpit")
        c = self._centre("knee")
        if c is not None:
            put((thigh | shank) & (np.linalg.norm(V - c, axis=1) < 55.0) & (z > c[..., 2]), "knee")

        palm_dir = self._palm_dir()
        dorsal = (N * palm_dir).sum(1) < -0.3
        for jid, joint in self.body.skel.joints.items():
            m = re.fullmatch(r"(?:mcp|pip)\d_([LR])", jid)
            if m:
                near = (np.linalg.norm(V - _np(joint[:3, 3]), axis=1) < 9.0) & ((self.left) == (m.group(1) == "L"))
                put((hand | finger) & near & dorsal, "knuckle")
        palm = hand & ((N * palm_dir).sum(1) > 0.5)
        sole = foot & (N[:, 1] < -0.5)
        for vol, _ in self.volumes:
            if "pad" in vol.tags:
                is_foot = vol.id.startswith(FOOT_PADS)
                hit = self._hit(vol, "cover", PAD_REACH)
                palm |= hand & hit & (not is_foot)
                sole |= foot & hit & is_foot
        put(palm, "palm")
        put(sole, "sole")

        rec = self.body.plan.kind("skin").get("navel")
        if rec is not None and "at" in rec:
            try:
                p = point_at(self.body.skel, self.body.layers.get("inner"), rec["at"], rec.get("side"))
                with torch.no_grad():
                    q = _np(F.project(self.node, p.to(self.dt)[None], iterations=12))[0]
                put(np.linalg.norm(V - q, axis=1) < NAVEL_MM, "navel")
            except (PlanError, KeyError, IndexError, RuntimeError):
                pass

        hits: dict[str, np.ndarray] = {}
        for vol, region in self.volumes:
            if region is not None:
                h = self._hit(vol, self._tier(vol), 2.5 if region in ("nipple", "areola") else 0.0)
                hits[region] = hits.get(region, np.zeros(self.n, bool)) | h
        for region in VOLUME_ORDER:
            if region in hits:
                put(hits[region], region)
        return out


FOOT_PADS = ("pad_heel", "pad_forefoot")
PAD_REACH = 8.0  # mm beyond cover that a pad claims palm and sole
NAVEL_MM = 12.0
NEAR_BAND = 200.0  # mm: how far the nearest bone is looked for when the body has no envelope


def vertex_regions(body: Body, V: np.ndarray) -> np.ndarray:
    """int16 labels (n,): the index into `REGIONS` of what each skin point V (n, 3, world mm) is."""
    V = np.ascontiguousarray(V, dtype=np.float64).reshape(-1, 3)
    if V.shape[0] == 0:
        return np.zeros(0, np.int16)
    return _Labeler(body, V).run()
