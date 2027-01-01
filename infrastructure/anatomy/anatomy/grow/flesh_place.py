"""Where the reference anatomy goes in a character: one similarity per bone, read from the carrier's fitted joints and the skin.

Every plan bone belongs to a group (`groups()`): a segment between two plan points (joint centres, or the mean of several)
that corresponds to a segment between two carrier points (a bone's head or tail, or the mean of several), and a third pair that
fixes the roll. A group's map turns the plan's segment frame (axis, then the third point's direction across it) onto the
character's and scales along the axis by the ratio of the two segments' lengths and across it by the group's girths. So a bone is
always a whole real bone, of the length the character's joints say, wherever its parent went.

Girths come from the skin: the skin vertices the carrier's weights give to the group's carrier bones, at the middle of the
segment, measured across the axis (root mean square along each of the two cross directions) on the character and on the carrier
at its default fit (a plan-sized adult: the size the plan's bones were grown for); the ratio is the group's soft girth. Bones
take it below 1 (a thin limb has thin bones) and only a third of it above (fat does not thicken a femur). The pelvic group's
width is the ratio of the hip joints' spread instead, so the femoral heads sit in the acetabula.

The skull and the face's bones fit the head: the plan's skull box is put inside the head's skin box (ears left out) less the
scalp's and the chin's soft tissue, at the head bone's rotation. The cervical vertebrae and the hyoid blend the thorax's map
into the head's by their height on the neck. Digit ends with no joint beyond them take their parent's map, moved onto their own
joint.

A muscle fibre point rides the bones near it: the maps of the groups of its nearest bone surfaces, blended by a Gaussian of
their distance beyond the nearest (`blend`), so a muscle crossing a joint bends with both bones and nothing tears.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SIDES = ("L", "R")
FINGERS = (2, 3, 4, 5)
TOES = (1, 2, 3, 4, 5)
SCALP_MM = 6.0  # scalp over the vault
CHIN_MM = 9.0  # soft tissue under the chin
SIDE_MM = 5.0  # over the parietals and the zygomatic arches
BONE_ABOVE = 1.0 / 3.0  # the share of a girth above 1 a bone takes
GIRTH_RANGE = (0.45, 2.5)
BLEND_MM = 12.0  # the fibre blend's Gaussian width beyond the nearest bone
BLEND_K = 24


def _rel(side: str, other: bool = False) -> str:
    return ("R" if side == "L" else "L") if other else side


def groups() -> list[dict[str, Any]]:
    """Every group: id, bones (plan instance ids), plan points a, b, c and carrier points A, B, C (a carrier point is `bone`
    for its head or `tail:bone`; a list is the mean), girth (carrier bones whose skin measures it), `like` (a group whose linear
    map an end without its own segment borrows), `lateral` (the group's width from the c points' spread)."""
    out: list[dict[str, Any]] = []  # midline groups name their left-right line by c2/C2
    out.append({"id": "pelvis", "bones": ["pelvis", "sacrum", "coccyx", "l1", "l2", "l3", "l4", "l5", "hip_bone_L", "hip_bone_R"],
                "a": ["hip_L", "hip_R"], "b": ["sternoclavicular_L", "sternoclavicular_R"], "c": "hip_L", "c2": "hip_R",
                "A": ["upperleg01.L", "upperleg01.R"], "B": ["clavicle.L", "clavicle.R"], "C": "upperleg01.L", "C2": "upperleg01.R",
                "girth": ["root", "pelvis.L", "pelvis.R", "spine05", "spine04"], "lateral": True})
    out.append({"id": "thorax", "bones": ["thorax", "sternum", "spine"] + [f"t{i}" for i in range(1, 13)]
                + [f"rib{i}_{s}" for i in range(1, 13) for s in SIDES],
                "a": ["hip_L", "hip_R"], "b": ["sternoclavicular_L", "sternoclavicular_R"], "c": "glenohumeral_L",
                "c2": "glenohumeral_R", "A": ["upperleg01.L", "upperleg01.R"], "B": ["clavicle.L", "clavicle.R"],
                "C": "upperarm01.L", "C2": "upperarm01.R",
                "girth": ["spine03", "spine02", "spine01"]})
    for s in SIDES:
        o = _rel(s, True)
        out.append({"id": f"girdle_{s}", "bones": [f"clavicle_{s}", f"scapula_{s}"],
                    "a": f"sternoclavicular_{s}", "b": f"glenohumeral_{s}", "c": f"hip_{s}",
                    "A": f"clavicle.{s}", "B": f"upperarm01.{s}", "C": f"upperleg01.{s}",
                    "girth": [f"clavicle.{s}", f"shoulder01.{s}"]})
        out.append({"id": f"upperarm_{s}", "bones": [f"humerus_{s}"], "a": f"glenohumeral_{s}", "b": f"humeroulnar_{s}",
                    "c": f"hip_{s}", "A": f"upperarm01.{s}", "B": f"lowerarm01.{s}", "C": f"upperleg01.{s}",
                    "girth": [f"upperarm01.{s}", f"upperarm02.{s}"]})
        out.append({"id": f"forearm_{s}", "bones": [f"ulna_{s}", f"radius_{s}"], "a": f"humeroulnar_{s}", "b": f"wrist_{s}",
                    "c": f"mcp1_{s}", "A": f"lowerarm01.{s}", "B": f"wrist.{s}", "C": f"finger1-2.{s}",
                    "girth": [f"lowerarm01.{s}", f"lowerarm02.{s}"]})
        out.append({"id": f"hand_{s}", "bones": [f"hand_{s}"] + [f"{b}_{s}" for b in (
                        "scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate")]
                    + [f"metacarpal{k}_{s}" for k in FINGERS],
                    "a": f"wrist_{s}", "b": f"mcp3_{s}", "c": f"mcp5_{s}",
                    "A": f"wrist.{s}", "B": f"finger3-1.{s}", "C": f"finger5-1.{s}",
                    "girth": [f"wrist.{s}"] + [f"metacarpal{k}.{s}" for k in (1, 2, 3, 4)]})
        out.append({"id": f"thumb1_{s}", "bones": [f"metacarpal1_{s}"], "a": f"cmc1_{s}", "b": f"mcp1_{s}", "c": f"mcp2_{s}",
                    "A": f"finger1-1.{s}", "B": f"finger1-2.{s}", "C": f"finger2-1.{s}", "girth": [f"finger1-1.{s}"]})
        out.append({"id": f"thumb2_{s}", "bones": [f"finger1_proximal_{s}"], "a": f"mcp1_{s}", "b": f"ip1_{s}",
                    "c": f"mcp2_{s}", "A": f"finger1-2.{s}", "B": f"finger1-3.{s}", "C": f"finger2-1.{s}",
                    "girth": [f"finger1-2.{s}"]})
        out.append({"id": f"thumb3_{s}", "bones": [f"finger1_distal_{s}"], "a": f"ip1_{s}", "A": f"finger1-3.{s}",
                    "like": f"thumb2_{s}", "girth": [f"finger1-3.{s}"]})
        for k in FINGERS:
            n = 4 if k == 5 else k + 1
            out.append({"id": f"finger{k}a_{s}", "bones": [f"finger{k}_proximal_{s}"], "a": f"mcp{k}_{s}", "b": f"pip{k}_{s}",
                        "c": f"mcp{n}_{s}", "A": f"finger{k}-1.{s}", "B": f"finger{k}-2.{s}", "C": f"finger{n}-1.{s}",
                        "girth": [f"finger{k}-1.{s}"]})
            out.append({"id": f"finger{k}b_{s}", "bones": [f"finger{k}_middle_{s}"], "a": f"pip{k}_{s}", "b": f"dip{k}_{s}",
                        "c": f"mcp{n}_{s}", "A": f"finger{k}-2.{s}", "B": f"finger{k}-3.{s}", "C": f"finger{n}-1.{s}",
                        "girth": [f"finger{k}-2.{s}"]})
            out.append({"id": f"finger{k}c_{s}", "bones": [f"finger{k}_distal_{s}"], "a": f"dip{k}_{s}", "A": f"finger{k}-3.{s}",
                        "like": f"finger{k}b_{s}", "girth": [f"finger{k}-3.{s}"]})
        out.append({"id": f"thigh_{s}", "bones": [f"femur_{s}", f"patella_{s}"], "a": f"hip_{s}", "b": f"knee_{s}",
                    "c": f"mtp3_{s}", "A": f"upperleg01.{s}", "B": f"lowerleg01.{s}", "C": f"toe3-1.{s}",
                    "girth": [f"upperleg01.{s}", f"upperleg02.{s}"]})
        out.append({"id": f"shank_{s}", "bones": [f"tibia_{s}", f"fibula_{s}"], "a": f"knee_{s}", "b": f"ankle_{s}",
                    "c": f"mtp3_{s}", "A": f"lowerleg01.{s}", "B": f"foot.{s}", "C": f"toe3-1.{s}",
                    "girth": [f"lowerleg01.{s}", f"lowerleg02.{s}"]})
        out.append({"id": f"foot_{s}", "bones": [f"foot_{s}"] + [f"{b}_{s}" for b in (
                        "talus", "calcaneus", "navicular", "cuboid", "cuneiform_medial", "cuneiform_intermediate",
                        "cuneiform_lateral")] + [f"metatarsal{k}_{s}" for k in TOES],
                    "a": f"ankle_{s}", "b": f"mtp3_{s}", "c": f"mtp1_{s}", "A": f"foot.{s}", "B": f"toe3-1.{s}",
                    "C": f"toe1-1.{s}", "girth": [f"foot.{s}"]})
        out.append({"id": f"toe1a_{s}", "bones": [f"toe1_proximal_{s}"], "a": f"mtp1_{s}", "b": f"ip_toe1_{s}",
                    "c": f"mtp2_{s}", "A": f"toe1-1.{s}", "B": f"toe1-2.{s}", "C": f"toe2-1.{s}", "girth": [f"toe1-1.{s}"]})
        out.append({"id": f"toe1c_{s}", "bones": [f"toe1_distal_{s}"], "a": f"ip_toe1_{s}", "A": f"toe1-2.{s}",
                    "like": f"toe1a_{s}", "girth": [f"toe1-2.{s}"]})
        for k in (2, 3, 4, 5):
            n = 4 if k == 5 else k + 1
            out.append({"id": f"toe{k}a_{s}", "bones": [f"toe{k}_proximal_{s}"], "a": f"mtp{k}_{s}", "b": f"pip_toe{k}_{s}",
                        "c": f"mtp{n}_{s}", "A": f"toe{k}-1.{s}", "B": f"toe{k}-2.{s}", "C": f"toe{n}-1.{s}",
                        "girth": [f"toe{k}-1.{s}"]})
            out.append({"id": f"toe{k}b_{s}", "bones": [f"toe{k}_middle_{s}"], "a": f"pip_toe{k}_{s}", "b": f"dip_toe{k}_{s}",
                        "c": f"mtp{n}_{s}", "A": f"toe{k}-2.{s}", "B": f"toe{k}-3.{s}", "C": f"toe{n}-1.{s}",
                        "girth": [f"toe{k}-2.{s}"]})
            out.append({"id": f"toe{k}c_{s}", "bones": [f"toe{k}_distal_{s}"], "a": f"dip_toe{k}_{s}", "A": f"toe{k}-3.{s}",
                        "like": f"toe{k}b_{s}", "girth": [f"toe{k}-3.{s}"]})
    return out


HEAD_BONES_BASE = ("skull", "frontal", "parietal", "temporal", "occipital", "sphenoid", "ethmoid", "malleus", "incus", "stapes",
                   "nasal", "maxilla", "lacrimal", "zygomatic", "palatine", "inferior_concha", "vomer", "mandible")
NECK = {f"c{i}": 0.15 + 0.75 * (7 - i) / 6 for i in range(1, 8)}  # head share of each cervical vertebra's map
NECK["hyoid"] = 0.55


def head_bone(name: str) -> bool:
    return name.split("_")[0] in HEAD_BONES_BASE or name.rsplit("_", 1)[0] in HEAD_BONES_BASE


@dataclass
class Body:
    """A carrier body in millimetres: bone heads and tails by name, rotations (world, of the bone's rest frame), skin vertices."""
    heads: dict[str, np.ndarray]
    tails: dict[str, np.ndarray]
    rotations: dict[str, np.ndarray]
    vertices: np.ndarray


@dataclass
class Map:
    """p -> origin + L (p - anchor)."""
    anchor: np.ndarray
    origin: np.ndarray
    linear: np.ndarray
    soft: np.ndarray  # (2,) the group's soft girths (the muscles' scale across)
    frame: np.ndarray | None = None  # (3, 3) columns: the character's axis and cross directions (settle's scale axes)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(p, np.float64) - self.anchor) @ self.linear.T

    def then(self, centre: np.ndarray, scale: np.ndarray, shift: np.ndarray, world: bool = False,
             turn: np.ndarray | None = None) -> "Map":
        """This map followed by a scale along its frame's axes (the world's with `world`) and a turn about `centre`, and a
        shift."""
        E = self.frame if self.frame is not None and not world else np.eye(3)
        S = (turn if turn is not None else np.eye(3)) @ E @ np.diag(scale) @ E.T
        return Map(self.anchor, centre + S @ (self.origin - centre) + shift, S @ self.linear, self.soft, self.frame)


def body_of(posed, bones: tuple[str, ...], scale: float = 1000.0) -> Body:
    """A carrier `Posed` (metres) as a Body in millimetres."""
    return Body(heads={b: posed.heads[i] * scale for i, b in enumerate(bones)},
                tails={b: posed.tails[i] * scale for i, b in enumerate(bones)},
                rotations={b: posed.matrices[i, :3, :3] for i, b in enumerate(bones)},
                vertices=np.asarray(posed.vertices, np.float64) * scale)


def _plan_point(joints: dict[str, np.ndarray], spec) -> np.ndarray:
    if isinstance(spec, list):
        return np.mean([_plan_point(joints, s) for s in spec], axis=0)
    if spec not in joints:
        raise KeyError(f"The reference anatomy has no joint {spec!r}.")
    return np.asarray(joints[spec], np.float64)


def _car_point(body: Body, spec) -> np.ndarray:
    if isinstance(spec, list):
        return np.mean([_car_point(body, s) for s in spec], axis=0)
    if spec.startswith("tail:"):
        return body.tails[spec[5:]]
    return body.heads[spec]


def _frame(a: np.ndarray, b: np.ndarray, c: np.ndarray, c2: np.ndarray | None = None) -> np.ndarray:
    """Columns: the axis a→b, c's direction across it (or c2→c's: a midline group's left-right line), their cross product."""
    u = b - a
    u = u / max(np.linalg.norm(u), 1e-9)
    w = c - a if c2 is None else c - c2
    w = w - (w @ u) * u
    n = np.linalg.norm(w)
    if n < 1e-6:
        w = np.cross(u, [0.0, 0.0, 1.0])
        n = np.linalg.norm(w)
        if n < 1e-6:
            w = np.cross(u, [1.0, 0.0, 0.0])
            n = np.linalg.norm(w)
    w = w / n
    return np.stack([u, w, np.cross(u, w)], axis=1)


def owners(weights: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Each vertex's carrier bone (the largest weight); -1 off the skin."""
    own = np.argmax(weights, axis=1).astype(np.int64)
    out = np.full(len(weights), -1, np.int64)
    out[skin] = own[skin]
    return out


def girths(V: np.ndarray, sel: np.ndarray, a: np.ndarray, frame: np.ndarray) -> np.ndarray | None:
    """Root mean square distance across the axis along each cross direction of the vertices `sel` whose axial position lies
    in the middle 15–85 % of the segment (all of them when too few do)."""
    if len(sel) < 6:
        return None
    rel = V[sel] - a
    t = rel @ frame[:, 0]
    lo, hi = np.percentile(t, 15), np.percentile(t, 85)
    keep = (t >= lo) & (t <= hi)
    if keep.sum() >= 6:
        rel = rel[keep]
    across = rel @ frame[:, 1:]
    across = across - across.mean(axis=0)
    return np.sqrt(np.mean(across ** 2, axis=0)) + 1e-6


def bone_scale(g: float) -> float:
    return g if g < 1.0 else 1.0 + BONE_ABOVE * (g - 1.0)


def place(joints: dict[str, np.ndarray], bone_boxes: dict[str, tuple[np.ndarray, np.ndarray]], char: Body, ref: Body,
          carrier_bones: tuple[str, ...], weights: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, Any]:
    """The maps: {"groups": {id: (bone Map, soft Map)}, "bone": {plan bone: group id}, "head": Map, "neck": {...}, "girth":
    {id: [g1, g2]}}. `joints` are the reference anatomy's joint centres (mm), `bone_boxes` its bones' boxes (lo, hi) for the
    head fit, `char` the character and `ref` the carrier at its default fit (both mm), `weights`/`regions` the carrier's."""
    index = {b: i for i, b in enumerate(carrier_bones)}
    own = owners(weights, regions["skin"])
    out_groups: dict[str, tuple[Map, Map]] = {}
    bone_group: dict[str, str] = {}
    girth_report: dict[str, list[float]] = {}
    specs = groups()
    by_id = {g["id"]: g for g in specs}
    for g in specs:
        for b in g["bones"]:
            bone_group[b] = g["id"]
    for g in specs:
        sel = np.nonzero(np.isin(own, [index[b] for b in g["girth"] if b in index]))[0]
        if "b" in g:
            a, b, c = (_plan_point(joints, g[k]) for k in ("a", "b", "c"))
            A, B, C = (_car_point(char, g[k]) for k in ("A", "B", "C"))
            Ar, Br, Cr = (_car_point(ref, g[k]) for k in ("A", "B", "C"))
            if "c2" in g:
                c2, C2, Cr2 = _plan_point(joints, g["c2"]), _car_point(char, g["C2"]), _car_point(ref, g["C2"])
            else:
                c2 = C2 = Cr2 = None
            f0, f1, fr = _frame(a, b, c, c2), _frame(A, B, C, C2), _frame(Ar, Br, Cr, Cr2)
            length = np.linalg.norm(B - A) / max(np.linalg.norm(b - a), 1e-9)
            gc, gr = girths(char.vertices, sel, A, f1), girths(ref.vertices, sel, Ar, fr)
            soft = np.clip(gc / gr, *GIRTH_RANGE) if gc is not None and gr is not None else np.ones(2)
            if g.get("lateral"):
                wide = abs((C - C2) @ f1[:, 1]) / max(abs((c - c2) @ f0[:, 1]), 1e-9)
                hard = np.array([wide, bone_scale(soft[1])])
            else:
                hard = np.array([bone_scale(soft[0]), bone_scale(soft[1])])
            lin_b = f1 @ np.diag([length, *hard]) @ f0.T
            lin_s = f1 @ np.diag([length, *soft]) @ f0.T
            out_groups[g["id"]] = (Map(a, A, lin_b, soft, f1), Map(a, A, lin_s, soft, f1))
            girth_report[g["id"]] = [round(float(x), 3) for x in soft]
    for g in specs:
        if "b" not in g:
            like = out_groups[g["like"]]
            a, A = _plan_point(joints, g["a"]), _car_point(char, g["A"])
            out_groups[g["id"]] = (Map(a, A, like[0].linear, like[0].soft, like[0].frame),
                                   Map(a, A, like[1].linear, like[1].soft, like[1].frame))
            girth_report[g["id"]] = girth_report[g["like"]]

    head = _head_map(bone_boxes, char, ref, regions)
    out_groups["head"] = (head, head)
    for b in bone_boxes:
        if head_bone(b) and b not in NECK:
            bone_group[b] = "head"
    girth_report["head"] = [round(float(x), 3) for x in head.soft]
    return {"groups": out_groups, "bone": bone_group, "girth": girth_report, "neck": dict(NECK), "specs": by_id}


def _head_map(bone_boxes: dict[str, tuple[np.ndarray, np.ndarray]], char: Body, ref: Body,
              regions: dict[str, np.ndarray]) -> Map:
    lo = np.min([v[0] for b, v in bone_boxes.items() if head_bone(b)], axis=0)
    hi = np.max([v[1] for b, v in bone_boxes.items() if head_bone(b)], axis=0)
    R = char.rotations["head"] @ ref.rotations["head"].T
    pivot = char.heads["head"]
    ears = np.union1d(regions.get("ear_l", np.zeros(0, np.int64)), regions.get("ear_r", np.zeros(0, np.int64)))
    sel = np.setdiff1d(regions["head"], ears)
    local = (char.vertices[sel] - pivot) @ R  # the head upright (R's inverse)
    hlo, hhi = local.min(axis=0), local.max(axis=0)
    sx = (hhi[0] - hlo[0] - 2 * SIDE_MM) / max(hi[0] - lo[0], 1e-6)
    sy = (hhi[1] - hlo[1] - SCALP_MM - CHIN_MM) / max(hi[1] - lo[1], 1e-6)
    sz = float(np.sqrt(sx * sy))
    S = np.diag([sx, sy, sz])
    # the skull's back on the scalp's back, its top under the scalp, centred across
    target = np.array([0.5 * (hlo[0] + hhi[0]), hhi[1] - SCALP_MM, hlo[2] + SCALP_MM])
    anchor = np.array([0.5 * (lo[0] + hi[0]), hi[1], lo[2]])
    soft = np.array([sx, sz])
    return Map(anchor, pivot + R @ target, R @ S, soft, R)


def bone_map(maps: dict[str, Any], bone: str, P: np.ndarray, neck_pivot: np.ndarray | None = None) -> np.ndarray:
    """A bone's points carried into the character (its group's bone map; a cervical vertebra or the hyoid blends the thorax's
    and the head's maps by NECK)."""
    if bone in maps["neck"]:
        w = maps["neck"][bone]
        return (1.0 - w) * maps["groups"]["thorax"][0](P) + w * maps["groups"]["head"][0](P)
    g = maps["bone"].get(bone)
    if g is None:
        raise KeyError(f"The bone {bone!r} has no group.")
    return maps["groups"][g][0](P)


def blend(maps: dict[str, Any], tree, vertex_bone: np.ndarray, bone_names: tuple[str, ...], P: np.ndarray,
          k: int = BLEND_K, width: float = BLEND_MM) -> tuple[np.ndarray, np.ndarray]:
    """Fibre points carried by their nearby bones' soft maps: (points (n, 3), soft girth (n,): the blended mean scale across).
    `tree` is a cKDTree of the reference bones' vertices, `vertex_bone` their bone index."""
    P = np.asarray(P, np.float64)
    d, idx = tree.query(P, k=k)
    d = np.atleast_2d(d)
    idx = np.atleast_2d(idx)
    names = np.array(bone_names, dtype=object)
    w = np.exp(-((d - d[:, :1]) / width) ** 2)
    out = np.zeros_like(P)
    soft = np.zeros(len(P))
    total = np.zeros(len(P))
    keys = names[vertex_bone[idx]]
    for key in np.unique(keys):
        m = keys == key
        wk = (w * m).sum(axis=1)
        rows = np.nonzero(wk > 0)[0]
        if not len(rows):
            continue
        q = P[rows]
        if key in maps["neck"]:
            a = maps["neck"][key]
            gt, gh = maps["groups"]["thorax"][1], maps["groups"]["head"][1]
            mapped = (1 - a) * gt(q) + a * gh(q)
            s = (1 - a) * gt.soft.mean() + a * gh.soft.mean()
        else:
            gm = maps["groups"][maps["bone"][key]][1]
            mapped = gm(q)
            s = gm.soft.mean()
        out[rows] += wk[rows, None] * mapped
        soft[rows] += wk[rows] * s
        total[rows] += wk[rows]
    total = np.maximum(total, 1e-12)
    return out / total[:, None], soft / total


SETTLE_ROUNDS = 16  # of each of the solve's two passes, at most
SETTLE_DAMPING = (0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)  # tried in turn until a step lowers the cost
SETTLE_DONE = 1e-5  # a round that gains less than this share of the cost ends the pass
SETTLE_REACH = 0.011  # the farthest a group is shifted from its joints, as a share of the body's height (19 mm at 1.75 m)
SETTLE_REACH_OWN = 0.75  # and of the group's own width across its axis (a finger's bone stays in its finger)


def reach_of(points: np.ndarray, frame: np.ndarray | None, height: float) -> float:
    """How far `settle` may shift a group of bone points (mm): SETTLE_REACH of the body's height, and never more than
    SETTLE_REACH_OWN of the group's own larger width across its axis."""
    E = frame if frame is not None else np.eye(3)
    across = np.ptp(np.asarray(points, np.float64) @ E[:, 1:], axis=0)
    return float(min(SETTLE_REACH * height, SETTLE_REACH_OWN * float(across.max())))
SETTLE_MARGIN = 1.0  # mm past the cover a settled bone aims for
SETTLE_SAMPLES = 6000
SCALE_COST = 400.0  # mm² of residual a 1.0 change of scale costs (a 5 % thinning costs 1 mm²)
SHIFT_COST = 0.02  # per mm² of shift
SCALE_RANGE = (0.6, 1.05)
SETTLE_STEP_MM = 15.0  # the longest shift of one round
AXIAL_COST = 2.0  # per mm² of shift along a segment (a bone keeps to its joints)
ANCHOR_WEIGHT = 8.0  # residual per mm an anchor is off
TURN_COST = 3000.0  # per rad² (a 5 degree turn costs 2.3 mm²)


def rotation(w: np.ndarray) -> np.ndarray:
    """The rotation of the rotation vector w (radians)."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def settle(points: np.ndarray, surface, cover: float, frame: np.ndarray | None, lock_shift: tuple[int, ...] = (0,),
           lock_scale: tuple[int, ...] = (0,), turn: tuple[int, ...] = (), pivot: np.ndarray | None = None,
           depth: np.ndarray | None = None, spheres: list[tuple[np.ndarray, float]] = (),
           anchors: list[tuple[np.ndarray, np.ndarray]] = (), reach: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """The shift, the scale along `frame`'s axes and a small turn about the frame axes in `turn`, about `pivot` (default the points' centre),
    that bring a group's bone points `cover` inside the closed `surface` (flesh_fill.Surface) at the least cost (Gauss-Newton on
    the points short of cover; shifts cheap, turns and scales dear; two passes, the place at the group's own size first, then
    the size with it, so the two sides of a body settle alike). A shift along a frame axis in `lock_shift` costs AXIAL_COST
    and the scale along an axis in `lock_scale` is kept: a limb's first axis is the segment between its joints (its length
    stays, the bone keeps to its joints), and a midline group keeps to the midline (its lateral axis locked too). `depth` (per
    point, mm) replaces `cover` where a region needs more soft tissue over its bone (the lips over the teeth); `spheres`
    (centre, radius) are kept out of (the eyeballs); `anchors` (a point of the group, where it should be) pull with
    ANCHOR_WEIGHT per mm (the orbits' centres to the eyeballs'). `reach` (mm) is the farthest the group may be shifted: a group too
    large for its place is made smaller there, never moved to where there is room (a shoulder blade into the chest). Returns (pivot, scale (3,), shift (3,), turn (3, 3), {"before", "after":
    the worst point's signed distance less its depth, mm; "spheres": the deepest point inside a sphere, mm})."""
    P = np.asarray(points, np.float64)
    need = np.full(len(P), float(cover)) if depth is None else np.asarray(depth, np.float64)
    if len(P) > SETTLE_SAMPLES:
        pick = np.linspace(0, len(P) - 1, SETTLE_SAMPLES).astype(np.int64)
        P, need = P[pick], need[pick]
    E = frame if frame is not None else np.eye(3)
    c = P.mean(axis=0) if pivot is None else np.asarray(pivot, np.float64)
    rel = (P - c) @ E  # coordinates along the frame
    x = np.zeros(9)  # shift (3), scale - 1 (3), turn (3)
    goal = -(need + SETTLE_MARGIN)
    before = float((surface.sd(P) + need).max())
    balls = [(np.asarray(cs, np.float64), float(rs) + SETTLE_MARGIN) for cs, rs in spheres]

    def inside_balls(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per point the depth inside the deepest sphere (<= 0 outside all) and its outward direction."""
        r = np.zeros(len(Q))
        u = np.zeros_like(Q)
        for cs, rs in balls:
            d = Q - cs
            n = np.linalg.norm(d, axis=1)
            k = rs - n
            take = k > r
            r[take] = k[take]
            u[take] = d[take] / np.maximum(n[take, None], 1e-9)
        return r, u
    shift_w = np.array([AXIAL_COST if k in lock_shift else SHIFT_COST for k in range(3)])
    T = E @ np.diag(shift_w) @ E.T  # the shift's cost in world axes
    lo = np.array([0.0 if k in lock_scale else SCALE_RANGE[0] - 1.0 for k in range(3)])
    hi = np.array([0.0 if k in lock_scale else SCALE_RANGE[1] - 1.0 for k in range(3)])
    prior = np.zeros((9, 9))
    prior[:3, :3] = T
    prior[3:6, 3:6] = np.eye(3) * SCALE_COST
    prior[6:, 6:] = np.eye(3) * TURN_COST

    def place(x_: np.ndarray, rows=slice(None)) -> np.ndarray:
        return c + (rel[rows] * (1.0 + x_[3:6])) @ E.T @ rotation(x_[6:]).T + x_[:3]

    A_rel = np.array([(np.asarray(a, np.float64) - c) @ E for a, _ in anchors]).reshape(-1, 3)
    A_goal = np.array([np.asarray(g, np.float64) for _, g in anchors]).reshape(-1, 3)

    def anchored(x_: np.ndarray) -> np.ndarray:
        return c + (A_rel * (1.0 + x_[3:6])) @ E.T @ rotation(x_[6:]).T + x_[:3]

    def cost(x_: np.ndarray) -> tuple[float, np.ndarray]:
        Q_ = place(x_)
        sd_ = surface.sd(Q_)
        r_ = np.maximum(sd_ - goal, 0.0)
        b_ = inside_balls(Q_)[0] if balls else np.zeros(len(Q_))
        a_ = ANCHOR_WEIGHT * (anchored(x_) - A_goal) if len(A_goal) else np.zeros(0)
        return float((r_ ** 2).sum() + (np.maximum(b_, 0.0) ** 2).sum() + (a_ ** 2).sum() + x_ @ prior @ x_), sd_

    def solve(x: np.ndarray, sized: bool) -> np.ndarray:
        """Gauss-Newton rounds from `x` (the scale moving only with `sized`): a scale at its bound that the slope pushes past
        stays there for the round, and a step that does not lower the cost is damped (Levenberg-Marquardt) until one does."""
        now, sd = cost(x)
        for _ in range(SETTLE_ROUNDS):
            act = np.nonzero(sd > goal)[0]
            ball_r, ball_u = inside_balls(place(x)) if balls else (np.zeros(len(P)), np.zeros_like(P))
            inb = np.nonzero(ball_r > 0)[0]
            if not len(act) and not len(inb) and not len(A_goal):
                break
            rows = np.concatenate([act, inb])
            Q = place(x, rows)
            n = np.zeros((len(rows), 3))
            if len(act):
                n[:len(act)] = surface.closest(Q[:len(act)])[1]
            n[len(act):] = -ball_u[inb]  # the residual grows toward the sphere's centre
            r = np.concatenate([sd[act] - goal[act], ball_r[inb]])
            rel_rows = rel[rows]
            Jw = np.cross(Q - c, n)  # d sd / d (world turn vector)
            J = np.concatenate([n, (n @ rotation(x[6:]) @ E) * rel_rows, Jw], axis=1)
            if len(A_goal):  # each anchor's three coordinates as residuals
                QA = anchored(x)
                RE = rotation(x[6:]) @ E
                for q, ar, g in zip(QA, A_rel, A_goal):
                    for k in range(3):
                        e = np.eye(3)[k]
                        row = ANCHOR_WEIGHT * np.concatenate([e, (e @ RE) * ar, np.cross(q - c, e)])
                        J = np.vstack([J, row])
                        r = np.append(r, ANCHOR_WEIGHT * (q[k] - g[k]))
            allowed = E[:, list(turn)] if turn else np.zeros((3, 0))
            J[:, 6:] = (J[:, 6:] @ allowed) @ allowed.T  # only turns about the allowed axes
            H = J.T @ J + prior
            g = J.T @ r + prior @ x
            free = np.ones(9, bool)
            free[3:6] = sized & ~(((x[3:6] <= lo + 1e-9) & (g[3:6] >= 0)) | ((x[3:6] >= hi - 1e-9) & (g[3:6] <= 0)))
            Hf = H[np.ix_(free, free)]
            for damp in SETTLE_DAMPING:
                step = np.zeros(9)
                step[free] = -np.linalg.solve(Hf + damp * np.diag(np.diag(Hf)), g[free])
                step[6:] = allowed @ (allowed.T @ step[6:])
                step[:3] *= min(1.0, SETTLE_STEP_MM / max(float(np.linalg.norm(step[:3])), 1e-9))
                x_try = x + step
                x_try[3:6] = np.clip(x_try[3:6], lo, hi)
                far = float(np.linalg.norm(x_try[:3]))
                if reach is not None and far > reach:
                    x_try[:3] *= reach / far
                got, sd_try = cost(x_try)
                if got < now:
                    break
            else:
                break
            gain = now - got
            x, now, sd = x_try, got, sd_try
            if gain < SETTLE_DONE * max(now, 1.0):
                break
        return x

    # first the place (where the group lies deepest at its own size), then the size, only as far as the place leaves it short:
    # solved together from the start, a thin limb's bone is first shrunk onto its axis and may never find its way back
    x = solve(solve(x, False), True)
    sd = cost(x)[1]
    final = place(x)
    rep = {"before": round(before, 2), "after": round(float((sd + need).max()), 2)}
    if balls:
        rep["spheres"] = round(float(inside_balls(final)[0].max()), 2)
    if len(A_goal):
        rep["anchorsMm"] = [round(float(x_), 1) for x_ in np.linalg.norm(anchored(x) - A_goal, axis=1)]
    return c, 1.0 + x[3:6], x[:3], rotation(x[6:]), rep


TRUNK_BIN_MM = 20.0
MIDLINE_MM = 22.0
BACK_MM = 10.0  # skin over the spinous processes and the sacrum
FRONT_MM = 12.0  # over the sternum and the pubic symphysis
SIDE_MM = 18.0  # over the ribs' and the iliac crests' widest points (fat and the flank's muscles)
DEPTH_RANGE = (0.5, 1.3)
WIDTH_RANGE = (0.6, 1.0)


def trunk_fit(bone: np.ndarray, torso: np.ndarray, width: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """The depth and width of an axial group (its bone points, mm) fitted to the torso's skin (its vertices) level by level:
    in 20 mm bands of height, the bones' back on the midline to BACK_MM under the skin's back, their front (where the band
    holds a sternum or a pubis: the bones span more than 100 mm there) to FRONT_MM under the skin's front, and their widest
    point to SIDE_MM inside the torso's (with `width`; the pelvis keeps the hip joints' spread); least squares of one scale and shift in depth (z) and one width scale about x = 0.
    Returns (scale (3,), shift (3,), report)."""
    y0, y1 = bone[:, 1].min(), bone[:, 1].max()
    back, front, wide = [], [], []
    for lo in np.arange(y0, y1, TRUNK_BIN_MM):
        b = bone[(bone[:, 1] >= lo) & (bone[:, 1] < lo + TRUNK_BIN_MM)]
        k = torso[(torso[:, 1] >= lo) & (torso[:, 1] < lo + TRUNK_BIN_MM)]
        bm = b[np.abs(b[:, 0]) < MIDLINE_MM]
        km = k[np.abs(k[:, 0]) < MIDLINE_MM]
        if len(bm) >= 4 and len(km) >= 3:
            back.append((bm[:, 2].min(), km[:, 2].min() + BACK_MM))
            if bm[:, 2].max() - bm[:, 2].min() > 100.0:
                front.append((bm[:, 2].max(), km[:, 2].max() - FRONT_MM))
        if len(b) >= 4 and len(k) >= 3:
            wide.append((np.abs(b[:, 0]).max(), np.abs(k[:, 0]).max() - SIDE_MM))
    scale, shift = np.ones(3), np.zeros(3)
    rep: dict = {"bands": len(back), "frontBands": len(front)}
    if back:
        pairs = np.array(back + front)
        if len(front) >= 3:
            A = np.stack([pairs[:, 0], np.ones(len(pairs))], axis=1)
            a, b = np.linalg.lstsq(A, pairs[:, 1], rcond=None)[0]
            a = float(np.clip(a, *DEPTH_RANGE))
            b = float(np.mean(pairs[:, 1] - a * pairs[:, 0]))
        else:
            a, b = 1.0, float(np.mean(pairs[:, 1] - pairs[:, 0]))
        scale[2], shift[2] = a, b
    if wide and width:
        w = np.array(wide)
        scale[0] = float(np.clip(np.median(w[:, 1] / np.maximum(w[:, 0], 1e-6)), *WIDTH_RANGE))
    rep["depthScale"], rep["depthShiftMm"], rep["widthScale"] = round(scale[2], 3), round(shift[2], 1), round(scale[0], 3)
    return scale, shift, rep
