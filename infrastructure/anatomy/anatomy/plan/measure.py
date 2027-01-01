"""Skeleton measurements of a built body against population norms (docs/design.md §6 step 11, spec/skeleton.md §4).

`measure_skeleton(plan, res, skel, bones=None)` returns the skeleton part of `measurements.json` (schema
`aistudio.body-measurements/1`): rows {id, label, value_mm, norm: {mean, sd, src} | None, z}. Heights are world y above the
floor (y = 0) of the skeleton's pose; breadths are distances between left and right landmarks; lengths come from joint
centres, landmarks or the bone's resolved `max_length`. ANSUR II norms are population means and SDs by sex (z against
them); a Winter segment row's norm is its fraction of this body's stature (no SD, no z). Heights are bony; the breadths and
the length ANSUR takes between skin points add the soft tissue over the bony points (`SKIN_OVER`: the plan's acromion and
crest tissue, the T-Table depths at zygion, glabella and opisthocranion), so they compare like with like. Landmarks are looked up by name on the left bone (the first of several names a
region may use); a missing one gives a row with `warning` and no value, never a failure.

`measure_body(body, targets, tissue)` returns the grown body's rows in the app's schema (`id`, `label`, `group`, `value`,
`unit`, `norm` {mean, sd, src}, `z`, and `target` {value, src, pinned} where the build knows one): tape girths, breadths
and depths (anatomy/plan/girths.py) against ANSUR II young adults of the body's sex (derived/ansur.json), and the body's
composition: volume (L), density against Siri's from the body-fat dial, mass by tissue (bone, muscle, organs, breasts,
subcutaneous fat, visceral fat, skin, and what no layer models, so the rows add up to the mass dial), the body-fat % the
tissues add up to, muscle as a share of mass against Janssen 2000 (skeletal muscle 30.6 % of body mass in women, 38.4 % in
men, all ages; the share here counts every muscle built) and one leg's muscle volume against Handsfield 2014
(V = 47·m·h + 1285 cm³ per leg, m kg, h m).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from . import frames
from .resolve import Resolved
from .schema import Plan
from .skeleton import Skeleton

SCHEMA = "aistudio.body-measurements/1"
ANSUR = "ANSUR II 2012, NATICK/TR-15/007 (spec/skeleton.md §4.1)"
WINTER = "Drillis & Contini in Winter Fig. 4.1 (spec/skeleton.md §4.2)"

# mm: (F mean, F sd), (M mean, M sd), source
NORMS: dict[str, tuple[tuple[float, float], tuple[float, float], str]] = {
    "stature": ((1628.5, 64.2), (1756.2, 68.6), ANSUR),
    "acromial_height": ((1335.1, 58.1), (1440.7, 63.3), ANSUR),
    "trochanterion_height": ((845.4, 44.7), (900.9, 49.2), ANSUR),
    "lateral_femoral_epicondyle_height": ((465.9, 27.1), (491.7, 26.6), ANSUR),
    "tibial_height": ((437.8, 25.0), (468.2, 26.6), ANSUR),
    "lateral_malleolus_height": ((62.7, 5.1), (72.9, 5.7), ANSUR),
    "biacromial_breadth": ((365.3, 18.3), (415.7, 19.2), ANSUR),
    "bicristal_breadth": ((273.3, 22.3), (275.4, 17.5), ANSUR),
    "bizygomatic_breadth": ((133.8, 5.6), (142.6, 6.2), ANSUR),
    "head_length": ((189.8, 7.4), (199.5, 7.0), ANSUR),
    "acromion_radiale_length": ((311.2, 17.2), (335.2, 17.5), ANSUR),
    "radiale_stylion_length": ((241.3, 15.2), (267.9, 15.4), ANSUR),
    "hand_length": ((181.1, 10.1), (193.3, 9.9), ANSUR),
    "foot_length": ((246.3, 12.4), (271.2, 13.1), ANSUR),
    "femur_length": ((406.9, 21.0), (447.9, 21.1), "Japanese cadavers n 150 + 150, PMC9902306 (spec/skeleton.md §5)"),
    "ulna_length": ((250.2, 14.5), (272.2, 15.6), "Croatian samples, PMC5470124 (spec/skeleton.md §5)"),
    "clavicle_length": ((139.0, 0.0), (154.0, 0.0), "Milan collection n 200 + 200, PMC12808299 (spec/skeleton.md §5)"),
}
# fractions of stature (Winter)
FRACTIONS = {"hip_centre_height": 0.530, "knee_centre_height": 0.285, "ankle_centre_height": 0.039, "upper_arm_length": 0.186,
             "forearm_length": 0.146, "hand_segment_length": 0.108, "thigh_length": 0.245, "shank_length": 0.246,
             "head_height": 0.130}

# landmark names regions may use, first match wins
ACROMION = ("acromion", "acromiale", "acromion_tip", "acromion_lateral")
TROCHANTER = ("trochanterion", "greater_trochanter", "greater_trochanter_tip", "trochanter_major")
EPICONDYLE = ("lateral_epicondyle", "epicondyle_lateral")
TIBIALE = ("tibiale", "tibiale_mediale", "medial_condyle", "plateau_medial")
MALLEOLUS = ("lateral_malleolus", "malleolus_lateral", "malleolus", "sphyrion_fibulare")
CREST = ("iliac_tubercle", "iliac_crest_lateral", "crest_lateral", "iliocristale", "iliac_crest_top")  # bicristal breadth is the crests' widest span
RADIALE = ("radiale", "radial_head_top", "head_top")
STYLION = ("stylion", "radial_styloid", "styloid")
TIP = ("tip", "dactylion", "apex")


# mm a row adds to its bony value: the soft tissue over both its ends (a plan value name × 2, or a number)
SKIN_OVER: dict[str, tuple[str | float, str]] = {
    "biacromial_breadth": ("scapula.acromion_skin", "2 × scapula.acromion_skin over the acromia"),
    "bicristal_breadth": ("pelvis.crest_soft_tissue", "2 × pelvis.crest_soft_tissue over the crests"),
    "bizygomatic_breadth": (7.5, "2 × 7.5 mm, T-Table zygion"),
    "head_length": (5.75, "5.5 mm glabella + 6.0 mm opisthocranion, T-Table"),
}


def _norm(rid: str, sex: str, stature: float) -> dict[str, Any] | None:
    if rid in NORMS:
        f, m, src = NORMS[rid]
        mean, sd = f if sex == "F" else m
        return {"mean": mean, "sd": sd, "src": src}
    if rid in FRACTIONS:
        return {"mean": FRACTIONS[rid] * stature, "sd": None, "src": WINTER, "fraction": FRACTIONS[rid]}
    return None


class _Look:
    def __init__(self, plan: Plan, skel: Skeleton):
        self.plan, self.skel = plan, skel

    def inst(self, base: str, side: str | None) -> str | None:
        for b in ([f"{base}_{side}"] if side else []) + [base]:
            if b in self.skel.bones:
                return b
        return None

    def point(self, base: str, names: tuple[str, ...], side: str | None = "L") -> tuple[torch.Tensor | None, str]:
        """World position of the first landmark (or anchor) of `names` on a bone, and what was looked for."""
        b = self.inst(base, side)
        want = f"{base}{'_' + side if side else ''}.{'|'.join(names)}"
        if b is None:
            return None, want
        anchors = self.plan.get("bones", b).get("anchors") or {}
        for n in names:
            if n in self.skel.landmarks.get(b, {}) or n in anchors:
                return self.skel.landmark(f"{b}.{n}"), want
        return None, want

    def centre(self, joint: str) -> tuple[torch.Tensor | None, str]:
        return (self.skel.joints[joint][:3, 3] if joint in self.skel.joints else None), f"joint {joint}"


def measure_skeleton(plan: Plan, res: Resolved, skel: Skeleton, bones: dict[str, Any] | None = None) -> dict[str, Any]:
    """{schema, sex, skeleton: {rows, warnings}} for the skeleton's pose."""
    for b, bone in (bones or {}).items():
        if b not in skel.landmarks:
            side_r = plan.get("bones", b).get("side") == "R"
            skel.landmarks[b] = {k: (frames.mirror_point(v) if side_r else v).to(frames.DTYPE) for k, v in bone.shape.landmarks.items()}
    look = _Look(plan, skel)
    rows: list[dict[str, Any]] = []
    root = plan.species.get("root", {})
    stature = None

    def add(rid: str, label: str, value, missing: str | None = None, note: str | None = None):
        nonlocal stature
        v = None if value is None else float(value)
        if v is not None and rid in SKIN_OVER:
            over, why = SKIN_OVER[rid]
            per = float(res.ns[over]) if isinstance(over, str) and over in res.ns else (0.0 if isinstance(over, str) else over)
            v += 2.0 * per
            note = f"bony + {2.0 * per:g} mm soft tissue ({why})" + (f"; {note}" if note else "")
        if rid == "stature" and v is not None:
            stature = v
        norm = _norm(rid, res.sex, stature if stature is not None else res.f("stature"))
        z = (v - norm["mean"]) / norm["sd"] if v is not None and norm and norm.get("sd") else None
        row = {"id": rid, "label": label, "value_mm": v, "norm": norm, "z": z}
        if v is None:
            row["warning"] = f"missing {missing}"
        if note:
            row["note"] = note
        rows.append(row)

    # stature: the top landmark plus the scalp
    top = root.get("top", "skull.vertex")
    bone, _, name = top.partition(".")
    p, want = look.point(bone, (name,), side=None)
    add("stature", "Stature", None if p is None else p[1] + float(res.value(root.get("scalp", 0.0))), want)

    def height(rid, label, base, names):
        p, want = look.point(base, names)
        add(rid, label, None if p is None else p[1], want)

    height("acromial_height", "Acromial height", "scapula", ACROMION)
    height("trochanterion_height", "Trochanterion height", "femur", TROCHANTER)
    height("lateral_femoral_epicondyle_height", "Lateral femoral epicondyle height", "femur", EPICONDYLE)
    height("tibial_height", "Tibial height", "tibia", TIBIALE)
    height("lateral_malleolus_height", "Lateral malleolus height", "fibula", MALLEOLUS)
    for rid, label, joint in (("hip_centre_height", "Hip joint centre height", "hip_L"),
                              ("knee_centre_height", "Knee joint centre height", "knee_L"),
                              ("ankle_centre_height", "Ankle joint centre height", "ankle_L")):
        p, want = look.centre(joint)
        add(rid, label, None if p is None else p[1], want)

    for b, label in (("humerus", "Humerus"), ("radius", "Radius"), ("ulna", "Ulna"), ("femur", "Femur"), ("tibia", "Tibia"),
                     ("fibula", "Fibula"), ("clavicle", "Clavicle")):
        key = f"{b}.max_length"
        add(f"{b}_length", f"{label} maximum length", res.ns.get(key), key, note="the bone's resolved max_length")

    def dist(a, b):
        return None if a is None or b is None else torch.linalg.norm(a - b)

    def breadth(rid, label, base, names):
        (l, wl), (r, wr) = look.point(base, names, "L"), look.point(base, names, "R")
        add(rid, label, None if l is None or r is None else (l[0] - r[0]).abs(), wl if l is None else wr)

    breadth("biacromial_breadth", "Biacromial breadth", "scapula", ACROMION)
    breadth("bicristal_breadth", "Bicristal breadth", "hip_bone", CREST)
    (hl, _), (hr, _) = look.centre("hip_L"), look.centre("hip_R")
    add("hip_joint_width", "Hip joint centre width", dist(hl, hr), "joints hip_L, hip_R")

    skull = look.inst("skull", None)

    def skull_half(rid, label, names, dim=None):
        p, want = look.point("skull", names, side=None)
        if p is not None:
            add(rid, label, 2 * frames.apply(frames.inverse(skel.bones[skull]), p)[0].abs(), want)
        elif dim and dim in res.ns:
            add(rid, label, res.ns[dim], want, note=f"from {dim} (no landmark {want})")
        else:
            add(rid, label, None, want)

    skull_half("bizygomatic_breadth", "Bizygomatic breadth", ("zygion",))
    g, wg = look.point("skull", ("glabella",), side=None)
    o, wo = look.point("skull", ("opisthocranion",), side=None)
    add("head_length", "Head length", dist(g, o), wg if g is None else wo)
    skull_half("head_breadth", "Head breadth", ("euryon",), dim="skull.XCB")

    def between(rid, label, a, b):
        (pa, wa), (pb, wb) = a, b
        add(rid, label, dist(pa, pb), wa if pa is None else wb)

    acromion, radiale = look.point("scapula", ACROMION), look.point("radius", RADIALE)
    between("acromion_radiale_length", "Acromion–radiale length", acromion, radiale)
    between("radiale_stylion_length", "Radiale–stylion length", radiale, look.point("radius", STYLION))
    between("upper_arm_length", "Upper arm (shoulder–elbow centres)", look.centre("glenohumeral_L"), look.centre("humeroulnar_L"))
    between("forearm_length", "Forearm (elbow–wrist centres)", look.centre("humeroulnar_L"), look.centre("wrist_L"))
    between("hand_segment_length", "Hand (wrist centre–fingertip)", look.centre("wrist_L"), look.point("finger3_distal", TIP))
    between("thigh_length", "Thigh (hip–knee centres)", look.centre("hip_L"), look.centre("knee_L"))
    between("shank_length", "Shank (knee–ankle centres)", look.centre("knee_L"), look.centre("ankle_L"))
    vertex = look.point(bone, (name,), side=None)
    menton = look.point("mandible", ("menton", "gnathion"), side=None)
    if vertex[0] is not None and menton[0] is not None:
        add("head_height", "Head height (vertex–menton)", vertex[0][1] - menton[0][1])
    else:
        add("head_height", "Head height (vertex–menton)", None, vertex[1] if vertex[0] is None else menton[1])
    for rid, label, key in (("hand_length", "Hand length", "hand.length"), ("foot_length", "Foot length", "foot.length")):
        add(rid, label, res.ns.get(key), key, note=f"the resolved {key}")

    warnings = sum(1 for r in rows if "warning" in r)
    return {"schema": SCHEMA, "sex": res.sex, "skeleton": {"rows": rows, "warnings": warnings}}



# ------------------------------------------------------------------------------------------------------ the grown body

ANSUR_YOUNG = "ANSUR II 2012 (NATICK/TR-15/007), ages 18-25"
JANSSEN = "Janssen 2000, J Appl Physiol 89:81 (skeletal muscle share of body mass, all ages)"
HANDSFIELD = "Handsfield 2014, J Biomech 47:631 (V per leg = 47·m·h + 1285 cm³)"
SIRI = "Siri 1961 (density = 495 / (body fat % + 450) g/cm³)"
JANSSEN_SHARE = {"F": 30.6, "M": 38.4}  # % of body mass
VISCERAL_TAG, BREAST_TAG = "visceral_fat", "breast"
FAT_DENSITY = 0.92  # g/cm³ (spec/soft-tissue.md §5)

# row id: (label, ANSUR column or None, dial that pins it); the girth/breadth/depth value comes from girths.body_girths
LEVELS: dict[str, tuple[str, str | None, str | None]] = {
    "bust_girth": ("Bust girth", "chestcircumference", "bust_cm"),
    "underbust_girth": ("Underbust girth", None, "underbust_cm"),
    "waist_girth": ("Natural waist girth", None, "waist_cm"),
    "navel_waist_girth": ("Navel waist girth", "waistcircumference", "navel_waist_cm"),
    "hip_girth": ("Hip girth", "buttockcircumference", "hip_cm"),
    "thigh_girth": ("Thigh girth", "thighcircumference", "thigh_cm"),
    "lower_thigh_girth": ("Lower thigh girth", "lowerthighcircumference", "lower_thigh_cm"),
    "knee_girth": ("Knee girth", None, "knee_cm"),
    "calf_girth": ("Calf girth", "calfcircumference", "calf_cm"),
    "ankle_girth": ("Ankle girth", "anklecircumference", "ankle_cm"),
    "upper_arm_girth": ("Upper arm girth", "bicepscircumferenceflexed", "upper_arm_cm"),  # ANSUR's is flexed; the body is relaxed
    "forearm_girth": ("Forearm girth", "forearmcircumferenceflexed", "forearm_cm"),
    "wrist_girth": ("Wrist girth", "wristcircumference", "wrist_cm"),
    "neck_girth": ("Neck girth", "neckcircumference", "neck_cm"),
    "shoulder_breadth": ("Shoulder breadth (bideltoid)", "bideltoidbreadth", "shoulder_breadth_cm"),
    "hip_breadth": ("Hip breadth", "hipbreadth", "hip_breadth_cm"),
    "chest_depth": ("Chest depth", "chestdepth", "chest_depth_cm"),
    "waist_depth": ("Waist depth", "waistdepth", "waist_depth_cm"),
    "buttock_depth": ("Buttock depth", "buttockdepth", "buttock_depth_cm"),
}


@lru_cache(maxsize=8)
def _ansur(path: str) -> dict[str, Any]:
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else {}


def ansur_young(plan: Plan, sex: str) -> dict[str, tuple[float, float]]:
    """{ANSUR column: (mean, sd)} of young adults of `sex` from the plan's derived/ansur.json (empty without it)."""
    doc = _ansur(str(plan.folder / "derived" / "ansur.json"))
    cols = (doc.get("sexes") or {}).get(sex, {}).get("measures") or {}
    return {k: (float(v["young"]["mean"]), float(v["young"]["sd"])) for k, v in cols.items() if v.get("young")}


def targets_from_dials(dials: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The dials that pin a level (`bust_cm` ...) as targets {row id: {value mm, src, pinned: True}}."""
    return {rid: {"value": float(dials[dial]) * 10.0, "src": f"dial {dial}", "pinned": True}
            for rid, (_, _, dial) in LEVELS.items() if dial and dials.get(dial) is not None}


def _row(rid: str, label: str, group: str, value: float | None, unit: str, norm: dict[str, Any] | None = None,
         target: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"id": rid, "label": label, "group": group, "value": None if value is None else float(value), "unit": unit}
    if norm is not None:
        row["norm"] = norm
        if value is not None and norm.get("sd"):
            row["z"] = (float(value) - norm["mean"]) / norm["sd"]
    if target is not None:
        row["target"] = {"value": float(target["value"]), "src": str(target.get("src", "")), "pinned": bool(target.get("pinned", False))}
    row.update({k: v for k, v in extra.items() if v is not None})
    return row


def girth_rows(found: dict[str, dict[str, Any]], norms: dict[str, tuple[float, float]],
               targets: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Rows for `girths.body_girths` output: the value, its ANSUR young norm and z, and the build's target. A girth's row is
    named after its dial (`bust_cm` → `bust_circumference`, group `circumference`), as the app reads the auto dials."""
    rows = []
    for rid, got in found.items():
        label, column, dial = LEVELS[rid]
        norm = None
        if column in norms:
            mean, sd = norms[column]
            norm = {"mean": mean, "sd": sd, "src": f"{ANSUR_YOUNG}, {column}"}
        kind, out = got["kind"], rid
        if kind == "girth" and dial:
            kind, out = "circumference", f"{dial.removesuffix('_cm')}_circumference"
        rows.append(_row(out, label, kind, got["mm"], "mm", norm, (targets or {}).get(rid),
                         height_mm=got.get("height_mm"), at=got.get("at")))
    return rows


def siri_density(bodyfat_percent: float) -> float:
    """Body density (kg/L) at a body-fat % (Siri 1961)."""
    return 495.0 / (bodyfat_percent + 450.0)


def handsfield_leg_cm3(mass_kg: float, height_m: float) -> float:
    """Muscle volume of one leg (cm³) of a young adult (Handsfield 2014)."""
    return 47.0 * mass_kg * height_m + 1285.0


def composition_rows(tissue: dict[str, Any], mass_kg: float, sex: str, bodyfat: float, groups: dict[str, str],
                     breast_fat_kg: float = 0.0, targets: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Volume, density, mass by tissue and the body-fat % from `body.tissue_masses` output. `groups` names each volume's
    group (organ | breast | visceral_fat). The organ mass is the volume layer less the breasts and the visceral fat, and
    `unmodelled_mass` the mass dial less every tissue, so the tissue rows add up to `mass_kg`."""
    layers = tissue["layers"]
    vols = tissue.get("volumes") or {}

    def kg(layer: str) -> float:
        return float(layers[layer]["mass_kg"]) if layer in layers else 0.0

    def group_kg(name: str) -> float:
        return sum(float(v["mass_kg"]) for k, v in vols.items() if groups.get(k) == name)

    visceral, breast = group_kg("visceral_fat"), group_kg("breast")
    parts = {"bone_mass": ("Bone mass", kg("bone")), "muscle_mass": ("Muscle mass", kg("muscle")),
             "organ_mass": ("Organ mass", kg("volume") - visceral - breast), "breast_mass": ("Breast mass", breast),
             "subcutaneous_fat_mass": ("Subcutaneous fat mass", kg("fat")), "visceral_fat_mass": ("Visceral fat mass", visceral),
             "skin_mass": ("Skin mass", kg("skin"))}
    modelled = sum(v for _, v in parts.values())
    t = targets or {}
    rows = [_row(rid, label, "tissue", v, "kg") for rid, (label, v) in parts.items()]
    rows.append(_row("unmodelled_mass", "Mass no layer models", "tissue", mass_kg - modelled, "kg"))
    rows.append(_row("total_mass", "Body mass", "tissue", mass_kg, "kg", target=t.get("total_mass", {"value": mass_kg, "src": "dial mass", "pinned": True})))
    litres = sum(float(l["volume_cm3"]) for l in layers.values()) / 1000.0
    if litres > 0:
        d = siri_density(bodyfat)
        rows.append(_row("body_volume", "Body volume", "composition", litres, "L",
                         target={"value": mass_kg / d, "src": f"mass dial / Siri density at {bodyfat:g} % body fat", "pinned": False}))
        rows.append(_row("body_density", "Body density", "composition", modelled / litres, "kg/L",
                         target={"value": d, "src": SIRI, "pinned": False}))
    fat_kg = parts["subcutaneous_fat_mass"][1] + visceral + breast_fat_kg
    rows.append(_row("bodyfat_percent", "Body fat", "composition", 100.0 * fat_kg / mass_kg, "%",
                     target={"value": bodyfat, "src": "dial bodyfat", "pinned": True}))
    rows.append(_row("muscle_share", "Muscle share of body mass", "composition", 100.0 * parts["muscle_mass"][1] / mass_kg, "%",
                     {"mean": JANSSEN_SHARE[sex], "sd": None, "src": JANSSEN}))
    return rows


def _volume_groups(body) -> tuple[dict[str, str], float]:
    groups = {k: ("visceral_fat" if VISCERAL_TAG in v.tags else "breast" if BREAST_TAG in v.tags else "organ")
              for k, v in body.volumes.items()}
    breast_fat = sum(float(v.meta["fat_ml"]) * FAT_DENSITY / 1000.0 for v in body.volumes.values() if "fat_ml" in v.meta)
    return groups, breast_fat


def leg_muscle_cm3(body, side: str = "L", voxel: float = 3.0, chunk: int = 1 << 17) -> float | None:
    """Volume (cm³) of the union of one leg's muscles, counted on a `voxel` grid; None when the body has none."""
    from . import field as F
    nodes = [q.node for q in body.parts if q.layer == "muscle" and q.region == "leg" and q.side == side]
    if not nodes:
        return None
    union = F.Union(nodes)
    lo, hi = union.bounds()
    P, _ = F.grid_points(lo, hi, voxel, dtype=frames.DTYPE)
    n = 0
    with torch.no_grad():
        for i in range(0, P.shape[0], chunk):
            n += int((F.evaluate(union, P[i:i + chunk], 2 * voxel) < 0).sum())
    return n * voxel ** 3 / 1000.0


def measure_body(body, targets: dict[str, dict[str, Any]] | None = None, tissue: dict[str, Any] | None = None,
                 *, voxel: float = 0.5) -> list[dict[str, Any]]:
    """The grown body's rows: girths, breadths and depths, composition and the leg muscle against Handsfield. `targets`
    {row id: {value, src, pinned}} are what the build aimed at (`targets_from_dials` for the pinned ones); `tissue` is
    `body.tissue_masses(body)` when the caller has it already."""
    from . import body as B, girths

    res = body.res
    rows = girth_rows(girths.body_girths(body, voxel=voxel), ansur_young(body.plan, res.sex), targets)
    tissue = tissue if tissue is not None else B.tissue_masses(body)
    groups, breast_fat = _volume_groups(body)
    mass, stature = res.f("mass"), res.f("stature")
    rows += composition_rows(tissue, mass, res.sex, res.f("bodyfat"), groups, breast_fat, targets)
    v = leg_muscle_cm3(body)
    if v is not None:
        rows.append(_row("leg_muscle_volume", "Muscle volume, left leg", "composition", v, "cm³",
                         target={"value": handsfield_leg_cm3(mass, stature / 1000.0), "src": HANDSFIELD, "pinned": False}))
    return rows
