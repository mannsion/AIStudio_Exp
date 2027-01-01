"""`plan_mold`: the mold's body and the deterministic DNA solve that fits the procedural human to drawn views (docs/design.md §7.1–7.2).

Params (contracts/api.ts `PlanMoldParams`): `phase` "body" or "solve", `plan` (default "human"), `dials`, `seed`, `pose`, `quality`;
the solve adds `round`, `cameras` (the body phase's), `views` ([{id, mask, picture, drawn, ours}]: `mask` and `picture` the names of
PNG inputs, `drawn` and `ours` COCO-WholeBody keypoints [[u, v, score] × 133] or null) and `pinned` (dial ids to leave alone).

Phase `body`: grows the body of the dials as they stand like `plan_build`'s skin stage (its own steps and build cache, the live
feed on the job; no inverse fit: a round measures the body its DNA grows), so a solve of the same dials finds it cached. Writes `skin.glb` (the skin
alone, character frame, metres as every glb of the worker), `layers.glb` (bones and skin), `preview.png`, and answers the rig
(`plan.mold.rig`): 8 body cameras at 1536 × 2048 and 3 head cameras at 1024 × 1024 framed from this skin, the stature and the seconds.

Phase `solve`: grows (or takes from the cache) the same body, rasterizes its skin with each view's camera as our mask and
  1. proportions: keypoints seen in two or more views lifted by linear least squares for the drawing and for our clay render,
     the ratios drawn / ours multiply the length and breadth dials (thigh, shank, upper_arm, forearm, torso, neck, head_size,
     hands, feet, shoulders, hips), inside each dial's range and the prior's ±2 sd; the stature is kept (the skeleton's
     `closure.stature` restores it whichever lengths change);
  2. supports: our skin sliced every 10 mm; per view the mask rows' intervals matched against ours, each edge a support of the
     slice of the part that forms it in our silhouette (`plan.mold.supports`);
  3. coarse dials: at each form dial's level (`inverse.objective.levels`) the drawn girth, breadth and depth = ours + the support
     offsets (`plan.mold.dials`: ∮Δ dφ), the side views' bust protrusion → `breast_volume_L/R`, where the fat is thin the limb
     offsets → `hyp_<group>`, the face landmarks' ratios and the profiles → the head dials;
  4. fine fit: when every coarse change is inside its tolerance (1 % per dial, breasts 15 mL, head 2 %), `fit_soft` with every
     support and the drawn girths as targets, `depot_dna` → the `depot_<id>` multipliers (`part: "fine"`); else the coarse
     changes are returned (`part: "coarse"`).
A dial named in `pinned` stays (`kept`), its evidence says what the solve wanted. Per view: IoU of the masks, mean symmetric
contour distance (px, scaled to a 2048-px height), mean keypoint distance in % of the image height (a view without keypoints in
both sets fails: an unreachable measure is not a pass), thresholds 0.97 / 0.98 (head views), 4 px, 1.5 %. Writes `mold.json`
(the result and every term) and `overlay.<view>.png`. Result: contracts/api.ts `PlanMoldBodyResult` / `PlanMoldSolveResult`.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops import plan_build
from anatomy.plan import build_cache, targets as plan_targets
from anatomy.plan.mold import dials as D, overlay, raster, rig, shell as SH, supports as S, triangulate as T

OP = "plan_mold"
SKIN_GLB, LAYERS_GLB, LAYERS_VIEW_GLB, SKELETON_JSON, PREVIEW_PNG, MOLD_JSON = "skin.glb", "layers.glb", "layers.view.glb", "skeleton.json", "preview.png", "mold.json"
MOLD_SKIN = "mold_skin"  # the skin mesh's name in the build cache
SCHEMA = "aistudio.mold/1"
BODY_IDS = tuple(i for i, _ in rig.BODY_VIEWS)
HEAD_IDS = tuple(i for i, _ in rig.HEAD_VIEWS)
IOU_MIN = {"body": 0.97, "head": 0.98}
CONTOUR_MAX_PX, KEYPOINT_MAX_PCT, CONTOUR_HEIGHT = 4.0, 1.5, 2048.0
TOL = {"mult": 0.01, "form": 0.01, "hyp": 0.01, "breast_ml": 15.0, "head": 0.02}
BODY_KEYPOINTS = tuple(range(0, 23))
FACE_KEYPOINTS = tuple(range(23, 91))
PROPORTION_KEYPOINTS = tuple(range(0, 23)) + tuple(range(91, 133))
# form dial of each level the objective reads that has one (targets.MEASURED's, plus the derived ones)
DIAL_OF = {"bust": "bust_cm", "navel_waist": "navel_waist_cm", "hip": "hip_cm", "thigh": "thigh_cm", "lower_thigh": "lower_thigh_cm",
           "calf": "calf_cm", "ankle": "ankle_cm", "wrist": "wrist_cm", "neck": "neck_cm", "shoulder_breadth": "shoulder_breadth_cm",
           "hip_breadth": "hip_breadth_cm", "chest_depth": "chest_depth_cm", "waist_depth": "waist_depth_cm",
           "buttock_depth": "buttock_depth_cm", "underbust": "underbust_cm", "waist": "waist_cm", "knee": "knee_cm",
           "upper_arm": "upper_arm_cm", "forearm": "forearm_cm"}
HYP_LEVEL = {"arms": "upper_arm", "forearms": "forearm", "calves": "calf", "shoulders": "shoulder_breadth"}


# ------------------------------------------------------------------------------------------------------------ params


def _keypoints(v: Any, where: str) -> list[list[float]] | None:
    if v is None:
        return None
    if not isinstance(v, list) or not all(isinstance(p, list) and len(p) == 3 and all(isinstance(x, (int, float)) for x in p) for p in v):
        raise ValueError(f"{where} must be null or a list of [u, v, score] keypoints.")
    return v


def _params(job: Job) -> dict[str, Any]:
    p = job.params or {}
    phase = p.get("phase")
    if phase not in ("body", "solve"):
        raise ValueError('phase must be "body" or "solve".')
    plan = p.get("plan", "human")
    if not isinstance(plan, str) or not plan:
        raise ValueError("plan must be the name of a body plan, such as \"human\".")
    dials = p.get("dials") or {}
    if not isinstance(dials, dict):
        raise ValueError("dials must be an object of dial id to value.")
    seed = p.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be a whole number.")
    pose = p.get("pose")
    if pose is not None and not isinstance(pose, (str, dict)):
        raise ValueError("pose must be a pose id of the plan or an object of joint to {dof: degrees}.")
    quality = p.get("quality", "preview")
    if quality not in plan_build.QUALITY:
        raise ValueError("quality must be \"preview\", \"full\" or \"max\".")
    out: dict[str, Any] = {"phase": phase, "plan": plan, "dials": dict(dials), "seed": seed, "pose": pose, "quality": quality}
    if phase == "body":
        return out
    rnd = p.get("round", 0)
    if not isinstance(rnd, int) or isinstance(rnd, bool):
        raise ValueError("round must be a whole number.")
    cams = p.get("cameras")
    if not isinstance(cams, list) or not cams:
        raise ValueError("cameras must be the mold rig's cameras (the body phase's answer).")
    for cam in cams:
        if not isinstance(cam, dict) or any(k not in cam for k in ("id", "azimuthDeg", "center", "right", "up", "forward", "mmPerPx", "width", "height")):
            raise ValueError("Every camera needs id, azimuthDeg, center, right, up, forward, mmPerPx, width and height.")
    views = p.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("views must list the views to mold to: [{id, mask, picture, drawn, ours}].")
    by_id = {c["id"]: c for c in cams}
    for v in views:
        if not isinstance(v, dict) or v.get("id") not in by_id or not isinstance(v.get("mask"), str) or not isinstance(v.get("picture"), str):
            raise ValueError("Every view needs the id of one of the cameras and the names of its mask and picture inputs.")
        cam = by_id[v["id"]]
        v["drawn"] = T.orient_keypoints(_keypoints(v.get("drawn"), f"view {v['id']}: drawn"), cam)
        v["ours"] = T.orient_keypoints(_keypoints(v.get("ours"), f"view {v['id']}: ours"), cam)
    pinned = p.get("pinned") or []
    if not isinstance(pinned, list) or not all(isinstance(x, str) for x in pinned):
        raise ValueError("pinned must be a list of dial ids.")
    shell = p.get("shell")
    if shell is not None and (not isinstance(shell, str) or not shell):
        raise ValueError("shell must be null or the name of a GLB guide mesh input.")
    return {**out, "round": rnd, "cameras": cams, "camera": by_id, "views": views, "pinned": list(pinned), "shell": shell}


# ------------------------------------------------------------------------------------------------------------ the body


def _grow(job: Job, p: dict[str, Any], feed: Feed, live: bool = False) -> plan_build.Build:
    """plan_build's skin stage over every part (so its cache keys are the full build's): resolve, skeleton, bones, the design
    solve and the inverse fit so any pinned form dials (`waist_cm`, `bust_cm`, `hip_cm`, etc.) are honoured on the grown skin.
    `live`: each layer goes to the live view as soon as it exists (`_grow_in_view`), not only the soft tissue's previews."""
    bone_voxel = min(1.5, float(plan_build.QUALITY[p["quality"]]["canon_voxel"]))
    b = plan_build.Build(job, p["plan"], dict(p["dials"]), p["seed"], p["pose"], list(plan_build.LAYERS), bone_voxel,
                         plan_build.PREVIEW, stage="skin", quality=p["quality"])
    b.feed = feed
    steps = dict(plan_build.STEPS)
    names = ("resolve", "skeleton", "bones", "design", "fit")
    for i, name in enumerate(names):
        b.at(name, i, len(names))
        feed.log(f"{name}: started")
        t0 = time.monotonic()
        if name == "bones" and live:
            _grow_in_view(b)
        steps[name](b)
        feed.log(f"{name}: done, {time.monotonic() - t0:.1f} s")
    if b.body is None or b.body.skin is None:
        raise ValueError("The plan grew no skin to mold.")
    return b


def _grow_in_view(b: plan_build.Build) -> None:
    """Advances the body steps up to the soft tissue so the mold only builds the outer skin it needs (never secretly extracting
    206 bone meshes or 249 muscle meshes that belong to later stages)."""
    from anatomy.plan.body import STEPS as BODY_STEPS

    for name in BODY_STEPS[:BODY_STEPS.index("soft") + 1]:
        plan_build._advance(b, name)


def skin_mesh(b: plan_build.Build) -> tuple[np.ndarray, np.ndarray]:
    """The skin's mesh at the quality's canon voxel: the cached one for this body step, else extracted (live) and kept."""
    from anatomy.plan import grid

    voxel = plan_build.QUALITY[b.quality]["canon_voxel"]
    got = build_cache.mesh(b.keys, "soft", MOLD_SKIN, voxel)
    if got is None:
        node = b.body.skin
        b.at("skin", 0, 1)
        got = grid.extract_parts({"skin": node}, voxel, progress=plan_build._blocks(b, "skin"), chunks=plan_build._chunks(b, "skin", node))["skin"]
        build_cache.keep_mesh(b.keys, "soft", MOLD_SKIN, voxel, *got)
    return got


def _joint(b: plan_build.Build, name: str) -> np.ndarray:
    return b.skel.center(name).detach().double().cpu().numpy()


def _body(job: Job) -> dict[str, Any]:
    from anatomy.plan import decimate, export, preview

    t_all = time.monotonic()
    p = _params(job)
    feed = Feed(job)
    b = _grow(job, p, feed, live=True)
    t0 = time.monotonic()
    V, F_ = skin_mesh(b)
    b.layer_meshes.setdefault("skin", []).append(("skin", V, F_))
    b.part("skin", "skin", V, F_, "layer", t0, replaces="skin:chunk|skin:preview")
    voxel = plan_build.QUALITY[b.quality]["fat_voxel"]
    stature = float(b.stature) if b.stature is not None else float(b.res.f("stature"))
    export.write_glb(job.output(SKIN_GLB), [{"name": "skin", "vertices_mm": V, "faces": F_, "layer": "skin", "extras": {"voxelMm": voxel}}],
                     extras={"aistudioBody": {"schema": plan_build.SCHEMA, "layers": ["skin"], "statureMm": stature}})
    meshes = [{"name": bid, "vertices_mm": bv, "faces": bf, "layer": "bone", "extras": {"bone": bid, "class": b.plan.get("bones", bid).get("class")}}
              for bid, (bv, bf) in b.meshes.items()]
    for layer, items in b.layer_meshes.items():
        if layer == "skin":
            continue
        meshes += [{"name": f"{layer}:{name}" if layer != name else layer, "vertices_mm": mv, "faces": mf, "layer": layer,
                    "extras": {"part": name}} for name, mv, mf in items]
    meshes.append({"name": "skin", "vertices_mm": V, "faces": F_, "layer": "skin", "extras": {"part": "skin"}})
    export.write_glb(job.output(LAYERS_GLB), meshes,
                     extras={"aistudioBody": {"schema": plan_build.SCHEMA, "layers": ["bone", *[k for k in b.layer_meshes if k != "skin"], "skin"], "statureMm": stature}})
    try:
        decimate.write_view_glb(job.output(LAYERS_GLB), job.output(LAYERS_VIEW_GLB))
    except Exception:
        pass
    try:
        job.output(SKELETON_JSON).write_text(json.dumps(plan_build.skeleton_json(b), indent=1))
    except Exception:
        pass
    cams = rig.body_cameras(V) + rig.head_cameras(V, float(_joint(b, "c7_t1")[1]))
    cut = preview.standard_cameras(V.min(0), V.max(0), plan_build.PREVIEW)
    cut = [c for c in cut if c["label"] in plan_build.PREVIEW_VIEWS]
    images = preview.render([(V, F_, export.LAYER_COLORS["skin"])], cut, size=plan_build.PREVIEW)
    preview.sheet(images, [c["label"].replace("_", " ") for c in cut], columns=len(cut)).save(job.output(PREVIEW_PNG))
    b.at("done", 1, 1)
    feed.flush()
    return {"phase": "body", "cameras": cams, "statureMm": stature, "seconds": round(time.monotonic() - t_all, 3)}


# ------------------------------------------------------------------------------------------------------------ the solve


def _read_views(job: Job, p: dict[str, Any], V: np.ndarray, F_: np.ndarray, b: plan_build.Build) -> list[S.View]:
    """Each view's drawn mask and our skin rasterized with its camera."""
    from PIL import Image

    views = []
    for i, v in enumerate(p["views"]):
        b.at("masks", i, len(p["views"]))
        cam = p["camera"][v["id"]]
        with Image.open(job.input(v["mask"])) as img:
            drawn = np.asarray(img.convert("L")) > 127
        if drawn.shape != (cam["height"], cam["width"]):
            raise ValueError(f"The mask of view {v['id']!r} is {drawn.shape[1]} × {drawn.shape[0]} px; its camera is {cam['width']} × {cam['height']}.")
        ours = raster.rasterize(rig.project(cam, V), F_, cam["width"], cam["height"])
        views.append(S.View(v["id"], cam, drawn, ours))
    return views


def _num(x: Any, default: float) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else default


def _wanted(dial: str, value: float, kind: str, specs: dict, prior: Any, base: float, evidence: str, tol: float,
            relative: bool = True) -> D.Want:
    """A Want for `dial` at `value` bounded and rounded; its change measured against `base` (relative, or absolute)."""
    value = D.rounded(kind, D.bound(specs.get(dial), dial, value, prior))
    change = (value / base - 1.0) if relative and base else value - base
    return D.Want(dial, value, evidence, change, tol)


def _lift(p: dict[str, Any], ids: tuple[str, ...], indices) -> tuple[list, dict, dict, dict]:
    cams = [p["camera"][v["id"]] for v in p["views"] if v["id"] in ids and v["drawn"] and v["ours"]]
    sel = [v for v in p["views"] if v["id"] in ids and v["drawn"] and v["ours"]]
    td, to, used = T.lift_pairs(cams, [v["drawn"] for v in sel], [v["ours"] for v in sel], indices)
    return cams, td, to, used


def _ratio_wants(ratios: dict[str, dict], used: dict, current: dict, specs: dict, prior: Any, tol: float, what: str,
                 terms: dict, skipped: list[str]) -> list[D.Want]:
    wants = []
    for dial, info in ratios.items():
        if dial not in specs:
            skipped.append(dial)
            continue
        cur = _num(current.get(dial), 1.0)
        views = sorted({v for pair in info["pairs"] for k in pair for v in used.get(k, [])})
        words = f"{what + ' ' if what else ''}{dial.replace('_', ' ')} drawn / ours {info['ratio']:.3f} ({info['n']} measure{'s' if info['n'] > 1 else ''}, views {', '.join(views) or 'none'})"
        wants.append(_wanted(dial, cur * info["ratio"], "mult", specs, prior, cur, words, tol))
        terms.setdefault("ratios", {})[dial] = {"ratio": round(info["ratio"], 5), "n": info["n"], "from": cur, "to": wants[-1].value}
    return wants


def _proportions(p: dict[str, Any], current: dict, specs: dict, prior: Any, terms: dict, feed: Feed) -> list[D.Want]:
    """Step 1: lengths and breadths from the lifted keypoints; the head dials from the head views' face landmarks."""
    skipped: list[str] = []
    out: dict[str, Any] = {}
    cams_h, td_h, to_h, used_h = _lift(p, HEAD_IDS, FACE_KEYPOINTS)
    face = T.face_ratios(td_h, to_h)
    cams_b, td, to, used = _lift(p, BODY_IDS, PROPORTION_KEYPOINTS)
    ratios = T.length_ratios(td, to)
    torso = T.torso_ratio(td, to)
    if torso:
        ratios["torso"] = torso
    neck = T.neck_ratio(td, to, face.get("head_size", {}).get("ratio", 1.0))
    if neck:
        ratios["neck"] = neck
    out["body"] = {"views": [c["id"] for c in cams_b], "drawn": T.to_lists(td), "ours": T.to_lists(to)}
    out["head"] = {"views": [c["id"] for c in cams_h], "drawn": T.to_lists(td_h), "ours": T.to_lists(to_h)}
    wants = _ratio_wants(ratios, used, current, specs, prior, TOL["mult"], "", out, skipped)
    wants += _ratio_wants(face, used_h, current, specs, prior, TOL["head"], "face", out, skipped)
    if skipped:
        out["skipped"] = f"the plan has no dial {', '.join(sorted(set(skipped)))}"
        feed.log(f"proportions: no dial {', '.join(sorted(set(skipped)))} in this plan")
    terms["proportions"] = out
    feed.log(f"proportions: {len(td)} body and {len(td_h)} face points lifted, {len(wants)} dials asked for")
    return wants


def _axes(b: plan_build.Build):
    from anatomy.plan.shell import form

    spec = form.design(b.plan)
    if not spec:
        raise ValueError(f"The plan {b.plan.name!r} has no skin shell design (skin.shell), so it has no levels to mold at.")
    fr = form.frame_of(b.skel, spec)
    names = ("hip", "knee", "ankle", "glenohumeral", "humeroulnar", "wrist")
    joints = {f"{n}_{s}": _joint(b, f"{n}_{s}") for n in names for s in "LR"}
    joints["c7_t1"] = _joint(b, "c7_t1")
    return S.Axes(joints, fr.levels, fr.back), fr


def _coarse(b: plan_build.Build, p: dict[str, Any], views: list[S.View], rows: dict, fr: Any, targets: dict, axes: S.Axes,
            current: dict, specs: dict, terms: dict, feed: Feed) -> tuple[list[D.Want], dict[str, float]]:
    """Step 3: the form dials from the support offsets at the objective's levels, the breasts, the bulk, ({name: drawn mm})."""
    from anatomy.plan.inverse import objective

    lvls = objective.levels(b.plan, b.res, b.skel, targets)
    with torch.no_grad():
        ours = {k: float(v) for k, v in objective.measure(b.body.skin, lvls).items()}
    wants, est, rec = [], {}, {}
    for name, lv in lvls.items():
        dial = DIAL_OF.get(name)
        if dial is None or dial not in specs or ours.get(name, 0.0) <= 0.0:
            continue
        c = [float(x) for x in lv.centre]
        if abs(float(lv.normal[1])) > 0.99:
            deltas = S.level_deltas(rows, c[1], c[0], c[2])
            curve = D.delta_curve(deltas)
            if curve is None:
                continue
            gain = D.perimeter_gain(curve) if lv.kind == "girth" else D.width_gain(curve, 0 if lv.kind == "breadth" else 2)
            how = f"{len(deltas)} support directions"
            if abs(c[0]) > 1e-3 and lv.kind == "girth":
                got = S.chord_ratio(views, c[1], c)
                if got is not None:
                    c_gain = ours[name] * (got[0] - 1.0)
                    pad = 0.0 if name == "ankle" else 0.01 * ours[name]
                    gain = min(max(gain, c_gain - pad), c_gain + pad)
                    how = f"{len(deltas)} support directions, frontal ratio {got[0]:.3f}"
        else:
            got = S.chord_ratio(views, c[1], c) if lv.kind == "girth" and name != "wrist" else None
            if got is None:
                continue
            gain, how = ours[name] * (got[0] - 1.0), f"width ratio {got[0]:.3f} in {got[1]} views"
        est[name] = D.clamp_step(ours[name], ours[name] + gain)
        built_cm, drawn_cm = ours[name] / 10.0, est[name] / 10.0
        cur = current.get(dial)
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            cur_cm = float(cur)
            delta_cm = drawn_cm - built_cm
            if (cur_cm - drawn_cm) * delta_cm > 0.0 and (cur_cm - built_cm) * delta_cm > 0.0:
                target_cm = cur_cm
            elif (cur_cm - built_cm) * delta_cm < 0.0 and abs(cur_cm - built_cm) > abs(delta_cm):
                target_cm = drawn_cm
            else:
                target_cm = D.clamp_step(cur_cm * 10.0, (cur_cm + delta_cm) * 10.0) / 10.0
        else:
            target_cm = drawn_cm
        words = f"{name.replace('_', ' ')} drawn {drawn_cm:.1f} cm, built {built_cm:.1f} cm ({how})"
        want = _wanted(dial, target_cm, "cm", specs, None, built_cm, words, TOL["form"])
        if isinstance(cur, (int, float)) and not isinstance(cur, bool) and abs(want.value - float(cur)) < 1e-6:
            want.change = 0.0
        else:
            want.change = (drawn_cm / built_cm - 1.0) if built_cm > 0.0 else 0.0
        wants.append(want)
        rec[name] = {"ours": round(ours[name], 2), "drawn": round(est[name], 2), "how": how}
    terms["coarse"] = rec
    # the bulk where the fat is thin: the limb's radial offset less what the fat can take
    muscle = b.body.layers.get("muscle")
    hyps = {}
    for group, name in HYP_LEVEL.items():
        key = f"hyp_{group}"
        if muscle is None or name not in est or key not in specs:
            continue
        with torch.no_grad():
            m = float(objective.measure(muscle, {name: lvls[name]})[name])
        k = 2.0 if lvls[name].kind == "breadth" else 2.0 * math.pi
        dr = (est[name] - ours[name]) / k
        cover = ours[name] / k - m / k
        dm = D.muscle_radius_change(dr, cover)
        dh = D.hyp_change(dm, m / k)
        hyps[group] = {"radial_offset_mm": round(dr, 2), "cover_mm": round(cover, 2), "muscle_mm": round(dm, 2), "hyp": round(dh, 4)}
        if abs(dh) < 1e-3:
            continue
        cur = _num(current.get(key), 1.0)
        words = f"{group}: drawn − built {dr:+.1f} mm radially, {cover:.1f} mm of fat over the muscle, so the muscle {dm:+.1f} mm"
        wants.append(_wanted(key, cur + dh, "hyp", specs, None, cur, words, TOL["hyp"]))
    terms["bulk"] = hyps
    # the breasts: the side views' protrusion beyond the chest wall
    vmap = {v.id: v for v in views}
    lo, hi = fr.levels["underbust"], fr.levels["shoulder"]
    ys = np.arange(math.floor(lo / S.STEP_MM) * S.STEP_MM, math.ceil(hi / S.STEP_MM) * S.STEP_MM + 1e-6, S.STEP_MM)
    breasts = {}
    for side, vid in (("L", "left"), ("R", "right")):
        key = f"breast_volume_{side}"
        if vid not in vmap or key not in specs:
            continue
        v = vmap[vid]
        a_o = S.protrusion_area(ys, S.front_profile(v, v.ours, axes, ys), lo, hi)
        a_d = S.protrusion_area(ys, S.front_profile(v, v.drawn, axes, ys), lo, hi)
        cur = _num(current.get(key), 0.0)
        vol = D.breast_volume(cur, a_o, a_d)
        if vol is not None and "bust" in est and "bust" in ours and (vol - cur) * (est["bust"] - ours["bust"]) <= 0.0:
            vol = cur + 0.25 * (vol - cur)
        breasts[side] = {"ours_mm2": a_o, "drawn_mm2": a_d, "from_ml": cur, "to_ml": vol}
        if vol is not None:
            words = f"{side} bust protrusion {a_d / 100:.1f} cm² drawn, {a_o / 100:.1f} cm² built, V ∝ A^1.5"
            wants.append(_wanted(key, vol, "ml", specs, None, cur, words, TOL["breast_ml"], relative=False))
    terms["breasts"] = breasts
    feed.log(f"coarse: {len(wants)} dials asked for at {len(est)} levels")
    return wants, est


def _measures(p: dict[str, Any], views: list[S.View]) -> list[dict[str, Any]]:
    """Per view: IoU, contour distance (px at a 2048-px height), keypoint distance (% of the height) and whether it passes."""
    out = []
    for v, spec in zip(views, p["views"]):
        head = v.id in HEAD_IDS
        iou = raster.iou(v.drawn, v.ours)
        contour = min(raster.contour_distance(v.drawn, v.ours) * CONTOUR_HEIGHT / v.height, 9999.0)
        kp = raster.keypoint_distance_pct(spec["drawn"], spec["ours"], FACE_KEYPOINTS if head else BODY_KEYPOINTS, v.height)
        ok = iou >= IOU_MIN["head" if head else "body"] and contour <= CONTOUR_MAX_PX and kp is not None and kp <= KEYPOINT_MAX_PCT
        out.append({"id": v.id, "iou": round(iou, 4), "contourPx": round(contour, 3),
                    "keypointsPct": None if kp is None else round(kp, 3), "pass": bool(ok)})
    return out


def _fine(b: plan_build.Build, p: dict[str, Any], rows: dict, axes: S.Axes, targets: dict, est: dict[str, float], current: dict,
          specs: dict, terms: dict, feed: Feed) -> list[D.Want]:
    """Step 4: the inverse fit to every support and the drawn girths; the depot multipliers it leaves."""
    from anatomy.plan.inverse.fit import depot_dna, fit_soft
    from anatomy.plan.inverse.objective import Support

    sup = S.make_supports(rows, axes, Support)
    goals = dict(targets)
    for name, mm in est.items():
        t = goals.get(name)
        if t is not None and DIAL_OF.get(name) not in p["pinned"]:
            goals[name] = replace(t, value=mm, pinned=True, source=f"the drawing (mold round {p['round']})")
    feed.log(f"fine: inverse fit to {len(sup)} supports and {len(est)} drawn girths, breadths and depths")
    fitted, report = fit_soft(b.build, b.res, goals, supports=sup, iterations=4, log=feed.log, progress=b.at)
    dna = depot_dna(fitted, b.res)
    terms["fine"] = {"supports": len(sup), "report": plan_build._plain(report), "dna": dna}
    wants = []
    for key, value in dna.items():
        cur = _num(current.get(key), 1.0)
        if key in specs and abs(value - cur) > 1e-4:
            words = f"inverse fit to {len(sup)} supports: depot amplitude {value / cur:.3f} × its dial"
            wants.append(_wanted(key, value, "mult", specs, None, cur, words, 0.0))
    return wants


def _solve(job: Job) -> dict[str, Any]:
    from PIL import Image

    from anatomy.plan.inverse import objective
    from anatomy.plan.prior import load_prior
    from anatomy.plan.resolve import defaults, dial_specs
    from anatomy.plan.schema import PlanError

    t_all = time.monotonic()
    p = _params(job)
    feed = Feed(job)
    b = _grow(job, p, feed)
    V, F_ = skin_mesh(b)
    views = _read_views(job, p, V, F_, b)
    specs = dial_specs(b.plan)
    current = {**defaults(b.plan, b.res.sex), **p["dials"]}
    try:
        prior = load_prior(b.plan, b.res.sex)
    except PlanError:
        prior = None
    terms: dict[str, Any] = {}
    wants = _proportions(p, current, specs, prior, terms, feed)

    axes, fr = _axes(b)
    targets = b.design.targets if b.design is not None else plan_targets.targets(b.plan, b.res)
    ankle = min(float(axes.j["ankle_L"][1]), float(axes.j["ankle_R"][1]))
    slicer = S.Slicer(V, F_)
    rows = S.build_rows(slicer, axes, views, ankle, float(axes.j["c7_t1"][1]) + 90.0, tick=lambda d, t: b.at("supports", d, t))
    if p.get("shell"):
        loaded_shell = SH.load_shell_glb(job.input(p["shell"]))
        if loaded_shell is not None:
            s_V, s_F = loaded_shell
            aligned_V, s_scale = SH.align_shell(s_V, V)
            shell_info = SH.apply_shell_supports(aligned_V, s_F, slicer, axes, rows)
            terms["shell"] = {"vertices": int(len(s_V)), "faces": int(len(s_F)), "scale": round(s_scale, 4), **shell_info}
            feed.log(f"shell: aligned {len(s_V)} vertices (scale {s_scale:.3f}), +{shell_info['occludedEdges']} occluded and {shell_info['blendedEdges']} blended support edges")
    terms["supports"] = {v.id: [[e.y, e.k, round(e.h, 2), round(e.h + e.delta, 2)] for r in rows.values() for e in r.edges if e.view == v.id]
                         for v in views}
    feed.log(f"supports: {sum(len(r.edges) for r in rows.values())} edges in {len(rows)} rows")
    coarse, est = _coarse(b, p, views, rows, fr, targets, axes, current, specs, terms, feed)
    wants += coarse

    free = [w for w in wants if w.dial not in p["pinned"]]
    part = "coarse"
    if all(w.settled for w in free):
        part = "fine"
        wants += _fine(b, p, rows, axes, targets, est, current, specs, terms, feed)

    dials, changes = dict(p["dials"]), []
    for w in wants:
        if w.settled and part == "coarse":
            continue
        cur = current.get(w.dial)
        if cur is not None and w.value == cur:
            continue
        kept = w.dial in p["pinned"]
        if not kept:
            dials[w.dial] = w.value
        changes.append({"dial": w.dial, "from": cur, "to": cur if kept and cur is not None else w.value,
                        "evidence": w.evidence + (f"; pinned, the solve wanted {w.value:g}" if kept else ""), "kept": kept})
    measures = _measures(p, views)
    for v, spec in zip(views, p["views"]):
        with Image.open(job.input(spec["picture"])) as picture:
            overlay.render(picture, v.drawn, v.ours).save(job.output(f"overlay.{v.id}.png"))
    result = {"phase": "solve", "round": p["round"], "views": measures, "changes": changes, "dials": dials, "part": part,
              "pass": all(m["pass"] for m in measures), "seconds": round(time.monotonic() - t_all, 3)}
    job.output(MOLD_JSON).write_text(json.dumps(plan_build._plain({"schema": SCHEMA, **result, "terms": terms}), indent=1))
    b.at("done", 1, 1)
    feed.flush()
    return result


def run(job: Job) -> dict[str, Any]:
    phase = (job.params or {}).get("phase")
    if phase == "body":
        return _body(job)
    if phase == "solve":
        return _solve(job)
    raise ValueError('phase must be "body" or "solve".')
