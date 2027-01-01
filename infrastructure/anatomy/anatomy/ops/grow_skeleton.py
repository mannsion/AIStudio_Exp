"""`grow_skeleton` (CPU): landmarks measured on the mold by geometric rules, then the carrier's skeleton fitted inside it
(`docs/grow.md`, Landmarks and skeleton; `anatomy/grow/landmarks.py` and `fitting.py` say how).

Inputs: `mold.glb`, `mold.json`, optional `keypoints.json` (the detector's points in the views: a second opinion on the face's
landmarks) and the view pictures it names (each view's 2D alignment against the mold's silhouette is measured once, undone
before its points are cast, and written to landmarks.json's `views` for the later stages). A sculpt whose head was sculpted from
the head ring and grafted on has `keypoints.json`'s `head` entry (the head ring's front view with its points), its picture
(`head.file`) and `graft.json` beside it; the face's points are then read from that picture alone (`keypoints.head_view`,
`shift_face`: the picture's camera placed by the graft, aligned to the mold's head by its outline, its face set on the sculpt's
own chin and mouth) and `landmarks.json`'s `face` names that picture. Without the entry they are read from the body ring's front
views as before; with it and no picture or no graft the op refuses. Params: `symmetric` (bool, default true: left and right share the mean of their measured lengths;
false keeps each side as measured), `sex` ("auto" | "female" | "male", default "auto": auto fits the body's `gender` as a number
from 0 to 1; female and male pin it at 1 and 0 and fit the rest of the build), `sexHint` (optional "female" | "male": what the
brief's own words say; with `sex` auto it decides the head's build).

The body's shape: after the joints, the carrier's build (`gender`, `muscle`, `weight`, `proportions`, `cupsize`, `firmness`,
`age`, never below the carrier's adult age) is fitted by least squares to the mold's trunk, chest, neck, arms and legs (not the
head, hands, feet, armpits, crotch or hair) with the trunk's width and depth per spine bone (`depth` in fit.json), every trial
re-solving the bone chains, from a female and a male start (the closer kept, each region counted once); the joints are then
placed and the bones solved once more on the fitted carrier (`fitting.fit_shape`, `fitting.Gap`). A fit not SHAPE_GAIN closer
than the middle body (the start the bust's prominence picks) is not kept. The head keeps its own build (`headPhenotype`: the
carrier's middle, gender 0 or 1): from `sex`, else `sexHint`, else the side of 0.5 the body's gender lands on; the log says which.
It is placed exactly as the middle body placed it (the skull's joint, its world size, the face's shift and the head's turn).
`landmarks.json` `sex` is the head's.

Outputs: `landmarks.json` (`aistudio.grow.landmarks/1`: points {id: {p, source, confidence, kind "surface" | "joint", bone}},
levels, sizes, the hands' frames), `fit.json` (`aistudio.grow.fit/1`, read by `carrier.pose`), `skeleton.json`
(`aistudio.grow.skeleton/1`: bones [{name, parent, head, tail, matrix, length, girth}] in metres, character frame),
`skeleton.glb` (node `skeleton`: one slim double pyramid per bone), `proxy.glb` (node `proxy`: the fitted carrier with its UVs,
the skin's prior), `skeleton.metrics.json`, `look.png`.

Gates: the largest distance from a fitted joint to its landmark beyond what sharing the sides' mean length moves it, the
largest left/right length difference of a limb chain as measured (only a broken side: LR_PERCENT; a few percent is a
sculpt's unevenness and `symmetric` evens it), the share of the main bones inside the mold, the fitted body no farther from
the mold than the carrier's middle body (the start the bust's prominence picks) was, every limb joint of the fitted skeleton
near where anatomy puts it in its section (PLACE_SHARE), each ankle's height against its foot's length (ANKLE_FOOT), both feet
flat on the floor (SOLE_GAP_MM, none through it), and with `symmetric` both sides' joints at one place along their limbs (ALONG).
With a head ring: the head picture overlapping the mold's head over the rows above the neck (HEAD_IOU), and its face's shift onto the
sculpt's chin and mouth no larger than FACE_SHIFT of the face's height, the two points' own shifts within FACE_SPREAD of it.
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.grow import carrier, look
from anatomy.grow.fitting import SHAPE, Gap, calibrate, fit_shape, held_head, inside_share, joint_bones, solve
from anatomy.grow.landmarks import joints as place_joints
from anatomy.grow.landmarks import fill_eyes, measure, picture_joints, to_json
from anatomy.grow.errors import step
from anatomy.grow.meshio import Part, read_mesh, write_glb
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops.grow_mold import gate, metric

OP = "grow_skeleton"
RESIDUAL_MM = 12.0
LR_PERCENT = 15.0  # a limb whose sides differ more than this is broken on one side (a few percent is a sculpt's unevenness)
# the share of the main bones' length inside the mold. A bone is a line between fitted joints; in a rake-thin limb or a flat foot
# a line a centimetre off the middle leaves the mold for a stretch (an alien measured 0.935 and grew sound anatomy: the flesh's
# own gate keeps every bone inside the skin). Under this the skeleton is misplaced, not thin
INSIDE = 0.90
ANKLE_AGREE = 0.02  # a pictured ankle farther than this share of the height from its foot's crease is not kept (a human's ankle
# lies 0 to 1.5 % of the height under the crease; the alien's shin narrowing the old rule took was 3 %)
# where a limb joint is against where anatomy puts it in its limb's section (landmarks.BEHIND; the shoulder on its upper arm's
# centre line; the wrist and the ankle at the middle of theirs): its distance there over the section's radius. The fit lands its
# joints within a few hundredths of it (a shared length moves a chain's end a few millimetres); a joint at a third of the radius
# from its place is on the limb's side, not in its middle
PLACE_SHARE = 0.3
# the ankle's height over the foot's length (along the sole, so a heel the sculpt raises off the floor does not shorten it: a
# figure on the balls of its feet measured 0.52 by the floor's run alone, 0.34 along the sole): a human's 0.26 (0.039 and 0.152 of the stature), the carrier's 0.28 to 0.32, the five
# bodies' 0.25 to 0.39; the shin narrowing an alien's old ankle took was 0.67 of his foot, the flat orc foot's fragment 0.17
ANKLE_FOOT = (0.2, 0.5)
# the soles against the floor (millimetres at 1.62 m): the foot's girth stands its lowest point on y = 0; the heel's and the
# forefoot's lowest points then lie at most this far above it (a foot pitched by a misplaced ankle or ball lifts one end:
# the alien's heel stood 121 mm up)
SOLE_GAP_MM = 15.0
# with `symmetric`, a joint's place along its limb on its two sides (the knee's and the elbow's share of their segment, the
# wrist's distance in from the fingertip over the hand's length): one answer for both, so a difference past this is a fault
ALONG = 0.02
CROTCH_SEEN = 0.01  # the mold's legs may join at most this share of the height below where the front picture shows them apart
# (fused thighs fail); a mold that parts them higher than the picture does is no fault: thighs that touch close a picture's gap
NOSE_PLACE = (0.05, 0.85)  # the profile's nose tip, placed between the mouth (0) and the eye line (1) the front view shows, lies within
# these: a brow taken for the nose reads over 1 (1.6 on the head that showed it), the lips under 0 (seven bodies read 0.25 to 0.45)
NASION_AGREE = 0.11  # the nasion lies within this share of the head's height of the eye line the front view shows (seven bodies read
# up to 0.07; a brow taken for the nose put it 0.18 off)
HEAD_PROPORTION = (1.6, 3.4)  # the head's height (the skull's under the hair) over the face's (chin to nasion): a human's is about
# 1.9 to 2.1, a stylised face's smaller under a larger skull up to about 3
HEAD_IOU = 0.90  # the head ring's picture and the mold's head, overlapping over the rows above the neck (IoU) once aligned: right on
# the first character made so, 0.943 (the camera taken through the unit frame instead of the sculpt's gave 0.854: a wrong chain)
FACE_SHIFT = 0.3  # the picture's face is set on the sculpt's by a vertical shift of at most this share of the face's height (chin to
# nasion): the first character's 8.7 mm was 0.11 of its 77 mm
FACE_SPREAD = 0.08  # ... and its chin's and its mouth's own shifts differ by at most this share (a face moved, not stretched: 0.5 mm, 0.007)
ARM_FREE = 1.35  # each armpit within this many half widths of the chest (at the bust) from the middle line (an arm webbed to the trunk is farther out)
SEGMENT_START = {"knee": "hip", "ankle": "knee", "ball": "ankle", "elbow": "shoulder", "wrist": "elbow"}  # each limb joint's segment
SHAPE_GAIN = 0.10  # the fitted body is kept only when it is at least this much closer to the mold than the middle body
SHAPE_SLACK_MM = 0.05  # the fitted body may lie this much farther from the mold than the middle body (rounding), no more
SHAPE_HEAT_MM = 15.0  # the look's distance colours run from this far inside the mold (blue) to this far outside (red), at 1.62 m
LIMB_WORDS = {"knee": "thigh (hip to knee)", "ankle": "shin (knee to ankle)", "ball": "foot (ankle to ball)",
              "elbow": "upper arm (shoulder to elbow)", "wrist": "forearm (elbow to wrist)"}


def _params(params: dict) -> tuple[bool, str, str | None]:
    symmetric = params.get("symmetric", True)
    if not isinstance(symmetric, bool):
        raise ValueError("symmetric must be true or false.")
    sex = params.get("sex", "auto")
    if sex not in ("auto", "female", "male"):
        raise ValueError(f"sex must be auto, female or male, not {sex!r}.")
    hint = params.get("sexHint")
    if hint not in (None, "female", "male"):
        raise ValueError(f"sexHint must be female or male when given, not {hint!r}.")
    return symmetric, sex, hint


def bone_mesh(posed: carrier.Posed) -> tuple[np.ndarray, np.ndarray]:
    """One slim double pyramid per bone, head to tail."""
    c = carrier.load()
    V, F = [], []
    for i in range(len(c.bones)):
        h, t = posed.heads[i], posed.tails[i]
        axis = t - h
        length = float(np.linalg.norm(axis))
        if length < 1e-5:
            continue
        a = axis / length
        ref = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(a, ref)
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        r = min(0.1 * length, 0.012)
        mid = h + 0.2 * axis
        ring = [mid + r * (np.cos(k * np.pi / 2) * u + np.sin(k * np.pi / 2) * w) for k in range(4)]
        base = len(V)
        V.extend([h, t, *ring])
        for k in range(4):
            q, n = 2 + k, 2 + (k + 1) % 4
            F.append([base, base + n, base + q])
            F.append([base + 1, base + q, base + n])
    return np.asarray(V), np.asarray(F, np.int64)


def spheres(points: list[np.ndarray], radius: float) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    ico = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    V, F = [], []
    for k, p in enumerate(points):
        V.append(np.asarray(ico.vertices) + p)
        F.append(np.asarray(ico.faces) + k * len(ico.vertices))
    return np.concatenate(V), np.concatenate(F)


HAIR_CROWN = 0.012  # metres at 1.62 m: the hair's thickness over the crown, taken off the hair's top beside any bun


def skull_from_hairline(m, V: np.ndarray, hair: np.ndarray, height: float) -> None:
    """The skull's height under the hair, from what the pictures show: the hair's top beside the middle line (3 to 5 cm out at
    1.62 m, so a bun or a topknot on the middle is not counted) less HAIR_CROWN, never taller than the mold's head and never
    below the hairline (at the forehead's middle: between the highest skin vertex and the lowest hair vertex above the
    nasion, within 1.5 cm of the middle line). Sets `m.levels["hairline"]` and `m.sizes["skull_height"]` (from the chin);
    nothing when the forehead shows no hairline (a bald head)."""
    nasion = m.points["nasion"]
    chin = m.points["chin"]
    zc = float(m.points["neck_raw"][2])
    k = height / 1.62
    band = (np.abs(V[:, 0]) < 0.015 * k) & (V[:, 1] > nasion[1]) & (V[:, 2] > zc)
    over = band & hair
    under = band & ~hair
    if not over.any() or not under.any():
        return
    low_hair = float(V[over, 1].min())
    near = under & (V[:, 1] < low_hair + 0.005)
    top_skin = float(V[near, 1].max()) if near.any() else low_hair
    hairline = 0.5 * (low_hair + top_skin)
    beside = (np.abs(V[:, 0]) > 0.03 * k) & (np.abs(V[:, 0]) < 0.05 * k) & (V[:, 1] > hairline) & hair
    crown = float(V[beside, 1].max()) - HAIR_CROWN * k if beside.any() else chin[1] + m.sizes["head_height"]
    top = float(np.clip(crown, hairline + 0.02 * k, chin[1] + m.sizes["head_height"]))
    m.levels["hairline"] = hairline
    m.levels["skull_top"] = top
    m.sizes["skull_height"] = top - float(chin[1])


def anatomy_checks(m, slicer, posed: carrier.Posed, report: dict, height: float,
                   placed: dict[str, np.ndarray]) -> tuple[dict, dict, dict, dict]:
    """The fitted skeleton against anatomy, measured on the mold: each limb joint from where anatomy puts it in its section
    (`landmarks.seat_offset`: the knee and the elbow BEHIND their sections' middles, the wrist at the middle of its section, the
    ankle at the middle of the leg's column above its crease, the shoulder on its upper arm's centre line), each ankle's height
    (against the body's, the foot's length and its crease) and its foot's pitch, the soles against the floor (`report["soles"]`),
    and left against right: each placed joint's (`placed`) place along its limb (the knee's and the elbow's shares of their segments, the wrist's
    distance in from the fingertip over the hand's length) and each joint against its mirrored other side (millimetres)."""
    from anatomy.grow.landmarks import ANKLE_COLUMN, BEHIND, _unit, arm_line, arm_station, seat_offset

    c = carrier.load()

    def head(name: str) -> np.ndarray:
        return posed.heads[c.bones.index(name)]

    places, feet, parts = {}, {}, {}
    for s in ("L", "R"):
        hip, knee, ankle = head(f"upperleg01.{s}"), head(f"lowerleg01.{s}"), head(f"foot.{s}")
        sh, el, wr = head(f"upperarm01.{s}"), head(f"lowerarm01.{s}"), head(f"wrist.{s}")
        ball = posed.tails[c.bones.index(f"foot.{s}")]
        column = m.levels[f"ankle_crease_{s}"] + ANKLE_COLUMN * m.top
        got = {"knee": seat_offset(slicer, knee, _unit(hip - knee) + _unit(knee - ankle), BEHIND["knee"]),
               "elbow": seat_offset(slicer, el, _unit(el - sh) + _unit(wr - el), BEHIND["elbow"]),
               "wrist": seat_offset(slicer, wr, wr - el, 0.0),
               "ankle": seat_offset(slicer, np.array([ankle[0], column, ankle[2]]), np.array([0.0, 1.0, 0.0]), 0.0)}
        line = arm_line(m, s, sh, el)
        r = m.sizes[f"upperarm_{s}"]
        got["shoulder"] = {"frontMm": float(sh[2] - line[2]) * 1000.0, "sideMm": float(sh[1] - line[1]) * 1000.0,
                           "share": float(np.linalg.norm(sh - line)) / max(r, 1e-9), "radiusMm": r * 1000.0}
        for k, v in got.items():
            if v is not None:
                places[f"{k}_{s}"] = v
        sole = report["soles"][s]
        run = float(np.hypot(ball[0] - ankle[0], ball[2] - ankle[2]))
        feet[s] = {"ankleMm": float(ankle[1]) * 1000.0, "ankleStature": float(ankle[1]) / height,
                   "ankleFoot": float(ankle[1]) / max(m.sizes[f"foot_length_{s}"], 1e-9), "creaseMm": m.levels[f"ankle_crease_{s}"] * 1000.0,
                   "liftMm": float(m.sizes.get(f"heel_lift_{s}", 0.0)) * 1000.0,
                   "pitchDeg": float(np.degrees(np.arctan2(ankle[1] - ball[1], run))),
                   "heelMm": sole["heel"] * 1000.0, "forefootMm": sole["forefoot"] * 1000.0, "girth": sole["girth"],
                   "widthGirth": sole["widthGirth"], "toesGirth": sole["toesGirth"],
                   "ballMm": sole["ball"][1] * 1000.0, "ruleBallMm": sole["ruleBallY"] * 1000.0, "stood": sole["stood"]}
        # along the limbs: the joints as placed (the fit then lands each within its residual, the gate above's)
        tip = arm_station(m, s, m.points[f"fingertip_{s}"])
        ss, es, ws = (arm_station(m, s, placed[f"{j}_{s}"]) for j in ("shoulder", "elbow", "wrist"))
        a, k, h = (placed[f"{j}_{s}"][1] for j in ("ankle", "knee", "hip"))
        parts[s] = {"knee": float((k - a) / (h - a)), "elbow": (es - ss) / (ws - ss),
                    "wrist": (tip - ws) / max(0.5 * (m.sizes["hand_length_L"] + m.sizes["hand_length_R"]), 1e-9)}
    along = {k: abs(parts["L"][k] - parts["R"][k]) for k in parts["L"]}
    mirror = np.array([-1.0, 1.0, 1.0])
    mirrored = {}
    for name, bone in (("shoulder", "upperarm01"), ("elbow", "lowerarm01"), ("wrist", "wrist"), ("hip", "upperleg01"),
                       ("knee", "lowerleg01"), ("ankle", "foot")):
        mirrored[name] = float(np.linalg.norm(head(f"{bone}.L") - mirror * head(f"{bone}.R"))) * 1000.0
    return places, feet, along, mirrored


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    symmetric, sex, hint = _params(job.params or {})
    feed = Feed(job)
    total = 7
    feed.step("read", "Reading the mold", 0, total)
    job.progress("reading", 0, total)
    V, F, _ = read_mesh(job.input("mold.glb"))
    facts = json.loads(job.input("mold.json").read_text())
    height = float(facts["heightM"])

    # pictures first: with the views' points, the limbs' joints are triangulated across the views and measured on the mold
    # along them; the rules refine them and stand alone when there are no views
    import open3d as o3d

    from anatomy.grow import keypoints

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    from anatomy.grow.sections import Slicer

    slicer = Slicer(V, F)  # the mold's sections, for the joints' places across their limbs
    has_views = "keypoints.json" in job.inputs and bool(json.loads(job.input("keypoints.json").read_text()).get("views"))
    aligned: dict = {}
    silhouettes: dict = {}
    triangulated: dict = {}
    guide: dict | None = None
    head_ring: dict | None = None  # the head ring's front view (keypoints.head_view), when the sculpt has a head ring
    face_set: dict | None = None  # how the head picture's face was set on the sculpt's (keypoints.shift_face)
    apart_named: dict[str, float] = {}  # the head picture's points from the body views' (millimetres), for the record
    apart_face: dict[str, float] = {}
    rejected: dict[str, str] = {}
    if has_views:
        feed.step("pictures", "Triangulating the joints from the views", 1, total)
        job.progress("triangulating", 1, total)

        def picture(name: str):
            return job.input(name) if name and name in job.inputs else None

        with step("Aligning the views to the mold"):
            aligned = keypoints.alignments(job.input("keypoints.json"), facts, (V, F), picture, cache=silhouettes)
        if aligned:
            feed.log("views aligned to the mold: " + ", ".join(f"{k} {np.hypot(*v['shiftPx']):.1f} px" for k, v in aligned.items()))
        else:
            feed.log("no view pictures beside keypoints.json: the views' points are read unaligned")
        with step("Triangulating the joints from the views"):
            triangulated = keypoints.triangulate(job.input("keypoints.json"), facts, aligned)
        seen = {k: np.asarray(v["p"]) for k, v in triangulated.items() if not k.startswith("hand_")}
        feed.log(f"triangulated {len(seen)} joints and {len(triangulated) - len(seen)} hand points from the views: " + ", ".join(
            f"{k} {v['views']}/{v['of']} views {v['rmsMm']:.0f} mm" for k, v in triangulated.items() if not k.startswith("hand_")))
        from anatomy.grow.landmarks import crotch_height, screen

        try:
            rule_crotch = crotch_height(slicer, float(V[:, 1].max()))
        except ValueError:
            rule_crotch = None
        guide, rejected = screen(seen, height, rule_crotch)
        if rejected:
            feed.log("pictures' joints the body's rules turn down (the rules place them): " + "; ".join(f"{k} {v}" for k, v in rejected.items()))
    feed.step("measure", "Measuring landmarks on the mold", 1, total)
    job.progress("measuring", 1, total)
    with step("Measuring the landmarks on the mold"):
        chin_seen = None
        face_seen: dict[str, float] = {}
        if has_views:
            kp = json.loads(job.input("keypoints.json").read_text())
            if kp.get("head"):  # the head ring's front view: the picture the head was sculpted from
                if "graft.json" not in job.inputs:
                    raise ValueError("The head ring's front view is in keypoints.json but graft.json was not sent: its camera cannot be placed.")
                with step("Placing the head ring's front view on the mold"):
                    head_ring = keypoints.head_view(kp, facts, json.loads(job.input("graft.json").read_text()),
                                               picture(str(kp["head"].get("file", ""))), (V, F))
                feed.log(f"face points: read from the head ring's front picture ({head_ring['file']}), not the body ring's views; its camera is the "
                         f"graft's head matrix on the mold's transform; outline overlap over the head's {head_ring['rows']} rows "
                         f"{head_ring['iou']['before']:.3f} placed, {head_ring['iou']['after']:.3f} aligned (shifted {head_ring['fit']['dx']:.1f}, "
                         f"{head_ring['fit']['dy']:.1f} px of {head_ring['fit']['width']}, scaled {head_ring['fit']['scale']:.4f}; outline "
                         f"{head_ring['contourPx']['before']:.1f} -> {head_ring['contourPx']['after']:.1f} px per 1024)")
            else:
                feed.log("face points: read from the body ring's front views (no head ring)")
            # the face as the front view shows it: which step of the head's profile is the jaw's underside, and between which
            # heights its nose lies (a stylised head's brow stands farther forward than its nose)
            def seen_heights(points: dict[str, np.ndarray]) -> tuple[float | None, dict[str, float]]:
                seen_face: dict[str, float] = {}
                for name in ("mouth", "nose_tip"):
                    if name in points:
                        seen_face[name] = float(points[name][1])
                if "eye_L" in points and "eye_R" in points:
                    seen_face["eyes"] = 0.5 * float(points["eye_L"][1] + points["eye_R"][1])
                return (float(points["chin"][1]) if "chin" in points else None), seen_face

            with step("Reading the chin's, the mouth's, the nose's and the eyes' heights from the views"):
                chin_seen, face_seen = seen_heights(keypoints.cast(job.input("keypoints.json"), facts, scene, aligned, head=head_ring)[0])
            if head_ring is not None:
                # the sculpt's face is not where the head ring's picture draws it inside the outline (the generator moves the features
                # against the ears and the hair): the picture's face is set on the sculpt's own chin and mouth, measured on the mold
                # (`jaw_first`: a picture's chin a centimetre off the jaw's underside would be taken for a step of the profile near it),
                # and the heights the landmark rules are given are then the sculpt's own
                with step("Setting the head picture's face on the sculpt's"):
                    own = measure(V, F, guide, chin_seen=chin_seen, face_seen=face_seen, jaw_first=True)
                    head_ring, face_set = keypoints.shift_face(head_ring, {k: own.points[k] for k in keypoints.FACE_ANCHORS})
                    chin_seen, face_seen = seen_heights(keypoints.cast(job.input("keypoints.json"), facts, scene, aligned, head=head_ring)[0])
                feed.log(f"head picture's face set on the sculpt's: shifted {face_set['shiftPx']:+.1f} px ({face_set['shiftMm']:+.1f} mm) so its chin "
                         f"and mouth stand on the sculpt's own, chin {own.points['chin'][1]:.3f} m and mouth {own.points['mouth'][1]:.3f} m "
                         f"({', '.join(f'{k} {v:+.1f} px' for k, v in face_set['offsetsPx'].items())}; the two differ by {face_set['spreadMm']:.1f} mm)")
        jaw = {"jaw_first": True} if head_ring is not None else {}  # the head ring's picture's chin is near enough to mislead the rule
        m = measure(V, F, guide, chin_seen=chin_seen, face_seen=face_seen, **jaw)
        # a pictured ankle far from the foot's own crease is a detector's point on a shin or a heel, not the ankle: both sides go
        # to the rule (a body's two sides come from one source), and the legs are measured again without them
        off = {s: abs(float(guide[f"ankle_{s}"][1]) - m.levels[f"ankle_crease_{s}"]) for s in ("L", "R")
               if guide and f"ankle_{s}" in guide}
        if any(v > ANKLE_AGREE * height for v in off.values()):
            for s in ("L", "R"):
                if guide and f"ankle_{s}" in guide:
                    rejected[f"ankle_{s}"] = (f"seen {off.get(s, 0.0) * 1000:.0f} mm from the foot's crease ({m.levels[f'ankle_crease_{s}']:.3f} m)"
                                              if off.get(s, 0.0) > ANKLE_AGREE * height else "its other side was not seen right")
                    guide.pop(f"ankle_{s}")
            feed.log("pictures' ankles away from the feet's creases (the rule places them): "
                     + "; ".join(f"{k} {v}" for k, v in rejected.items() if k.startswith("ankle")))
            m = measure(V, F, guide, chin_seen=chin_seen, face_seen=face_seen, **jaw)
        if m.source.get("chin") == "pictures":
            feed.log(f"chin: taken at {m.points['chin'][1]:.3f} m, where the front view shows it ({chin_seen:.3f} m)")
        if "chin_picture_off" in m.levels:
            feed.log(f"chin: the sculpt's own jaw, {m.points['chin'][1]:.3f} m; the front view shows the chin "
                     f"{abs(m.levels['chin_picture_off']) * 1000:.0f} mm {'lower' if m.levels['chin_picture_off'] < 0 else 'higher'} ({chin_seen:.3f} m)")
        if m.source.get("nose_tip") == "pictures":
            feed.log(f"nose tip: the profile's most forward point at {m.points['nose_tip'][1]:.3f} m, between the mouth and the eyes "
                     "the front view shows (" + ", ".join(f"{k} {v:.3f} m" for k, v in sorted(face_seen.items())) + ")")
        if m.source.get("nasion") == "pictures":
            feed.log(f"nasion: the profile's deepest point at {m.points['nasion'][1]:.3f} m, by the eye line the front view shows "
                     f"({face_seen['eyes']:.3f} m)")
    feed.log(f"crotch {m.crotch:.3f} m, bust {m.levels['bust']:.3f}, waist {m.levels['waist']:.3f}, hips {m.levels['hips']:.3f}; "
             f"chin {m.points['chin'][1]:.3f}, nose {m.points['nose_tip'][1]:.3f}, nasion {m.points['nasion'][1]:.3f}")
    feed.measured([{"id": "crotch", "on": "mold", "value": m.crotch}, {"id": "bust", "on": "mold", "value": m.levels["bust"]},
                   {"id": "waist", "on": "mold", "value": m.levels["waist"]}])

    feed.step("calibrate", "Measuring the carrier by the same rules", 2, total)
    job.progress("calibrating", 2, total)
    base = dict(carrier.DEFAULT_PHENOTYPE)
    bodies = {}
    for name, gender in (("female", 1.0), ("male", 0.0)):
        if sex in ("auto", name):
            with step(f"Measuring the {name} carrier by the same rules"):
                bodies[name] = calibrate(m, {**base, "gender": gender}, height)
    if sex == "auto":  # the start the joints are first placed by (the body's shape is fitted from both starts below)
        pf = bodies["female"][1].sizes["bust_prominence"]
        pm = bodies["male"][1].sizes["bust_prominence"]
        chosen = "female" if m.sizes["bust_prominence"] >= 0.5 * (pf + pm) else "male"
        feed.log(f"bust prominence {m.sizes['bust_prominence'] * 1000:.0f} mm (carrier female {pf * 1000:.0f}, male {pm * 1000:.0f}): "
                 f"the joints are first placed by the {chosen} carrier")
    else:
        chosen = sex
    phenotype = {**base, "gender": 1.0 if chosen == "female" else 0.0}
    _, cbody, truth = bodies[chosen]
    fill_eyes(m, cbody, (V, F))
    for s in ("L", "R"):
        if f"eye_{s}" in m.points:
            feed.log(f"eye {s}: {m.source[f'eye_{s}']} (recess {m.sizes.get(f'eye_depth_{s}', 0.0) * 1000:.1f} mm)")

    feed.step("joints", "Placing the joints", 3, total)
    job.progress("joints", 3, total)
    rule_joints: dict[str, np.ndarray] = {}
    pictured: dict[str, np.ndarray] = {}
    placed: dict[str, str] = {}
    with step("Placing the joints"):
        if guide:
            pictured, placed = picture_joints((V, F), guide)
        joint_points = place_joints(m, cbody, truth, pictured, rule_joints, slicer=slicer, symmetric=symmetric)
    sources = {j: ("pictures" if j in pictured else "geometry") for j in joint_points}
    apart = {j: float(np.linalg.norm(pictured[j] - rule_joints[j])) for j in pictured if j in rule_joints}
    if pictured:
        feed.log("joints from the pictures (the rules' answer apart): " + ", ".join(
            f"{j} {placed[j]}" + (f" {apart[j] * 1000:.0f} mm" if j in apart else " (no rule answer)") for j in sorted(pictured)))

    crotch_seen = None
    hair = None
    if has_views:
        with step("Aligning the views' heads to the mold"):
            shoulders = float(min(joint_points["shoulder_L"][1], joint_points["shoulder_R"][1]))
            keypoints.align_heads(aligned, silhouettes, shoulders)
            depth = float(0.5 * (joint_points["hip_L"][2] + joint_points["hip_R"][2]))
            crotch_seen = keypoints.picture_crotch(silhouettes, aligned, m.crotch, height, depth)
        if crotch_seen is not None:
            feed.log(f"crotch: the front picture shows it at {crotch_seen:.3f} m, the mold at {m.crotch:.3f} m")
        if silhouettes:
            feed.step("hair", "Reading the hair from the pictures' colours", 3, total)
            t = m.curves["trunk"]
            levels = {"neck": float(m.points["neck_raw"][1]), "knee": float(0.5 * (joint_points["knee_L"][1] + joint_points["knee_R"][1])),
                      "bust": float(m.levels["bust"]), "crotch": float(m.crotch),
                      "trunkHalf": 0.5 * float(np.interp(m.levels["waist"], t["y"], t["width"]))}
            with step("Reading the hair from the pictures' colours"):
                hair = keypoints.hair_by_colour(silhouettes, aligned, (V, F), levels, keypoints.front_face_outline(job.input("keypoints.json")))
            skull_from_hairline(m, V, hair["vertices"], height)
            feed.log(("hair by colour: the head is bald (too little of it leaves the skin's hue or is darker to be a head of hair); "
                      if hair.get("bald") else "hair by colour: ")
                     + f"{hair['hairVertices']:,} of {hair['headVertices']:,} head vertices "
                     f"({hair['seenShare'] * 100:.0f} % seen); skin Lab {', '.join(f'{x:.0f}' for x in hair['skinLab'])}"
                     + (f", hair Lab {', '.join(f'{x:.0f}' for x in hair['hairLab'])}" if hair["hairLab"] else "")
                     + (f"; hairline {m.levels['hairline']:.3f} m, skull {m.sizes['skull_height'] * 1000:.0f} mm tall"
                        if "skull_height" in m.sizes else "; no hairline at the forehead"))

    feed.step("fit", "Fitting the skeleton and the body's shape", 4, total)
    job.progress("fitting", 4, total)
    with step("Fitting the skeleton to the joints"):
        middle, report = solve(m, joint_points, cbody, truth, phenotype, height, (V, F), symmetric=symmetric, log=lambda *_: None)
    shape_t0 = time.monotonic()
    gap = Gap((V, F), None if hair is None else hair["faces"], height)
    middle_posed = carrier.pose(middle)
    before = gap.measure(middle_posed.vertices)
    feed.log(f"the {chosen} middle body lies {before['mean']:.1f} mm from the mold (95 % within {before['p95']:.1f} mm; "
             + ", ".join(f"{k} {v:.1f}" for k, v in before["regions"].items()) + ")")
    free = SHAPE if sex == "auto" else tuple(k for k in SHAPE if k != "gender")
    # the head keeps its own build (the carrier's middle, gender 0 or 1): `sex`, else the brief's `sexHint`, else the side of
    # 0.5 the body's fitted gender lands on (known only after the fit: each start then keeps its own head while it is fitted)
    known = sex if sex != "auto" else hint
    middle_points, middle_body, middle_truth, middle_phenotype, middle_report = joint_points, cbody, truth, phenotype, report
    best = None
    for name in bodies:  # each start (female and male with auto): the joints placed by its calibration, then its shape fitted
        start = {**base, "gender": 1.0 if name == "female" else 0.0}
        if name == chosen:
            js, rep = joint_points, report
        else:
            with step(f"Placing the joints by the {name} carrier"):
                js = place_joints(m, bodies[name][1], bodies[name][2], pictured, {}, slicer=slicer, symmetric=symmetric)
                _, rep = solve(m, js, bodies[name][1], bodies[name][2], start, height, (V, F), symmetric=symmetric, log=lambda *_: None)
        with step(f"Fitting the body's shape from the {name} carrier"):
            got = fit_shape(m, js, rep, start, height, gap, symmetric=symmetric, free=free, log=feed.log,
                            head={**base, "gender": 1.0 if (known or name) == "female" else 0.0})
        feed.log(f"body shape from the {name} carrier: {got['gap']['mean']:.2f} mm from the mold ("
                 + ", ".join(f"{k} {v:.1f}" for k, v in got["gap"]["regions"].items()) + f"; {got['gap']['balanced']:.2f} mm a region) after {got['evaluations']} trials")
        if best is None or got["gap"]["balanced"] < best["gap"]["balanced"]:  # each region once: the chest is small but says most
            best = got
    phenotype = best["phenotype"]
    if sex != "auto":
        fitted_sex, rule = sex, "the sex asked for"
    elif hint:
        fitted_sex, rule = hint, "the brief's words (sexHint)"
    else:
        fitted_sex, rule = ("female" if phenotype["gender"] >= 0.5 else "male"), "the side of 0.5 the body's fitted gender is on"
    head = {**base, "gender": 1.0 if fitted_sex == "female" else 0.0}
    feed.log(f"the head keeps the carrier's middle {fitted_sex} build, decided by {rule}")
    with step("Measuring the fitted carrier by the same rules"):
        _, cbody, truth = calibrate(m, phenotype, height, head)
    with step("Placing the joints by the fitted carrier"):
        joint_points = place_joints(m, cbody, truth, pictured, {}, slicer=slicer, symmetric=symmetric)
    # the head sits where and as large as the middle body's did: its joint and its world size are kept, so the face and ears
    # start from the same prior whatever the body became
    joint_points["skull"] = middle_points["skull"]
    def hold(phenotype: dict[str, float]) -> dict:
        return {"ratio": held_head(middle_report["ratios"]["head"], (middle_phenotype, None), (phenotype, head), height),
                "faceShift": middle_report["faceShift"], "rotation": middle["bones"]["head"]["rotation"]}

    with step("Fitting the skeleton to the joints"):
        fit, report = solve(m, joint_points, cbody, truth, phenotype, height, (V, F), symmetric=symmetric, trunk=best["girths"],
                            head=head, hold_head=hold(phenotype), log=feed.log)
    posed = carrier.pose(fit)
    after = gap.measure(posed.vertices)
    shape_kept = after["mean"] <= (1.0 - SHAPE_GAIN) * before["mean"]
    if not shape_kept:  # not clearly closer: the middle body stays (with the head's build)
        feed.log(f"the fitted body ({after['mean']:.1f} mm) is not {SHAPE_GAIN * 100:.0f} % closer to the mold than the middle body "
                 f"({before['mean']:.1f} mm): the middle body is kept")
        joint_points, cbody, truth, phenotype = middle_points, middle_body, middle_truth, middle_phenotype
        with step("Fitting the skeleton to the joints"):
            fit, report = solve(m, joint_points, cbody, truth, phenotype, height, (V, F), symmetric=symmetric, head=head,
                                hold_head=hold(phenotype), log=feed.log)
        posed = carrier.pose(fit)
        after = gap.measure(posed.vertices)
    shape_seconds = time.monotonic() - shape_t0
    for s in ("L", "R"):  # the ball where standing the foot flat put it (its height; its place along and across the foot the rule's)
        joint_points[f"ball_{s}"] = np.asarray(report["soles"][s]["ball"], np.float64)
    feed.log("body shape: " + ", ".join(f"{k} {phenotype[k]:.2f}" for k in SHAPE)
             + f"; {before['mean']:.1f} mm from the mold before, {after['mean']:.1f} mm after (95 % within {before['p95']:.1f}, "
             f"{after['p95']:.1f} mm); {shape_seconds:.1f} s")
    c = carrier.load()
    names = joint_bones(phenotype)
    residual = {j: float(np.linalg.norm(posed.heads[c.bones.index(b)] - joint_points[j])) for j, b in names.items()}
    # with `symmetric` a chain takes the mean of its sides' lengths, so its end lands off its own landmark by the share of the
    # difference: that part is the asked-for symmetry, not a miss; the skull's joint moves with the face's placement
    missed = {j: max(0.0, r - report.get("sharedOffsets", {}).get(j, 0.0)) for j, r in residual.items()}
    worst = max(missed, key=missed.get)
    share, outside = inside_share((V, F), posed)
    # each limb segment's length measured between its two joints, left against right
    uneven = {}
    for k, start in SEGMENT_START.items():
        a, b = (float(np.linalg.norm(joint_points[f"{k}_{s}"] - joint_points[f"{start}_{s}"])) for s in ("L", "R"))
        uneven[k] = abs(a - b) / max(0.5 * (a + b), 1e-9) * 100.0
    lr_limb = max(uneven, key=uneven.get)
    lr = uneven[lr_limb]
    feed.log(f"joint residual max {missed[worst] * 1000:.1f} mm ({worst}); left/right lengths differ by up to {lr:.1f} % ({lr_limb}); "
             f"bones inside {share * 100:.1f} %"
             + (f" (out: {', '.join(outside[:6])})" if outside else ""))
    places, feet, along, mirrored = anatomy_checks(m, slicer, posed, report, height, joint_points)
    worst_place = max(places, key=lambda k: places[k]["share"])
    worst_along = max(along, key=along.get)
    feed.log("joints from where anatomy puts them across their limbs (share of the radius): "
             + ", ".join(f"{k} {v['share']:.2f}" for k, v in places.items())
             + "; ankles " + ", ".join(f"{s} {v['ankleMm']:.0f} mm ({v['ankleFoot']:.2f} of the foot, foot pitched {v['pitchDeg']:.0f} deg)"
                                       for s, v in feet.items())
             + "; soles (heel, forefoot) " + ", ".join(f"{s} {v['heelMm']:.1f}, {v['forefootMm']:.1f} mm" for s, v in feet.items())
             + "; left against right along the limbs " + ", ".join(f"{k} {v:.3f}" for k, v in along.items()))

    feed.step("write", "Writing the skeleton", 5, total)
    job.progress("writing", 5, total)
    landmarks = to_json(m, joint_points)
    for j, b in names.items():
        landmarks["points"][j]["bone"] = b
        landmarks["points"][j]["source"] = sources[j]
        if j in pictured:
            landmarks["points"][j]["placed"] = placed[j]
            landmarks["points"][j]["views"] = triangulated[j]["views"]
        if j in apart:
            landmarks["points"][j]["ruleApartMm"] = apart[j] * 1000.0
    for name, src in m.source.items():
        if name in landmarks["points"]:
            landmarks["points"][name]["source"] = src
    landmarks["levels"]["crotchSource"] = m.source.get("crotch", "geometry")
    if hair is not None:
        import base64

        landmarks["hair"] = {"rule": "colour", "faces": int(len(F)), "hairFaces": int(hair["faces"].sum()),
                             "packed": base64.b64encode(np.packbits(hair["faces"]).tobytes()).decode("ascii"),
                             "skinPacked": base64.b64encode(np.packbits(hair["seenSkin"]).tobytes()).decode("ascii"),
                             "skinLab": hair["skinLab"], "hairLab": hair["hairLab"], "limit": hair["limit"], "seenShare": hair["seenShare"]}
    else:
        landmarks["hair"] = {"rule": "geometry"}
    if triangulated:
        landmarks["pictures"] = {k: {**v, **({"turnedDown": rejected[k]} if k in rejected else {})} for k, v in triangulated.items()}
    landmarks["faceMeasured"] = bool(report["faceMeasured"])
    landmarks["sex"] = fitted_sex
    disagreements: list[dict] = []
    if has_views:
        landmarks["views"] = {k: {kk: (vv if kk != "head" else {"shiftPx": vv["shiftPx"], "scale": vv["scale"]})
                                  for kk, vv in v.items() if kk not in ("width", "height", "before", "after")} for k, v in aligned.items()}
        if aligned:
            feed.log("views aligned to the mold (body, head): " + ", ".join(
                f"{k} {np.hypot(*v['shiftPx']):.1f}, {np.hypot(*v.get('head', v)['shiftPx']):.1f} px" for k, v in aligned.items()))
        with step("Casting the detector's points onto the mold"):
            detected, counts, widths = keypoints.cast(job.input("keypoints.json"), facts, scene, aligned, head=head_ring)
            face = keypoints.face_targets(job.input("keypoints.json"), facts, scene, aligned, None if hair is None else hair["faces"],
                                          float(m.points["nose_tip"][2]), head=head_ring)
            if head_ring is not None:  # for the record: where the body ring's views would have put the same points
                body_detected = keypoints.cast(job.input("keypoints.json"), facts, scene, aligned)[0]
                body_face = keypoints.face_targets(job.input("keypoints.json"), facts, scene, aligned, None if hair is None else hair["faces"],
                                                   float(m.points["nose_tip"][2]))
                apart_named = keypoints.source_distances(detected, body_detected)
                apart_face = keypoints.source_distances({k: np.asarray(v) for k, v in (face or {}).get("points", {}).items()},
                                                        {k: np.asarray(v) for k, v in (body_face or {}).get("points", {}).items()})
                feed.log("head picture's points against the body views': " + ", ".join(f"{k} {v:.1f} mm" for k, v in apart_named.items())
                         + (f"; the {len(apart_face)} face points both cast: median {np.median(list(apart_face.values())):.1f}, largest "
                            f"{max(apart_face.values()):.1f} mm" if apart_face else ""))
        if face is not None:
            portrait = (kp.get("portrait") or {})
            marks = ((portrait.get("person") or {}).get("face") or {}).get("landmarks")
            if marks and portrait.get("image"):
                face["portrait"] = {"image": portrait["image"], "points": {str(q["name"]): [float(q["x"]), float(q["y"])] for q in marks}}
            landmarks["face"] = face
            feed.log(f"face: {len(face['points'])} of {len(face['pixels'])} {'head ring' if head_ring is not None else 'front-view'} face points cast onto the mold"
                     + ("; the portrait's points kept for the face's check" if "portrait" in face else ""))
        disagreements = keypoints.merge(landmarks["points"], detected, counts)
        landmarks["sizes"].update(widths)
        landmarks["detector"] = {"points": {k: [float(x) for x in v] for k, v in detected.items()}, "disagreements": disagreements}
        words = [f"{d['id']} " + ("new" if d["distanceMm"] is None else f"{d['distanceMm']:.0f} mm from the geometry's") + f" (kept the {d['used']}'s)"
                 for d in disagreements]
        feed.log(f"detector: {len(detected)} face points from the views; " + (", ".join(words) or "all agree with the geometry"))
    job.output("landmarks.json").write_text(json.dumps(landmarks))
    job.output("fit.json").write_text(json.dumps(fit))
    bones = []
    for i, b in enumerate(c.bones):
        p = int(c.parents[i])
        bones.append({"name": b, "parent": None if p < 0 else c.bones[p], "head": [float(x) for x in posed.heads[i]],
                      "tail": [float(x) for x in posed.tails[i]], "matrix": [[float(x) for x in r] for r in posed.matrices[i]],
                      "length": float(fit["bones"][b]["length"]), "girth": float(fit["bones"][b]["girth"])})
    job.output("skeleton.json").write_text(json.dumps({"schema": "aistudio.grow.skeleton/1", "carrier": carrier.NAME, "bones": bones}))
    BV, BF = bone_mesh(posed)
    write_glb(job.output("skeleton.glb"), [Part("skeleton", BV, BF, material={"color": [0.85, 0.25, 0.2, 1.0]})])
    write_glb(job.output("proxy.glb"), [Part("proxy", posed.vertices, c.faces.astype(np.int64), uv=c.uvs, face_uv=c.face_uvs)])
    feed.part("bone", "skeleton", BV * 1000.0, BF, max_faces=len(BF))
    feed.part("skin", "proxy", posed.vertices * 1000.0, c.faces, max_faces=len(c.faces))

    metrics = [metric(f"residual_{j}", f"Joint off its landmark: {j}", residual[j] * 1000.0, "mm", "joints") for j in sorted(residual)]
    metrics += [metric(f"uneven_{k}", f"Left/right length difference measured: {LIMB_WORDS[k]}", v, "%", "lengths") for k, v in uneven.items()]
    metrics += [metric(f"length_{k}", f"Length scale {k}", v, "", "lengths") for k, v in report["lengths"].items()]
    metrics += [metric(f"ratio_{k}", f"Measured ratio {k}", v, "", "ratios") for k, v in report["ratios"].items()]
    metrics += [metric(f"girth_{k}", f"Girth scale {k}", v, "", "girths") for k, v in report["girths"].items()]
    metrics += [metric("inside", "Main bones inside the mold", share * 100.0, "%", "skeleton"),
                metric("crotch", "Crotch height", m.crotch, "m", "levels"),
                metric("bust", "Bust height", m.levels["bust"], "m", "levels"),
                metric("waist", "Waist height", m.levels["waist"], "m", "levels"),
                metric("hips", "Hip height", m.levels["hips"], "m", "levels")]
    for j in sorted(joint_points):
        if j in apart:
            metrics.append(metric(f"pictures_apart_{j}", f"Pictures' joint from the rules' answer: {j}", apart[j] * 1000.0, "mm", "pictures"))
    for k, v in places.items():
        metrics.append(metric(f"place_{k}", f"Joint from where anatomy puts it in its limb's section: {k} (share of the radius)",
                              v["share"], "", "joints"))
        metrics.append(metric(f"place_{k}_front", f"... front to back (+ in front): {k}", v["frontMm"], "mm", "joints"))
        metrics.append(metric(f"place_{k}_side", f"... side to side: {k}", v["sideMm"], "mm", "joints"))
    for s, v in feet.items():
        metrics += [metric(f"ankle_height_{s}", f"Ankle's height ({s})", v["ankleMm"], "mm", "feet"),
                    metric(f"ankle_stature_{s}", f"Ankle's height over the body's ({s})", v["ankleStature"] * 100.0, "%", "feet"),
                    metric(f"ankle_foot_{s}", f"Ankle's height over the foot's length ({s})", v["ankleFoot"], "", "feet"),
                    metric(f"ankle_crease_{s}", f"Ankle's crease (where the leg's front turns into the instep) ({s})", v["creaseMm"], "mm", "feet"),
                    metric(f"heel_lift_{s}", f"Heel off the floor in the sculpt, which the fit stands flat ({s})", v["liftMm"], "mm", "feet"),
                    metric(f"foot_pitch_{s}", f"Foot's bones pitched down from the ankle to the ball ({s})", v["pitchDeg"], "deg", "feet"),
                    metric(f"sole_heel_{s}", f"Heel's lowest point above the floor ({s})", v["heelMm"], "mm", "feet"),
                    metric(f"sole_forefoot_{s}", f"Forefoot's lowest point above the floor ({s})", v["forefootMm"], "mm", "feet"),
                    metric(f"foot_girth_{s}", f"Foot's girth that stands it on the floor ({s})", v["girth"], "", "feet"),
                    metric(f"foot_width_girth_{s}", f"Foot's girth its measured width gave ({s})", v["widthGirth"], "", "feet"),
                    metric(f"ball_height_{s}", f"Ball's height standing the foot flat (the rule's: {v['ruleBallMm']:.0f} mm) ({s})",
                           v["ballMm"], "mm", "feet"),
                    metric(f"foot_stood_{s}", f"Foot stood flat by its ball's height (1) or its lowest point only (0) ({s})",
                           1.0 if v["stood"] else 0.0, "", "feet"),
                    metric(f"toes_girth_{s}", f"Toes' girth that stands them on the floor ({s})", v["toesGirth"], "", "feet")]
    metrics += [metric(f"along_{k}", f"Left against right along the limb: {k}", v, "", "symmetry") for k, v in along.items()]
    metrics += [metric(f"mirrored_{k}", f"Left joint against the right one mirrored: {k}", v, "mm", "symmetry") for k, v in mirrored.items()]
    metrics.append(metric("face_shift", "Head moved to put its face on the mold's", float(np.linalg.norm(report["faceShift"])) * 1000.0,
                          "mm", "head"))
    metrics.append(metric("face_measured", "Face measured on the mold (1) or hidden (0: the head is not placed by it)",
                          1.0 if report["faceMeasured"] else 0.0, "", "head"))
    metrics.append(metric("joints_from_pictures", "Joints placed from the pictures", len(pictured), "", "pictures"))
    metrics += [metric(f"shape_{k}", f"Body shape: {k} (0 to 1)", phenotype[k], "", "shape") for k in SHAPE]
    for key, words, g in (("before", "the middle body", before), ("after", "the fitted body", after)):
        metrics.append(metric(f"gap_{key}_mean", f"Distance to the mold, {words}: mean both ways", g["mean"], "mm", "shape"))
        metrics.append(metric(f"gap_{key}_p95", f"Distance to the mold, {words}: 95th percentile", g["p95"], "mm", "shape"))
        metrics.append(metric(f"gap_{key}_balanced", f"Distance to the mold, {words}: mean of the regions", g["balanced"], "mm", "shape"))
        metrics += [metric(f"gap_{key}_{r}", f"Distance to the mold, {words}: {r}", v, "mm", "shape") for r, v in g["regions"].items()]
    metrics.append(metric("shape_seconds", "Time to fit the body's shape", shape_seconds, "s", "shape"))
    metrics.append(metric("shape_kept", "Fitted body kept (1) or the middle body (0: the fit was not clearly closer)",
                          1.0 if shape_kept else 0.0, "", "shape"))
    metrics.append(metric("head_female", "The head's build: female (1) or male (0)", head["gender"], "", "shape"))
    if crotch_seen is not None:
        metrics.append(metric("crotch_seen", "Crotch height in the front picture", crotch_seen, "m", "levels"))
    t = m.curves["trunk"]
    chest = 0.5 * float(np.interp(m.levels["bust"], t["y"], t["width"]))
    arm_free = max(abs(float(m.points[f"armpit_{s}"][0])) for s in ("L", "R")) / max(chest, 1e-6)
    head_height = float(m.sizes.get("skull_height", m.sizes["head_height"]))
    head_proportion = head_height / max(float(m.sizes["face_height"]), 1e-6)
    metrics.append(metric("head_height", "Head height (the skull's under the hair when the pictures showed the hairline)", head_height,
                          "m", "head"))
    metrics.append(metric("head_proportion", "Head height over the face's height", head_proportion, "", "head"))
    metrics.append(metric("hair_rule", "Hair read from the pictures' colours (1) or the head's shape (0)", 1.0 if hair is not None else 0.0, "", "head"))
    if hair is not None:
        metrics.append(metric("hair_faces", "Mold faces that are hair by colour", float(hair["faces"].sum()), "", "head"))
    metrics.append(metric("armpit_reach", "Armpits from the middle line, in half widths of the chest", arm_free, "", "levels"))
    metrics.append(metric("detector_disagreements", "Detector points away from the geometry's", len(disagreements), "", "face"))
    if head_ring is not None:
        metrics += [metric("head_view_iou_placed", "Head ring's picture against the mold's head over the rows above the neck: overlap, camera as placed",
                           head_ring["iou"]["before"], "", "face"),
                    metric("head_view_iou", "Head ring's picture against the mold's head over the rows above the neck: overlap, aligned",
                           head_ring["iou"]["after"], "", "face"),
                    metric("head_view_outline", "Head ring's picture: the mold's outline from the picture's, aligned (per 1024 px)",
                           head_ring["contourPx"]["after"], "px", "face"),
                    metric("face_shift", "Head ring's picture: the face's shift onto the sculpt's chin and mouth", face_set["shiftMm"], "mm", "face"),
                    metric("face_spread", "Head ring's picture: the chin's and the mouth's own shifts apart", face_set["spreadMm"], "mm", "face")]
        metrics += [metric(f"head_vs_body_{k}", f"Face point from the head ring's picture against the body views': {k}", v, "mm", "face")
                    for k, v in apart_named.items()]
        if apart_face:
            metrics.append(metric("head_vs_body_face_median", "The 68 face points both pictures cast: median distance between the two", float(np.median(list(apart_face.values()))), "mm", "face"))
            metrics.append(metric("head_vs_body_face_max", "The 68 face points both pictures cast: largest distance between the two", max(apart_face.values()), "mm", "face"))
    # the profile's nose and nasion against the heights the front view shows
    nose_place = nasion_off = None
    if "mouth" in face_seen and "eyes" in face_seen and face_seen["eyes"] - face_seen["mouth"] > 1e-4:
        nose_place = (float(m.points["nose_tip"][1]) - face_seen["mouth"]) / (face_seen["eyes"] - face_seen["mouth"])
        metrics.append(metric("nose_place", "Nose tip between the mouth (0) and the eye line (1) the front view shows", nose_place, "", "face"))
    if "eyes" in face_seen:
        nasion_off = abs(float(m.points["nasion"][1]) - face_seen["eyes"]) / max(float(m.sizes["head_height"]), 1e-6)
        metrics.append(metric("nasion_seen", "Nasion's height off the front view's eye line (share of the head's height)", nasion_off, "", "face"))
    for s in ("L", "R"):
        if f"eye_{s}" in m.confidence:
            metrics.append(metric(f"eye_confidence_{s}", f"Eye found ({s})", m.confidence[f"eye_{s}"], "", "face"))
    gates = [
        gate("residual", "Largest joint distance from its landmark (beyond the shared length)", missed[worst] * 1000.0, RESIDUAL_MM, "mm", "<=",
             f"The worst is {worst}; the bone chains cannot reach the measured joints."),
        gate("left_right", "Largest left/right length difference of a limb", lr, LR_PERCENT, "%", "<=",
             f"The {LIMB_WORDS[lr_limb]} is {lr:.0f} % longer on one side than the other: one side of the sculpt is broken there."),
        gate("arms_free", "Armpits from the middle line, in half widths of the chest", arm_free, ARM_FREE, "", "<=",
             "An arm stays joined to the trunk past where an armpit can be: the sculpt's arm is webbed to the body."),
        *([gate("crotch_seen", "Legs joined below where the front picture shows them apart",
                max(crotch_seen - m.crotch, 0.0) / height * 100.0, CROTCH_SEEN * 100.0, "% of height", "<=",
                f"The mold's legs join at {m.crotch:.2f} m but the front picture shows them apart up to {crotch_seen:.2f} m: "
                "the sculpt's thighs are fused.")] if crotch_seen is not None else []),
        *([gate("nose_low", "Nose tip between the mouth (0) and the eye line (1) the front view shows", nose_place, NOSE_PLACE[0], "", ">=",
                f"The profile's nose tip is at {m.points['nose_tip'][1]:.3f} m, at or under the mouth the front view shows "
                f"({face_seen['mouth']:.3f} m): the lips or the chin were taken for the nose, and the face is measured wrong."),
           gate("nose_high", "Nose tip between the mouth (0) and the eye line (1) the front view shows", nose_place, NOSE_PLACE[1], "", "<=",
                f"The profile's nose tip is at {m.points['nose_tip'][1]:.3f} m, at or over the eyes the front view shows "
                f"({face_seen['eyes']:.3f} m): the brow was taken for the nose, and the face is measured wrong.")]
          if nose_place is not None else []),
        *([gate("nasion_seen", "Nasion's height off the front view's eye line (share of the head's height)", nasion_off, NASION_AGREE, "", "<=",
                f"The nasion is at {m.points['nasion'][1]:.3f} m but the front view shows the eyes at {face_seen['eyes']:.3f} m: "
                "the face's height (chin to nasion) is measured wrong, and the head is sized by it.")]
          if nasion_off is not None else []),
        *([gate("head_view_iou", "Head ring's picture against the mold's head (overlap over the rows above the neck)", head_ring["iou"]["after"],
                HEAD_IOU, "", ">=",
                "The head ring's picture does not sit on the mold's head through the graft's camera: the face's points would land on the wrong "
                "places (the graft or the picture is not this sculpt's).")] if head_ring is not None else []),
        *([gate("face_shift", "Head picture's face shift onto the sculpt's (share of the face's height)",
                abs(face_set["shiftMm"]) / max(float(m.sizes["face_height"]) * 1000.0, 1e-6), FACE_SHIFT, "", "<=",
                f"The sculpt's chin and mouth lie {abs(face_set['shiftMm']):.0f} mm from the head picture's: its face is not this sculpt's face."),
           gate("face_spread", "Head picture's chin and mouth shifts apart (share of the face's height)",
                face_set["spreadMm"] / max(float(m.sizes["face_height"]) * 1000.0, 1e-6), FACE_SPREAD, "", "<=",
                f"The picture's chin and mouth lie {face_set['spreadMm']:.0f} mm apart from the sculpt's own: the face is stretched, not moved, "
                "so one shift cannot set it on the sculpt.")] if head_ring is not None else []),
        gate("head_low", "Head height over the face's height", head_proportion, HEAD_PROPORTION[0], "", ">=",
             "The head is short for its face: the face or the skull was measured wrong."),
        gate("head_high", "Head height over the face's height", head_proportion, HEAD_PROPORTION[1], "", "<=",
             "The head is tall for its face: the hair may have been taken for the skull."),
        gate("joint_place", "Largest distance of a limb joint from where anatomy puts it in its section (share of the radius)",
             places[worst_place]["share"], PLACE_SHARE, "", "<=",
             f"The {worst_place} lies {places[worst_place]['share']:.2f} of its limb's radius from where anatomy puts it: it is on the "
             "limb's side, not in its middle."),
        gate("ankle_low", "Lowest ankle's height over its foot's length", min(v["ankleFoot"] for v in feet.values()), ANKLE_FOOT[0], "",
             ">=", "An ankle sits too low for its foot: the ankle was taken in the foot (a fragment of the sole, the heel)."),
        gate("ankle_high", "Highest ankle's height over its foot's length", max(v["ankleFoot"] for v in feet.values()), ANKLE_FOOT[1], "",
             "<=", "An ankle sits too high for its foot: the ankle was taken up the shin, and the foot's bones pitch down to the ball."),
        gate("soles", "Largest gap of a heel or a forefoot above the floor", max(max(v["heelMm"], v["forefootMm"]) for v in feet.values()),
             SOLE_GAP_MM * height / 1.62, "mm", "<=",
             "A foot does not stand flat on the floor: its heel or its forefoot is lifted (the ankle or the ball is misplaced)."),
        gate("soles_under", "Lowest point of a sole against the floor", min(min(v["heelMm"], v["forefootMm"]) for v in feet.values()),
             -1.0, "mm", ">=", "A sole goes through the floor: its girth could not stand it on the floor."),
        *([gate("along", "Left against right along the limbs (shares)", along[worst_along], ALONG, "", "<=",
                f"The {worst_along} differs between the sides along its limb: the joints were not evened.")] if symmetric else []),
        gate("inside", "Main bones inside the mold", share * 100.0, INSIDE * 100.0, "%", ">=",
             "Bones poke out of the sculpt: " + ", ".join(outside[:6]) if outside else "Every main bone is inside."),
        gate("shape_gap", "Fitted body's mean distance to the mold (no more than the middle body's)", after["mean"],
             before["mean"] + SHAPE_SLACK_MM, "mm", "<=",
             f"The fitted body lies {after['mean']:.1f} mm from the mold, farther than the carrier's middle body "
             f"({before['mean']:.1f} mm): the body-shape fit went wrong."),
    ]
    job.output("skeleton.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}))

    feed.step("look", "Drawing the contact sheet", 6, total)
    job.progress("drawing", 6, total)
    SV, SF = spheres([np.asarray(p) for p in joint_points.values()] + [m.points[k] for k in ("chin", "nose_tip", "nasion", "mouth")
                                                                        + tuple(f"eye_{s}" for s in "LR" if f"eye_{s}" in m.points)],
                     0.006)
    parts = [Part("mold", V, F), Part("proxy", posed.vertices, c.faces.astype(np.int64)), Part("skeleton", BV, BF), Part("landmarks", SV, SF)]
    styles = {"mold": look.Style((0.8, 0.8, 0.8), 0.3), "proxy": look.Style((0.45, 0.6, 0.85), 0.45),
              "skeleton": look.Style((0.85, 0.2, 0.15), 1.0), "landmarks": look.Style((0.95, 0.8, 0.1), 1.0)}
    focus = look.closeups(landmarks["points"], landmarks.get("frames"))
    close = tuple(k for k in ("face", "palm", "handBack", "foot") if k in focus)
    # the fitted body and the middle body beside it, each coloured by its signed distance to the mold (blue inside, red outside)
    import open3d as o3d

    reach = SHAPE_HEAT_MM * height / 1.62 / 1000.0

    def heat(P: np.ndarray) -> look.Style:
        d = gap.scene.compute_signed_distance(o3d.core.Tensor(P.astype(np.float32))).numpy().astype(np.float64)
        return look.Style(heat=d, heat_range=(-reach, reach))

    body_views = ("front", "side", "back", "threeQuarter")
    rows = [("", parts, ("front", "side", "threeQuarter") + close, styles),
            ("fitted body", [Part("proxy", posed.vertices, c.faces.astype(np.int64))], body_views, {"proxy": heat(posed.vertices)}),
            ("middle body", [Part("proxy", middle_posed.vertices, c.faces.astype(np.int64))], body_views,
             {"proxy": heat(middle_posed.vertices)})]
    look.contact_rows(rows, job.output("look.png"), size=384, mode="heat", focus=focus,
                      title=f"skeleton: worst joint {missed[worst] * 1000:.1f} mm ({worst}), bones inside {share * 100:.1f} %; "
                            f"body to the mold {before['mean']:.1f} -> {after['mean']:.1f} mm (blue inside, red outside, "
                            f"+-{SHAPE_HEAT_MM * height / 1.62:.0f} mm); " + ", ".join(f"{k} {phenotype[k]:.2f}" for k in SHAPE))
    feed.picture("look.png", "view")
    feed.step("done", "Skeleton ready", total, total)
    job.progress("done", total, total)
    return {"sex": fitted_sex, "phenotype": {k: phenotype[k] for k in SHAPE}, "shapeKept": shape_kept, "gapMm": [before["mean"], after["mean"]],
            "residualMm": missed[worst] * 1000.0, "inside": share, "leftRightPercent": lr,
            "gates": {g["id"]: g["ok"] for g in gates}, "seconds": time.monotonic() - t0}


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Placing the skeleton"):
        return _run(job)
