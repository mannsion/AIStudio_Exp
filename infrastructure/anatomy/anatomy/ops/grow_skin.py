"""`grow_skin` (CPU): the skin, the last layer of the body (`docs/grow.md`, Skin; `anatomy/grow/skin.py`, `anatomy/grow/relief.py`). The order
is the anatomy's own: the skeleton, then the body's boundary fitted to the sculpt (`grow_body`: the solve), then the flesh grown inside it
(`grow_flesh`), then the skin over all of it. This op does not solve again: the body's surface is the skin's base; it makes the fine skin and
its relief, cuts the hair, draws the face, measures the face and the head against the sculpt and the pictures, and checks the skin against
the flesh under it.

Inputs: `body.npz` (`grow_body`'s: `vertices`, `trust`, `deviation`, `prior`, `passes`, the cranium's record), `mold.glb`, `fit.json`,
`landmarks.json`, `bones.glb`, `muscles.glb` and `fat.glb` (`grow_flesh`'s); optional: `graft.json` (the head was sculpted on its own), and
for the face's comparison in `look.png` the front view's picture by its camera row's flat name (landmarks.json `face.file`, else
`view00_azim000.png`) and `portrait.png` with `portrait.json` (its points are also in landmarks.json `face.portrait`); each left out is
said in the log. The face's layout is found again from the mold and the pictures (`grow_body.prepare`, a few seconds, deterministic) and
checked against `body.npz`'s `prior`: a body made from other inputs is refused. Params: `detail` (bool, default true: also write
`skin.hi.glb`, twice subdivided and moved onto the trusted mold, `relief.fit`); any other param (`fairness` and `symmetry` are
`grow_body`'s) is ignored and said in the log.

Outputs: `skin.glb` (node `skin`: every carrier vertex in the carrier's order, with its UVs), `skin.npz` (`vertices` (N, 3),
`trust` (N,), `deviation` (N,) signed distance to the mold in metres, NaN off the skin, `prior` (N, 3) the carrier the solve started from
(fitted, the face moved onto the pictures), `hair` the mold's hair face count: the body's, unchanged; and the body's `premap` (N, 3) and `mirrored` (N,) when its head was moved: where the
skin was matched to the sculpt before the head map, an ear replaced by the other's mirror image on its twin's place, `grow_paint` reads the views there), `skin.deviation.glb` (vertex colours:
blue inside, white on, red outside the mold, +-5 mm), `skin.trust.glb` (vertex colours: black untrusted to green trusted), `skin.hi.glb` (when
`detail`), `skin.fine.npz` and `skin.fine.glb` (when `detail`: the fine skin, `relief.fine_skin`; the npz holds `vertices`, `faces`, `uvs`,
`face_uvs`, `source_a`/`source_b` the carrier vertices each fine vertex is the mean of, `face_parent` the carrier face of each fine face,
`allowed` the relief share and `seat` where it keeps the base's surface), `hair.glb` (node `hair`: the mold's hair as a separate closed solid
in the character frame, closing just under the scalp, at most 60 000 faces, with normals; not written when the mold has no hair),
`skin.metrics.json`, `look.png`.

The face (when landmarks.json has the pictures' 68 face points, `anatomy/grow/face.py`; `grow_body` fitted it): the portrait's layout
registered to the front view, with each eye's opening measured on the portrait, the mouth seated on the sculpt as one piece, each eye seated in
the picture's opening as one piece, the head warped onto the brows' points and about the mouth and eyes, the nose onto the mold's tip, the
brows' points held in the solve, and the mold followed fully where its surface is real (the sculpt decides the face's shape; its eyes, its
hair and its slabs are not followed; the jaw's points hold nothing). `look.png` ends with a row comparing the solved head with the front view
and the portrait through their cameras.

When `body.npz` holds the head map `grow_body` fitted to the portrait (`headmap_*`), the sculpt's head is carried through the same map before the skin is compared
with it, before the skin's detail and its hair are taken from it and before the look sheet draws it (`head_map.carry`): the gates ask whether the skin still follows
the sculpt as the portrait reshaped it. Without a map nothing is carried.

Gates (today's, with today's ids): deviation from the mold in trusted regions (mean and 95th percentile), the offset field's roughness where
the mold is not trusted, self-intersections (no more than the fitted carrier had) and flipped triangles (none) against the fitted carrier;
the face's points against the front view's and the portrait's (median), each eye's opening across (EYE_WIDTH) and up and down (EYE_HEIGHT) and
the mouth's width (MOUTH_WIDTH) over the picture's, the nose's tip from the mold's (NOSE_TIP_MM), the face under the nose's mean distance from
the mold (LOWER_FACE_MM), each part of the head (brow, nose, cheeks, jaw, outline) against the sculpt where it is real, both ways
(`face.surface_fit`: at most FIT_SHARE of it more than face.FIT_FAR off either way), each eye seen through its lids (EYES_SEEN of its rim, the
rig's rule), the cranium under the hair (its form within CRANIUM_FORM_MM, inside the hair); five separate fingers and toes a side, the head's
width against the face's height (HEAD_WIDTH), each long ear's tip (EAR_TIP_MM), the share of the hair-coloured sculpt inside the hair solid
(HAIR_COVERED; only when a hair solid was made), and for a head sculpted on its own the head's sides and the throat against the sculpt.
And what only this order can check: the skin lies outside the flesh. `cover_least`: the least thickness of tissue under the skin (to the
nearest muscle or bone), at the 1st percentile of the skin's vertices, at least COVER_LEAST_MM; `cover_flesh_out`: the share of the skin's
vertices (the skin's own surface: not the mouth's bag nor the eye sockets, inside the head by design) with a muscle or a bone at or above
the surface, at most COVER_OUT_SHARE; `cover_fat_out`: the same for the fat's inner boundary.
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.grow import carrier, look
from anatomy.grow import skin as solver
from anatomy.grow.meshio import Part, read_parts, write_glb
from anatomy.grow import relief as fine_relief
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops.grow_body import DEVIATION_MEAN_MM, DEVIATION_P95_MM, ROUGHNESS_MM, UNTRUSTED, THROAT_DOWN, THROAT_HALF, _params, prepare
from anatomy.ops.grow_mold import gate, metric

OP = "grow_skin"
HEAD_WIDTH = (1.0, 2.6)  # the head's width over the face's height: a human's is about 1.2 to 1.4, a stylised face's up to about 2.2
FACE_FRONT_PCT = 8.0  # median distance of the solved face points from the front view's, as a share of the eyes' outer spacing
FACE_PORTRAIT_PCT = 10.0  # ... and from the portrait's through a camera fitted to them
EYE_WIDTH = (0.8, 1.25)  # each eye's opening across over the picture's outline's (face.measures)
EYE_HEIGHT = (0.6, 1.6)  # ... and up and down (the rig needs an opening; the lids' rims are held by rows, the opening by their scaling)
MOUTH_WIDTH = (0.8, 1.2)  # the mouth's corners' spacing over the picture's (good faces measure 0.83 to 0.95)
NOSE_TIP_MM = 6.0  # the nose's tip at most this far from the mold's
HEAD_GAP_MM = 10.0  # a head sculpted on its own: the skin's head at most this far inside the sculpt's, at any height. Measured on the two sculpts of
# the first such character: 6.3 and 8.9 mm (the cap is about 4 mm; the rest is the crown's roundness and the hair about the knot); 10 mm is the
# larger plus a margin of one. A bald sculpt (no hair on the mold) measures the bare head: about 0.
HEAD_OUTSIDE_MM = 2.0  # ... and at most this far outside it (the signed distance in thin hair is noisy to a millimetre or two)
CAP_INSIDE_PCT = 5.0  # a head sculpted on its own: the cranium's depth under the sculpt's surface is read at this percentile (a few vertices
# about the ear's root and the hair's edge are dragged out by what is round them: the least of 254 was 7 mm out, the 5th percentile is 0.6 mm in)
THROAT_P95_MM = 5.0  # a head sculpted on its own: the throat's 95th percentile distance from the sculpt
FIT_SHARE = 0.4  # at most this share of a part of the head (brow, nose, cheeks, jaw, outline) lies more than face.FIT_FAR off the
# sculpt either way, skin from sculpt or sculpt from skin, where the sculpt is real (a mean of 4.5 mm passed a face 39 % of
# which lay more than 3 mm inside the sculpt: before this change faces measured 0.41 to 1.00 in their worst part, sound
# ones 0.07 to 0.12)
EYES_SEEN = 0.5  # each eye seen through at least this share of its lids' rim (the rig's own rule)
CRANIUM_FORM_MM = 4.0  # the cranium under the hair at most this far off the placed skull's form (95th percentile)
CAP_FORM_MM = 5.0  # ... under a tight cap (the sculpt's own skull): the vertices about an ear's root and the hair's edge are dragged off it by what is round
# them (4.1 and 2.6 mm on the two sculpts of the first such character)
LOWER_FACE_MM = 3.0  # the face under the nose (cheeks, jaw, chin; not the lips) from the mold, mean where trusted: a mouth and chin
# standing off the sculpt as a muzzle measured 3.1 to 5.3 mm on four of five kinds of face, and sound ones measure 1.0 to 2.0
EAR_TIP_MM = 5.0  # the sculpt's long ear's tip from the skin, and the ear's reach past it (the goblin's measure 0.8 and 3.1 mm,
# and 0; the short fin the carrier's ear made before long ears were shaped left the tip 8.2 and 8.8 mm off)
# the ear's surface against the sculpt's is reported, not gated: the short fin measured as close as the shaped ear (the sculpt's
# ear from the skin 3.2 and 3.9 mm against 4.0 and 4.2; its outer half 2.8 and 3.5 against 1.5 to 2.5), so no limit there fails
# only the fault
HAIR_COVERED = 0.9  # at least this share of the sculpt's hair-coloured surface lies inside (or on) the hair solid


STEPS = 9  # the op's steps, for its progress
COVER_LEAST_MM = 1.5  # the least thickness of tissue under the skin (muscle or bone to skin, the 1st percentile of its vertices): the flesh keeps
# 2 mm off the skin, and the eight inputs (anime, realistic, goblin, orc, alien, a stylised woman's two sculpts) measure 2.2 to 3.3 mm there
COVER_OUT_SHARE = 0.001  # the share of the skin's vertices with a muscle or a bone at or above the surface: the eight measure 0 to 0.03 % (six
# toes' vertices on the goblin, eight at the top of the orc's brow); 0.1 % is a margin of three
COVER_FAT_SHARE = 0.001  # ... and with the fat's inner boundary at or above it: the eight measure none
PRIOR_TOLERANCE = 1e-6  # metres: the layout found again from the mold must be the body's (it is deterministic: it is exact)


def _heat_colors(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return look._ramp((np.nan_to_num(values) - lo) / (hi - lo))


def _face_pictures(job: Job, face_marks: dict, V: np.ndarray, feed: Feed) -> tuple[np.ndarray | None, tuple | None]:
    """The front view picture (by its camera row's file name, landmarks.json `face.file`, else view00_azim000.png) and the
    portrait (portrait.png with its 68 points from landmarks.json `face.portrait` or portrait.json, and its camera fitted to the
    solved skin), each None when it was not sent; the log says what is missing."""
    from anatomy.grow import face as facial
    from anatomy.grow import paint_portrait
    from anatomy.grow.paint_views import read_picture

    name = str(face_marks.get("file") or "view00_azim000.png")
    front = None
    def flat(path) -> np.ndarray:
        rgb, alpha = read_picture(path)
        return rgb if alpha is None else rgb * alpha[..., None] + 0.93 * (1.0 - alpha[..., None])

    if name in job.inputs:
        front = flat(job.input(name))
    else:
        feed.log(f"no {name}: the face's comparison leaves out the front view's picture")
    portrait = None
    if "portrait.png" in job.inputs:
        points = {k: np.asarray(v, np.float64) for k, v in ((face_marks.get("portrait") or {}).get("points") or {}).items()}
        size = (face_marks.get("portrait") or {}).get("image")
        if not points and "portrait.json" in job.inputs:
            points, w, h = paint_portrait.read(job.input("portrait.json"))
            size = {"width": w, "height": h}
        if points and size:
            got = facial.portrait_camera(V, points, int(size["width"]), int(size["height"]))
            if got is None:
                feed.log("the portrait's camera could not be fitted to the face: the comparison leaves the portrait out")
            else:
                portrait = (flat(job.input("portrait.png")), points, got["camera"])
        else:
            feed.log("portrait.png came without its points (portrait.json): the comparison leaves the portrait out")
    else:
        feed.log("no portrait.png: the face's comparison leaves out the portrait")
    return front, portrait


def _append_rows(path, title: str, tiles: list[tuple[str, np.ndarray]]) -> None:
    """Adds a titled row of tiles under the contact sheet at `path`."""
    from PIL import Image, ImageDraw

    sheet = Image.open(path).convert("RGB")
    size = tiles[0][1].shape[0]
    width = max(sheet.width, size * len(tiles))
    out = Image.new("RGB", (width, sheet.height + 22 + 18 + size), tuple(int(c * 255) for c in look.BACKGROUND))
    out.paste(sheet, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.text((6, sheet.height + 4), title, fill=(30, 30, 30))
    for k, (label, tile) in enumerate(tiles):
        x, y = k * size, sheet.height + 22
        out.paste(Image.fromarray(tile), (x, y + 18))
        draw.text((x + 6, y + 3), label, fill=(40, 40, 40))
    out.save(path)


def _joined(path) -> tuple[np.ndarray, np.ndarray]:
    """All the parts of a flesh file as one mesh (vertices, faces)."""
    parts = read_parts(path)
    offset = np.cumsum([0] + [len(p.vertices) for p in parts])
    return (np.concatenate([p.vertices for p in parts]).astype(np.float64),
            np.concatenate([p.faces + o for p, o in zip(parts, offset)]).astype(np.int64))


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    feed = Feed(job)
    total = STEPS
    if not isinstance((job.params or {}).get("detail", True), bool):
        raise ValueError("detail must be true or false.")
    unknown = sorted(set(job.params or {}) - {"detail"})
    if unknown:
        feed.log(f"params this op does not read are ignored: {', '.join(unknown)} (`detail` is the skin's; `fairness` and `symmetry` are grow_body's)")
    needed = ("body.npz", "bones.glb", "muscles.glb", "fat.glb")
    missing = [n for n in needed if n not in job.inputs]
    if missing:
        raise ValueError(f"The skin goes over the body and its flesh: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing.")
    st = prepare(job, feed, total, live=False)
    with np.load(job.input("body.npz"), allow_pickle=False) as d:
        saved = {k: d[k] for k in d.files}
    if saved["prior"].shape != st.prior.shape or float(np.abs(saved["prior"] - st.prior).max()) > PRIOR_TOLERANCE:
        raise ValueError("The body.npz was not made from these inputs: its starting surface is not the one the mold, the fit and the pictures give.")
    V = saved["vertices"]
    info = json.loads(str(saved["cranium_info"]))
    crown = {**info, "ids": saved["cranium_ids"], "places": saved["cranium_places"]} if len(saved["cranium_ids"]) else {}
    passes = [{"pass": int(p[0]), "beta": p[1], "reach": p[2], "dataVertices": int(p[3]), "pullSamples": int(p[4]), "meanPlaneMm": p[5] * 1000.0}
              for p in saved["passes"]]
    result = solver.Result(vertices=V, trust=saved["trust"], deviation=saved["deviation"], passes=passes, cranium=crown)
    MV, MF, c, coloured, eye_scales, face, face_marks, face_rows, faces = st.MV, st.MF, st.c, st.coloured, st.eye_scales, st.face, st.face_marks, st.face_rows, st.faces
    feature_scales, fitted, hair, hair_rule, head_ring, landmarks, long_ears = st.feature_scales, st.fitted, st.hair, st.hair_rule, st.head_ring, st.landmarks, st.long_ears
    marks, mold, outer_faces, pixels, prior, ridge_faces, seat = st.marks, st.mold, st.outer_faces, st.pixels, st.prior, st.ridge_faces, st.seat
    settings, sk_faces, warp_info, warp_refused = st.settings, st.sk_faces, st.warp_info, st.warp_refused
    nose_tip = landmarks["nose_tip"]["p"] if "nose_tip" in landmarks else None
    if "headmap_src" in saved:
        # the head took its proportions from the portrait (grow_body): the sculpt is carried through the same map before the skin is compared with it
        # (and before its detail and its hair are taken), so what the gates ask is whether the skin still follows the sculpt as the portrait reshaped it
        from anatomy.grow import head_map

        carried = head_map.carry(MV, saved, c)
        mold_carried = solver.Mold(carried, MF)
        for name in ("ridge", "hair", "face", "skin_seen", "eye"):
            setattr(mold_carried, name, getattr(mold, name))
        feed.log(f"the sculpt carried through the head map of grow_body: {int((np.linalg.norm(carried - MV, axis=1) > 1e-6).sum()):,} of its "
                 f"{len(MV):,} vertices moved, {np.linalg.norm(carried - MV, axis=1).max() * 1000:.1f} mm at most")
        mold, MV = mold_carried, carried
        if nose_tip is not None:
            nose_tip = head_map.carry(np.asarray(nose_tip, np.float64)[None], saved, c)[0]

    ear_numbers = {side: solver.ear_measures(V, outer_faces, mold, ear) for side, ear in long_ears.items()}
    for side, e in ear_numbers.items():
        feed.log(f"{'left' if side == 'l' else 'right'} ear against the sculpt's: tip {e['tipMm']:.1f} mm off (the ear "
                 f"reaches {e['pastMm']:.1f} mm past it), the sculpt's ear "
                 f"{e['sculptMm']:.2f} mm from the skin (mean; its outer half {e['outerMm']:.2f} mm), the ear {e['skinMm']:.2f} mm "
                 "from the sculpt (mean)")

    feed.step("check", "Checking the skin", 2, total)
    job.progress("checking", 2, total)
    trusted_ids = np.unique(np.concatenate([c.regions[r] for r in solver.TRUSTED]))
    trusted_ids = trusted_ids[(result.trust[trusted_ids] > 0.5) & np.isfinite(result.deviation[trusted_ids])]
    dev = np.abs(result.deviation[trusted_ids]) * 1000.0
    dev_mean = float(dev.mean()) if len(dev) else float("inf")
    dev_p95 = float(np.percentile(dev, 95)) if len(dev) else float("inf")
    # the offset's roughness is a fault only where the mold is not trusted: there the skin is the fitted body plus a smooth
    # offset, so a bump a few edges wide is the solve's own. Where the mold is trusted the same measure is the relief the skin
    # took from it (an orc's muscles, a rib cage), which the deviation gates hold to the mold: reported, never gated
    skin_ids = c.regions["skin"]
    held = skin_ids[result.trust[skin_ids] < UNTRUSTED]
    rough = solver.roughness(V, prior, faces, held) * 1000.0
    relief = solver.roughness(V, prior, faces, skin_ids[result.trust[skin_ids] >= UNTRUSTED]) * 1000.0
    flips = solver.flipped(V, fitted, outer_faces)  # against the fitted carrier: a fold the face's warp made counts too
    flips_inside = solver.flipped(V, fitted, sk_faces[~solver.seen_faces(c, sk_faces)])  # in the mouth's bag: reported only
    crossings = solver.self_intersections(V, sk_faces)
    crossings_prior = solver.self_intersections(fitted, sk_faces)
    crossings_new = solver.self_intersections(V, sk_faces, fitted, solver.contact_vertices(c))
    digits = solver.digits_apart(V)
    sym = float(np.sqrt(np.mean(np.sum((V[c.regions["skin"]] - V[c.mirror[c.regions["skin"]]] * np.array([-1.0, 1.0, 1.0])) ** 2,
                                       axis=1)))) * 1000.0
    face_tiles, face_numbers = [], {}
    if face_marks.get("camera") and face_marks.get("pixels"):
        from anatomy.grow import face as facial

        front_picture, portrait = _face_pictures(job, face_marks, V, feed)
        face_tiles, face_numbers = facial.comparison(V, sk_faces, (MV, MF), face_marks, front_picture, portrait)
        for key, words in (("front", "front view"), ("portrait", "portrait")):
            if key in face_numbers:
                e = face_numbers[key]
                feed.log(f"face against the {words}: median {e['median']:.1f} %, worst {e['worst']:.1f} % of the eyes' spacing; "
                         + ", ".join(f"{g} {v['median']:.1f} / {v['worst']:.1f}" for g, v in e["groups"].items()))
    face_measures = {}
    if face_rows is not None:
        face_measures = facial.measures(V, face_marks, pixels, nose_tip,
                                        settings.symmetry > 0)
        feed.log("face's features against the pictures: " + ", ".join(f"{k} {v:.2f}" for k, v in face_measures.items()))
    # the head against the sculpt where its surface is real, both ways and per part; the eyes seen through their lids; the
    # lower lids' shelf; the cranium under the hair
    fit_parts, seen, shelf = {}, {}, {}
    if face_rows is not None:
        fit_parts = facial.surface_fit(V, sk_faces, mold, prior)
        feed.log("the head against the sculpt where its surface is real (shares more than "
                 f"{facial.FIT_FAR * 1000:.0f} mm off, the skin inside / outside it, then the sculpt's): " + "; ".join(
                     f"{k} {r['skinIn']:.2f} / {r['skinOut']:.2f}, {r['moldIn']:.2f} / {r['moldOut']:.2f}" for k, r in fit_parts.items()))
        if seat is not None:
            seen = facial.eyes_seen(V, sk_faces)
            shelf = facial.lid_shelf(V, sk_faces)
            feed.log("eyes seen through their lids: " + ", ".join(f"{'left' if k == 'L' else 'right'} {v:.0%} of the rim" for k, v in seen.items())
                     + "; lower lids' shelf facing the light " + ", ".join(f"{v * 1000:.1f} mm" for v in shelf.values()))
    crown_form = crown_inside = None
    if crown:
        import open3d as o3d

        ids = crown["ids"]
        crown_form = float(np.percentile(np.linalg.norm(V[ids] - crown["places"], axis=1), 95)) * 1000.0
        if head_ring:  # the skull a tight cap sits on: its depth under the sculpt's surface by rays (a sheet-thin hair has no reliable inside)
            crown_inside = float(np.percentile(solver.cap_depth(mold, V, sk_faces, ids), CAP_INSIDE_PCT)) * 1000.0
        else:
            crown_inside = float(-np.max(mold.scene.compute_signed_distance(o3d.core.Tensor(V[ids].astype(np.float32))).numpy())) * 1000.0
        feed.log(f"the solved cranium keeps the skull's form within {crown_form:.1f} mm (95th percentile) and lies at least "
                 f"{crown_inside:.1f} mm inside the hair's surface")
    reprojection = (face_numbers.get("front") or {}).get("median")
    portrait_error = (face_numbers.get("portrait") or {}).get("median")
    # the head's width (ear to ear without the ears, at the eyes' height) over the face's height (chin to nasion)
    head_ids = np.setdiff1d(np.union1d(c.regions["head"], c.regions["face"]), np.union1d(c.regions["ear_l"], c.regions["ear_r"]))
    eye_y = float(np.mean([V[carrier.features()[f"eye_{s}"]].mean(axis=0)[1] for s in ("L", "R")]))
    band = head_ids[np.abs(V[head_ids, 1] - eye_y) < 0.01]
    head_width = float(np.ptp(V[band, 0])) / max(float(marks["sizes"].get("face_height", 0.1)), 1e-6)
    # the head's sides against the sculpt's, row by row (a head sculpted on its own wears a cap a few millimetres thick), the eyes' places
    # against the sculpt's lids, and the throat against the sculpt (its folds are form, and a ledge under the jaw shows)
    gaps = solver.head_gaps(V, sk_faces, mold, head_ids)
    neck_y, chin_y = float(marks["points"]["neck"]["p"][1]), float(marks["points"]["chin"]["p"][1])
    throat_ids = np.unique(np.concatenate([c.regions[r] for r in ("neck", "head", "face")]))
    throat_ids = throat_ids[(np.abs(V[throat_ids, 0]) < THROAT_HALF) & (V[throat_ids, 1] > neck_y - THROAT_DOWN) & (V[throat_ids, 1] < chin_y)
                            & (V[throat_ids, 2] > 0.5 * (V[:, 2].max() + V[:, 2].min()) * 0.0 + float(marks["points"]["neck"]["p"][2]))
                            & np.isfinite(result.deviation[throat_ids])]
    throat = np.abs(result.deviation[throat_ids]) * 1000.0
    throat_mean = float(throat.mean()) if len(throat) >= 20 else None
    throat_p95 = float(np.percentile(throat, 95)) if len(throat) >= 20 else None
    by_region = {}
    for r in ("torso", "breast_l", "arm_l", "leg_l", "neck", "face"):
        ids = c.regions[r]
        ids = ids[np.isfinite(result.deviation[ids]) & (result.trust[ids] > 0.5)]
        if len(ids):
            by_region[r] = float(np.abs(result.deviation[ids]).mean() * 1000.0)
    # the face under the nose (not the lips, the mouth or the lids), where a mouth and chin standing off the sculpt show
    low = np.setdiff1d(c.regions["face"], np.concatenate([c.regions[r] for r in ("lips", "mouth", "eye_l", "eye_r", "eye_socket_l",
                                                                                 "eye_socket_r")]))
    low = low[(V[low, 1] < V[int(carrier.features()["nose_tip"][0]), 1]) & np.isfinite(result.deviation[low]) & (result.trust[low] > 0.5)]
    lower_face = float(np.abs(result.deviation[low]).mean() * 1000.0) if len(low) >= 50 else None
    closed = solver.self_intersections(V, sk_faces, fitted) - crossings_new
    feed.log(f"trusted deviation mean {dev_mean:.2f} mm, 95th {dev_p95:.2f} mm; roughness {rough:.2f} mm; flipped {flips}; "
             f"self-intersecting triangle pairs {crossings} (the fitted body has {crossings_prior} of its own; new {crossings_new}, "
             f"and {closed} lid on lid or lip on lip, a closed eye's or mouth's margins, not counted as new); digits apart {digits}")

    # the skin over the flesh (the order's own check): the least thickness of tissue under it, and whether muscle, bone or the fat's inner boundary
    # stands out past it
    feed.step("cover", "Measuring the skin over the flesh", 3, total)
    job.progress("cover", 3, total)
    bones, muscles, fat = _joined(job.input("bones.glb")), _joined(job.input("muscles.glb")), _joined(job.input("fat.glb"))
    core = (np.concatenate([bones[0], muscles[0]]), np.concatenate([bones[1], muscles[1] + len(bones[0])]))
    # the skin's own surface: not the mouth's bag nor the eye sockets, which are inside the head, among its muscles and bones, by design
    inner = np.unique(np.concatenate([c.regions[r] for r in ("mouth", "eye_socket_l", "eye_socket_r")]))
    visible = np.setdiff1d(c.regions["skin"], inner)
    cov = solver.tissue_cover(V, sk_faces, visible, core, fat)
    cover_least = float(np.percentile(cov["coverMm"], 1))
    cover_out = float(cov["coreOut"].mean())
    fat_out = float(cov["fatOut"].mean())
    feed.log(f"the skin over the flesh: the least tissue under it {float(cov['coverMm'].min()):.1f} mm, {cover_least:.1f} mm at the 1st percentile "
             f"({float(np.median(cov['coverMm'])):.1f} mm the median); muscle or bone at or above the surface at {cover_out * 100:.2f} % of its "
             f"vertices, the fat's inner boundary at {fat_out * 100:.2f} %")
    cover_metrics = [
        metric("cover_least_mm", "The least tissue under the skin (muscle or bone to skin), the 1st percentile of its vertices", cover_least, "mm", "cover"),
        metric("cover_min_mm", "The least tissue under the skin at any vertex (negative: flesh stands out past it)", float(cov["coverMm"].min()), "mm", "cover"),
        metric("cover_median_mm", "The tissue under the skin (median)", float(np.median(cov["coverMm"])), "mm", "cover"),
        metric("cover_flesh_out_share", "Skin vertices with a muscle or a bone at or above the surface", cover_out * 100.0, "%", "cover"),
        metric("cover_fat_out_share", "Skin vertices with the fat's inner boundary at or above the surface", fat_out * 100.0, "%", "cover"),
        metric("cover_fat_least_mm", "The fat's thickness (skin to its inner boundary), the 1st percentile", float(np.percentile(cov["fatMm"], 1)), "mm", "cover"),
    ]
    cover_gates = [
        gate("cover_least", "The least tissue under the skin (1st percentile of its vertices)", cover_least, COVER_LEAST_MM, "mm", ">=",
             "The skin is thinner over the flesh than a skin can be: muscle or bone is at its surface."),
        gate("cover_flesh_out", "Skin vertices with muscle or bone at or above the surface", cover_out * 100.0, COVER_OUT_SHARE * 100.0, "%", "<=",
             "Muscle or bone stands out through the skin."),
        gate("cover_fat_out", "Skin vertices with the fat's inner boundary at or above the surface", fat_out * 100.0, COVER_FAT_SHARE * 100.0, "%", "<=",
             "The fat's layer stands out through the skin."),
    ]

    feed.step("write", "Writing the skin", 4, total)
    job.progress("writing", 4, total)
    write_glb(job.output("skin.glb"), [Part("skin", V, faces, uv=c.uvs, face_uv=c.face_uvs)])
    np.savez_compressed(job.output("skin.npz"), vertices=V, trust=result.trust, deviation=result.deviation, prior=prior,
                        hair=np.array(hair), **{k: saved[k] for k in ("premap", "mirrored") if k in saved})
    write_glb(job.output("skin.deviation.glb"), [Part("skin", V, faces, colors=_heat_colors(result.deviation, -0.005, 0.005))])
    green = np.stack([0.1 + 0.0 * result.trust, 0.1 + 0.8 * result.trust, 0.1 + 0.2 * result.trust], axis=1)
    write_glb(job.output("skin.trust.glb"), [Part("skin", V, faces, colors=green)])
    HV_hair, HF_hair, hair_info = solver.hair_part(mold, V[c.regions["skin"]], solver.local_skin_faces(c), cap=head_ring)
    covered = None
    if coloured is not None and coloured.any() and len(HF_hair):
        covered = solver.hair_covered(MV[coloured], HV_hair, HF_hair)
    if len(HF_hair):
        write_glb(job.output("hair.glb"), [Part("hair", HV_hair, HF_hair, material={"color": [0.35, 0.27, 0.22, 1.0]})])
        feed.part("skin", "hair", HV_hair * 1000.0, HF_hair, max_faces=len(HF_hair))
        feed.log(f"hair: a closed solid of {hair_info['faces']:,} faces ({hair_info['volumeL']:.2f} L), {hair_info['dropped']} crumbs "
                 "dropped")
    elif hair:
        feed.log(f"the hair-coloured sculpt stands only {hair_info['volumeL']:.2f} L off the skin (a wearable needs "
                 f"{solver.HAIR_LEAST_M3 * 1000:.1f} L): the head is bald, no hair.glb")
    else:
        feed.log("the mold has no hair: no hair.glb")
    hi_info = None
    if settings.detail:
        feed.step("detail", "Adding the mold's fine detail where it is trusted", 5, total)
        job.progress("detail", 5, total)
        keep = np.isin(c.faces, c.regions["skin"]).all(axis=1)
        local = np.full(len(V), -1, np.int64)
        local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
        HV, HF, HUV, HFUV, hi_info = solver.detail(mold, V[c.regions["skin"]], local[faces[keep]], c.uvs.astype(np.float64),
                                                   c.face_uvs[keep].astype(np.int64), result.trust[c.regions["skin"]],
                                                   allow=fine_relief.allowed(c.regions, c.regions["skin"]))
        write_glb(job.output("skin.hi.glb"), [Part("skin", HV, HF, uv=HUV, face_uv=HFUV)])
        feed.part("skin", "skin:detail", HV * 1000.0, HF, max_faces=120_000, replaces="skin:")
        feed.log(f"detail: {hi_info['faces']:,} faces; the mold measured at {hi_info['measured']:,} vertices (mean "
                 f"{hi_info['measuredMeanMm']:.2f} mm off the base's own surface); dropped: {hi_info['brokenVertices']:,} at jumps "
                 f"between layers, {hi_info['outliers']:,} standing off the fitted surface (crumbs, folds); followed in full at "
                 f"{hi_info['followed']:,} (residual mean {hi_info['residualMeanMm']:.2f} mm, 95th {hi_info['residualP95Mm']:.2f} mm), "
                 f"elsewhere back to the base's own surface; height {hi_info['heightMinMm']:.2f} to {hi_info['heightMaxMm']:.2f} mm, "
                 f"largest step across an edge {hi_info['stepBeforeMm']:.2f} mm measured, {hi_info['stepAfterMm']:.2f} mm kept")
        # the fine skin: one subdivision finer than the base, an inscribed sampling of skin.hi (the base kept on the seated parts)
        skin_ids = c.regions["skin"]
        fine = fine_relief.fine_skin(V[skin_ids], local[faces[keep]], c.uvs.astype(np.float64), c.face_uvs[keep].astype(np.int64),
                                     HV, fine_relief.seated(c.regions, skin_ids), fine_relief.allowed(c.regions, skin_ids))
        np.savez_compressed(job.output("skin.fine.npz"), vertices=fine.vertices, faces=fine.faces, uvs=fine.uv,
                            face_uvs=fine.face_uv, source_a=skin_ids[fine.source[:, 0]], source_b=skin_ids[fine.source[:, 1]],
                            face_parent=np.flatnonzero(keep)[fine.face_parent], allowed=fine.allowed, seat=fine.seat)
        write_glb(job.output("skin.fine.glb"), [Part("skin", fine.vertices, fine.faces, uv=fine.uv, face_uv=fine.face_uv)])
        moved = np.linalg.norm(fine.vertices[:len(skin_ids)] - V[skin_ids], axis=1) * 1000.0
        feed.part("skin", "skin:fine", fine.vertices * 1000.0, fine.faces, max_faces=len(fine.faces), replaces="skin:")
        feed.log(f"fine skin (skin.fine.npz, skin.fine.glb): the base subdivided once, {len(fine.vertices):,} vertices and "
                 f"{len(fine.faces):,} triangles placed on skin.hi's surface (the lids, eyes, lips and mouth kept on the base's "
                 f"surface); its base vertices moved {np.median(moved):.2f} mm (median), {moved.max():.2f} mm at most")
    else:
        feed.part("skin", "skin:final", V * 1000.0, faces, max_faces=len(faces), replaces="skin:")

    metrics = [
        *cover_metrics,
        metric("deviation_mean", "Distance from the sculpt where trusted (mean)", dev_mean, "mm", "deviation"),
        metric("deviation_p95", "Distance from the sculpt where trusted (95th percentile)", dev_p95, "mm", "deviation"),
        *[metric(f"deviation_{r}", f"Mean distance from the sculpt: {r}", v, "mm", "deviation") for r, v in by_region.items()],
        *([metric("deviation_lower_face", "Mean distance from the sculpt: the face under the nose", lower_face, "mm", "deviation")]
          if lower_face is not None else []),
        metric("roughness", "Roughness of the offset from the fitted body where the sculpt is not trusted (95th percentile)", rough, "mm", "fairness"),
        metric("relief", "Relief the skin took from the sculpt where it is trusted (95th percentile)", relief, "mm", "fairness"),
        metric("symmetry", "Left/right mismatch (RMS)", sym, "mm", "fairness"),
        metric("flipped", "Flipped triangles", flips, "", "topology"),
        metric("flippedInside", "Triangles turned over inside the mouth (never seen, not checked)", flips_inside, "", "topology"),
        metric("self_intersections", "Self-intersecting triangles", crossings, "", "topology"),
        metric("self_intersections_prior", "Self-intersecting triangles in the fitted body", crossings_prior, "", "topology"),
        metric("hair_faces", "Sculpt faces taken as hair", hair, "", "trust"),
        metric("face_faces", "Sculpt faces seen as the face", face, "", "trust"),
        metric("hair_kept", "Hair faces kept as a wearable (hair.glb; 0: none written)", hair_info["faces"], "", "hair"),
        metric("hair_dropped", "Hair crumbs dropped", hair_info["dropped"], "", "hair"),
        metric("hair_volume", "Hair volume", hair_info["volumeL"], "L", "hair"),
        metric("hair_rule", "Hair read from the pictures' colours (1) or the head's shape (0)", 1.0 if hair_rule == "colour" else 0.0, "", "hair"),
        *([metric("hair_covered", "Hair-coloured sculpt inside the hair solid", covered * 100.0, "%", "hair")] if covered is not None else []),
        metric("head_width", "Head width over the face's height", head_width, "", "head"),
        metric("head_gap_worst", "The head's sides: the largest row's median distance of the skin inside the sculpt", gaps["worstMm"], "mm", "head"),
        metric("head_gap_outside", "The head's sides: the most the skin stands outside the sculpt at any row", gaps["outsideMm"], "mm", "head"),
        metric("head_gap_median", "The head's sides: the median of the rows' distances of the skin inside the sculpt", gaps["medianMm"], "mm", "head"),
        *([metric("throat_dev_mean", "The throat from the sculpt (mean)", throat_mean, "mm", "deviation"),
           metric("throat_dev_p95", "The throat from the sculpt (95th percentile)", throat_p95, "mm", "deviation")] if throat_mean is not None else []),
        *[metric(f"ear_{s}_{k}", f"{'Left' if s == 'l' else 'Right'} ear: {label}", e[key], "mm", "ears")
          for s, e in ear_numbers.items() for k, key, label in (
              ("tip", "tipMm", "the sculpt's ear tip from the skin"), ("past", "pastMm", "reach past the sculpt's ear tip"), ("sculpt", "sculptMm", "the sculpt's ear from the skin (mean)"),
              ("outer", "outerMm", "the sculpt's ear's outer half from the skin (mean)"),
              ("skin", "skinMm", "the ear from the sculpt's (mean)"))],
        *[metric(f"face_{k}", label, face_measures[k], unit, "face") for k, label, unit in (
            ("eye_width_L", "Left eye's opening across over the picture's", ""), ("eye_width_R", "Right eye's opening across over the picture's", ""),
            ("eye_height_L", "Left eye's opening up and down over the picture's", ""),
            ("eye_height_R", "Right eye's opening up and down over the picture's", ""),
            ("mouth_width", "Mouth's width over the picture's", ""), ("nose_width", "Nose's width at the wings over the picture's", ""),
            ("nose_tip_mm", "Nose's tip from the sculpt's", "mm"),
            ("lip_upper", "Upper lip's thickness over the picture's", ""), ("lip_lower", "Lower lip's thickness over the picture's", ""),
            ("lip_tilt_deg", "Lip line's tilt against the picture's", "deg"),
            ("lip_bow_mm", "Lip line's bow against the picture's (its middle above the corners)", "mm")) if k in face_measures],
        *[metric(f"fit_{k}_{w}", f"The head against the sculpt, {k}: {label} more than {facial.FIT_FAR * 1000:.0f} mm off", r[key] * 100.0, "%", "fit")
          for k, r in fit_parts.items() for w, key, label in (("skin_in", "skinIn", "skin inside the sculpt"),
                                                                ("skin_out", "skinOut", "skin outside the sculpt"),
                                                                ("mold_in", "moldIn", "sculpt outside the skin"),
                                                                ("mold_out", "moldOut", "sculpt inside the skin"))],
        *[metric(f"fit_{k}_p95", f"The head against the sculpt, {k}: 95th percentile both ways", max(r["skinP95"], r["moldP95"]) * 1000.0, "mm", "fit")
          for k, r in fit_parts.items()],
        *[metric(f"eye_seen_{k}", f"{'Left' if k == 'L' else 'Right'} eye seen through its lids' rim", v * 100.0, "%", "eyes") for k, v in seen.items()],
        *[metric(f"lid_shelf_{k}", f"{'Left' if k == 'L' else 'Right'} lower lid's shelf facing the light (width)", v * 1000.0, "mm", "eyes")
          for k, v in shelf.items()],
        *[metric(f"eye_{k}_{n}", f"{'Left' if k == 'L' else 'Right'} eye seated: {label}", e[n], "", "eyes") for k, e in eye_scales.items()
          for n, label in (("across", "across over the carrier's"), ("up", "upper lid over the carrier's"),
                           ("down", "lower lid over the carrier's"), ("ball", "ball over the carrier's"))],
        *([metric("cranium_vertices", "Cranium vertices under the hair", crown["covered"], "", "cranium"),
           metric("cranium_form", "The cranium off the placed skull's form (95th percentile)", crown_form, "mm", "cranium"),
           metric("cranium_inside", "The cranium's least depth inside the hair", crown_inside, "mm", "cranium"),
           *[metric(f"cranium_scale_{a}", f"The skull's scale under the hair ({a})", v, "", "cranium") for a, v in zip("xyz", crown["scale"])]]
          if crown else []),
        *([metric("face_refused", "Face points refused as wrong measurements (share)", warp_refused * 100.0, "%", "face")]
          if warp_refused is not None else []),
        *([metric("face_warp_points", "Face points the warp moved onto the pictures'", warp_info["used"], "", "face"),
           metric("face_warp_move", "Face warp's mean move", warp_info["meanMoveMm"], "mm", "face")] if warp_info else []),
        *[metric(f"face_{key}_{stat}", f"Face points off the {words}'s ({stat}, share of the eyes' spacing)", e[stat], "%", "face")
          for key, words in (("front", "front view"), ("portrait", "portrait")) if key in face_numbers
          for e in [face_numbers[key]] for stat in ("median", "worst")],
        *[metric(f"face_{key}_{g}_{stat}", f"Face points off the {words}'s: {g} ({stat}, share of the eyes' spacing)", v[stat], "%",
                 "face")
          for key, words in (("front", "front view"), ("portrait", "portrait")) if key in face_numbers
          for g, v in face_numbers[key]["groups"].items() for stat in ("median", "worst")],
        *[metric(f"feature_{k}", f"Feature scaled to the sculpt: {k}", v, "", "face") for k, v in feature_scales.items()],
        metric("ridge_faces", "Sculpt faces taken as ridges", ridge_faces, "", "trust"),
        metric("trusted_vertices", "Skin vertices held by the sculpt", int((result.trust > 0.5).sum()), "", "trust"),
        *[metric(f"pass{p['pass']}_plane", f"Pass {p['pass']}: mean plane distance", p["meanPlaneMm"], "mm", "solve") for p in result.passes],
    ]
    if hi_info:
        metrics += [metric("detail_followed", "Detail vertices on the sculpt (followed in full)", hi_info["followed"], "", "detail"),
                    metric("detail_residual_p95", "Detail: distance from the sculpt where followed (95th percentile)",
                           hi_info["residualP95Mm"], "mm", "detail"),
                    metric("detail_step", "Detail: largest height step across an edge, kept", hi_info["stepAfterMm"], "mm", "detail"),
                    metric("detail_step_measured", "Detail: largest height step across an edge, as measured", hi_info["stepBeforeMm"],
                           "mm", "detail")]
    gates = [
        *cover_gates,
        gate("deviation_mean", "Mean distance from the sculpt where trusted", dev_mean, DEVIATION_MEAN_MM, "mm", "<=",
             "The skin does not follow the sculpt where it is trusted."),
        gate("deviation_p95", "95th percentile distance from the sculpt where trusted", dev_p95, DEVIATION_P95_MM, "mm", "<=",
             "Parts of the trusted skin stay far from the sculpt."),
        gate("roughness", "Offset roughness where the sculpt is not trusted", rough, ROUGHNESS_MM, "mm", "<=",
             "The skin is bumpy where it should hold the body's own form; raise the smoothness."),
        gate("self_intersections", "Crossing triangle pairs the fitted body does not have (lip on lip and lid on lid aside)",
             crossings_new, 0, "",
             "<=", "The skin passes through itself."),
        gate("flipped", "Flipped triangles", flips, 0, "", "<=", "Some triangles turned inside out."),
        *([gate("face_front", "Face points off the front view's", reprojection, FACE_FRONT_PCT, "%", "<=",
                 "The solved face does not land where the front view shows its eyes, nose and mouth.")] if reprojection is not None else []),
        *[gate(f"face_{k}_{end}", label, face_measures[k], limits[i], "", cmp, hint)
          for k, label, limits, hint in (
              ("eye_width_L", "Left eye's opening across over the picture's", EYE_WIDTH, "The left eye is not as wide as the picture's."),
              ("eye_width_R", "Right eye's opening across over the picture's", EYE_WIDTH, "The right eye is not as wide as the picture's."),
              ("eye_height_L", "Left eye's opening up and down over the picture's", EYE_HEIGHT, "The left eye is not as open as the picture's."),
              ("eye_height_R", "Right eye's opening up and down over the picture's", EYE_HEIGHT, "The right eye is not as open as the picture's."),
              ("mouth_width", "Mouth's width over the picture's", MOUTH_WIDTH, "The mouth is not as wide as the picture's."))
          if k in face_measures for i, (end, cmp) in enumerate((("low", ">="), ("high", "<=")))],
        *([gate("face_nose_tip", "Nose's tip from the sculpt's", face_measures["nose_tip_mm"], NOSE_TIP_MM, "mm", "<=",
                "The nose does not reach the sculpt's nose.")] if "nose_tip_mm" in face_measures else []),
        *[gate(f"fit_{k}", f"The head against the sculpt, {k}: the largest share more than {facial.FIT_FAR * 1000:.0f} mm off, either way",
               r["worst"] * 100.0, FIT_SHARE * 100.0, "%", "<=", f"The skin's {k} is not the sculpt's (it lies off it, or the sculpt off it).")
          for k, r in fit_parts.items() if k in facial.FIT_PARTS],
        *[gate(f"eye_seen_{k}", f"{'Left' if k == 'L' else 'Right'} eye seen through its lids", v * 100.0, EYES_SEEN * 100.0, "%", ">=",
               "The lids close in front of the eye: the rig cannot show it.") for k, v in seen.items()],
        *([gate("cranium_form", "The cranium under the hair keeps the skull's form", crown_form, CAP_FORM_MM if head_ring else CRANIUM_FORM_MM, "mm", "<=",
                "The hair shapes the head."),
           gate("cranium_inside", "The cranium lies inside the hair", crown_inside, 0.0, "mm", ">=", "The head pokes out of the hair.")]
          if crown else []),
        *([gate("face_lower", "The face under the nose: mean distance from the sculpt where trusted", lower_face, LOWER_FACE_MM, "mm",
                "<=", "The mouth and chin stand off the sculpt's.")] if lower_face is not None else []),
        *([gate("face_portrait", "Face points off the portrait's", portrait_error, FACE_PORTRAIT_PCT, "%", "<=",
                 "The solved face's proportions differ from the portrait's.")] if portrait_error is not None else []),
        *[gate(f"ear_{s}_tip", f"The sculpt's {'left' if s == 'l' else 'right'} ear tip from the skin", e["tipMm"], EAR_TIP_MM, "mm", "<=",
                 "The ear does not reach the sculpt's ear tip.") for s, e in ear_numbers.items()],
        *[gate(f"ear_{s}_past", f"{'Left' if s == 'l' else 'Right'} ear's reach past the sculpt's ear tip", e["pastMm"], EAR_TIP_MM,
               "mm", "<=", "The ear grows past the sculpt's ear.") for s, e in ear_numbers.items()],
        gate("head_narrow", "Head width over the face's height", head_width, HEAD_WIDTH[0], "", ">=", "The head is narrow for its face."),
        *([gate("head_gap", "The head's sides inside the sculpt's (the largest row)", gaps["worstMm"], HEAD_GAP_MM, "mm", "<=",
                "The skin's head is narrower than the sculpt's hair-covered head less its cap."),
           gate("head_outside", "The head's sides outside the sculpt's (the most at any row)", gaps["outsideMm"], HEAD_OUTSIDE_MM, "mm", "<=",
                "The skin's head stands out of the sculpt's.")] if head_ring else []),
        *([gate("throat", "The throat's 95th percentile distance from the sculpt", throat_p95, THROAT_P95_MM, "mm", "<=",
                "The throat is not the sculpt's.")] if head_ring and throat_p95 is not None else []),
        gate("head_wide", "Head width over the face's height", head_width, HEAD_WIDTH[1], "", "<=",
             "The head is wide for its face: the hair may have been taken for the head."),
        *([gate("hair_covered", "Hair-coloured sculpt inside the hair solid", covered * 100.0, HAIR_COVERED * 100.0, "%", ">=",
                "The hair solid misses hair the pictures show.")] if covered is not None else []),
        *[gate(f"digits_{k}", f"Separate {k.split('_')[0]} ({'left' if k.endswith('L') else 'right'})", v, 5, "", ">=",
               "Digits touch or merged.") for k, v in digits.items()],
    ]
    job.output("skin.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}))

    feed.step("look", "Drawing the contact sheet", 7, total)
    job.progress("drawing", 7, total)
    focus = look.closeups(marks["points"], marks.get("frames"))
    rows = [("", [Part("skin", V, faces)], ("front", "side", "back", "threeQuarter"), None),
            ("", [Part("skin", V, faces)], tuple(k for k in ("face", "palm", "handBack", "foot") if k in focus), None)]
    if len(HF_hair):
        both = [Part("skin", V, faces), Part("hair", HV_hair, HF_hair)]
        hair_style = {"skin": look.Style((0.82, 0.78, 0.74)), "hair": look.Style((0.45, 0.35, 0.3))}
        rows.append(("with hair", both, ("front", "side", "back") + (("face",) if "face" in focus else ()), hair_style))
    look.contact_rows(rows, job.output("look.png"), size=448, focus=focus,
                      title=f"skin: trusted deviation {dev_mean:.2f} mm mean, {dev_p95:.2f} mm p95; flipped {flips}; "
                            f"new crossings {crossings_new}; hair {hair_info['faces']:,} faces")
    if face_tiles:
        _append_rows(job.output("look.png"), "the face against the pictures: green the picture's 68 points, red the skin's, "
                     "yellow the distance between them", face_tiles)
    feed.picture("look.png", "view")
    feed.step("done", "Skin ready", total, total)
    job.progress("done", total, total)
    return {"deviationMeanMm": dev_mean, "deviationP95Mm": dev_p95, "roughnessMm": rough, "flipped": flips,
            "selfIntersections": crossings, "hairFaces": hair, "digits": digits, "gates": {g["id"]: g["ok"] for g in gates},
            "seconds": time.monotonic() - t0}


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Solving the skin"):
        return _run(job)
