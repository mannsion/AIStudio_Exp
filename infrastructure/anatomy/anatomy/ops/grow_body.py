"""`grow_body` (CPU): the body's boundary fitted to the sculpt (`docs/grow.md`, Body, Skin): the carrier's vertices are the unknown, held to
the mold where it is trusted, to the fitted carrier where it is not, and fair everywhere (`anatomy/grow/skin.py` says how). It is the
solve that `grow_skin` made before the flesh existed, moved ahead of the muscle and the fat: the skeleton, then the body's boundary, then the
flesh inside it (`grow_flesh` reads `body.npz`), then the skin over all of it (`grow_skin`, which takes this surface as its base).

Inputs: `mold.glb`, `fit.json`, `landmarks.json`; optional: `graft.json` (the head was sculpted on its own and grafted on: its hair is a tight
cap, and its cranium, throat and hair are read as such), the face's pictures (the front view by its camera row's flat name, `portrait.png` with
`portrait.json`: they say where the face's features are; the sculpt decides its shape). Params: `fairness` (0 to 1, default 0.5: the smallest
relief of the mold the surface follows, 4 mm at 0 to 22 mm at 1), `symmetry` (0 to 1, default 0.5).

Outputs: `body.npz` (`vertices` (N, 3) every carrier vertex in the carrier's order, metres, character frame; `trust` (N,); `deviation` (N,)
signed distance to the mold along its normal, NaN off the skin; `prior` (N, 3) the carrier the solve started from, fitted and with the face
moved onto the pictures; `hair` the mold's hair face count; `passes` (P, 6): pass, thin-plate scale, reach, vertices held, mold points
pulling, mean plane distance (m); `cranium_ids`, `cranium_places` and `cranium_info` (JSON text): the cranium under the hair, empty without
hair), `body.glb` (node `body`, with the carrier's UVs, for the viewer; every pass is shown live, layer `skin`, parts `body:...`) and `body.metrics.json`.

After the solve the head takes its front proportions from the portrait (`anatomy/grow/head_map.py`: one thin-plate map in head-normalised
coordinates, never a camera: the face's points, the head's outline and the ears' shapes against the portrait's; the sculpt's head is longer and
narrower than the design's), so the flesh, the skin, the paint and the rig see the corrected head. A body with no portrait, or a portrait that is
not a bald head with a face in it (hair hides the skull), is left as the solve made it and the log says so. Its measures (brows, eye line, nose base, mouth, chin and the widest row as shares of the
head's height on the portrait and on the skin before and after, the outline's overlap with the portrait's, the profile angle, the triangles
turned over and the crossings it added) are in `body.metrics.json` and `body.npz`'s `headmap` (JSON text); they never stop anything.

Gates (the fit as a surface): deviation from the mold in trusted regions (mean and 95th percentile), roughness of the offset where the mold is
not trusted, crossing triangle pairs the fitted carrier does not have, flipped triangles against it, five separate fingers and toes a side.
The face's, the head's and the hair's gates, which need the skin's own pictures and hair part, are `grow_skin`'s.
"""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np

from anatomy.grow import carrier
from anatomy.grow import head_map
from anatomy.grow import skin as solver
from anatomy.grow.meshio import Part, read_mesh, write_glb
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops.grow_mold import gate, metric

OP = "grow_body"
LAYER = "skin"  # the live layer the passes are shown on (the layers are fixed: `anatomy/live.py`), their parts named "body:..."
PART = "body"
DEVIATION_MEAN_MM = 2.5
DEVIATION_P95_MM = 6.0
ROUGHNESS_MM = 1.0
UNTRUSTED = 0.25  # under this trust the skin holds the fitted body's form (hands, feet, lids, lips, ears, what hair hides)
THROAT_HALF = 0.04  # metres either side of the middle line and ...
THROAT_DOWN = 0.03  # ... this far under the neck's point up to the chin: the throat (a head sculpted on its own has one: its crease is form)
WARP_LIMIT = 0.5  # a face target farther than this share of the face's height (chin to nasion) from the fitted head is wrong
WARP_REFUSE = 0.25  # ... and with more than this share of them so, the pictures' face is refused as a whole
SOLVES = solver.PASSES + solver.REPAIRS * solver.FINAL  # the most solves a run makes (repairs are added only when needed)


def _params(params: dict) -> solver.Settings:
    out = {}
    for key, default in (("fairness", 0.5), ("symmetry", 0.5)):
        v = params.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{key} must be a number from 0 to 1, not {v!r}.")
        out[key] = float(v)
    d = params.get("detail", True)  # (the skin's: this op ignores it; a malformed one is the skin's to refuse)
    return solver.Settings(fairness=out["fairness"], symmetry=out["symmetry"], detail=d if isinstance(d, bool) else True)


def prepare(job: Job, feed: Feed, total: int, live: bool = True) -> SimpleNamespace:
    """Everything the solve starts from, found by the mold and the pictures alone (no solve): the mold's ridges, hair and face, the face's
    layout (the mouth seated on the sculpt, the eyes seated in the pictures' openings, the head warped onto the brows' points and about
    them, the nose), the ears, and the prior the solve starts from. Deterministic: `grow_skin` finds it again (it is a few seconds) and
    checks it against `body.npz`'s `prior`, so the skin and the body are one run. With `live` the prior is shown on the live layer."""
    feed.step("read", "Reading the mold and the fit", 0, total)
    job.progress("reading", 0, total)
    settings = _params(job.params or {})
    pixels: dict = {}
    MV, MF, _ = read_mesh(job.input("mold.glb"))
    fit = json.loads(job.input("fit.json").read_text())
    marks = json.loads(job.input("landmarks.json").read_text())
    landmarks = marks["points"]
    if marks.get("faceMeasured") is False:
        # the face was hidden from the rules (hair over it): its points say nothing, the face keeps the carrier's layout
        landmarks = {k: v for k, v in landmarks.items() if k not in ("nose_tip", "mouth", "eye_L", "eye_R")}
    c = carrier.load()
    posed = carrier.pose(fit)
    prior = posed.vertices
    fitted = prior
    faces = c.faces.astype(np.int64)
    sk_faces = solver.skin_faces(c)

    feed.step("trust", "Finding ridges and hair on the mold", 1, total)
    job.progress("trust", 1, total)
    mold = solver.Mold(MV, MF)
    head_ring = "graft.json" in job.inputs  # the head was sculpted on its own and grafted on: its hair is tied back, a thin cap
    face = solver.face_patch(mold, marks["points"], marks.get("levels", {}))
    if "neck" in landmarks:  # ridges are cloth's edges; above the neck they are a face's wrinkles and folds, which are the look
        mold.ridge[mold.V[mold.F].mean(axis=1)[:, 1] > float(landmarks["neck"]["p"][1])] = 0.0
        if head_ring:  # a head sculpted on its own has a throat under its jaw: its crease is form, no cloth's edge
            middle = mold.V[mold.F].mean(axis=1)
            mold.ridge[(np.abs(middle[:, 0]) < THROAT_HALF) & (middle[:, 1] > float(landmarks["neck"]["p"][1]) - THROAT_DOWN)] = 0.0
    shoulders = min(posed.heads[c.bones.index("upperarm01.L")][1], posed.heads[c.bones.index("upperarm01.R")][1])
    crown = float(landmarks["nasion"]["p"][1]) + 0.01 if "nasion" in landmarks else None
    hair_rule = (marks.get("hair") or {}).get("rule", "geometry")
    coloured = None
    if hair_rule == "colour" and int(marks["hair"].get("faces", -1)) == len(MF):
        # the pictures' colours said which faces are hair (grow_skeleton): a bob beside the face is not the head
        import base64

        packed = np.frombuffer(base64.b64decode(marks["hair"]["packed"]), np.uint8)
        mold.hair = np.unpackbits(packed)[: len(MF)].astype(bool)
        if marks["hair"].get("skinPacked"):  # what the pictures show as skin: an ear's tip must be there
            mold.skin_seen = np.unpackbits(np.frombuffer(base64.b64decode(marks["hair"]["skinPacked"]), np.uint8))[: len(MF)].astype(bool)
        coloured = np.zeros(len(MV), bool)
        coloured[MF[mold.hair].ravel()] = True
        hair = int(mold.hair.sum())
    else:
        hair_rule = "geometry"
        hair = solver.mark_hair(mold, prior, sk_faces, shoulders, solver.head_faces(c, sk_faces), crown)
    ridge_faces = int((mold.ridge > 0.5).sum())
    rule_words = "the pictures' colours" if hair_rule == "colour" else "the head's shape"
    feed.log(f"mold: {len(MF):,} faces, face seen {face:,} faces, hair {hair:,} faces (by {rule_words}), ridges {ridge_faces:,} faces")
    face_marks = marks.get("face") or {}
    warp_info = None
    face_rows = None
    warp_refused = None
    mouth_hold = None  # the mouth's vertices, held as placed on the sculpt
    hook: dict = {}  # a hanging nose's columella and the sculpt's bulb (`face.nose_hook`)
    seat = None  # the eyes' vertices and how fully each is held as seated in the picture's openings
    eye_scales, openings = {}, {}
    if face_marks.get("camera") and face_marks.get("pixels"):
        # the face follows the pictures: its points (the portrait's layout where there is one) moved onto them before the data
        # solve, and held to them in it
        from anatomy.grow import face as facial

        landmarks0, marks0 = landmarks, marks
        if "portrait.png" in job.inputs and (face_marks.get("portrait") or {}).get("points"):
            # the eyes' openings as the design draws them (the detector's points trace a human eye about the iris)
            from anatomy.grow.paint_views import read_picture

            points = {k: np.asarray(v, np.float64) for k, v in face_marks["portrait"]["points"].items()}
            picture = read_picture(job.input("portrait.png"))[0]
            measured = {}
            for label in ("right", "left"):
                got, numbers = facial.eye_opening(picture, points, label)
                if got is not None:
                    measured.update(got)
                    openings[label] = numbers
            if measured:
                face_marks = {**face_marks, "portrait": {**face_marks["portrait"], "opening": {k: v.tolist() for k, v in measured.items()}}}
                feed.log("eyes' openings measured on the portrait: " + ", ".join(
                    f"{label} {o['width']:.2f} as wide and {o['height']:.2f} as open as the detector's points" for label, o in openings.items()))
        chin = facial.mold_chin(face_marks, mold)
        pixels, layout_info = facial.layout(face_marks, settings.symmetry > 0, chin)
        placed, lip_scales = facial.shape_lips(prior, face_marks, pixels, settings.symmetry > 0, mold)
        if lip_scales:
            feed.log("mouth seated on the sculpt as one piece: " + f"{lip_scales['across']:.2f} of the carrier's size, "
                     f"{lip_scales['backMm']:+.1f} mm back, tipped {lip_scales['pitchDeg']:+.0f} degrees onto its profile "
                     f"({lip_scales['found']:.0f} of 10 rays through the lips met the sculpt); upper lip {lip_scales['upper']:.2f} and lower lip "
                     f"{lip_scales['lower']:.2f} of its thickness")
            mouth_hold = facial.mouth_ids(c)
        lipped = placed
        eyed = all(f"{label}_eye_{k}" in pixels for label in ("right", "left") for k in range(6))
        if eyed:  # the eyes are seated as pieces (`face.seat_eyes`); the sculpt's own eyes are not followed
            mold.eye = facial.eye_faces(face_marks, pixels, mold, prior)
        held = facial.pairs(placed, pixels, settings.symmetry > 0)
        targets = facial.lift(face_marks, mold, prior, facial.warp_pairs(prior, held))
        nose, nose_scales = facial.nose_targets(prior, face_marks, pixels,
                                                landmarks["nose_tip"]["p"] if "nose_tip" in landmarks else None)
        targets.update(nose)
        hook, hook_info = facial.nose_hook(prior, mold, landmarks["nose_tip"]["p"] if "nose_tip" in landmarks else None)
        targets.update(hook)
        if hook_info:  # ... and held there in the solve (its bulb is a hanging edge the surface data alone cannot pull down)
            feed.log(f"the sculpt's nose hangs {hook_info['dropMm']:.0f} mm below the carrier's nose base: its underside is carried down")
        if nose_scales:
            feed.log(f"nose scaled onto the sculpt's tip: {nose_scales['down']:.2f} of the carrier's length down, "
                     f"{nose_scales['out']:.2f} of its reach out, {nose_scales['across']:.2f} of its width (the picture's wings)")
        # without seated eyes the lids are opened in the solve (skin._eye_rows) to the picture's outline: its middle, width and height
        sizes = dict(marks.get("sizes", {}))
        landmarks = dict(landmarks)
        for side, box in (facial.eye_boxes(face_marks, pixels, prior) if not eyed else {}).items():
            sizes[f"eye_width_{side}"], sizes[f"eye_height_{side}"] = box["width"], box["height"]
            if f"eye_{side}" in landmarks:
                p = np.asarray(landmarks[f"eye_{side}"]["p"], np.float64)
                landmarks[f"eye_{side}"] = {**landmarks[f"eye_{side}"], "p": [float(box["centre"][0]), float(box["centre"][1]),
                                                                              float(p[2])]}
        marks = {**marks, "sizes": sizes}
        # a target farther than WARP_LIMIT of the face's height from the carrier is a wrong measurement, not a face: refused
        limit = WARP_LIMIT * float(marks["sizes"].get("face_height", 0.07))
        far, refused, worst = facial.far_targets(prior, targets, limit)
        if refused > WARP_REFUSE:
            feed.log(f"the pictures' face points lie up to {worst * 1000:.0f} mm "
                     f"from the fitted head ({refused * 100:.0f} % of them farther than {limit * 1000:.0f} mm): a measurement is "
                     "wrong (the head's placement or the skull's size), so the face keeps the fitted carrier's layout under the mold")
            prior, targets, held, landmarks, marks, mouth_hold, eyed, hook = fitted, {}, [], landmarks0, marks0, None, False, {}
            mold.eye[:] = False
        elif far:
            feed.log(f"{len(far)} of the pictures' face points lie farther than {limit * 1000:.0f} mm from the fitted head: "
                     "left out as wrong measurements")
            targets = {v: t for v, t in targets.items() if v not in far}
            held = [h for h in held if h[0] not in far]
        warp_refused = refused
        # the warp carries the face to the pictures' points and about the placed mouth and eyes, which it must not bend; each
        # eye goes only as far toward the picture's opening as folds nothing about it (facial.EYE_REACH)
        start = prior
        best = None
        for reach in (facial.EYE_REACH if eyed else (None,)):
            placed = lipped
            seat = eye_firm = None
            eye_scales = {}
            if reach is not None:
                placed, seat, eye_firm, eye_scales = facial.seat_eyes(lipped, face_marks, pixels, mold, settings.symmetry > 0, reach)
            firm = {int(v): placed[v] for v in mouth_hold} if mouth_hold is not None else {}
            if seat is not None:
                firm.update({int(v): placed[v] for v in eye_firm})
            warped, warp_info = facial.warp(start, targets, firm=firm or None)
            if mouth_hold is not None:  # the mouth stays as placed
                warped[mouth_hold] = placed[mouth_hold]
            folds = 0
            if seat is not None:  # the eyes as seated, the outer lids blended from the warp's place to theirs
                ids, share = seat
                warped[ids] = warped[ids] + share[:, None] * (placed[ids] - warped[ids])
                folds = solver.folds_about(warped, fitted, sk_faces, solver.seen_faces(c, sk_faces), ids, solver.contact_vertices(c))
            if best is None or folds < best[0]:
                best = (folds, reach, warped, warp_info, placed, seat, eye_scales)
            if not folds:
                break
        folds, reach, prior, warp_info, placed, seat, eye_scales = best
        if mouth_hold is not None:  # the pictures' lip rows give way to the mouth
            lips = set(mouth_hold.tolist())
            held = [h for h in held if h[0] not in lips]
        if seat is not None:  # ... and the lids' rows to the seated eyes
            held = [h for h in held if h[0] not in set(seat[0][seat[1] >= 0.5].tolist())]
            feed.log("eyes seated in the picture's openings as one piece each"
                     + (f" ({reach:.0%} of the way from the carrier's size: further folded the lids)" if reach < 1.0 else "") + ": "
                     + ", ".join(f"{'left' if k == 'L' else 'right'} {e['across']:.2f} across, {e['up']:.2f} and {e['down']:.2f} up and "
                                 f"down, the ball {e['ball']:.2f} of the carrier's, turned {e['turnDeg']:+.0f} degrees, "
                                 f"{e['depthMm']:+.1f} mm onto the sculpt" for k, e in eye_scales.items())
                     + f"; {int(mold.eye.sum()):,} faces of the sculpt's eyes not followed"
                     + (f"; {folds} triangles about them still folded" if folds else ""))
        face_rows = facial.rows(face_marks, held) if held else None
        feed.log(f"face warped onto {warp_info['used']} points of the pictures: mean move "
                 f"{warp_info['meanMoveMm']:.1f} mm, largest {warp_info['maxMoveMm']:.1f} mm"
                 + (f", eased {warp_info['eased']} times where it folded the skin ({warp_info['folded']} triangles still turned)"
                    if warp_info["eased"] else "")
                 + (f"; the portrait's layout registered to the front view within {layout_info['registrationPct']:.1f} % of the "
                    "eyes' spacing" if layout_info.get("portrait") else "; no portrait: the front view's points alone"))
    else:
        feed.log("no face points from the pictures: the face keeps the fitted carrier's layout under the mold")
    long_ears: dict = {}
    prior, feature_scales = solver.stylised_prior(mold, prior, landmarks, marks.get("sizes", {}), hair_by_colour=hair_rule == "colour",
                                                  pictured=face_rows is not None, mouth_placed=mouth_hold is not None,
                                                  ears_found=long_ears)
    if feature_scales:
        feed.log("features scaled to the mold: " + ", ".join(f"{k} {v:.2f}" for k, v in feature_scales.items()))
    for side, ear in long_ears.items():
        feed.log(f"{'left' if side == 'l' else 'right'} ear: the sculpt's is long ({ear['length'] * 1000:.0f} mm from its root to its tip, "
                 f"the carrier's {ear['carrier']['length'] * 1000:.0f} mm), so the carrier's is shaped to it ({ear['along']:.2f} along, "
                 f"{ear['across']:.2f} across, bent {ear['bendDeg']:.0f} degrees, turned {ear['twistDeg']:+.0f} degrees) and "
                 f"follows the sculpt there ({len(ear['follow'])} vertices)")
    outer_faces = sk_faces[solver.seen_faces(c, sk_faces)]  # folds are looked for on what can be seen: not inside the mouth
    seated = prior.copy()
    home = None
    if seat is not None:  # easing a fold never pulls the seated eyes back toward the fitted body's (their rim and margins stay)
        home = fitted.copy()
        home[seat[0]] = seated[seat[0]]
    prior, unfolded = solver.unfold(fitted, prior, outer_faces, solver.contact_vertices(c), toward=home)
    if mouth_hold is not None:  # the mouth is one sound piece where it was seated: easing a fold beside it never moves it
        prior[mouth_hold] = seated[mouth_hold]
    if seat is not None:  # ... and so are the eyes
        prior[seat[0]] = seated[seat[0]]
    if unfolded:
        feed.log(f"the face's moves eased about {unfolded} vertices where they turned triangles over or passed through the skin")
    if live:
        feed.part(LAYER, f"{PART}:prior", prior * 1000.0, faces, max_faces=len(faces), replaces=f"{PART}:")
    return SimpleNamespace(MF=MF, MV=MV, c=c, coloured=coloured, eye_scales=eye_scales, face=face, face_marks=face_marks, face_rows=face_rows, faces=faces, feature_scales=feature_scales, fitted=fitted, hair=hair, hair_rule=hair_rule, head_ring=head_ring, hook=hook, landmarks=landmarks, long_ears=long_ears, marks=marks, mold=mold, mouth_hold=mouth_hold, outer_faces=outer_faces, pixels=pixels, prior=prior, ridge_faces=ridge_faces, seat=seat, settings=settings, sk_faces=sk_faces, warp_info=warp_info, warp_refused=warp_refused)


def solve(st: SimpleNamespace, job: Job, feed: Feed, total: int) -> tuple[np.ndarray, solver.Result]:
    """The skin solve from `prepare`'s prior, every pass shown live; then the last word: where the solve itself turned a triangle over
    against the fitted body, or drove the surface through itself, its move is eased back there toward where it started. Returns the
    surface (N, 3) and the solver's result (whose `vertices` are before that last easing; the deviation and trust are as the solve
    measured them)."""
    c = st.c
    face_rows = st.face_rows
    faces = st.faces
    fitted = st.fitted
    head_ring = st.head_ring
    hook = st.hook
    landmarks = st.landmarks
    long_ears = st.long_ears
    marks = st.marks
    mold = st.mold
    mouth_hold = st.mouth_hold
    outer_faces = st.outer_faces
    prior = st.prior
    seat = st.seat
    settings = st.settings
    def on_pass(k: int, n: int, V: np.ndarray, info: dict) -> None:
        feed.step("solve", f"Solving the body, pass {k} of {n}", 1 + k, total)
        job.progress("solving", 1 + k, total)
        feed.log(f"pass {k}: thin-plate scale {info['beta'] * 1000:.0f} mm, reach {info['reach'] * 1000:.0f} mm, "
                 f"{info['dataVertices']} vertices held, {info['pullSamples']} mold points pulling, mean plane distance "
                 f"{info['meanPlaneMm']:.2f} mm")
        feed.part(LAYER, f"{PART}:pass{k}", V * 1000.0, faces, max_faces=len(faces), replaces=f"{PART}:")

    result = solver.solve(mold, prior, landmarks, settings, sizes=marks.get("sizes", {}), on_pass=on_pass, face_rows=face_rows,
                          fitted=fitted, hold=mouth_hold if face_rows is not None else None, seat=seat if face_rows is not None else None,
                          follow=np.concatenate([e["follow"] for e in long_ears.values()]) if long_ears else None,
                          tips={**{e["tip_id"]: e["tip"] for e in long_ears.values()}, **hook}, tight_hair=head_ring)
    V = result.vertices
    crown = result.cranium
    if crown:
        feed.log(f"cranium under the hair ({crown['covered']} vertices): the fitted skull placed by {crown['ring']} vertices of the "
                 f"bare head about the hair's edge, scaled {', '.join(f'{s:.2f}' for s in crown['scale'])} (x, y, z), moved "
                 f"{crown['shiftMm']:.1f} mm; at least {crown['insideMm']:.1f} mm inside the hair, {crown['shortShare'] * 100:.0f} % "
                 f"less than {solver.HAIR_MIN * 1000:.0f} mm")
    # the last word: where the solve itself turned a triangle over against the fitted body, or drove the skin through itself,
    # its move is eased back there toward where it started (the fitted body with the face placed: a sound surface near the
    # result, so a fold in a lip never sends the mouth back to the fitted body's), so the skin is always a sound surface; the
    # few vertices it moves keep the deviation the solve measured
    V, eased = solver.unfold(fitted, V, outer_faces, solver.contact_vertices(c), toward=prior)
    if eased:
        feed.log(f"the solve's result eased about {eased} vertices back toward its start where it turned triangles over or passed through the skin")

    return V, result


def surface_numbers(st: SimpleNamespace, V: np.ndarray, trust: np.ndarray, deviation: np.ndarray) -> dict:
    """The fit as a surface, from the surface `V`, the solve's `trust` and `deviation` (`prepare`'s `st` has the fitted carrier and the
    faces): the trusted regions' distance from the mold (mean, 95th percentile, mm), the offset's roughness where the mold is not trusted
    and the relief it took where it is (mm), left/right mismatch (RMS, mm), flipped triangles against the fitted carrier (what can be
    seen, and inside the mouth's bag), crossing pairs (all, the fitted body's own, and the new ones lip on lip and lid on lid aside) and
    the digits apart."""
    c = st.c
    trusted_ids = np.unique(np.concatenate([c.regions[r] for r in solver.TRUSTED]))
    trusted_ids = trusted_ids[(trust[trusted_ids] > 0.5) & np.isfinite(deviation[trusted_ids])]
    dev = np.abs(deviation[trusted_ids]) * 1000.0
    skin_ids = c.regions["skin"]
    faces = c.faces.astype(np.int64)
    contact = solver.contact_vertices(c)
    return {
        "devMean": float(dev.mean()) if len(dev) else float("inf"),
        "devP95": float(np.percentile(dev, 95)) if len(dev) else float("inf"),
        "roughness": solver.roughness(V, st.prior, faces, skin_ids[trust[skin_ids] < UNTRUSTED]) * 1000.0,
        "relief": solver.roughness(V, st.prior, faces, skin_ids[trust[skin_ids] >= UNTRUSTED]) * 1000.0,
        "symmetry": float(np.sqrt(np.mean(np.sum((V[skin_ids] - V[c.mirror[skin_ids]] * np.array([-1.0, 1.0, 1.0])) ** 2, axis=1)))) * 1000.0,
        "flipped": solver.flipped(V, st.fitted, st.outer_faces),
        "flippedInside": solver.flipped(V, st.fitted, st.sk_faces[~solver.seen_faces(c, st.sk_faces)]),
        "crossings": solver.self_intersections(V, st.sk_faces),
        "crossingsPrior": solver.self_intersections(st.fitted, st.sk_faces),
        "crossingsNew": solver.self_intersections(V, st.sk_faces, st.fitted, contact),
        "digits": solver.digits_apart(V),
        "trustedVertices": int((trust > 0.5).sum()),
    }


def _normals(V: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(N, 3) the surface's vertex normals (area weighted)."""
    normals = np.zeros_like(V)
    tri = V[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def portrait_head(st: SimpleNamespace, job: Job, feed: Feed, V: np.ndarray, deviation: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, dict]:
    """The solved surface `V` with the head's proportions of the portrait (`head_map.fit`), the triangles it turned over and the crossings it
    added (against the fitted body and against the solved surface) eased away (`solver.unfold`, as the solve's last word is), and the deviation
    from the sculpt moved with the surface (along its normals). Returns the surface, the deviation and the record (with `flipped` and
    `crossings` after, `eased` and what was left)."""
    c = st.c
    rgb = points = None
    portrait = (st.face_marks or {}).get("portrait") or {}
    if "portrait.png" in job.inputs and portrait.get("points"):
        from anatomy.grow.paint_views import read_picture

        rgb = read_picture(job.input("portrait.png"))[0]
        points = {k: np.asarray(v, np.float64) for k, v in portrait["points"].items()}
    sets = head_map.head_sets(c)
    forms = head_map.ear_form(V, c, sets)  # the ears' form, measured: a cone beside a good ear is replaced by the good ear mirrored
    base = head_map.mirror_ear(V, c, sets, forms["verdict"]) if forms["verdict"] in ("ear_l", "ear_r") else V
    out, info = head_map.fit(base, c, rgb, points, st.settings.symmetry > 0)
    info["earForm"] = forms
    if forms["verdict"] == "both":
        feed.log("ears: both are cones by the measure (height over stand-off under " + f"{head_map.EAR_CONE_D}" + "): left as the sculpt has them")
    elif base is not V:
        feed.log(f"ears: the {'left' if forms['verdict'] == 'ear_l' else 'right'} ear is a cone (height over stand-off {forms[forms['verdict']]['ratio']:.1f}, rim curvature "
                 f"{forms[forms['verdict']]['curvature']:.1f} against the other's {forms['ear_r' if forms['verdict'] == 'ear_l' else 'ear_l']['curvature']:.1f}): "
                 "replaced by the other ear mirrored across the head's mid-plane, set on its root")
    tops = info.get("tops")
    if tops:
        feed.log("the portrait's skull top, by the colour matte: row " + f"{tops['matte']:.0f}" + (f", by the dome fitted above the ears: row {tops['dome']:.0f}" if tops.get("dome") is not None else "")
                 + f"; the face points allow rows {tops['range'][0]:.0f} to {tops['range'][1]:.0f}" + (f"; taken: row {tops['top']:.0f} ({tops['method']})" if "top" in tops and np.isfinite(tops["top"]) else "; none taken"))
    if not info["applied"]:
        feed.log(f"head proportions refused ({info['code']}): " + info["reason"])
        out = base
    if out is V:
        return V, deviation, info
    contact = solver.contact_vertices(c)

    def counts(surface: np.ndarray) -> tuple[int, int]:
        """The triangles turned over and the crossings the surface has that neither the fitted body nor the one it came from had."""
        flips = solver.flipped(surface, st.fitted, st.outer_faces) + solver.flipped(surface, base, st.outer_faces)
        cross = solver.self_intersections(surface, st.sk_faces, st.fitted, contact) + solver.self_intersections(surface, st.sk_faces, base, contact)
        return flips, cross

    flipped, crossings = counts(out)
    info["flippedBeforeEasing"], info["crossingsBeforeEasing"] = flipped, crossings
    if flipped or crossings:  # eased from the fitted body's, toward the surface it came from (a sound one near it), as the solve's last word is
        out, eased = solver.unfold(st.fitted, out, st.outer_faces, contact, toward=base)
        flipped, crossings = counts(out)
        for _ in range(4):  # what is left is eased again (each pass halves the move about it, sixteen times)
            if not (flipped or crossings):
                break
            out, more = solver.unfold(st.fitted, out, st.outer_faces, contact, toward=base)
            out, again = solver.unfold(base, out, st.outer_faces, contact)
            eased += more + again
            flipped, crossings = counts(out)
        for _ in range(30):  # a triangle that still stands turned over (about an ear's root): its corners go to their neighbours' middle, until it does not
            if not flipped:
                break
            bad = np.unique(st.outer_faces[np.union1d(solver._flipped_faces(out, st.fitted, st.outer_faces), solver._flipped_faces(out, base, st.outer_faces))])
            A = solver.adjacency(len(out), st.outer_faces)
            deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
            out[bad] = 0.5 * out[bad] + 0.5 * ((A @ out) / deg[:, None])[bad]
            flipped, crossings = counts(out)
        info["eased"] = eased
    info["flipped"], info["crossings"] = flipped, crossings
    if not info["applied"]:
        return out, deviation + np.sum((out - V) * _normals(V, st.faces), axis=1), info
    moved = np.linalg.norm(out - V, axis=1)
    deviation = deviation + np.sum((out - V) * _normals(V, st.faces), axis=1)
    m = info["measures"]
    feed.log(f"head proportions taken from the portrait (thin-plate map, lambda {info['map']['lambda']:g}, least Jacobian determinant "
             f"{info['map']['minDet']:.2f}, {info['map']['pairs']['points']} face points and {info['map']['pairs']['outline']} outline pairs "
             f"reached within {info['map']['targetErrorPct']:.2f} % of the head's height): the head moved {moved.max() * 1000:.1f} mm at most; eye line "
             f"{m['v']['eyes']['before'] * 100:.1f} -> {m['v']['eyes']['after'] * 100:.1f} % (portrait {m['v']['eyes']['portrait'] * 100:.1f}), "
             f"outline overlap {m['iou']['before'] * 100:.0f} -> {m['iou']['after'] * 100:.0f} %, flipped {flipped}, new crossings {crossings}")
    return out, deviation, info


def headmap_metrics(info: dict) -> list[dict]:
    """The head map's measures as the op's metrics (shares of the head's height in %, none gating)."""
    out = []
    forms = info.get("earForm")
    if forms:
        for key, words in (("ear_l", "the carrier's left (the picture's right)"), ("ear_r", "the carrier's right (the picture's left)")):
            e = forms[key]
            out += [metric(f"head_{key}_ratio", f"Height over stand-off from the skull of the ear on {words} (a cone is under 3.5)", e["ratio"], "", "ears"),
                    metric(f"head_{key}_stand", f"Stand-off from the skull of the ear on {words}", e["stand"] * 1000.0, "mm", "ears"),
                    metric(f"head_{key}_curvature", f"Helix rim's mean curvature times height of the ear on {words}", e["curvature"], "", "ears")]
        out.append(metric("head_ear_cone", "Cone ears: 0 none, 1 one (replaced by the other ear mirrored), 2 both (left as they are)",
                          {None: 0, "both": 2}.get(forms["verdict"], 1), "", "ears"))
    out.append(metric("head_map_refused", "Head map refused (0 made, 1 refused" + (f": {info['code']}" if info.get("code") else "") + ")", 0 if info.get("applied") else 1, "", "head"))
    tops = info.get("tops")
    if tops:
        out += [metric("head_top_matte", "Skull's top in the portrait by the colour matte (row)", tops["matte"], "px", "head"),
                metric("head_top_range_low", "Skull's top the face points allow, highest (row)", tops["range"][0], "px", "head"),
                metric("head_top_range_high", "Skull's top the face points allow, lowest (row)", tops["range"][1], "px", "head")]
        if tops.get("dome") is not None:
            out.append(metric("head_top_dome", "Skull's top in the portrait by the dome fitted above the ears (row)", tops["dome"], "px", "head"))
        if "top" in tops and np.isfinite(tops["top"]):
            out.append(metric("head_top_taken", "Skull's top taken (row)", tops["top"], "px", "head"))
    if not info.get("applied"):
        return out
    m = info["measures"]
    labels = {"brows": "brows", "eyes": "eye line", "nose_base": "nose base", "mouth": "mouth", "chin": "chin"}
    which = {"portrait": "the portrait", "before": "the skin before", "after": "the skin after"}
    for key, label in labels.items():
        for k, words in which.items():
            value = m["v"][key].get(k)
            if value is not None:
                out.append(metric(f"head_{key}_v_{k}", f"Height of the {label} below the skull's top, {words}", value * 100.0, "% of head height", "head"))
    for k, words in which.items():
        w = m["widest"][k]
        out.append(metric(f"head_widest_v_{k}", f"Widest row of the head's outline, height below the top, {words}", w["v"] * 100.0, "% of head height", "head"))
        out.append(metric(f"head_widest_u_{k}", f"Widest row of the head's outline, half-width, {words}", w["halfWidth"] * 100.0, "% of head height", "head"))
    out += [metric("head_outline_iou_before", "Head outline's overlap with the portrait's, before", m["iou"]["before"] * 100.0, "%", "head"),
            metric("head_outline_iou_after", "Head outline's overlap with the portrait's, after", m["iou"]["after"] * 100.0, "%", "head"),
            metric("head_flipped", "Triangles the head map turned over (against the fitted and the solved body), after easing", info["flipped"], "", "head"),
            metric("head_crossings", "Crossings the head map added, after easing", info["crossings"], "", "head"),
            metric("head_profile_before", "Profile angle (nasion, nose tip, chin), before", m["profileDeg"]["before"], "deg", "head"),
            metric("head_profile_after", "Profile angle (nasion, nose tip, chin), after", m["profileDeg"]["after"], "deg", "head"),
            metric("head_map_lambda", "Smoothing of the head map", info["map"]["lambda"], "", "head"),
            metric("head_map_min_det", "Least Jacobian determinant of the head map", info["map"]["minDet"], "", "head"),
            metric("head_map_point_error", "Face points' distance from the portrait's after the map (RMS)", info["map"]["pointErrorPct"], "% of head height", "head")]
    out += [metric("head_map_pairs", "Pairs the head map was fitted to (face points, outline, ear roots, top and chin, anchors)", sum(v for k, v in info["map"]["pairs"].items()), "", "head"),
            metric("head_relief_scale_min", "Least scale of the face's relief by the map", info["relief"]["scaleMin"], "", "head"),
            metric("head_relief_scale_max", "Greatest scale of the face's relief by the map", info["relief"]["scaleMax"], "", "head")]
    for side in ("l", "r"):
        e = info.get(f"ear_{side}") or {}
        if e.get("similarity"):
            out.append(metric(f"head_ear_{side}_scale", f"Scale of the ear on the picture's {'left' if side == 'l' else 'right'}", e["scale"], "", "head"))
    return out


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    feed = Feed(job)
    total = SOLVES + 5
    unknown = sorted(set(job.params or {}) - {"fairness", "symmetry"})
    if unknown:
        feed.log(f"params this op does not read are ignored: {', '.join(unknown)} (it reads `fairness` and `symmetry`)")
    st = prepare(job, feed, total)
    V, result = solve(st, job, feed, total)
    c = st.c
    feed.step("head", "Taking the head's proportions from the portrait", SOLVES + 1, total)
    job.progress("head", SOLVES + 1, total)
    before = V
    V, deviation, head = portrait_head(st, job, feed, V, result.deviation)
    result.deviation = deviation
    premap, mirrored = before.copy(), np.zeros(len(before), bool)  # where the skin was matched to the sculpt: the places the views know (`grow_paint` reads them)
    if (head.get("earForm") or {}).get("verdict") in ("ear_l", "ear_r"):
        bad = head_map.head_sets(st.c)[head["earForm"]["verdict"]]  # the ear replaced by the other one's mirror image: it sits on its twin's place there
        premap[bad], mirrored[bad] = before[st.c.mirror[bad]], True
    record = head.pop("record", None)  # the map itself: `grow_skin` carries the sculpt through it before it compares the skin with the sculpt
    if result.cranium and len(result.cranium.get("ids", [])):  # the cranium under the hair is held where it was placed: that moves with the head
        ids = np.asarray(result.cranium["ids"], np.int64)
        result.cranium = {**result.cranium, "places": np.asarray(result.cranium["places"], np.float64) + (V[ids] - before[ids])}
    feed.step("check", "Checking the body", SOLVES + 2, total)
    job.progress("checking", SOLVES + 2, total)
    n = surface_numbers(st, V, result.trust, result.deviation)
    feed.log(f"trusted deviation mean {n['devMean']:.2f} mm, 95th {n['devP95']:.2f} mm; roughness {n['roughness']:.2f} mm; flipped {n['flipped']}; "
             f"self-intersecting triangle pairs {n['crossings']} (the fitted body has {n['crossingsPrior']} of its own; new {n['crossingsNew']}); "
             f"digits apart {n['digits']}")
    feed.step("write", "Writing the body", SOLVES + 3, total)
    job.progress("writing", SOLVES + 3, total)
    faces = c.faces.astype(np.int64)
    write_glb(job.output("body.glb"), [Part("body", V, faces, uv=c.uvs, face_uv=c.face_uvs)])
    crown = result.cranium or {}
    passes = np.array([[p["pass"], p["beta"], p["reach"], p["dataVertices"], p["pullSamples"], p["meanPlaneMm"] / 1000.0] for p in result.passes], np.float64)
    info = {k: v for k, v in crown.items() if k not in ("ids", "places")}
    np.savez_compressed(job.output("body.npz"), vertices=V, trust=result.trust, deviation=result.deviation, prior=st.prior,
                        hair=np.array(st.hair), passes=passes, cranium_ids=np.asarray(crown.get("ids", np.zeros(0)), np.int64),
                        cranium_places=np.asarray(crown.get("places", np.zeros((0, 3))), np.float64), cranium_info=np.array(json.dumps(info)),
                        headmap=np.array(json.dumps(head, default=float)), **(head_map.pack(record) if record else {}),
                        **({"premap": premap, "mirrored": mirrored} if not np.array_equal(V, before) else {}))
    metrics = [
        metric("deviation_mean", "Distance from the sculpt where trusted (mean)", n["devMean"], "mm", "deviation"),
        metric("deviation_p95", "Distance from the sculpt where trusted (95th percentile)", n["devP95"], "mm", "deviation"),
        metric("roughness", "Roughness of the offset from the fitted body where the sculpt is not trusted (95th percentile)", n["roughness"], "mm", "fairness"),
        metric("relief", "Relief the surface took from the sculpt where it is trusted (95th percentile)", n["relief"], "mm", "fairness"),
        metric("symmetry", "Left/right mismatch (RMS)", n["symmetry"], "mm", "fairness"),
        metric("flipped", "Flipped triangles", n["flipped"], "", "topology"),
        metric("flippedInside", "Triangles turned over inside the mouth (never seen, not checked)", n["flippedInside"], "", "topology"),
        metric("self_intersections", "Self-intersecting triangles", n["crossings"], "", "topology"),
        metric("self_intersections_prior", "Self-intersecting triangles in the fitted body", n["crossingsPrior"], "", "topology"),
        metric("hair_faces", "Sculpt faces taken as hair", st.hair, "", "trust"),
        metric("face_faces", "Sculpt faces seen as the face", st.face, "", "trust"),
        metric("ridge_faces", "Sculpt faces taken as ridges", st.ridge_faces, "", "trust"),
        metric("trusted_vertices", "Surface vertices held by the sculpt", n["trustedVertices"], "", "trust"),
        *[metric(f"pass{int(p[0])}_plane", f"Pass {int(p[0])}: mean plane distance", p[5] * 1000.0, "mm", "solve") for p in passes],
        *headmap_metrics(head),
    ]
    gates = [
        gate("deviation_mean", "Mean distance from the sculpt where trusted", n["devMean"], DEVIATION_MEAN_MM, "mm", "<=",
             "The surface does not follow the sculpt where it is trusted."),
        gate("deviation_p95", "95th percentile distance from the sculpt where trusted", n["devP95"], DEVIATION_P95_MM, "mm", "<=",
             "Parts of the trusted surface stay far from the sculpt."),
        gate("roughness", "Offset roughness where the sculpt is not trusted", n["roughness"], ROUGHNESS_MM, "mm", "<=",
             "The surface is bumpy where it should hold the body's own form; raise the smoothness."),
        gate("self_intersections", "Crossing triangle pairs the fitted body does not have (lip on lip and lid on lid aside)", n["crossingsNew"], 0, "", "<=",
             "The surface passes through itself."),
        gate("flipped", "Flipped triangles", n["flipped"], 0, "", "<=", "Some triangles turned inside out."),
        *[gate(f"digits_{k}", f"Separate {k.split('_')[0]} ({'left' if k.endswith('L') else 'right'})", v, 5, "", ">=", "Digits touch or merged.")
          for k, v in n["digits"].items()],
    ]
    job.output("body.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}))
    feed.part(LAYER, f"{PART}:final", V * 1000.0, faces, max_faces=len(faces), replaces=f"{PART}:")
    feed.step("done", "Body ready", total, total)
    job.progress("done", total, total)
    return {"deviationMeanMm": n["devMean"], "deviationP95Mm": n["devP95"], "roughnessMm": n["roughness"], "flipped": n["flipped"],
            "selfIntersections": n["crossings"], "hairFaces": st.hair, "digits": n["digits"], "gates": {g["id"]: g["ok"] for g in gates},
            "seconds": time.monotonic() - t0}


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Fitting the body"):
        return _run(job)
