"""The detector's second opinion on the landmarks (`docs/grow.md`, Landmarks): 2D points the vision service found in the drawn
views, cast onto the mold through each view's camera.

`keypoints.json`: `{"views": [{"camera": {id, file, azimuthDeg, elevationDeg, fovDeg, distance, width, height}, "image":
{"width", "height"}, "person": {"body": [{name, x, y, score}...], "face": {"landmarks": [{name, x, y, score}] (iBUG-68),
"eyes": {"left": [x, y], "right": [x, y]}, "mouth": {"center": [x, y], ...}}, "hands": [...], "feet": [...]}}]}` in the pixels
of the analysed picture (scaled to the camera's size; same aspect). Cameras follow `paint_views` (generator frame, composed with
`mold.json`'s transform). A view or a part of a person may be missing. When a view's picture is at hand, its 2D alignment against the mold's silhouette
(`alignments`, paint_views.align) is measured once and undone before its points are cast, so these rays and the paint's
projection agree.

Read here: the eyes (and their outlines, for their widths and openness), the nostrils' wings, the mouth's centre (and its corners, for its width), the nose tip (`nose_3`) and the chin (`jaw_8`), from views within FRONT_DEG of the
front, with a score of at least MIN_SCORE. Each point's ray from its view hits the mold (the first hit); a landmark is the
median of its hits over the views. Left and right are taken from where the point lands (x > 0 is the subject's left), never
from the detector's label.

The head ring's front view: a sculpt whose head was sculpted from the head ring and grafted on (`grow_graft`) has that ring's
head, drawn four to five times larger than the body ring's face and another drawing of it, so the face's points are read from
the head ring's front picture alone (`keypoints.json`'s top-level `head`: {camera (the head ring's camera row), image, person,
file}) and not from the body ring's views. The head ring's pictures and its sculpt share the generator's frame (each ring's
sculpt is what its own pictures were made into, `head_view` proves it against the picture's matte), and `graft.json`'s
`head.matrix` carries that sculpt onto the body's sculpt, which `mold.json`'s transform carries into the character frame: the
head camera is `character_camera` of `mold.transform @ head.matrix`. The picture is then aligned to the mold's head like the
body views are (`paint_views.align`, kept to the rows above the neck), and its points are cast through that alignment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from anatomy.gpu import camera as cam
from anatomy.grow.paint_views import ViewSpec, character_camera

FRONT_DEG = 50.0
MIN_SCORE = 0.3
DISAGREE_M = 0.008  # a detector point farther than this from the geometry's is a disagreement (reported)
FACE_POINTS = {"nose_tip": "nose_3", "chin": "jaw_8"}
EYE_OPEN_MIN = 0.38  # a rest eye is open: its opening is at least this share of its width (closing is the rig's blink)
EYE_OPEN_MAX = 0.7
DETECTOR_FIRST = ("eye_L", "eye_R")  # the profile finds the midline's points well; the eyes it often cannot
LIMB = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
FOOT = ("heel", "big_toe", "small_toe")
HAIR_HUE = 4.0  # CIELAB a*b*: a head vertex's colour this far off the skin's own hue line (from grey through the skin's a*b*) may be hair
HAIR_DARK = 20.0  # ... or one this much darker (L*) than the skin, whatever its hue (black and brown hair)
HAIR_SKIN_SHARE = 99.0  # ... and beyond this percentile of the body's own skin by the same measure (its shading and blush)
HAIR_SCALP = 0.05  # hair covering less of the head's vertices than this share is no head of hair (a bald head's brows, shadows)
HAIR_PIECE = 0.05  # a hair-coloured piece smaller than this share of the largest is not hair (brows, eyes, lips, a shadow)
HAIR_LEAST = 200  # ... nor one of fewer vertices
HAIR_HOLE = 0.02  # a piece of the head that is not hair and smaller than this share of the head (a highlight in the hair) is hair
SEEN_FACING = 0.25  # a vertex is read from a view only facing it at least this much (cos)
SEEN_DEPTH = 0.004  # metres: a vertex is visible when the mold's own first hit through its pixel is this near
HAND = ("wrist",) + tuple(f"{f}_{k}" for f in ("thumb", "index", "middle", "ring", "pinky") for k in (1, 2, 3, 4))
TRI_SCORE = 0.5  # a body, foot or hand point the detector scores lower is not triangulated
TRI_REACH_M = 0.03  # a view's ray farther than this (or 2.5 times the median) from the consensus point is an outlier
TRI_RMS_M = 0.02  # a triangulated point whose kept rays miss it by more than this (RMS) is not kept
SIDE_DEG = 15.0  # views within this of the front or the back decide the sides first
FACE_DEPTH = 0.06  # metres: a face point cast farther than this behind the nose tip is not on the face
SIDE_PX = 8.0  # per 1024 px: a view where a part's two sides project closer than this cannot tell them apart
HEAD_ID = "head_front"  # the head ring's front view in the face record (the body ring's own front view is "front")
GRAFT_SCHEMA = "aistudio.grow.graft/1"
FACE_ANCHORS = ("chin", "mouth")  # the sculpt's own profile (landmarks.measure) the head picture's face is set on, by height


def _xy(value) -> tuple[float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    return None


def view_points(person: dict) -> dict[str, tuple[float, float]]:
    """The face points of one person record (pixels), by our names; eyes as `eye_a` / `eye_b` (sides decided later)."""
    out: dict[str, tuple[float, float]] = {}
    face = person.get("face") or {}
    eyes = face.get("eyes") or {}
    for key, name in (("left", "eye_a"), ("right", "eye_b")):
        p = _xy(eyes.get(key))
        if p:
            out[name] = p
    mouth = face.get("mouth") or {}
    p = _xy(mouth.get("center"))
    if p:
        out["mouth"] = p
    for key in ("left", "right"):
        p = _xy(mouth.get(key))
        if p:
            out[f"mouthcorner:{key}"] = p
    marks = {m.get("name"): m for m in face.get("landmarks") or [] if isinstance(m, dict)}
    for ours, theirs in FACE_POINTS.items():
        m = marks.get(theirs)
        if m and float(m.get("score", 1.0)) >= MIN_SCORE:
            out[ours] = (float(m["x"]), float(m["y"]))
    for theirs in ("nose_4", "nose_8"):  # the nostrils' wings (iBUG 31 and 35), for the nose's width
        m = marks.get(theirs)
        if m and float(m.get("score", 1.0)) >= MIN_SCORE:
            out[f"wing:{theirs}"] = (float(m["x"]), float(m["y"]))
    for label in ("left", "right"):  # each eye's outline (iBUG 36-41 and 42-47), for its width
        for k in range(6):
            m = marks.get(f"{label}_eye_{k}")
            if m and float(m.get("score", 1.0)) >= MIN_SCORE:
                out[f"corner:{label}:{k}"] = (float(m["x"]), float(m["y"]))
    return out


def eye_ratios(person: dict) -> dict[str, float]:
    """Each eye's height over its width in a picture (the lids' distance at the outline's middle points over the corners'),
    by the subject's side: the eye farther right in a front picture is the subject's left."""
    marks = {m.get("name"): m for m in ((person.get("face") or {}).get("landmarks") or []) if isinstance(m, dict)}
    out: dict[str, tuple[float, float]] = {}
    for label in ("left", "right"):
        p = [marks.get(f"{label}_eye_{k}") for k in range(6)]
        if any(q is None for q in p):
            continue
        xy = np.array([[float(q["x"]), float(q["y"])] for q in p])
        width = float(np.linalg.norm(xy[0] - xy[3]))
        if width <= 0:
            continue
        height = 0.5 * (np.linalg.norm(xy[1] - xy[5]) + np.linalg.norm(xy[2] - xy[4]))
        out[label] = (float(xy[:, 0].mean()), height / width)
    if len(out) == 2:
        right_in_image = max(out, key=lambda k: out[k][0])
        return {"L": out[right_in_image][1], "R": out[next(k for k in out if k != right_in_image)][1]}
    return {}


def alignments(path: Path, mold_facts: dict, mold: tuple[np.ndarray, np.ndarray], picture, head_above: float | None = None,
               cache: dict | None = None) -> dict[str, dict]:
    """Each view's 2D alignment (paint_views.align: the mold's silhouette through the view's camera onto the picture's matte),
    for every view of keypoints.json whose picture `picture(file)` finds (a path, or None): {id: {shiftPx: [x, y], scale,
    before, after, head}} in the picture's pixels; `head` is the same fit kept to the silhouette above `head_above` (world
    height: the shoulders), used for the face's points. Measured once here; every later stage reads it from landmarks.json."""
    from anatomy.grow import paint_views as pv

    data = json.loads(Path(path).read_text())
    transform = np.asarray(mold_facts["transform"], np.float64).reshape(4, 4)
    out: dict[str, dict] = {}
    for view in data.get("views") or []:
        row = view.get("camera") or {}
        found = picture(str(row.get("file", "")))
        if found is None:
            continue
        rgb, alpha = pv.read_picture(found)
        h, w = rgb.shape[:2]
        spec = ViewSpec(str(row.get("id", "view")), str(row.get("file", "")), float(row["azimuthDeg"]), float(row["elevationDeg"]),
                        float(row["fovDeg"]), float(row["distance"]), int(row["width"]), int(row["height"]))
        camera = character_camera(spec, transform, w, h)
        reference = pv.silhouette(mold[0], mold[1], camera)
        picture_mask = pv.matte(rgb, alpha)[0]
        fit = pv.align(reference, picture_mask)
        out[spec.id] = {"shiftPx": [fit["dx"], fit["dy"]], "scale": fit["scale"], "before": fit["before"], "after": fit["after"],
                        "width": w, "height": h}
        if cache is not None:
            cache[spec.id] = (camera, reference, picture_mask, rgb)
        if head_above is not None:
            align_heads(out, {spec.id: (camera, reference, picture_mask)}, head_above)
    return out


def align_heads(out: dict[str, dict], cache: dict, head_above: float) -> None:
    """Adds each view's `head` fit to `out` (in place): the alignment kept to the silhouette above `head_above` (world height:
    the shoulders), since a reconstruction's head may sit a few pixels off its legs."""
    from anatomy.grow import paint_views as pv

    for view_id, (camera, reference, picture_mask, *_) in cache.items():
        row = float(cam.project(camera, np.array([[0.0, head_above, 0.0]]))[0][0, 1])
        keep = np.zeros_like(reference)
        keep[: max(int(row), 0)] = True
        head = pv.align(reference, picture_mask, keep=keep)
        out[view_id]["head"] = {"shiftPx": [head["dx"], head["dy"]], "scale": head["scale"], "before": head["before"],
                                "after": head["after"]}


def head_matrix(mold_facts: dict, graft: dict) -> np.ndarray:
    """The 4 x 4 from the generator's frame of the head ring's pictures to the character frame: `mold.json`'s transform (the
    body's sculpt to the character) times `graft.json`'s `head.matrix` (the head ring's sculpt, which its pictures share the frame
    of, set onto the body's sculpt by the graft's second registration)."""
    if graft.get("schema") != GRAFT_SCHEMA or "matrix" not in (graft.get("head") or {}):
        raise ValueError(f"The graft (graft.json) is not a {GRAFT_SCHEMA} file with the head's matrix.")
    return np.asarray(mold_facts["transform"], np.float64).reshape(4, 4) @ np.asarray(graft["head"]["matrix"], np.float64).reshape(4, 4)


def _aligned_mask(reference: np.ndarray, fit: dict) -> np.ndarray:
    """The reference silhouette seen where the alignment (q = c + k (p - c) + d) puts it on the picture."""
    h, w = reference.shape
    c = np.array([0.5 * w, 0.5 * h])
    jj, ii = np.mgrid[0:h, 0:w]
    px = c[0] + (ii + 0.5 - fit["dx"] - c[0]) / fit["scale"]
    py = c[1] + (jj + 0.5 - fit["dy"] - c[1]) / fit["scale"]
    i = np.floor(px).astype(np.int64)
    j = np.floor(py).astype(np.int64)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    out = np.zeros_like(reference)
    out[ok] = reference[j[ok], i[ok]]
    return out


def _iou(a: np.ndarray, b: np.ndarray, rows: int) -> float:
    a, b = a[:rows], b[:rows]
    return float((a & b).sum() / max((a | b).sum(), 1))


def head_view(data: dict, mold_facts: dict, graft: dict, picture: Path | None, mold: tuple[np.ndarray, np.ndarray]) -> dict | None:
    """The head ring's front view as the face's points are read from it, or None when `data` (keypoints.json) has no `head`.
    {id, file, camera (character frame, for the picture's own size), fit {dx, dy, scale, shiftPx, width, height}, person,
    rows, iou {before, after}, contourPx {before, after}}: the camera is `head_matrix` applied to the head ring's camera row, the
    picture's alignment is `paint_views.align` of the mold's silhouette through it onto the picture's matte, kept to the rows above
    the neck (`graft.json`'s neck, the least section: the picture's shoulders are a block the body's own are not), and `iou` is the
    silhouette's overlap with the matte over those rows before and after the alignment. Refuses (a sentence) when the head's
    picture or the graft is missing: the face's points are never silently taken from the body ring's views instead."""
    entry = data.get("head")
    if not entry:
        return None
    from anatomy.grow import paint_views as pv

    row = entry.get("camera") or {}
    person = entry.get("person")
    if not person or "azimuthDeg" not in row:
        raise ValueError("The head ring's front view in keypoints.json has no camera row or no person.")
    if picture is None:
        raise ValueError(f"The head ring's front picture ({entry.get('file')}) was not sent with keypoints.json.")
    if not graft:
        raise ValueError("The head ring's front view is in keypoints.json but graft.json was not sent: its camera cannot be placed.")
    image = entry.get("image") or {"width": row["width"], "height": row["height"]}
    spec = ViewSpec(HEAD_ID, str(entry.get("file", "")), float(row["azimuthDeg"]), float(row["elevationDeg"]), float(row["fovDeg"]),
                    float(row["distance"]), int(row["width"]), int(row["height"]))
    to_character = head_matrix(mold_facts, graft)
    camera = character_camera(spec, to_character, int(image["width"]), int(image["height"]))
    rgb, alpha = pv.read_picture(picture)
    h, w = rgb.shape[:2]
    if (w, h) != (int(image["width"]), int(image["height"])):
        raise ValueError(f"The head ring's front picture is {w} x {h} but its points are for {image['width']} x {image['height']}.")
    reference = pv.silhouette(mold[0], mold[1], camera)
    mask = pv.matte(rgb, alpha)[0]
    neck = graft.get("neck") or {}
    if "axis" not in neck or "y" not in neck:
        raise ValueError("The graft (graft.json) has no neck: the head's rows cannot be told from the shoulders'.")
    # the neck is in the body's sculpt's frame (the graft's own), which `mold.json`'s transform takes to the character frame
    top = np.asarray(mold_facts["transform"], np.float64).reshape(4, 4) @ np.array([float(neck["axis"][0]), float(neck["y"]),
                                                                                    float(neck["axis"][1]), 1.0])
    rows = int(np.clip(cam.project(camera, top[None, :3])[0][0, 1], 1, h))
    keep = np.zeros_like(reference)
    keep[:rows] = True
    fit = pv.align(reference, mask, keep=keep)
    moved = {"dx": fit["dx"], "dy": fit["dy"], "scale": fit["scale"]}
    return {"id": HEAD_ID, "file": spec.file, "camera": camera, "person": person, "rows": rows,
            "fit": {"dx": fit["dx"], "dy": fit["dy"], "scale": fit["scale"], "shiftPx": [fit["dx"], fit["dy"]], "width": w, "height": h},
            "iou": {"before": _iou(reference, mask, rows), "after": _iou(_aligned_mask(reference, moved), mask, rows)},
            "contourPx": {"before": fit["before"], "after": fit["after"]}}


def shift_face(head: dict, anchors: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """The head ring's picture is aligned by its outline (`head_view`), and the sculpt's face is not where its own picture draws it
    inside that outline: the generator moves the features relative to the ears and the hair (measured on the first character made
    this way: the picture's eyes, mouth and chin 38 to 48 px, 8 to 10 mm, above the sculpt's, the outline within a pixel or two).
    The picture's face is therefore set on the sculpt's: the vertical shift that puts the picture's chin (`jaw_8`) and mouth (the
    mouth's centre) on the heights the sculpt's own profile gave them (`anchors`, character frame: landmarks `chin` and `mouth`,
    measured on the mold alone), the mean of the two; every other feature then lands wherever the picture's layout puts it
    against those. Returns (the head view with that shift added to its alignment, {shiftPx, shiftMm, spreadMm, offsetsPx}):
    `spreadMm` is how far the two anchors' own shifts differ (a face that was moved and not stretched has them alike)."""
    points = view_points(head["person"])
    wanted = {"chin": points.get("chin"), "mouth": points.get("mouth")}
    missing = [k for k in FACE_ANCHORS if wanted[k] is None or k not in anchors]
    if missing:
        raise ValueError(f"The head ring's picture or the sculpt's profile has no {', '.join(missing)} to set the face on.")
    camera, fit = head["camera"], head["fit"]
    centre = np.array([0.5 * fit["width"], 0.5 * fit["height"]])
    offsets, depth = {}, []
    for name in FACE_ANCHORS:
        q, z = cam.project(camera, np.asarray(anchors[name], np.float64)[None])
        at = centre + fit["scale"] * (q[0] - centre) + np.array(fit["shiftPx"])
        offsets[name] = float(wanted[name][1] - at[1])
        depth.append(float(z[0]))
    mm_per_px = float(np.mean(depth)) / cam.focal_px(camera) * 1000.0
    shift = float(np.mean(list(offsets.values())))
    moved = {**fit, "dy": fit["dy"] + shift, "shiftPx": [fit["shiftPx"][0], fit["shiftPx"][1] + shift]}
    info = {"shiftPx": shift, "shiftMm": shift * mm_per_px, "spreadMm": (max(offsets.values()) - min(offsets.values())) * mm_per_px,
            "offsetsPx": offsets}
    return {**head, "fit": moved, "face": info}, info


def source_distances(head: dict[str, np.ndarray], body: dict[str, np.ndarray]) -> dict[str, float]:
    """How far (millimetres) each point the head ring's view put on the mold lies from the body ring's views' one."""
    return {k: float(np.linalg.norm(np.asarray(head[k]) - np.asarray(body[k]))) * 1000.0 for k in sorted(head) if k in body}


def picture_crotch(cache: dict, aligned: dict[str, dict], crotch: float, height: float, depth: float) -> float | None:
    """The crotch's height as the front picture shows it (world metres): in the front view (azimuth and elevation within
    SIDE_DEG of 0), up the middle line from 10 % of the height, the first row where the picture's matte is the body across
    three pixels; the row's ray met at the crotch's depth `depth`. None without a front view, or when the gap never closes
    below 75 % of the height."""
    for view_id, (camera, reference, matte, *_) in cache.items():
        world = cam.to_world(camera)
        forward = -world[:3, 2]
        if forward[2] > -np.cos(np.radians(SIDE_DEG)):
            continue  # not the front view (it looks down -z)
        fit = aligned.get(view_id)
        h, w = matte.shape

        def pixel(y: float) -> np.ndarray:
            p, _ = cam.project(camera, np.array([[0.0, y, depth]]))
            q = p[0]
            if fit is not None:  # where the picture shows it
                c = np.array([0.5 * w, 0.5 * h])
                q = c + fit["scale"] * (q - c) + np.array(fit["shiftPx"])
            return q

        low, high = pixel(0.1 * height), pixel(0.75 * height)
        col = int(round(0.5 * (low[0] + high[0]) - 0.5))
        if not 1 <= col < w - 1:
            return None
        for row in range(int(low[1]), int(high[1]), -1):
            if 0 <= row < h and matte[row, col - 1:col + 2].all():
                o, d = _ray(camera, fit and {**fit, "width": w, "height": h}, col + 0.5, row + 0.5)
                if abs(d[2]) < 1e-9:
                    return None
                return float((o + ((depth - o[2]) / d[2]) * d)[1])
        return None
    return None


def _ray(camera: dict, fit: dict | None, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """The ray (origin, unit direction) through a picture's pixel (x, y), the view's alignment undone first (`fit`: shiftPx,
    scale, width and height of the picture it was measured on; None: none)."""
    world = cam.to_world(camera)
    f = cam.focal_px(camera)
    w, h = float(camera["width"]), float(camera["height"])
    if fit is not None:  # the picture's pixel back to where the mold projects (the inverse of the view's alignment)
        ratio = w / float(fit["width"])
        px, py = x / ratio, y / ratio
        cx, cy = 0.5 * fit["width"], 0.5 * fit["height"]
        px = cx + (px - fit["shiftPx"][0] - cx) / fit["scale"]
        py = cy + (py - fit["shiftPx"][1] - cy) / fit["scale"]
        x, y = px * ratio, py * ratio
    local = np.array([(x - 0.5 * w) / f, -(y - 0.5 * h) / f, -1.0])
    return world[:3, 3].copy(), world[:3, :3] @ (local / np.linalg.norm(local))


def nearest_point(O: np.ndarray, D: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """The point nearest a set of rays (origins O, unit directions D) in the weighted least-squares sense."""
    w = np.ones(len(O)) if w is None else w
    P = np.eye(3)[None] - np.einsum("ni,nj->nij", D, D)
    A = np.einsum("n,nij->ij", w, P)
    b = np.einsum("n,nij,nj->i", w, P, O)
    return np.linalg.solve(A + 1e-12 * np.eye(3), b)


def ray_distance(p: np.ndarray, O: np.ndarray, D: np.ndarray) -> np.ndarray:
    rel = p - O
    return np.linalg.norm(rel - np.einsum("ni,ni->n", rel, D)[:, None] * D, axis=1)


def robust_point(O: np.ndarray, D: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """A consensus point of rays: least squares, then the rays farther than TRI_REACH_M (or 2.5 times the median distance,
    whichever is larger) dropped and solved again until no ray changes. Returns (point, kept rays, RMS distance of the kept
    rays) or None when fewer than two rays from different directions are left."""
    keep = np.ones(len(O), bool)
    p = None
    for _ in range(6):
        if keep.sum() < 2:
            return None
        if np.linalg.norm(np.cross(D[keep][0], D[keep]), axis=1).max() < 0.05:  # all from one direction: no depth
            return None
        p = nearest_point(O[keep], D[keep], w[keep])
        r = ray_distance(p, O, D)
        new = r <= max(TRI_REACH_M, 2.5 * float(np.median(r[keep])))
        if (new == keep).all():
            break
        keep = new
    if keep.sum() < 2:
        return None
    r = ray_distance(p, O[keep], D[keep])
    return p, keep, float(np.sqrt(np.mean(r ** 2)))


def _detections(person: dict) -> dict[str, dict[str, tuple[float, float, float]]]:
    """A person's body, feet and hand points by part and the detector's side label: {part: {"left"|"right": (x, y, score)}}.
    Hand points are parts `hand:<name>` (wrist, thumb_1 ... pinky_4), sided by the hand's own label."""
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for row in list(person.get("body") or []) + list(person.get("feet") or []):
        name = str(row.get("name", ""))
        side, _, part = name.partition("_")
        if side in ("left", "right") and part in LIMB + FOOT and float(row.get("score", 0.0)) >= TRI_SCORE:
            out.setdefault(part, {})[side] = (float(row["x"]), float(row["y"]), float(row["score"]))
    for hand in person.get("hands") or []:
        side = hand.get("side")
        if side not in ("left", "right") or float(hand.get("score", 0.0)) < TRI_SCORE:
            continue
        for row in hand.get("points") or []:
            if str(row.get("name")) in HAND and float(row.get("score", 0.0)) >= TRI_SCORE:
                out.setdefault(f"hand:{row['name']}", {})[side] = (float(row["x"]), float(row["y"]), float(row["score"]))
    return out


def triangulate(path: Path, mold_facts: dict, aligned: dict[str, dict] | None = None) -> dict[str, dict]:
    """The detector's body joints, feet and hand points triangulated across the views (character frame): {name: {p, views,
    rmsMm}} with names `<part>_L` / `_R` (shoulder, elbow, wrist, hip, knee, ankle, heel, big_toe, small_toe) and
    `hand_<point>_L` / `_R`. Each view's rays undo its body alignment. Sides by geometry, never by the detector's label (it
    flips between front and back views): first the front and back views (within SIDE_DEG of them) put each detection on the
    side where its ray crosses the body's middle depth; then in every view the two detections of a part are paired with the
    two sides by their distance to those estimates' projections (a view where the two sides project closer than SIDE_PX is
    left out for that part: it cannot tell them apart); a hand goes with the wrist its own wrist point is nearest. Then a
    robust consensus (`robust_point`); a point is kept when at least two views agree within TRI_RMS_M."""
    data = json.loads(Path(path).read_text())
    transform = np.asarray(mold_facts["transform"], np.float64).reshape(4, 4)
    bounds = mold_facts.get("bounds") or {}
    zc = 0.5 * (float(bounds["min"][2]) + float(bounds["max"][2])) if bounds else 0.0
    views = []
    for view in data.get("views") or []:
        row = view.get("camera") or {}
        person = view.get("person")
        if not person or "azimuthDeg" not in row:
            continue
        spec = ViewSpec(str(row.get("id", "view")), str(row.get("file", "")), float(row["azimuthDeg"]), float(row["elevationDeg"]),
                        float(row["fovDeg"]), float(row["distance"]), int(row["width"]), int(row["height"]))
        image = view.get("image") or {"width": spec.width, "height": spec.height}
        camera = character_camera(spec, transform, int(image["width"]), int(image["height"]))
        whole = (aligned or {}).get(spec.id)
        fit = None if whole is None else {k: v for k, v in whole.items() if k != "head"}
        views.append((spec, camera, fit, _detections(person)))
    parts = sorted({p for *_, det in views for p in det})

    def at_middle(camera, fit, xy) -> np.ndarray | None:
        o, d = _ray(camera, fit, xy[0], xy[1])
        if abs(d[2]) < 1e-6:
            return None
        return o + ((zc - o[2]) / d[2]) * d

    # first estimates from the front and back views
    estimate: dict[str, np.ndarray] = {}
    for part in parts:
        if part.startswith("hand:"):
            continue
        sides: dict[str, list[np.ndarray]] = {"L": [], "R": []}
        for spec, camera, fit, det in views:
            if abs(spec.elevation_deg) > SIDE_DEG or min(abs(((spec.azimuth_deg + 180.0) % 360.0) - 180.0),
                                                         abs((spec.azimuth_deg % 360.0) - 180.0)) > SIDE_DEG:
                continue
            got = [at_middle(camera, fit, xy) for xy in det.get(part, {}).values()]
            got = [g for g in got if g is not None]
            if len(got) == 2 and np.sign(got[0][0]) == np.sign(got[1][0]):
                continue
            for g in got:
                sides["L" if g[0] > 0 else "R"].append(g)
        for s, pts in sides.items():
            if pts:
                estimate[f"{part}_{s}"] = np.mean(pts, axis=0)
    rays: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for spec, camera, fit, det in views:
        unit = float(camera["width"]) / 1024.0
        hands: dict[str, str] = {}  # the detector's hand label -> our side, by the hand's wrist
        if any(p.startswith("hand:") for p in det) and "wrist_L" in estimate and "wrist_R" in estimate:
            proj = {s: cam.project(camera, estimate[f"wrist_{s}"][None])[0][0] for s in ("L", "R")}
            for label in ("left", "right"):
                xy = (det.get("hand:wrist") or {}).get(label)
                if xy is None:
                    pts = [v[label] for k, v in det.items() if k.startswith("hand:") and label in v]
                    xy = tuple(np.mean([q[:2] for q in pts], axis=0)) if pts else None
                if xy is None or np.linalg.norm(proj["L"] - proj["R"]) < SIDE_PX * unit:
                    continue
                hands[label] = min(("L", "R"), key=lambda s: float(np.linalg.norm(proj[s] - np.asarray(xy[:2]))))
            if len(set(hands.values())) < len(hands):  # both hands on one wrist: neither is trusted
                hands = {}
        for part, found in det.items():
            if part.startswith("hand:"):
                for label, xy in found.items():
                    if label in hands:
                        o, d = _ray(camera, fit, xy[0], xy[1])
                        rays.setdefault(f"hand_{part[5:]}_{hands[label]}", []).append((o, d, xy[2]))
                continue
            if f"{part}_L" not in estimate or f"{part}_R" not in estimate:
                for label, xy in found.items():  # one side only: by where its ray crosses the middle depth
                    g = at_middle(camera, fit, xy)
                    if g is not None and abs(spec.azimuth_deg % 180.0) < SIDE_DEG:
                        o, d = _ray(camera, fit, xy[0], xy[1])
                        rays.setdefault(f"{part}_{'L' if g[0] > 0 else 'R'}", []).append((o, d, xy[2]))
                continue
            proj = {s: cam.project(camera, estimate[f"{part}_{s}"][None])[0][0] for s in ("L", "R")}
            if np.linalg.norm(proj["L"] - proj["R"]) < SIDE_PX * unit:
                continue
            labels = list(found)
            pts = {k: np.asarray(found[k][:2]) for k in labels}
            if len(labels) == 2:
                a, b = labels
                straight = np.linalg.norm(pts[a] - proj["L"]) + np.linalg.norm(pts[b] - proj["R"])
                crossed = np.linalg.norm(pts[a] - proj["R"]) + np.linalg.norm(pts[b] - proj["L"])
                pairing = {a: "L", b: "R"} if straight <= crossed else {a: "R", b: "L"}
            else:
                a = labels[0]
                pairing = {a: min(("L", "R"), key=lambda s: float(np.linalg.norm(pts[a] - proj[s])))}
            for label, side in pairing.items():
                o, d = _ray(camera, fit, found[label][0], found[label][1])
                rays.setdefault(f"{part}_{side}", []).append((o, d, found[label][2]))
    out: dict[str, dict] = {}
    for name, rs in rays.items():
        O = np.array([r[0] for r in rs])
        D = np.array([r[1] for r in rs])
        w = np.array([r[2] for r in rs])
        got = robust_point(O, D, w)
        if got is None:
            continue
        p, keep, rms = got
        if rms <= TRI_RMS_M:
            out[name] = {"p": [float(x) for x in p], "views": int(keep.sum()), "of": int(len(rs)), "rmsMm": rms * 1000.0}
    return out


def front_face_outline(path: Path) -> tuple[np.ndarray, str] | None:
    """The face's outline (jaw closed over the lifted brows: paint_portrait.face_outline) in the front view's picture pixels and
    the view's id, or None when the front view or its 68 points are missing."""
    from anatomy.grow.paint_portrait import face_outline

    data = json.loads(Path(path).read_text())
    for view in data.get("views") or []:
        row = view.get("camera") or {}
        if abs(((float(row.get("azimuthDeg", 99.0)) + 180.0) % 360.0) - 180.0) > SIDE_DEG or abs(float(row.get("elevationDeg", 0.0))) > SIDE_DEG:
            continue
        marks = ((view.get("person") or {}).get("face") or {}).get("landmarks") or []
        points = {str(m["name"]): np.array([float(m["x"]), float(m["y"])]) for m in marks if isinstance(m, dict) and "x" in m}
        outline = face_outline(points)
        if outline is not None:
            return outline, str(row.get("id"))
    return None


def face_targets(path: Path, mold_facts: dict, scene, aligned: dict[str, dict], hair_faces: np.ndarray | None,
                 nose_z: float, head: dict | None = None) -> dict | None:
    """The 68 face points of the front view cast onto the mold (character frame) through the view's head alignment: {view,
    file (the view's picture), camera (the view's camera), alignment (the head's), pixels {name: [x, y]}, points {name: [x, y, z]}} or None without a
    front view's face. A point whose ray first meets hair (`hair_faces`, per mold face) or lands more than FACE_DEPTH behind
    the nose tip's depth (a strand's edge, the side of the head) has no 3D point; its pixel is kept. With `head` (`head_view`)
    the points are the head ring's front picture's, through its own alignment, and `view` is HEAD_ID, `file` the head picture."""
    import open3d as o3d

    if head is not None:
        marks = ((head["person"] or {}).get("face") or {}).get("landmarks") or []
        found = (HEAD_ID, head["file"], head["camera"], head["fit"], marks)
    else:
        found = None
        data = json.loads(Path(path).read_text())
        transform = np.asarray(mold_facts["transform"], np.float64).reshape(4, 4)
        for view in data.get("views") or []:
            row = view.get("camera") or {}
            if abs(((float(row.get("azimuthDeg", 99.0)) + 180.0) % 360.0) - 180.0) > SIDE_DEG or abs(float(row.get("elevationDeg", 0.0))) > SIDE_DEG:
                continue
            marks = ((view.get("person") or {}).get("face") or {}).get("landmarks") or []
            spec = ViewSpec(str(row.get("id", "view")), str(row.get("file", "")), float(row["azimuthDeg"]), float(row["elevationDeg"]),
                            float(row["fovDeg"]), float(row["distance"]), int(row["width"]), int(row["height"]))
            image = view.get("image") or {"width": spec.width, "height": spec.height}
            whole = aligned.get(spec.id)
            found = (spec.id, spec.file, character_camera(spec, transform, int(image["width"]), int(image["height"])),
                     None if whole is None else {**whole, **whole.get("head", {})}, marks)
            break
    if found is None:
        return None
    view_id, file, camera, fit, marks = found
    pixels = {str(m["name"]): (float(m["x"]), float(m["y"])) for m in marks if isinstance(m, dict) and "x" in m
              and float(m.get("score", 1.0)) >= MIN_SCORE}
    if not pixels:
        return None
    names = sorted(pixels)
    rays = np.array([np.concatenate(_ray(camera, fit, *pixels[n])) for n in names], np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t = hit["t_hit"].numpy().astype(np.float64)
    tri = hit["primitive_ids"].numpy().astype(np.int64)
    points = {}
    for k, n in enumerate(names):
        if not np.isfinite(t[k]) or (hair_faces is not None and hair_faces[tri[k]]):
            continue
        p = rays[k, :3].astype(np.float64) + t[k] * rays[k, 3:].astype(np.float64)
        if p[2] < nose_z - FACE_DEPTH:
            continue
        points[n] = [float(x) for x in p]
    alignment = {"dx": 0.0, "dy": 0.0, "scale": 1.0} if fit is None else {"dx": fit["shiftPx"][0], "dy": fit["shiftPx"][1],
                                                                           "scale": fit["scale"]}
    return {"view": view_id, "file": file, "camera": camera, "alignment": alignment, "pixels": {n: list(pixels[n]) for n in names},
            "points": points}


def _lab(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab

    return rgb2lab(np.clip(rgb, 0.0, 1.0)[None])[0]


def off_skin(lab: np.ndarray, skin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far CIELAB colours (n, 3) leave the skin's colour `skin` as hair would: (hue, dark). `hue` is the a*b* distance from
    the skin's hue line (the ray from grey through the skin's a*b*; on the far side of grey, the distance from grey): light and
    shade on skin keep its hue and only scale its chroma, so a highlight or a shadow scores near nought, blond on pale skin or
    green hair scores its hue's departure. `dark` is how much darker than the skin it is (L*; lighter scores nought)."""
    lab = np.atleast_2d(np.asarray(lab, np.float64))
    ab = lab[:, 1:]
    u = np.asarray(skin[1:], np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-6:  # a grey skin has no hue line: the distance from grey
        hue = np.linalg.norm(ab, axis=1)
    else:
        u = u / norm
        along = ab @ u
        hue = np.where(along >= 0.0, np.abs(ab[:, 0] * u[1] - ab[:, 1] * u[0]), np.linalg.norm(ab, axis=1))
    return hue, np.maximum(float(skin[0]) - lab[:, 0], 0.0)


def vertex_colours(cache: dict, aligned: dict[str, dict], mold: tuple[np.ndarray, np.ndarray], pick: np.ndarray,
                   head_above: float) -> tuple[np.ndarray, np.ndarray]:
    """The pictures' colour (RGB 0..1) of the mold's vertices `pick` (ids) and its weight (0 where no view sees it): each view
    (`cache` from `alignments`) read where the vertex projects, through the view's alignment (the head's above `head_above`),
    only where the vertex faces the camera (SEEN_FACING) and is the mold's first hit there (SEEN_DEPTH) and inside the
    picture's matte; views weighted by facing squared."""
    import open3d as o3d

    from anatomy.grow import paint_views as pv
    from anatomy.grow.skin import vertex_normals

    V, F = mold
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    normals = vertex_normals(V, F)[pick]
    P = V[pick]
    total = np.zeros((len(pick), 3))
    weight = np.zeros(len(pick))
    for view_id, (camera, _reference, matte, rgb) in cache.items():
        depth, _ = pv.depth_map(scene, camera)
        world = cam.to_world(camera)
        to_eye = world[:3, 3] - P
        facing = np.einsum("ij,ij->i", normals, to_eye / np.linalg.norm(to_eye, axis=1, keepdims=True))
        px, z = cam.project(camera, P)
        h, w = depth.shape
        i = np.clip(px[:, 0].astype(np.int64), 0, w - 1)
        j = np.clip(px[:, 1].astype(np.int64), 0, h - 1)
        seen = (facing > SEEN_FACING) & (np.abs(depth[j, i] - z) < SEEN_DEPTH)
        fit = aligned.get(view_id) or {"shiftPx": [0.0, 0.0], "scale": 1.0}
        head = fit.get("head", fit)
        q = np.empty_like(px)
        upper = P[:, 1] > head_above
        q[upper] = pv.apply_alignment(px[upper], {"dx": head["shiftPx"][0], "dy": head["shiftPx"][1], "scale": head["scale"]}, w, h)
        q[~upper] = pv.apply_alignment(px[~upper], {"dx": fit["shiftPx"][0], "dy": fit["shiftPx"][1], "scale": fit["scale"]}, w, h)
        qi = np.clip(q[:, 0].astype(np.int64), 0, w - 1)
        qj = np.clip(q[:, 1].astype(np.int64), 0, h - 1)
        seen &= matte[qj, qi]
        k = np.where(seen)[0]
        wk = facing[k] ** 2
        total[k] += wk[:, None] * pv.bilinear(rgb, q[k])
        weight[k] += wk
    colour = np.where(weight[:, None] > 0, total / np.maximum(weight, 1e-12)[:, None], 0.0)
    return colour, weight


def hair_by_colour(cache: dict, aligned: dict[str, dict], mold: tuple[np.ndarray, np.ndarray], levels: dict[str, float],
                   outline: tuple[np.ndarray, str] | None) -> dict:
    """Which of the mold's faces are hair, read from the pictures' colours (a bob beside the face cannot be told from the head
    by its shape). The skin's colour is learned where the body is skin for certain (the trunk and the legs between the knees and
    the bust, away from the crotch); a head vertex (above the neck) is hair-coloured when its colour leaves the skin's own hue
    line (`off_skin`: a highlight or a shadow on skin moves along it, lighter or darker with the same hue, so a bald head's
    shine is never hair) by more than HAIR_HUE, or is darker than the skin by more than HAIR_DARK, each also beyond the body's
    own skin at its HAIR_SKIN_SHARE percentile (shading, blush); the face's own non-skin parts (brows, eyes,
    lips) are kept out by the face's outline in the front view (`outline`) and by size: hair is the connected hair-coloured
    pieces of the head of at least HAIR_PIECE of the largest. Head vertices no view sees (under a bob) take their class from
    their seen neighbours across the mesh; a piece of the head that is not hair and smaller than HAIR_HOLE of the head (a
    highlight) is hair. Hair covering less than HAIR_SCALP of the head is none: the head is bald. A face is hair when most of
    its corners are. Returns {faces (bool per mold face), vertices (bool), seenSkin (bool per face: seen and skin-coloured),
    skinLab, hairLab, limit (the hue limit), darkLimit, bald, seenShare, headVertices, hairVertices}."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from anatomy.grow import paint_views as pv

    V, F = mold
    neck = float(levels["neck"])
    skin_band = (V[:, 1] > float(levels["knee"])) & (V[:, 1] < float(levels["bust"])) & (np.abs(V[:, 1] - float(levels["crotch"])) > 0.03)
    skin_band &= np.abs(V[:, 0]) < float(levels.get("trunkHalf", 0.25))
    head = V[:, 1] > neck
    pick = np.where(head | skin_band)[0]
    colour, weight = vertex_colours(cache, aligned, mold, pick, neck)
    lab = np.zeros((len(V), 3))
    seen = np.zeros(len(V), bool)
    lab[pick] = _lab(colour)
    seen[pick] = weight > 0
    ref = lab[skin_band & seen]
    if len(ref) < 100:
        raise ValueError("The pictures show too little of the body's skin to learn its colour.")
    skin = np.median(ref, axis=0)
    hue_ref, dark_ref = off_skin(ref, skin)
    limit = max(HAIR_HUE, float(np.percentile(hue_ref, HAIR_SKIN_SHARE)))
    dark_limit = max(HAIR_DARK, float(np.percentile(dark_ref, HAIR_SKIN_SHARE)))
    hue, dark = off_skin(lab, skin)
    far = head & seen & ((hue > limit) | (dark > dark_limit))
    if outline is not None and outline[1] in cache:
        camera, _ref, matte, _rgb = cache[outline[1]]
        h, w = matte.shape
        inside = pv.polygon_mask(outline[0], w, h)
        px, _ = cam.project(camera, V)
        fit = aligned.get(outline[1]) or {"shiftPx": [0.0, 0.0], "scale": 1.0}
        head_fit = fit.get("head", fit)
        q = pv.apply_alignment(px, {"dx": head_fit["shiftPx"][0], "dy": head_fit["shiftPx"][1], "scale": head_fit["scale"]}, w, h)
        qi = np.clip(q[:, 0].astype(np.int64), 0, w - 1)
        qj = np.clip(q[:, 1].astype(np.int64), 0, h - 1)
        from anatomy.grow.skin import vertex_normals

        front = vertex_normals(V, F)[:, 2] > 0.2
        far &= ~(inside[qj, qi] & front)
    # the connected hair-coloured pieces of the head
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    keep = far[i] & far[j]
    graph = coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(len(V), len(V)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[far], minlength=label.max() + 1)
    big = sizes.max() if len(sizes) and sizes.max() > 0 else 0
    good = (sizes >= HAIR_PIECE * big) & (sizes >= HAIR_LEAST)
    hair = far & good[label]
    # unseen head vertices take their seen neighbours' class (spread across the mesh until every head vertex has one)
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(V), len(V))).tocsr()
    known = head & seen
    score = np.where(known, hair.astype(np.float64), 0.0)
    count = known.astype(np.float64)
    for _ in range(200):
        todo = head & (count == 0)
        if not todo.any():
            break
        s_n, c_n = A @ score, A @ count
        fill = todo & (c_n > 0)
        score[fill] = s_n[fill] / c_n[fill]
        count[fill] = 1.0
    hair = hair | (head & ~known & (score > 0.5))
    # a highlight on the hair (a small piece of the head that is not hair, apart from the face and neck) is hair too
    rest = head & ~hair
    keep = rest[i] & rest[j]
    graph = coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(len(V), len(V)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[rest], minlength=label.max() + 1)
    small = sizes < HAIR_HOLE * max(int(head.sum()), 1)
    hair |= rest & small[label]
    bald = int(hair.sum()) < HAIR_SCALP * max(int(head.sum()), 1)
    if bald:
        hair[:] = False
    faces = hair[F].sum(axis=1) >= 2
    seen_skin = (seen & ~far & ~hair)[F].all(axis=1)  # faces the pictures show as skin (not taken from neighbours)
    return {"faces": faces, "vertices": hair, "seenSkin": seen_skin, "skinLab": [float(x) for x in skin],
            "hairLab": [float(x) for x in np.median(lab[hair & seen], axis=0)] if (hair & seen).any() else None,
            "limit": limit, "darkLimit": dark_limit, "bald": bald, "seenShare": float(seen[head].mean()) if head.any() else 0.0, "headVertices": int(head.sum()),
            "hairVertices": int(hair.sum())}


def span_shares(person: dict) -> dict[str, float]:
    """The mouth's width (its corners) and the nose's (its wings, iBUG 31 and 35) as shares of the eyes' span (outer corner to
    outer corner) in one picture."""
    face = person.get("face") or {}
    marks = {m.get("name"): m for m in face.get("landmarks") or [] if isinstance(m, dict)}
    corners = [marks.get(n) for n in ("right_eye_0", "right_eye_3", "left_eye_0", "left_eye_3")]
    if any(m is None for m in corners):
        return {}
    xs = [float(m["x"]) for m in corners]
    ys = [float(m["y"]) for m in corners]
    i, j = int(np.argmin(xs)), int(np.argmax(xs))
    span = float(np.hypot(xs[j] - xs[i], ys[j] - ys[i]))
    if span <= 0:
        return {}
    out = {}
    mouth = face.get("mouth") or {}
    a, b = _xy(mouth.get("left")), _xy(mouth.get("right"))
    if a and b:
        out["mouth_width"] = float(np.hypot(a[0] - b[0], a[1] - b[1])) / span
    a, b = marks.get("nose_4"), marks.get("nose_8")
    if a and b:
        out["nose_width"] = float(np.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))) / span
    return out


def cast(path: Path, mold_facts: dict, scene, aligned: dict[str, dict] | None = None,
         head: dict | None = None) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, float]]:
    """The detector's face landmarks on the mold (character frame), how many views each came from, and each eye's width (its
    corners' distance on the mold, `eye_width_L` / `_R`), its opening (`eye_height_*`: the width times the openness the best
    picture shows, `eye_ratio_*`, at least EYE_OPEN_MIN and at most EYE_OPEN_MAX), and the mouth's and the nose's widths (their
    shares of the eyes' span in the best picture times the span on the mold, else measured on the mold from the views). The
    best picture is the top-level `portrait` entry (a close-up of the head, no camera), else `design` (the design picture), else
    the front view. With `head` (`head_view`: the head ring's front view) every point and size comes from that picture alone,
    through its own camera and alignment, and no body view or other picture is read."""
    data = json.loads(Path(path).read_text())
    transform = np.asarray(mold_facts["transform"], np.float64).reshape(4, 4)
    hits: dict[str, list[np.ndarray]] = {}
    sources = []  # (camera, the alignment the rays undo, person)
    if head is not None:
        sources.append((head["camera"], head["fit"], head["person"]))
    views = [] if head is not None else data.get("views") or []
    for view in views:
        row = view.get("camera") or {}
        person = view.get("person")
        if not person or abs(((float(row.get("azimuthDeg", 0.0)) + 180.0) % 360.0) - 180.0) > FRONT_DEG:
            continue
        spec = ViewSpec(str(row.get("id", "view")), str(row.get("file", "")), float(row["azimuthDeg"]), float(row["elevationDeg"]),
                        float(row["fovDeg"]), float(row["distance"]), int(row["width"]), int(row["height"]))
        image = view.get("image") or {"width": spec.width, "height": spec.height}
        camera = character_camera(spec, transform, int(image["width"]), int(image["height"]))
        whole = (aligned or {}).get(spec.id)
        fit = None if whole is None else {**whole, **whole.get("head", {})}  # face points: the head's own alignment
        sources.append((camera, fit, person))
    import open3d as o3d

    for camera, fit, person in sources:
        for name, (x, y) in view_points(person).items():
            o, d = _ray(camera, fit, x, y)
            t = float(scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d]).astype(np.float32)[None]))["t_hit"].numpy()[0])
            if not np.isfinite(t):
                continue
            p = o + t * d
            if name in ("eye_a", "eye_b"):
                name = "eye_L" if p[0] > 0 else "eye_R"
            hits.setdefault(name, []).append(p)
    points = {k: np.median(np.asarray(v), axis=0) for k, v in hits.items()}
    widths: dict[str, float] = {}
    outer = {}
    for label in ("left", "right"):
        ring = [points.pop(f"corner:{label}:{k}", None) for k in range(6)]
        a, b = ring[0], ring[3]
        if a is not None and b is not None:
            widths[f"eye_width_{'L' if (a[0] + b[0]) > 0 else 'R'}"] = float(np.linalg.norm(a - b))
            outer[label] = a if abs(a[0]) > abs(b[0]) else b
    a, b = points.pop("wing:nose_4", None), points.pop("wing:nose_8", None)
    if a is not None and b is not None:
        widths["nose_width"] = float(np.linalg.norm(a - b))
    a, b = points.pop("mouthcorner:left", None), points.pop("mouthcorner:right", None)
    if a is not None and b is not None:
        widths["mouth_width"] = float(np.linalg.norm(a - b))
    # shapes that need resolution, from the best picture: the portrait, else the design, else the front view (the head ring's
    # front view when the face is read from it: the picture the sculpt was made from)
    best = head["person"] if head is not None else (data.get("portrait") or {}).get("person") or (data.get("design") or {}).get("person")
    if not best:
        fronts = [v.get("person") for v in data.get("views") or []
                  if v.get("person") and abs(((float((v.get("camera") or {}).get("azimuthDeg", 0.0)) + 180.0) % 360.0) - 180.0) < 1.0]
        best = fronts[0] if fronts else None
    if best:
        for side, ratio in eye_ratios(best).items():
            widths[f"eye_ratio_{side}"] = ratio
            if f"eye_width_{side}" in widths:
                widths[f"eye_height_{side}"] = float(np.clip(max(ratio, EYE_OPEN_MIN), 0.0, EYE_OPEN_MAX)) * widths[f"eye_width_{side}"]
        if len(outer) == 2:  # the mouth's and the nose's widths as shares of the eyes' span, carried onto the mold's span
            span = float(np.linalg.norm(outer["left"] - outer["right"]))
            for key, share in span_shares(best).items():
                widths[key] = share * span
                widths[f"{key}_share"] = share
    for side in ("L", "R"):
        if f"eye_width_{side}" in widths and f"eye_height_{side}" not in widths:
            widths[f"eye_height_{side}"] = EYE_OPEN_MIN * widths[f"eye_width_{side}"]
    counts = {k: len(v) for k, v in hits.items() if k in points}
    return points, counts, widths


def merge(points: dict, detected: dict[str, np.ndarray], counts: dict[str, int]) -> list[dict]:
    """Compares the detector's points with the geometry's in `points` (landmarks.json's `points`, changed in place): where they
    agree the geometry stays. Where they disagree by more than DISAGREE_M the disagreement is returned for the report, and the
    detector's point is used (source `detector`) for the eyes (DETECTOR_FIRST), where the geometry has no point, only a prior or
    a confidence under one half;
    the midline's points (nose, mouth, chin) keep the profile's."""
    report = []
    for name, p in detected.items():
        mine = points.get(name)
        distance = None if mine is None else float(np.linalg.norm(np.asarray(mine["p"]) - p))
        if mine is None or distance > DISAGREE_M:
            use = mine is None or name in DETECTOR_FIRST or mine.get("source") == "prior" or float(mine.get("confidence", 1.0)) < 0.5
            report.append({"id": name, "distanceMm": None if distance is None else distance * 1000.0, "views": counts[name],
                           "geometry": None if mine is None else mine["p"], "detector": [float(x) for x in p],
                           "used": "detector" if use else "geometry"})
            if not use:
                continue
            points[name] = {"p": [float(x) for x in p], "source": "detector", "confidence": 1.0, "kind": "surface",
                            "views": counts[name]}
    return report
