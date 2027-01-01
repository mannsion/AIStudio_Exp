"""grow_paint: colour from the drawn views onto the solved skin, on the CPU (docs/grow.md, Paint; the method is anatomy/grow/paint.py).

Inputs (flat names): `skin.npz` (`vertices` (N, 3) on the carrier's topology, metres, character frame; `trust` (N,); optionally `premap` (N, 3) and
`mirrored` (N,) from the body when its head took the portrait's proportions: the views are read where the skin was before, anatomy/grow/paint.py `bake`), `mold.glb`
(the mold in the character frame: what hides the skin from a view, the silhouette each view is aligned to, and its vertex
colours when it has any), `mold.json` (its `transform`: the generator's frame to the character frame), optionally `hair.glb`
(the sculpt's hair as a wearable cut from the mold: one part `hair`, character frame, at most MAX_HAIR_FACES faces) and
optionally the views with `cameras.json` (the schema and the frame conventions are in anatomy/grow/paint_views.py),
optionally `landmarks.json` (grow_skeleton's; its `views` alignments, the head's on the head, are used instead of measuring
them here, and its `hair.packed`, the mold's hair faces, joins hair.glb as the hair solid no skin behind takes colour), optionally
`portrait.png` with `portrait.json` (a close-up of the face and its detected points: anatomy/grow/paint_portrait.py).

Params: `tone` (#rrggbb, default DEFAULT_TONE): the skin's colour where nothing gives one (no views, or a part no view's colour
reaches); `hairTone` (#rrggbb, default paint.HAIR_TONE): the hair's colour without views, and where no view's colour
reaches a piece of it; `delight` (0 to 1, default paint.DELIGHT): how much of each view's light is divided out.

Outputs: `albedo.png` (4096², the carrier's UV layout), `painted.glb` (the skin with the albedo, the eyes `eye_l` and `eye_r` when
an eye colour was measured (a ball over each of the carrier's eyeballs with the iris, pupil and white drawn on it: the rig builds
its own eyes, these are what this stage's picture shows); with hair a node `hair` with its vertex colours), `eyes.json` (the eyes' measured colours: anatomy/grow/paint_eyes.py), `hair.painted.glb`
(with hair: the part `hair` with vertex colours: the studio's hair layer until the hair stage fits the hair model's hair; the
rig never reads it, the character's hair is grow_hair's), `paint.metrics.json`
({metrics, gates}) and `look.png` (colour: front, side, back, three-quarter, face, hand, foot). Result {views, painted,
viewDelta, seamDelta, seconds}.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_paint"
DEFAULT_TONE = "#d2a68c"
LOOK_SIZE = 384
MAX_HAIR_FACES = 60_000


def _focus(V: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, tuple]:
    def around(ids, radius, direction=None):
        p = V[np.asarray(ids, np.int64)]
        centre = 0.5 * (p.min(axis=0) + p.max(axis=0))
        r = max(radius, 0.6 * float(np.max(p.max(axis=0) - p.min(axis=0))))
        return (centre, r) if direction is None else (centre, r, direction)

    return {"face": around(regions["face"], 0.1), "hand": around(regions["hand_l"], 0.08),
            "foot": around(regions["foot_l"], 0.1, (0.5, 0.35, 0.8))}


def _eyeball_parts(V: np.ndarray, c, eyes: dict[str, Any]) -> list:
    """The preview's eyes (nodes eye_l and eye_r): seated inside the solved lids with eyes.place so preview eyeballs
    never clip through reshaped eyelids, with the measured iris, pupil and white drawn on them."""
    from anatomy.grow import carrier, eyes as E, meshio, paint, paint_eyes as pe

    features = carrier.features()
    reference = carrier.pose(carrier.default_fit(pose="t")).vertices
    F = np.asarray(c.faces, np.int64)
    iris = paint.hex_rgb(eyes["irisColor"])
    sclera = paint.hex_rgb(eyes["scleraColor"]) if eyes.get("scleraColor") else None
    out = []
    for side in ("l", "r"):
        ids = np.asarray(c.regions.get(f"eyeball_{side}", []), np.int64)
        rim = np.asarray(features.get(f"eye_opening_{side.upper()}", []), np.int64)
        if not len(ids) or not len(rim):
            continue
        placed = E.place(side, V, reference, F, c.regions[f"eye_{side}"], c.regions["skin"], ids)
        centre, radius = placed.centre, placed.radius
        angle = pe.iris_angle(float(eyes["irisShare"]), float(np.ptp(V[rim][:, 0])), radius)
        ring = [paint.hex_rgb(c) for c in eyes["irisProfile"]] if eyes.get("irisProfile") else None
        verts, faces, uv, texture = pe.eyeball_mesh(radius, iris, sclera, angle, ring, float(eyes.get("irisGlow", 0.0)),
                                                    eyes.get("pupilShare"))
        out.append(meshio.Part(f"eye_{side}", verts + centre, faces, uv=uv, face_uv=faces, texture=texture,
                               material={"color": [1.0, 1.0, 1.0, 1.0], "roughness": 0.14}))
    return out


def run(job: Job) -> dict[str, Any]:
    from PIL import Image

    from anatomy.grow import carrier, look, meshio, paint
    from anatomy.grow import paint_views as pv

    started = time.monotonic()
    feed = Feed(job)
    tone = job.params.get("tone", DEFAULT_TONE)
    hair_tone = job.params.get("hairTone", paint.HAIR_TONE)
    paint.hex_rgb(tone)
    paint.hex_rgb(hair_tone)
    delight = job.params.get("delight", paint.DELIGHT)
    if isinstance(delight, bool) or not isinstance(delight, (int, float)) or not 0.0 <= float(delight) <= 1.0:
        raise ValueError(f"delight must be a number from 0 to 1, not {delight!r}.")
    unknown = sorted(set(job.params) - {"tone", "hairTone", "delight"})
    if unknown:
        raise ValueError(f"grow_paint has no param {', '.join(unknown)}; its params are tone, hairTone and delight.")

    job.progress("Reading the skin", 0, 1)
    c = carrier.load()
    with np.load(job.input("skin.npz")) as data:
        V = np.asarray(data["vertices"], np.float64)
        trust = np.asarray(data["trust"], np.float64) if "trust" in data else None
        premap = np.asarray(data["premap"], np.float64) if "premap" in data else None
        mirrored = np.asarray(data["mirrored"], bool) if "mirrored" in data else None
    if V.shape != (len(c.weights), 3):
        raise ValueError(f"skin.npz has {len(V)} vertices; the carrier {c.name} has {len(c.weights)}.")
    if trust is None:
        raise ValueError("skin.npz has no trust.")
    if premap is not None:
        feed.log(f"The skin's head was moved after the views were drawn (the portrait's proportions): the views are read where it was before, "
                 f"{float(np.linalg.norm(premap - V, axis=1)[~(mirrored if mirrored is not None else np.zeros(len(V), bool))].max()) * 1000:.1f} mm "
                 f"away at most; {int(mirrored.sum()) if mirrored is not None else 0} vertices of an ear read the other ear's colours mirrored.")
    mold_v, mold_f, mold_c = meshio.read_mesh(job.input("mold.glb"))
    mold_colours = None
    if mold_c is not None and float(np.ptp(mold_c[:, :3], axis=0).max()) > 1e-3:
        mold_colours = mold_c[:, :3]
        feed.log("The mold carries vertex colours: they colour skin the views do not see.")
    hair = None
    if "hair.glb" in job.inputs:
        parts = meshio.read_parts(job.input("hair.glb"))
        named = [p for p in parts if p.name == "hair"]
        if len(named) != 1:
            raise ValueError(f"hair.glb must hold one part named hair; it holds {', '.join(p.name for p in parts) or 'nothing'}.")
        hair = (named[0].vertices, named[0].faces)
        if len(hair[1]) > MAX_HAIR_FACES:
            raise ValueError(f"hair.glb has {len(hair[1])} faces; at most {MAX_HAIR_FACES} are painted.")
        feed.log(f"Hair: {len(hair[0])} vertices, {len(hair[1])} faces.")
    job.progress("Reading the skin", 1, 1)

    views: list[paint.View] = []
    transform = None
    if "cameras.json" in job.inputs:
        specs = pv.read_cameras(job.input("cameras.json"))
        transform = pv.mold_transform(json.loads(job.input("mold.json").read_text()))
        for k, spec in enumerate(specs):
            job.progress("Reading the views", k, len(specs))
            rgb, alpha = pv.read_picture(job.input(spec.file))
            views.append(paint.View(spec, rgb, alpha))
        job.progress("Reading the views", len(specs), len(specs))
        feed.log(f"{len(views)} views with their cameras.")
    else:
        stray = sorted(n for n in job.inputs if n.lower().startswith("view") and n.lower().endswith(".png"))
        if stray:
            raise ValueError(f"{len(stray)} view pictures came without cameras.json, so they cannot be placed.")
        feed.log(f"No views: the skin is painted one tone, {tone}.")

    landmarks = json.loads(job.input("landmarks.json").read_text()) if "landmarks.json" in job.inputs else None
    portrait = None
    if ("portrait.png" in job.inputs) != ("portrait.json" in job.inputs):
        raise ValueError("A portrait needs both portrait.png and portrait.json.")
    if "portrait.png" in job.inputs:
        from anatomy.grow import paint_portrait as pp

        points, pw, ph = pp.read(job.input("portrait.json"))
        rgb, alpha = pv.read_picture(job.input("portrait.png"))
        if rgb.shape[1] != pw or rgb.shape[0] != ph:
            raise ValueError(f"portrait.json describes a {pw} x {ph} picture; portrait.png is {rgb.shape[1]} x {rgb.shape[0]}.")
        eye_rgb = None
        if "portrait.eyes.png" in job.inputs:
            er, _ = pv.read_picture(job.input("portrait.eyes.png"))
            if er.shape[:2] == rgb.shape[:2]:
                eye_rgb = er
        normal_rgb = None
        if "portrait.normal.png" in job.inputs:
            nr, _ = pv.read_picture(job.input("portrait.normal.png"))
            if nr.shape[:2] == rgb.shape[:2]:
                normal_rgb = nr
        portrait = paint.Portrait(rgb, alpha, points, eye_rgb=eye_rgb, normal_rgb=normal_rgb)
        feed.log(f"A portrait of {pw} x {ph} with {len(points)} face points" + (" (+ AI surface normals)." if normal_rgb is not None else "."))

    baked = paint.bake(vertices=V, trust=trust, faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions, tone=tone,
                       views=views, transform=transform, mold=(mold_v, mold_f), mold_colours=mold_colours,
                       hair=hair, hair_tone=hair_tone, delight=float(delight), landmarks=landmarks, portrait=portrait,
                       features=carrier.features(), premap=premap, mirrored=mirrored, twin=c.mirror, progress=job.progress, log=feed.log)

    job.progress("Writing the files", 0, 3)
    Image.fromarray(baked.albedo).save(job.output("albedo.png"), optimize=False, compress_level=6)
    if baked.face_normal is not None:
        Image.fromarray(baked.face_normal).save(job.output("face.normal.png"), optimize=False, compress_level=6)
    part = meshio.Part("skin", V, c.faces, uv=c.uvs, face_uv=c.face_uvs, texture=baked.albedo,
                       material={"color": [1.0, 1.0, 1.0, 1.0], "roughness": 0.55})
    parts = [part]
    if "irisColor" in baked.eyes and "irisShare" in baked.eyes:
        parts += _eyeball_parts(V, c, baked.eyes)
    if hair is not None:
        hair_part = meshio.Part("hair", hair[0], hair[1], colors=baked.hair_colours)
        meshio.write_glb(job.output("hair.painted.glb"), [hair_part])
        parts.append(hair_part)
    meshio.write_glb(job.output("painted.glb"), parts)
    job.progress("Writing the files", 1, 3)
    # a colour that could not be read is left out (never written empty): the rig keeps its default for it
    eyes = {k: baked.eyes[k] for k in ("source", "irisColor", "scleraColor", "irisShare", "irisProfile", "irisGlow", "pupilShare", "irisOffset", "irisSeat", "irisHeight", "irisWhite", "irisCovered", "openingShape", "caruncle")
            if baked.eyes.get(k) not in (None, "")}
    job.output("eyes.json").write_text(json.dumps(eyes, indent=1))
    if eyes["source"] == "none":
        feed.log("Eyes: no colour could be measured; the rig keeps its default.")
    else:
        differ = ""
        if baked.eyes.get("agree") is False:
            differ = f"; the two irises differ by {baked.eyes['irisDelta']:.1f} ΔE, the clearer one is kept"
        white = eyes.get("scleraColor") or "not read (the rig keeps its default white)"
        feed.log(f"Eyes from the {eyes['source']}: iris {eyes['irisColor']}, white {white}, "
                 f"iris {100 * eyes['irisShare']:.0f}% of the eye's width{differ}.")
    job.output("paint.metrics.json").write_text(json.dumps({"metrics": baked.metrics, "gates": baked.gates}, indent=1))
    s = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in baked.summary.items()}
    if s["views"]:
        # the sheet's font has no Greek: colour differences are written "dE"
        differ = "" if s["viewDelta"] is None else f", views differ by {s['viewDelta']:.1f} dE"
        hair_note = "" if s["hair"] is None else f", {s['hair']:.0f}% of the hair seen"
        if s["portrait"] is not None:
            hair_note += (f", portrait on the face ({s['portrait']['errorAllPct']:.1f}% error)" if s["portrait"]["used"]
                          else f", portrait not used ({s['portrait']['errorAllPct']:.1f}% error)")
        title = (f"Painted from {s['views']} views: {s['painted']:.0f}% of the skin seen{hair_note}{differ}, "
                 f"seams {s['seamDelta']:.1f} dE")
    else:
        hair_note = "" if hair is None else f", hair {hair_tone}"
        title = f"No views: one skin tone {tone}{hair_note} (inner parts in their own colours)"
    look.contact_sheet(parts, job.output("look.png"), views=("front", "side", "back", "threeQuarter", "face", "hand", "foot"),
                       size=LOOK_SIZE, mode="color", focus=_focus(V, c.regions), title=title)
    job.progress("Writing the files", 3, 3)
    failed = [g["label"] for g in baked.gates if not g["ok"]]
    feed.log("Gates passed." if not failed else f"Failed: {', '.join(failed)}.")
    feed.flush()
    return {"views": s["views"], "painted": round(s["painted"], 2), "hair": s["hair"], "portrait": s["portrait"], "viewDelta": s["viewDelta"], "seamDelta": s["seamDelta"],
            "alignment": s["alignment"], "seconds": round(time.monotonic() - started, 1)}
