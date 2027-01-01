"""`grow_graft` (CPU): the bust's own sculpt put in place of the body's head (`docs/grow.md`, Bust; the rules in
`anatomy/grow/bust.py`). What it writes is the sculpt `grow_mold` reads next; nothing else changes for it.

Steps: the guess's bust (`bust.glb`, back in the guess's frame through `bust.json`'s similarity and times the guide renderer's
1.1, its flat cuts left out) is registered to the body's sculpt by a trimmed similarity: the guess and the body's sculpt are two
reconstructions, so where the guess's neck and head lie in the body's frame is measured, not assumed. The bust's sculpt is set on
the bust's box (its longest side and middle; the generator frames its own output), carried there, and its head (above the neck's
least section) is registered to the body's head by a second trimmed similarity. The cut is a plane in the neck: the band runs from
it up to the neck's least section; the body's head pieces are taken out above it, the bust's head pieces put in above it, eased
onto the body's neck across the band and zipped to it at the cut, loop to loop.

Gates (what only a real fault fails): the head's registration residual (HEAD_RESIDUAL of the head's height), the step left at the
seam (SEAM_STEP neck radii), a loop at the seam with no partner on the other side (a hole or a doubled sheet: none), the head's
size against the body's own (its registered scale within HEAD_SCALE of where the guess put it), nothing of the body left above
the band within the head's column (the old head's leftovers).

Inputs: `sculpt.glb` (the body's sculpt, generator frame), `bust.sculpt.glb` (the generator's sculpt of the bust's ring, unit
frame), `bust.json` and `bust.glb` (from `grow_bust`). Params: none. Outputs: `sculpt.glb` (one part `sculpt`, the generator's
frame), `graft.json` (`aistudio.grow.graft/1`), `graft.metrics.json`, `graft.look.png` (named apart
from the mold's `look.png`: the sculpt stage keeps both in one run).
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.grow import bust as B
from anatomy.grow import look
from anatomy.grow.meshio import Part, read_mesh, write_glb
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops.grow_mold import gate, metric

OP = "grow_graft"
CAP_NEAR = 2.0  # bust.glb voxels: a face this near a cut plane and facing along it is the cut's flat cap, not the guess's surface
HEAD_RESIDUAL = 0.03  # the head's registration RMS over the head's height (the five stand-ins: 0.0031 to 0.0044, not yet measured on a real
# bust sculpt, whose face differs from the body's by what the bust is for)
SEAM_STEP = 0.1  # neck radii: the most the bust's edge at the seam may stand off the body's surface (the five stand-ins: 0.003 to 0.010)
HEAD_SCALE = (0.8, 1.25)  # the head's registered scale over the scale the guess's frame gave it (the five stand-ins: 1.015 to 1.08)
GUESS_RESIDUAL = 0.08  # the guess's registration RMS over the head's height (two reconstructions; the five: 0.0077 to 0.0143)


def _list(v) -> list[float]:
    return [float(x) for x in np.asarray(v).ravel()]


def caps(V: np.ndarray, F: np.ndarray, planes: dict, near: float) -> np.ndarray:
    """The faces of the guess's bust (guess frame) that are its flat cuts: within `near` of a cut plane, facing along it (an
    arm's only where that arm's cut applies)."""
    n, _ = B.face_normals(V, F)
    c = V[F].mean(axis=1)
    out = np.zeros(len(F), bool)
    for name, p in planes.items():
        normal = np.asarray(p["normal"], np.float64)
        on = (np.abs((c - np.asarray(p["point"])) @ normal) <= near) & (n @ normal > 0.9)
        if name != "bottom":
            on &= (c[:, 1] < p["belowY"]) | (np.abs(c[:, 0] - p["axisX"]) > p["reach"])
        out |= on
    return out


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    feed = Feed(job)
    total = 6

    feed.step("read", "Reading the body's sculpt and the bust's", 0, total)
    job.progress("reading", 0, total)
    facts = json.loads(job.input("bust.json").read_text())
    if facts.get("schema") != B.SCHEMA:
        raise ValueError(f"bust.json is not a {B.SCHEMA} file.")
    Vb, Fb = B.weld(*read_mesh(job.input("sculpt.glb"))[:2])
    Vs, Fs = B.weld(*read_mesh(job.input("bust.sculpt.glb"))[:2])
    Vg, Fg, _ = read_mesh(job.input("bust.glb"))
    feed.log(f"body's sculpt: {len(Fb):,} faces; bust's sculpt: {len(Fs):,} faces")
    m = facts["measured"]
    to_guess = np.asarray(facts["similarity"]["matrix"], np.float64)
    planes = facts["cuts"]

    feed.step("guess", "Registering the guess's frame to the body's sculpt", 1, total)
    job.progress("guess", 1, total)
    Pg = B.apply(to_guess, Vg)
    cap = caps(Pg, Fg, planes, CAP_NEAR * facts["bust"]["voxel"])
    src1, _ = B.sample(Pg, Fg, B.SAMPLES, np.where(~cap)[0], seed=1)
    start1 = B.similarity_matrix(B.ALIGNED_SCALE, np.eye(3), np.zeros(3))
    lo, hi = B.apply(start1, Pg).min(axis=0), B.apply(start1, Pg).max(axis=0)
    pad = 0.2 * (hi - lo)
    c = Vb[Fb].mean(axis=1)
    near = np.where(np.all((c >= lo - pad) & (c <= hi + pad), axis=1))[0]
    if len(near) < 100:
        raise ValueError("The body's sculpt has nothing where the guess's bust is: the two are not of one figure.")
    dst1, _ = B.sample(Vb, Fb, 4 * B.SAMPLES, near, seed=2)
    reg1 = B.register(src1, dst1, start1)
    T1 = reg1["matrix"]
    s1 = B.matrix_scale(T1)
    neck = B.apply(T1, [[m["neck"]["x"], m["neck"]["y"], m["neck"]["z"]]])[0]
    base_y = float(B.apply(T1, [[m["neck"]["x"], m["neckBase"], m["neck"]["z"]]])[0, 1])
    radius = m["neck"]["radius"] * s1
    head_h = m["head"]["height"] * s1
    feed.log(f"guess to body: scale {s1:.3f}, turned {B.matrix_turn_deg(T1):.1f} degrees; residual {reg1['rms']:.4f} units "
             f"({reg1['rms'] / head_h * 100:.1f} % of the head's height) over the nearest {B.TRIM_KEEP * 100:.0f} %")

    feed.step("head", "Registering the bust's head to the body's head", 2, total)
    job.progress("head", 2, total)
    lo_g, hi_g = np.asarray(facts["bust"]["bounds"]["min"]), np.asarray(facts["bust"]["bounds"]["max"])
    lo_s, hi_s = Vs.min(axis=0), Vs.max(axis=0)
    k = float(np.max(hi_g - lo_g) / np.max(hi_s - lo_s))
    N = B.similarity_matrix(k, np.eye(3), 0.5 * (lo_g + hi_g) - k * 0.5 * (lo_s + hi_s))  # onto the bust's box (unit frame)
    start2 = T1 @ to_guess @ N
    P2 = B.apply(start2, Vs)
    neck_y = y1 = float(neck[1])
    axis = np.array([neck[0], neck[2]])
    column = B.HEAD_COLUMN * m["head"]["reach"] * s1
    head_s = np.where(np.all(P2[Fs][:, :, 1] > y1, axis=1) & (np.hypot(P2[Fs][:, :, 0].mean(axis=1) - axis[0],
                                                                       P2[Fs][:, :, 2].mean(axis=1) - axis[1]) <= column))[0]
    head_b = np.where(np.all(Vb[Fb][:, :, 1] > y1 - 0.5 * radius, axis=1) & (np.hypot(c[:, 0] - axis[0], c[:, 2] - axis[1]) <= column))[0]
    if len(head_s) < 100 or len(head_b) < 100:
        raise ValueError("No head was found above the neck in " + ("the bust's sculpt." if len(head_s) < 100 else "the body's sculpt."))
    src2, _ = B.sample(Vs, Fs, B.SAMPLES, head_s, seed=4)
    dst2, _ = B.sample(Vb, Fb, 4 * B.SAMPLES, head_b, seed=5)
    reg2 = B.register(src2, dst2, start2)
    T2 = reg2["matrix"]
    scale_ratio = B.matrix_scale(T2) / B.matrix_scale(start2)
    shift = float(np.linalg.norm(B.apply(T2, src2).mean(axis=0) - B.apply(start2, src2).mean(axis=0)))
    feed.log(f"bust's head to body's head: residual {reg2['rms']:.4f} units ({reg2['rms'] / head_h * 100:.2f} % of the head's height); "
             f"moved {shift:.4f} units, turned {B.matrix_turn_deg(T2 @ np.linalg.inv(start2)):.1f} degrees and scaled {scale_ratio:.3f} "
             "from where the guess put it")

    feed.step("graft", "Taking the old head out and easing the new one onto the neck", 3, total)
    job.progress("grafting", 3, total)
    Vp = B.apply(T2, Vs)
    y0, y1, band_seen = B.band(Vb, Fb, neck_y, max(neck_y - B.BAND_NECK * radius, base_y + B.BAND_ABOVE_BASE * (neck_y - base_y)),
                               axis, column, radius)
    body_top = float(Vb[np.unique(Fb[head_b]), 1].max())
    bust_top = float(Vp[np.unique(Fs[head_s]), 1].max())
    g = B.graft((Vb, Fb), (Vp, Fs), y0=y0, y1=y1, axis=axis, column=column, body_top=body_top, bust_top=bust_top,
                neck_radius=radius)
    steps = [p["step"] for p in g["pairs"]]
    step_max = max(steps) if steps else float("inf")
    lonely = len(g["lonelyBody"]) + len(g["lonelyBust"])
    feed.log(f"cut at {y0:.4f} (band {y1 - y0:.4f} units"
             f"{', the neck clean all along it' if band_seen['clean'] else ', no section of the neck alone was found'}"
             f"{', raised over the jaw' if band_seen['raised'] else ''}); {len(g['pairs'])} loops zipped "
             f"({', '.join(p['winding'] for p in g['pairs'])}), the bust's edge at most {step_max:.5f} units off the body's surface "
             f"({step_max / radius:.3f} neck radii); {lonely} loops with no partner, {g['crumbs']} crumbs")
    feed.log(f"eased {g['ease']['eased']:,} bust vertices; at the cut they moved {g['ease']['moveAtCut']:.4f} units (median), "
             f"{g['ease']['moveAtCutMax']:.4f} at most; {g['ease']['unpartnered']} found no body surface facing their way")

    feed.step("measure", "Measuring the graft", 4, total)
    job.progress("measuring", 4, total)
    from scipy.spatial import cKDTree

    Vo, Fo = g["oldHead"]
    Vn, Fn = g["newHead"]
    old_pts, _ = B.sample(Vo, Fo, 20_000, np.where(np.all(Vo[Fo][:, :, 1] > y1, axis=1))[0], seed=6)
    new_pts, _ = B.sample(Vn, Fn, 80_000, seed=7)
    d_old, _ = cKDTree(new_pts).query(old_pts)
    uncovered = float(np.mean(d_old > radius))
    size_ratio = (bust_top - y0) / max(body_top - y0, 1e-9)

    feed.step("write", "Writing the grafted sculpt", 5, total)
    job.progress("writing", 5, total)
    write_glb(job.output("sculpt.glb"), [Part("sculpt", g["V"], g["F"])])
    out = {
        "schema": B.GRAFT_SCHEMA,
        "guess": {"matrix": [_list(r) for r in T1], "scale": s1, "turnDeg": B.matrix_turn_deg(T1), "rms": reg1["rms"],
                  "median": reg1["median"], "p90": reg1["p90"], "capFaces": int(cap.sum())},
        "head": {"start": [_list(r) for r in start2], "matrix": [_list(r) for r in T2], "boxScale": k, "scaleOverStart": scale_ratio,
                 "shift": shift, "turnDeg": B.matrix_turn_deg(T2 @ np.linalg.inv(start2)), "rms": reg2["rms"],
                 "median": reg2["median"], "p90": reg2["p90"]},
        "neck": {"axis": _list(axis), "y": neck_y, "base": base_y, "radius": radius, "column": column},
        "cut": {"y": y0, "bustY": g["seamAbove"], "normal": [0.0, 1.0, 0.0]},
        "band": {"from": y0, "to": y1, "height": y1 - y0, "seen": band_seen, "ease": g["ease"]},
        "seam": {"pairs": g["pairs"], "lonelyBody": g["lonelyBody"], "lonelyBust": g["lonelyBust"], "crumbs": g["crumbs"]},
        "kept": {"bodyFaces": g["facesBody"], "headFaces": g["facesHead"], "seamFaces": g["facesSeam"],
                 "body": "everything below the cut and every piece not the head's", "bust": "its head's pieces above the cut"},
        "headSize": {"newOverOld": size_ratio, "oldUncovered": uncovered, "oldLeftFaces": g["oldLeft"]},
    }
    job.output("graft.json").write_text(json.dumps(out))
    metrics = {
        "metrics": [
            metric("guess_rms", "Guess to body residual over the head's height", reg1["rms"] / head_h * 100, "%", "registration"),
            metric("head_rms", "Bust's head to body's head residual over the head's height", reg2["rms"] / head_h * 100, "%", "registration"),
            metric("head_turn", "Head turned from where the guess put it", out["head"]["turnDeg"], "deg", "registration"),
            metric("head_shift", "Head moved from where the guess put it", shift / head_h * 100, "% head", "registration"),
            metric("band", "Band's height", (y1 - y0) / radius, "neck radii", "seam"),
            metric("seam_loops", "Loops zipped at the seam", len(g["pairs"]), "", "seam"),
            metric("ease_at_cut", "Bust moved onto the body's neck at the cut (median)", g["ease"]["moveAtCut"] / radius, "neck radii", "seam"),
            metric("size_ratio", "New head's height over the old's (above the cut)", size_ratio, "x", "head"),
            metric("old_uncovered", "Old head's surface more than a neck radius from the new", uncovered * 100, "%", "head"),
            metric("faces", "Grafted sculpt's faces", len(g["F"]), "", "sculpt"),
        ],
        "gates": [
            gate("guess_residual", "Guess to body residual over the head's height", reg1["rms"] / head_h, GUESS_RESIDUAL, "", "<=",
                 "The guess's bust does not sit on the body's sculpt: they may not be of one figure."),
            gate("head_residual", "Head residual over the head's height", reg2["rms"] / head_h, HEAD_RESIDUAL, "", "<=",
                 "The bust's head could not be registered to the body's head."),
            gate("seam_step", "Largest step at the seam", step_max / radius, SEAM_STEP, "neck radii", "<=",
                 "The new head's neck does not meet the body's: there is a step at the seam."),
            gate("seam_lonely", "Seam loops with no partner (holes or doubled sheets)", lonely, 0, "", "<=",
                 "Something crosses the cut on one side only (hair, a shell): the seam has a hole or a doubled sheet there."),
            gate("head_small", "Head's scale over the guess's", scale_ratio, HEAD_SCALE[0], "x", ">=",
                 "The new head came out much smaller than the body's own."),
            gate("head_large", "Head's scale over the guess's", scale_ratio, HEAD_SCALE[1], "x", "<=",
                 "The new head came out much larger than the body's own."),
            gate("old_left", "Faces of the body left above the band in the head's column", g["oldLeft"], 0, "", "<=",
                 "Part of the body's own head was left standing beside the new one."),
        ],
    }
    job.output("graft.metrics.json").write_text(json.dumps(metrics))
    feed.part("shell", "sculpt", g["V"] * 1000.0, g["F"], max_faces=80_000, seconds=time.monotonic() - t0)
    picture(job.output("graft.look.png"), (Vb, Fb), g, axis, y0, y1, body_top, radius, column)
    feed.picture("graft.look.png", "view")
    feed.step("done", "Graft ready", total, total)
    job.progress("done", total, total)
    return {"faces": int(len(g["F"])), "guessRms": reg1["rms"], "headRms": reg2["rms"], "seamStep": step_max,
            "lonely": lonely, "scaleRatio": scale_ratio, "seconds": time.monotonic() - t0}


def picture(path, body, g: dict, axis: np.ndarray, y0: float, y1: float, top: float, radius: float, column: float) -> None:
    """Before | after: the head and neck from the front, three-quarter, side and back (the new head and the seam in their own
    colours), and the seam close up; only what lies within the head's column, so a T pose's hands do not hide the neck."""
    Vb, Fb = body
    V, F, part = g["V"], g["F"], g["part"]
    centre = np.array([axis[0], 0.5 * (y0 + top), axis[1]])
    r = 0.7 * (top - y0) + radius
    seam = np.array([axis[0], y0, axis[1]])
    rs = 1.6 * radius
    focus = {}
    for name, d in (("front", (0.0, 0.0, 1.0)), ("threeQuarter", (0.7071, 0.0, 0.7071)), ("side", (1.0, 0.0, 0.0)),
                    ("back", (0.0, 0.0, -1.0))):
        focus[f"head {name}"] = (centre, r, d)
        focus[f"seam {name}"] = (seam, rs, d)
    views = ("head front", "head threeQuarter", "head side", "head back")
    def inside(P, G):
        c = P[G].mean(axis=1)
        return (P[G][:, :, 1].max(axis=1) > y0 - 2 * r) & (np.hypot(c[:, 0] - axis[0], c[:, 2] - axis[1]) <= column)

    before = [Part("body", Vb, Fb[inside(Vb, Fb)])]
    keep = inside(V, F)
    after = [Part("body", V, F[keep & (part == 0)]), Part("head", V, F[keep & (part == 1)]), Part("seam", V, F[keep & (part == 2)])]
    styles = {"body": look.Style((0.82, 0.78, 0.74)), "head": look.Style((0.72, 0.8, 0.86)), "seam": look.Style((0.9, 0.3, 0.25))}
    look.contact_rows([
        ("before", before, views, None),
        ("after", after, views, styles),
        ("after", after, ("seam front", "seam threeQuarter", "seam side", "seam back"), styles),
    ], path, size=384, focus=focus, title=f"graft: the body's head (before) and the bust's (blue, after), the seam in red")


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Grafting the bust's head"):
        return _run(job)
