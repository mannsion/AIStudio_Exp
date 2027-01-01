"""`grow_bust` (CPU): the bust cut out of the views stage's quick 3D guess and set as the generator's unit figure, so the head can be
drawn and sculpted as a figure of its own (`docs/grow.md`, Bust; the rules in `anatomy/grow/bust.py`).

Steps: the guess is rebuilt as one closed solid (its shards dropped and counted); the arms' roots, the armpits, the shoulders' line,
the neck's least section and base and the head are measured by sections; the bust is everything above the armpits' height less
the arms beyond their roots below the neck, cut as a signed distance field so it is closed; it is placed in the unit frame (its
box's middle at the origin, its longest side 1/1.1 of the views' frame, as a whole guess stands) and the similarity back to the
guess is written.

Gates: the bust is closed and one piece; the cuts
are where a body has them (the armpits and the neck at the shares of the height ARMPIT_SHARE and NECK_SHARE give, the arms'
roots ROOT_SHARE of the height from the middle line); a head stands above a neck (at least HEAD_SHARE of the height, its widest
section at least HEAD_OVER_NECK of the neck's).

Inputs: `guess.glb` (the views stage's quick guess; generator frame: Y up, front +Z). Params: none. Outputs: `bust.glb` (one
closed part `bust`, the unit frame), `bust.json` (`aistudio.grow.bust/1`), `bust.metrics.json`, `bust.look.png` (named apart from
the other ops' `look.png`: the views stage keeps them in one run). `bust.glb` carries the guess's own colours as vertex colours
(`bust.paint`: the texture at the nearest point of the guess's surface), which the guide renderer draws as it draws the guess's
texture; a guess with no colours fails the `coloured` gate, since the head's views are drawn over colour renders.
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.grow import bust as B
from anatomy.grow import look
from anatomy.grow.meshio import Part, read_parts, write_glb
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.ops.grow_mold import edge_facts, gate, metric

OP = "grow_bust"
# where a body has its cuts, as shares of the figure's height from its floor: measured on the five guesses (anime, realistic,
# goblin, orc, alien) the armpits stand at 0.76 to 0.80 and the neck's least section at 0.85 to 0.90
ARMPIT_SHARE = (0.62, 0.9)
NECK_SHARE = (0.75, 0.97)
ROOT_SHARE = (0.03, 0.15)  # an arm's root lies this share of the height from the middle line (measured 0.056 to 0.083)


def _list(v) -> list[float]:
    return [float(x) for x in np.asarray(v).ravel()]


def _slab(point, normal, half: float, depth: float, below: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A thin square slab on a cut plane (for the picture), clipped to below `below` when given."""
    import trimesh

    n = np.asarray(normal, np.float64)
    _, u, w = B.basis(n)
    box = trimesh.creation.box(extents=(2 * half, 2 * half, depth))
    R = np.stack([u, w, n], axis=1)
    V = np.asarray(box.vertices) @ R.T + np.asarray(point)
    if below is not None:
        V[:, 1] = np.minimum(V[:, 1], below)
    return V, np.asarray(box.faces, np.int64)


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    feed = Feed(job)
    total = 5

    feed.step("read", "Reading the quick guess", 0, total)
    job.progress("reading", 0, total)
    guess_parts = read_parts(job.input("guess.glb"))
    if not guess_parts:
        raise ValueError("guess.glb has no triangles.")
    offsets = np.cumsum([0] + [len(p.vertices) for p in guess_parts])
    V = np.concatenate([p.vertices for p in guess_parts])
    F = np.concatenate([p.faces + o for p, o in zip(guess_parts, offsets)])
    feed.log(f"guess: {len(F):,} faces")

    feed.step("close", "Rebuilding the guess as one closed solid", 1, total)
    job.progress("closing", 1, total)
    Vc, Fc, closing = B.closed_figure(V, F)
    feed.log(f"guess as it came: {closing['piecesIn']:,} pieces; rebuilt from {B.REBUILD_VOXELS} voxels along its height: one solid "
             f"of {closing['faces']:,} faces, {closing['strayPieces']} pieces apart from it dropped ({closing['strayShare'] * 100:.2f} % of the faces)")

    feed.step("measure", "Measuring the neck, the shoulders and the arms' roots", 2, total)
    job.progress("measuring", 2, total)
    m = B.measure(Vc, Fc)
    h = m["height"]
    neck = m["neck"]
    feed.log(f"figure {h:.3f} units tall (floor {m['floor']:.3f}, top {m['top']:.3f}); armpits at {(m['armpit'] - m['floor']) / h * 100:.0f} %, "
             f"shoulders' line at {(m['shoulders'] - m['floor']) / h * 100:.0f} %, neck's base at {(m['neckBase'] - m['floor']) / h * 100:.0f} % "
             f"and its least section at {(neck['y'] - m['floor']) / h * 100:.0f} % of the height, "
             + (f"under the chin at {(m['chin'] - m['floor']) / h * 100:.0f} %" if m["chin"] is not None else "no chin found"))
    for side in ("L", "R"):
        a = m["arms"][side]
        feed.log(f"{'left' if side == 'L' else 'right'} arm leaves the trunk {abs(a['root'][0]):.3f} units from the middle line "
                 f"({abs(a['root'][0]) / neck['width']:.1f} neck widths; the free arm {a['thickness']:.3f} thick)")

    feed.step("cut", "Cutting the bust and closing it", 3, total)
    job.progress("cutting", 3, total)
    Vb, Fb, cutting = B.cut(Vc, Fc, m)
    frame = B.unit_frame(Vb)
    k = frame["scale"]
    Vu = (Vb - frame["middle"]) * k
    edges = edge_facts(Fb)
    broken = edges["open"] + edges["nonManifold"] + edges["sameDirection"]
    head_share = m["head"]["height"] * k / B.FRAME_HEIGHT
    face_px = B.face_pixels(m["head"]["faceWidth"], k)
    face_px_whole = B.face_pixels(m["head"]["faceWidth"], 1.0)
    feed.log(f"bust: {len(Fb):,} faces from a {cutting['voxel'] * 1000:.2f} mm (milli-unit) grid, {cutting['stray']['pieces']} bits apart dropped; "
             f"its longest side {frame['longest']:.3f} units, scaled {k:.2f} times into the unit frame")
    feed.log(f"in a 1024 px view the face is {face_px:.0f} px wide (the whole figure's views: {face_px_whole:.0f} px) and the head "
             f"takes {head_share * 100:.0f} % of the frame's height")

    feed.step("write", "Colouring the bust from the guess and writing it", 4, total)
    job.progress("writing", 4, total)
    colours, painting = B.paint(Vb, guess_parts)
    if colours is None:
        feed.log("the guess carries no colours (no texture, no vertex colours): the bust is written without them")
    else:
        feed.log(f"bust coloured from the guess's {painting['from']}: the nearest surface lay {painting['nearestMedian'] / cutting['voxel']:.2f} "
                 f"bust voxels away at the median, {painting['nearestP99'] / cutting['voxel']:.2f} at the 99th percentile")
    write_glb(job.output("bust.glb"), [Part("bust", Vu, Fb, colors=colours)])
    to_guess = frame["toGuess"]
    arms = {s: {"root": _list(a["root"]), "direction": _list(a["direction"]), "thickness": a["thickness"],
                "armpitY": a["armpitY"], "shoulderY": a["shoulderY"]} for s, a in m["arms"].items()}
    lo, hi = Vu.min(axis=0), Vu.max(axis=0)
    facts = {
        "schema": B.SCHEMA,
        "frame": {"alignedScale": B.ALIGNED_SCALE, "fill": B.FRAME_FILL, "height": B.FRAME_HEIGHT, "viewPx": B.VIEW_PX},
        "guess": {**closing, "bounds": {"min": _list(Vc.min(axis=0)), "max": _list(Vc.max(axis=0))}},
        "measured": {"floor": m["floor"], "top": m["top"], "height": h, "crotch": m["crotch"], "armpit": m["armpit"],
                     "shoulders": m["shoulders"], "chin": m["chin"], "neck": neck, "neckBase": m["neckBase"], "head": m["head"],
                     "arms": arms},
        "cuts": cutting["planes"],
        "paint": painting,
        "similarity": {"from": "unit", "to": "guess", "scale": 1.0 / k, "translation": _list(frame["middle"]),
                       "matrix": [_list(r) for r in to_guess]},
        "bust": {"faces": int(len(Fb)), "voxel": cutting["voxel"], "bounds": {"min": _list(lo), "max": _list(hi)},
                 "longest": frame["longest"], "headShare": head_share, "faceWidth": m["head"]["faceWidth"] * k,
                 "facePx": face_px, "facePxWhole": face_px_whole, "magnification": k},
    }
    job.output("bust.json").write_text(json.dumps(facts))
    armpit_share = (m["armpit"] - m["floor"]) / h
    neck_share = (neck["y"] - m["floor"]) / h
    roots = [abs(m["arms"][s]["root"][0] - neck["x"]) / h for s in ("L", "R")]
    over = m["head"]["widest"] / neck["width"]
    metrics = {
        "metrics": [
            metric("guess_pieces", "Pieces in the guess as it came", closing["piecesIn"], "", "guess"),
            metric("figure_height", "Figure's height", h, "units", "guess"),
            metric("armpit_share", "Armpits (the bottom cut) over the height", armpit_share * 100, "%", "cuts"),
            metric("shoulders_share", "Shoulders' line over the height", (m["shoulders"] - m["floor"]) / h * 100, "%", "cuts"),
            metric("neck_base_share", "Neck's base over the height", (m["neckBase"] - m["floor"]) / h * 100, "%", "cuts"),
            metric("neck_share", "Neck's least section over the height", neck_share * 100, "%", "cuts"),
            metric("root_left", "Left arm's root from the middle line over the height", roots[0] * 100, "%", "cuts"),
            metric("root_right", "Right arm's root from the middle line over the height", roots[1] * 100, "%", "cuts"),
            metric("head_over_neck", "Head's widest section over the neck's", over, "x", "cuts"),
            metric("bust_faces", "Bust faces", len(Fb), "", "bust"),
            metric("magnification", "Bust's scale over the whole figure's", k, "x", "bust"),
            metric("head_share", "Head (neck's least section to the top) over the frame's height", head_share * 100, "%", "bust"),
            metric("face_px", "Face's width in a 1024 px view", face_px, "px", "bust"),
            metric("face_px_whole", "Face's width in the whole figure's 1024 px view", face_px_whole, "px", "bust"),
            *([metric("paint_far", "Bust vertices' distance to the guess's surface, 99th percentile, in bust voxels",
                      painting["nearestP99"] / cutting["voxel"], "voxels", "bust")] if colours is not None else []),
        ],
        "gates": [
            gate("coloured", "The bust carries the guess's colours", 1 if colours is not None else 0, 1, "", ">=",
                 "The guess has no colours (no texture, no vertex colours): the head's views are drawn over colour renders of the bust."),
            gate("closed", "Bust edges that are open, non-manifold or wound both ways", broken, 0, "", "<=",
                 "The bust could not be closed at its cuts."),
            gate("one_piece", "Share of the bust apart from its largest piece", cutting["stray"]["share"] * 100, 2.0, "%", "<=",
                 "The cuts left the bust in pieces: the arms or the neck were not where they were measured."),
            gate("head_over_neck", "Head's widest section over the neck's", over, B.HEAD_OVER_NECK, "x", ">=",
                 "No head stands above a neck: the guess is not a standing figure with a head."),
            gate("armpit_low", "Armpits over the height", armpit_share * 100, ARMPIT_SHARE[0] * 100, "%", ">=",
                 "The arms leave the trunk far lower than a body's do: the arms' roots were not found."),
            gate("armpit_high", "Armpits over the height", armpit_share * 100, ARMPIT_SHARE[1] * 100, "%", "<=",
                 "The arms leave the trunk higher than a body's do: the arms' roots were not found."),
            gate("neck_low", "Neck over the height", neck_share * 100, NECK_SHARE[0] * 100, "%", ">=",
                 "The neck was found far lower than a body has it."),
            gate("neck_high", "Neck over the height", neck_share * 100, NECK_SHARE[1] * 100, "%", "<=",
                 "The neck was found where the head should be."),
            gate("head_tall", "Head above the neck over the height", m["head"]["height"] / h * 100, B.HEAD_SHARE * 100, "%", ">=",
                 "Hardly anything stands above the neck: no head was found."),
            gate("roots_near", "Arms' roots from the middle line over the height (the nearer)", min(roots) * 100, ROOT_SHARE[0] * 100, "%", ">=",
                 "An arm's root lies inside the neck: the arm was followed into the trunk."),
            gate("roots_far", "Arms' roots from the middle line over the height (the farther)", max(roots) * 100, ROOT_SHARE[1] * 100, "%", "<=",
                 "An arm's root lies far out along the arm: the trunk was not found where the arm meets it."),
        ],
    }
    job.output("bust.metrics.json").write_text(json.dumps(metrics))
    feed.part("shell", "bust", Vu * 1000.0, Fb, max_faces=60_000, seconds=time.monotonic() - t0)
    picture(job.output("bust.look.png"), (Vc, Fc), (Vu, Fb), cutting["planes"], m, face_px)
    feed.picture("bust.look.png", "view")
    feed.step("done", "Bust ready", total, total)
    job.progress("done", total, total)
    return {"faces": int(len(Fb)), "headShare": head_share, "facePx": face_px, "magnification": k, "seconds": time.monotonic() - t0}


def picture(path, figure, bust, planes: dict, m: dict, face_px: float) -> None:
    """The whole guess with what is kept and what the cuts take away, the cut planes marked, beside the bust in its unit frame
    (each tile the views' own frame, 1.0 unit), front, three-quarter, side and back, and the cut seen from below."""
    Vc, Fc = figure
    Vu, Fu = bust
    c = Vc[Fc].mean(axis=1)
    kept = c[:, 1] >= planes["bottom"]["point"][1]
    for side in ("L", "R"):
        kept &= B.arm_away(c, planes[f"arm{side}"]) <= 0
    half = 0.6 * m["head"]["height"] + 0.5 * m["neck"]["width"]
    slabs = [_slab(planes["bottom"]["point"] + np.array([m["neck"]["x"], 0.0, m["neck"]["z"]]), planes["bottom"]["normal"],
                   2.2 * half, 0.002 * m["height"])]
    for side in ("L", "R"):
        a = planes[f"arm{side}"]
        slabs.append(_slab(a["point"], a["normal"], half, 0.002 * m["height"], below=a["belowY"]))
    sv = np.concatenate([s[0] for s in slabs])
    sf = np.concatenate([s[1] + 8 * k for k, s in enumerate(slabs)])
    parts = [Part("kept", Vc, Fc[kept]), Part("away", Vc, Fc[~kept]), Part("cuts", sv, sf)]
    styles = {"kept": look.Style((0.82, 0.78, 0.74)), "away": look.Style((0.55, 0.62, 0.72), 0.55),
              "cuts": look.Style((0.9, 0.25, 0.2), 0.45)}
    centre = np.array([m["neck"]["x"], 0.5 * (m["top"] + planes["bottom"]["point"][1]), m["neck"]["z"]])
    radius = 0.6 * (m["top"] - planes["bottom"]["point"][1]) + 0.02
    focus = {"cut front": (centre, radius, (0.0, 0.0, 1.0)), "cut side": (centre, radius, (1.0, 0.0, 0.0)),
             "cut back": (centre, radius, (0.0, 0.0, -1.0)), "cut threeQuarter": (centre, radius, (0.7071, 0.0, 0.7071))}
    for name, d in (("front", (0.0, 0.0, 1.0)), ("threeQuarter", (0.7071, 0.0, 0.7071)), ("side", (1.0, 0.0, 0.0)),
                    ("back", (0.0, 0.0, -1.0)), ("below", (0.25, -0.9, 0.35))):
        focus[f"bust {name}"] = (np.zeros(3), 0.5 * B.FRAME_HEIGHT, d)
    look.contact_rows([
        ("guess", parts, ("front", "threeQuarter", "side", "back"), styles),
        ("guess", parts, ("cut front", "cut threeQuarter", "cut side", "cut back"), styles),
        ("unit frame", [Part("bust", Vu, Fu)], ("bust front", "bust threeQuarter", "bust side", "bust back"), None),
        ("unit frame", [Part("bust", Vu, Fu)], ("bust below",), None),
    ], path, size=384, focus=focus,
        title=f"bust: the guess's cuts (red) and the bust in the views' frame; face {face_px:.0f} px of 1024")


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Cutting the bust"):
        return _run(job)
