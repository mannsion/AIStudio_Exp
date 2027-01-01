"""grow_rig: the solved skin made a character: joints, weights, face shapes, eyes and test clips in one `character.glb`, on the
CPU (docs/grow.md, Rig; the parts are anatomy/grow/rig.py, rig_face.py, eyes.py, clips.py and rig_glb.py).

Inputs (flat names): `skin.npz` (`vertices` (N, 3) on the carrier's topology, metres, character frame, in the solved pose, which
becomes the bind pose), `fit.json` (read only through `carrier.pose`), `skeleton.json` (the fitted joints the skeleton stage
reported; the rig's joints are checked against them) and optionally `albedo.png` (the paint stage's colour in the carrier's UVs)
and the hair: `hair.cards.glb` with `hair.rig.json` (grow_hair's: the hair model's cards fitted to this head, skinned to the head
and the chains' joints, and the chains, their spring settings and the head's collision spheres; both or neither). Without them
the character has no hair. The sculpt's own hair (`hair.painted.glb`, `hair.glb`) is never the character's hair: given, it is
named in the log and not read.

Optional `eyes.json` (the paint stage's: {source: portrait | view | none, irisColor, scleraColor, irisShare (the iris's diameter as
a share of the lid opening's width, and the paint's reading of the iris's pattern when it could: irisProfile (the iris ring by ring,
sRGB hex), irisGlow (how much lighter its bottom is than its sides) and pupilShare (the pupil's radius as a share of the iris's)})
colours and sizes the irises when `irisColor` is not given and its source is not none; with irisProfile the iris texture is that
pattern (eyes.texture).

Params: `irisColor` (#rrggbb; absent or empty: eyes.json's, else eyes.DEFAULT_IRIS; given, it wins), `clips` (true or false,
default true: the test clips rest, a-pose, idle, walk and face).

1. Joints: the carrier's 104 bones at the fit's matrices (the bind pose), the eye joints moved to the eyeballs' centres.
2. Weights: the carrier's dense weights, the four largest a vertex, renormalised.
3. Face shapes: the lips sealed at rest first (rig_face.seal_lips: the carrier's rest mouth is parted; a mouth made open is
   left), then the carrier's 52 facial actions carried to the solved face through local frames, one morph target each; a carried
   shape may turn triangles over only where the carrier's own shape does on its rest face (folds elsewhere are smoothed out).
4. Eyes: the carrier's eyeballs replaced by finer ones sized and seated from the solved lids, held off the lids open and closed,
   with a procedural iris on the cornea's bulge, and the lids' shade over each (a shell that does not turn with the eye); the
   eye must be seen through at least EYE_SEEN of its lid opening.
5. Hair: the chains' joints (`hair_<c>_<k>`) added under the `head` joint at their bind positions, and the cards a skinned node
   `hair` on them and the head as grow_hair skinned them (their normals, colours, UVs and material carried over). hair.rig.json's
   head joint must be this rig's (the hair was fitted to this skin); every clip moves the chains by their spring bones against the
   head's motion (anatomy/grow/clips.py `hair`). The scalp layer (`scalp_part`) is a node `scalp` of its own: each of its
   vertices takes the joints, four weights and face-shape offsets of the skin vertex under it (hair.rig.json's `scalp.source`),
   so it stays on the skin in every pose and expression.
5b. Mouth (rig_face.py): the jaw shapes made from the jaw's own rigid motion shared out as the carrier shares it; teeth (both
   arches with their gums, sized by the head against the carrier's, seated behind the lips with the front teeth in the mouth's
   opening and nothing outside the head at rest or in any jaw shape) and the carrier's tongue carried into the solved mouth, each
   a skinned node of its own (`teeth`, `tongue`, vertex colours, the face shapes; the lower teeth and the tongue ride the jaw
   shapes; the tongue seated low in the lower arch, its body riding the jaw); the mouth's inside coloured by depth in the albedo,
   and how much of the sky each tooth and tongue vertex sees with the jaw open baked into their colours (the viewer casts no
   shadows).
6. Clips, the file, then the proof: the file read back with pygltflib (every accessor, bound, alignment, weight and channel
   checked; trimesh must read it too) and posed from its own data at every key of every clip, against the rig's own four-weight
   skinning (the file says what was meant; the hair against the rig's skinning of it too), the hair's vertices inside the posed
   skin, the scalp layer's under it (at rest, at the keys looked at and in every face shape that moves it), and for triangles
   turned over; what four weights cost against the carrier's dense
   weights is measured per clip (a cost of glTF's four influences, reported, not gated).

The fine skin (optional `skin.fine.npz`, grow_skin's, with `skin.hi.glb` for its normal map): the surface rigged instead of the
base (docs/grow.md, Rig): it follows what the rig did to the base, takes the base's weights and face shapes through its operator
(`drawn_surface`, `fine_mesh`), its lids between the base's laid onto the eyes (`clear_fine_lids`), and every check of what sits
against the skin uses it; the shapes are written sparse and the map as the skin's normal texture, also `skin.normal.png`.

Every optional input that is missing (albedo.png, the hair, eyes.json or any of its fields, an eyes.json with source none,
skin.fine.npz, skin.hi.glb) is a logged sentence and a default, never an error.

Outputs: `skin.normal.png` (with the fine skin and skin.hi.glb), `character.glb` (at most MAX_MB; nodes `skin`, `teeth`, `tongue`, `eye_L`, `eye_R`, `eye_L_shade`,
`eye_R_shade`, `hair`, `scalp`), `rig.metrics.json`
({metrics, gates}: numbers only; the eye colours, which are words, are in the log and the file's extras) and `look.png` (from the file's own data, two rows: rest front and side, the a-pose, a walk stride; the face
close up at rest, smiling, with the jaw open, and the jaw open from three quarters). Result {joints, vertices, morphs, clips,
sizeMb, seconds}.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_rig"
MAX_MB = 40.0
FILE_ERROR_MM = 0.05     # the file's skinning against the rig's own (float32 storage)
SKELETON_MM = 1.0        # the rig's joints against skeleton.json's
LOOK_SIZE = 384
# surface that may turn over where it can be seen, over every clip (the worst key of each, summed): the old limit of 8 of the base's
# triangles, as area, so the same fault passes or fails on the base and the fine skin alike. The triangles that turn over on the
# five bodies' base rigs measure 15.6 to 74.4 mm² (median per body; the anime body folds none), median 28.4: eight are 2.3 cm²
FLIPS_SEEN_CM2 = 2.3
PARAMS = ("irisColor", "clips")
SEARCH_FRAMES = 48       # frames of a clip the arms' and stride's search looks at for folds, spread evenly (the idle has 361 keys):
#                          a choice only; every key of every clip is checked on the surface drawn for the `flips` gate
SEARCH_FOLD_CM2 = 0.8     # a frame of the search folds when more than this is turned over where it is seen: the back of the
#                          armpit's crease turns one or two of the base's triangles over (34 to 40 mm² each: 0.8 cm² is two of them) at every arm angle
#                          on the carrier's own weights and on this body's; the file's flips gate still counts every key
SEARCH_CROSS_EVERY = 4   # of the frames the search looks at, every this many is looked at for arm skin gone into the body
SEARCH_CROSS_MM = 10.0   # an arm's skin this deep in the body has gone through it, not rested on it (deform.contact presses the
#                          key poses' crossings to under 11 mm; the hanging arm without it went 23 to 51 mm in)
HEAD_MM = 1.0            # hair.rig.json's head joint against this rig's: the hair was fitted to this skin
HAIR_DEEP_MM = 5.0       # a hair vertex this far inside the posed skin has gone through it, not grazed it (a card bound far
#                          from its chain grazed a nape by 3.6 mm in idle while the spheres missed the nape)
HAIR_KEYS = 40           # keys a clip is looked at for hair inside the skin (evenly spread, its first and last among them)
HAIR_THROUGH = 0         # hair vertices allowed deeper than HAIR_DEEP_MM inside the posed skin at any key looked at
SCALP_FIT_MM = 0.5       # the scalp layer's vertices against this skin's, beyond its lift: the hair was fitted to this skin
SCALP_UNDER_MM = 0.0     # how deep a scalp-layer vertex may go under the posed skin: none (it rides its skin vertex, lifted)
EYE_SEGMENTS, EYE_ROWS = 120, 60  # the drawn eyeball's segments and rows from the limbus to the back (the white is lifted to meet the lids)
SHAPE_ROUNDS = 4          # tries at raising the upper margin until the lids hide the portrait's share of the iris
SHAPE_COVERED_TOL = 0.04  # the share of the iris the lids hide may exceed the portrait's by this much
SHAPE_RAISE = 0.9         # the upper margin is raised by this share of (the excess hidden, times the iris's width), as a share of the opening's width
SHAPE_RAISE_MAX = 0.06    # but by no more than this much of the opening's width in a round
BLINK_OPEN_M = 0.0003   # a blink that leaves the opening this open (metres, at its middle) has its margins carried to the middle line
EYE_SEEN = 0.5           # the least share of the lid opening the eye is seen through: open lids leave 0.69 to 0.87 of it (the
#                          margin's slope takes the rest); the alien's solved lids met in front of its eyes and left 0.03


def _metric(rows, id_, label, value, unit, group):
    rows.append({"id": id_, "label": label, "value": None if value is None or (isinstance(value, float) and not np.isfinite(value)) else
                 (round(float(value), 4) if isinstance(value, float) else value), "unit": unit, "group": group})


def _gate(rows, id_, label, ok, value, limit, unit, comparison, hint):
    rows.append({"id": id_, "label": label, "ok": bool(ok), "value": None if value is None or not np.isfinite(value) else round(float(value), 4),
                 "limit": limit, "unit": unit, "comparison": comparison, "hint": hint})


def params(raw: dict[str, Any]) -> dict[str, Any]:
    from anatomy.grow import eyes

    unknown = sorted(set(raw) - set(PARAMS))
    if unknown:
        raise ValueError(f"grow_rig has no param {', '.join(unknown)}; its params are {', '.join(PARAMS)}.")
    iris = raw.get("irisColor") or None
    if iris is not None:
        eyes.hex_rgb(iris)
    clips = raw.get("clips", True)
    if not isinstance(clips, bool):
        raise ValueError("clips must be true or false.")
    return {"irisColor": iris, "clips": clips}


EYE_SOURCES = ("portrait", "view", "none")


def eye_colours(param: str | None, doc: Any) -> dict[str, Any]:
    """The irises' colour, the sclera's and the iris's size (share of the lid opening's width, None: the default limbus), which
    was used (the param when given, else eyes.json's when its source is not none, else the default) and `notes`: a sentence for
    each default taken because something optional was missing (no eyes.json, a source of none, a field left out or empty). A
    value that is given but wrong is an error."""
    from anatomy.grow import eyes

    if param:
        return {"iris": param, "sclera": None, "share": None, "used": "param", "notes": []}
    if doc is None:
        return {"iris": eyes.DEFAULT_IRIS, "sclera": None, "share": None, "used": "default",
                "notes": ["No eyes.json: the default iris colour, white and size."]}
    if not isinstance(doc, dict) or doc.get("source") not in EYE_SOURCES:
        raise ValueError(f"eyes.json needs a source, one of {', '.join(EYE_SOURCES)}.")
    if doc["source"] == "none":
        return {"iris": eyes.DEFAULT_IRIS, "sclera": None, "share": None, "used": "default",
                "notes": ["eyes.json says the paint could not read the eyes: the default iris colour, white and size."]}
    notes = []
    iris = doc.get("irisColor") or None
    if iris is None:
        notes.append("eyes.json has no iris colour: the default one.")
    else:
        eyes.hex_rgb(iris, "eyes.json's irisColor")
    sclera = doc.get("scleraColor") or None  # the white is left out when the paint could not read it: the default then
    if sclera is None:
        notes.append("eyes.json has no white: the default one.")
    else:
        eyes.hex_rgb(sclera, "eyes.json's scleraColor")
    pattern: dict[str, Any] = {}      # the iris's pattern, only when eyes.json has one: profile, glow, pupil
    if doc.get("irisProfile"):
        rings = doc["irisProfile"]
        if not isinstance(rings, list) or len(rings) < 4:
            raise ValueError("eyes.json's irisProfile must be a list of at least four colours.")
        pattern.update({"profile": [eyes.hex_rgb(c, "eyes.json's irisProfile") for c in rings], "glow": 0.0, "pupil": None})
        for key, field, low, high in (("glow", "irisGlow", 0.0, 1.0), ("pupil", "pupilShare", 0.1, 0.8)):
            value = doc.get(field)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
                raise ValueError(f"eyes.json's {field} must be a number from {low} to {high}.")
            pattern[key] = float(value)
    seat = doc.get("irisSeat")
    if seat is not None:
        ok = isinstance(seat, dict) and all(k in seat and isinstance(seat[k], list) and len(seat[k]) == 2 for k in ("R", "L"))
        if not ok or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not -0.5 <= float(v) <= 1.5 for k in seat for v in seat[k]):
            raise ValueError("eyes.json's irisSeat must be {R: [u, v], L: [u, v]}, each a share of the opening.")
        pattern["seat"] = {k: (float(seat[k][0]), float(seat[k][1])) for k in ("R", "L")}
        covered = doc.get("irisCovered")
        if isinstance(covered, (int, float)) and not isinstance(covered, bool):
            pattern["covered"] = float(covered)                        # the share of the iris the portrait's lids hide
        white = doc.get("irisWhite")
        if isinstance(white, list) and len(white) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in white):
            pattern["white"] = (float(white[0]), float(white[1]))      # the portrait's: for the measures
    shape = doc.get("openingShape")
    if shape is not None:
        ok = isinstance(shape, dict) and all(k in shape and all(isinstance(shape[k].get(m), list) and len(shape[k][m]) >= 3 for m in ("up", "low"))
                                             for k in ("R", "L") if isinstance(shape.get(k), dict)) and all(isinstance(shape.get(k), dict) for k in ("R", "L"))
        if not ok or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not -0.1 <= float(v) <= 0.6
                         for k in ("R", "L") for m in ("up", "low") for v in shape[k][m]):
            raise ValueError("eyes.json's openingShape must be {R: {up, low}, L: {up, low}}, each a list of at least three shares of the opening's width.")
        pattern["shape"] = {k: (np.array(shape[k]["up"], np.float64), np.array(shape[k]["low"], np.float64)) for k in ("R", "L")}
    if doc.get("caruncle"):
        pattern["caruncle"] = eyes.hex_rgb(doc["caruncle"], "eyes.json's caruncle")
    share = doc.get("irisShare")
    if share is None or share == "":
        notes.append("eyes.json has no iris size: the default one.")
        share = None
    elif isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.1 <= float(share) <= 1.0:
        raise ValueError("eyes.json's irisShare must be a number from 0.1 to 1.")
    return {"iris": iris or eyes.DEFAULT_IRIS, "sclera": sclera, "share": None if share is None else float(share),
            "used": f"eyes.json ({doc['source']})", "notes": notes, **pattern}


LUMP = ("hair.painted.glb", "hair.glb")  # the sculpt's hair: never the character's


def read_hair(job: Job) -> tuple[Any, dict[str, Any]] | None:
    """The fitted hair (hair.read_wearable of hair.cards.glb, hair.rig.json) when both are given; one without the other is an
    error, and so is a file whose chains do not match the other's."""
    from anatomy.grow import hair as H

    given = [n for n in ("hair.cards.glb", "hair.rig.json") if n in job.inputs]
    if not given:
        return None
    if len(given) == 1:
        missing = ({"hair.cards.glb", "hair.rig.json"} - set(given)).pop()
        raise ValueError(f"The hair needs both hair.cards.glb and hair.rig.json; {missing} is missing.")
    wear = H.read_wearable(job.input("hair.cards.glb"))
    doc = json.loads(job.input("hair.rig.json").read_text())
    if not isinstance(doc, dict) or doc.get("schema") != "aistudio.grow.hair/1":
        raise ValueError("hair.rig.json is not grow_hair's (schema aistudio.grow.hair/1).")
    names = ["head"] + [r["name"] for c in doc["chains"] for r in c["joints"]]
    if wear.names != names:
        raise ValueError("hair.cards.glb's joints are not the chains hair.rig.json names; fit the hair again.")
    if not np.all(np.isfinite(wear.vertices)) or not len(wear.faces):
        raise ValueError("hair.cards.glb's hair has no triangles or vertices that are not numbers.")
    scalp = doc.get("scalp")
    if (scalp is None) != (wear.scalp is None):
        raise ValueError("hair.cards.glb and hair.rig.json do not agree on the scalp layer; fit the hair again.")
    if scalp is not None and len(scalp.get("source") or []) != len(wear.scalp.vertices):
        raise ValueError("hair.rig.json's scalp does not name a skin vertex for every vertex of the scalp layer; fit the hair again.")
    return wear, doc


def hair_rig(joints: Any, wear: Any, doc: dict[str, Any]) -> tuple[Any, Any, Any]:
    """The rig's joints with the hair chains' joints added under its head joint, the cards as a skinned part on them (G.SkinMesh
    `hair`) and the chains to simulate (clips.HairChains). The hair must have been fitted to this rig's head joint (HEAD_MM)."""
    from anatomy.grow import clips as C, hair as H, rig as R, rig_glb as G

    head = joints.index("head")
    fitted = np.asarray(doc["head"]["bind"], np.float64)
    off = 1000 * float(np.linalg.norm(fitted[:3, 3] - joints.bind[head, :3, 3]))
    turn = float(np.abs(fitted[:3, :3] - joints.bind[head, :3, :3]).max())
    if off > HEAD_MM or turn > 1e-3:
        raise ValueError(f"The hair was fitted to another head (its head joint is {off:.1f} mm from this rig's): fit the hair again "
                         "on this skin.")
    B = len(joints.names)
    index = np.r_[head, B + np.arange(len(wear.names) - 1)]  # the file's joints in the rig
    parents = np.r_[joints.parents, index[np.maximum(wear.parents[1:], 0)]]
    extended = R.Joints(names=joints.names + tuple(wear.names[1:]), parents=parents.astype(np.int64),
                        bind=np.concatenate([joints.bind, wear.bind[1:]]))
    dense = np.zeros((len(wear.vertices), len(wear.names)))
    np.add.at(dense, (np.repeat(np.arange(len(wear.vertices)), wear.joint_ids.shape[1]), wear.joint_ids.reshape(-1)),
              wear.weights.reshape(-1))
    ids, w = R.top_weights(dense)
    pad = ((0, 0), (0, R.TOP - ids.shape[1]))  # fewer joints than influences (no chains): the empty slots weigh nothing
    ids, w = np.pad(ids, pad), np.pad(w, pad)
    mesh = G.SkinMesh(vertices=wear.vertices, normals=wear.hair.normals, uv=wear.uv, faces=wear.faces,
                      joint_ids=index[ids], weights=G.weights32(w), morph_names=[], morphs=np.zeros((0, len(wear.vertices), 3)),
                      name="hair", colors=wear.hair.colors, material="hair", surface=wear.hair.surface, tangents=wear.hair.tangents)
    chains, members = [], []
    for row in doc["chains"]:
        J = np.array([r["head"] for r in row["joints"]] + [row["tip"]], np.float64)
        chains.append(H.Chain(joints=J, stiffness=float(row["stiffness"]), unit=float(row["unit"]), drag=float(row["drag"]),
                              gravity=(0.0, -float(row["gravity"]), 0.0), hit=float(row["hitRadius"])))
        members.append([extended.index(r["name"]) for r in row["joints"]])
    spheres = doc.get("spheres") or []
    return extended, mesh, C.HairChains(joints=members, chains=chains,
                                        sphere_joints=np.array([joints.index(s["joint"]) for s in spheres], np.int64),
                                        centres=np.array([s["centre"] for s in spheres], np.float64).reshape(-1, 3),
                                        radii=np.array([s["radius"] for s in spheres], np.float64), head=head)


def scalp_part(wear: Any, doc: dict[str, Any], V: np.ndarray, weights: np.ndarray, names: list[str], carried: np.ndarray,
               drawn: dict[str, Any] | None = None) -> Any:
    """The scalp layer bound to the skin (G.SkinMesh `scalp`, an inner part): every vertex takes the joints, four weights and
    face-shape offsets of the skin vertex it lies over (hair.rig.json's `source`), so it stays on the skin in every pose and
    expression. The layer must lie over this skin (within SCALP_FIT_MM of its lift), or the rig says to fit the hair again.
    With the fine skin drawn (`drawn_surface`), each vertex is laid on the fine skin instead, at its lift along the fine skin's
    normal over the point of it nearest, and takes the weights and shape offsets there (the triangle's corners blended)."""
    from anatomy.grow import rig as R, rig_glb as G

    source = np.asarray(doc["scalp"]["source"], np.int64)
    if source.min() < 0 or source.max() >= len(V):
        raise ValueError("hair.rig.json's scalp names skin vertices this skin does not have; fit the hair again.")
    v = wear.scalp.vertices
    lift = float(doc["scalp"].get("liftMm", 1.0))
    off = 1000 * float(np.linalg.norm(v - V[source], axis=1).max())
    if off > lift + SCALP_FIT_MM:
        raise ValueError(f"The scalp layer lies {off:.1f} mm from this skin: it was fitted to another; fit the hair again on this skin.")
    if drawn is None or drawn.get("P") is None:
        ids, w = R.top_weights(weights[source])
        return G.SkinMesh(vertices=v, normals=R.vertex_normals(v, wear.scalp.faces), uv=wear.scalp.uv, faces=wear.scalp.faces,
                          joint_ids=ids, weights=G.weights32(w), morph_names=names, morphs=carried[:, source], name="scalp",
                          material="scalp", surface=wear.scalp.surface, tangents=wear.scalp.tangents)
    import open3d as o3d

    P, Ff = drawn["P"], drawn["fine_faces"]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(P.astype(np.float32)), o3d.core.Tensor(Ff.astype(np.uint32)))
    near = scene.compute_closest_points(o3d.core.Tensor(np.asarray(v, np.float32)))
    tri = Ff[near["primitive_ids"].numpy().astype(np.int64)]
    uvb = near["primitive_uvs"].numpy().astype(np.float64)
    bary = np.stack([1.0 - uvb[:, 0] - uvb[:, 1], uvb[:, 0], uvb[:, 1]], axis=1)
    normals = R.vertex_normals(P, Ff)
    n = np.einsum("ij,ijk->ik", bary, normals[tri])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    laid = np.einsum("ij,ijk->ik", bary, P[tri]) + (lift / 1000.0) * n
    # Push out any scalp vertex that concave fine-skin creases (around ears/brow) placed under the surface
    from anatomy.grow import hair as H
    fine_solid = H.Solid(P, Ff)
    min_clear = max(0.0004, 0.4 * lift / 1000.0)
    for _ in range(4):
        sd = fine_solid.signed(laid)
        bad = sd < min_clear
        if not bad.any():
            break
        on, push_n = fine_solid.nearest(laid[bad])
        push_n /= np.maximum(np.linalg.norm(push_n, axis=1, keepdims=True), 1e-12)
        laid[bad] = on + min_clear * push_n
    ids, w = R.top_weights(np.einsum("ij,ijk->ik", bary, drawn["dense"][tri]))
    morphs = np.einsum("ij,aijk->aik", bary, drawn["fine_carried"][:, tri])
    return G.SkinMesh(vertices=laid, normals=R.vertex_normals(laid, wear.scalp.faces), uv=wear.scalp.uv, faces=wear.scalp.faces,
                      joint_ids=ids, weights=G.weights32(w), morph_names=names, morphs=morphs, name="scalp",
                      material="scalp", surface=wear.scalp.surface, tangents=wear.scalp.tangents)


SHAPE_ZERO_M = 1e-6  # a face shape's offset under a micrometre is none: stored exactly zero (sparse), never as float noise


def read_fine(job: Job, c: Any, V: np.ndarray) -> tuple[Any, np.ndarray | None]:
    """skin.fine.npz as a relief.FineSkin when given (checked against this skin: the base's first subdivision, its seated parts
    on the base's own surface) and skin.hi.glb's vertices (the second level, for the normal map) when given too."""
    from anatomy.grow import meshio, relief

    if "skin.fine.npz" not in job.inputs:
        return None, None
    sk = c.regions["skin"]
    keep = np.isin(c.faces, sk).all(axis=1)
    local = np.full(len(V), -1, np.int64)
    local[sk] = np.arange(len(sk))
    F_local = local[np.asarray(c.faces, np.int64)[keep]]
    with np.load(job.input("skin.fine.npz")) as data:
        fine = relief.fine_from_npz(data, sk, V[sk])
    if len(fine.faces) != 4 * len(F_local) or not np.array_equal(relief.base_to_fine(F_local, len(sk)), fine.source):
        raise ValueError("skin.fine.npz is not this skin's first subdivision: it was made from another skin run.")
    hi = meshio.read_parts(job.input("skin.hi.glb"))[0].vertices if "skin.hi.glb" in job.inputs else None
    return fine, hi


def drawn_surface(c: Any, V: np.ndarray, V_skin: np.ndarray, carried: np.ndarray, F: np.ndarray, fine: Any,
                  weights: np.ndarray | None = None) -> dict[str, Any]:
    """The surface the character draws, as the rig's checks need it: vertices on the carrier's numbering (the fine skin's own
    after them), the face shapes, the skin's triangles and the carrier's regions (each holding the fine vertices between two of
    its own). Without the fine skin it is the base. With it: the fine skin follows what the rig did to the base since skin.npz
    (the lids laid on the eyes, the lips sealed: the seated parts, where it is the base's own surface), its face shapes and
    dense weights (`weights`, the body's: deform.body_weights; the carrier's when not given) are the base's carried
    (`relief.carry`), and the numbers of what that costs."""
    from anatomy.grow import relief

    weights = c.weights if weights is None else weights
    sk = c.regions["skin"]
    if fine is None:
        return {"V": V, "carried": carried, "faces": F[np.isin(F, sk).all(axis=1)], "regions": c.regions, "P": None}
    N, n0, n1 = len(V), len(sk), len(fine.vertices)
    src = fine.source
    P = fine.vertices + relief.carry(src, V[sk] - V_skin[sk])
    Vx = np.concatenate([V, P[n0:]])
    Vx[sk] = P[:n0]
    g = np.r_[sk, N + np.arange(n1 - n0)]
    a, b = sk[src[:, 0]], sk[src[:, 1]]
    cf = 0.5 * (carried[:, a] + carried[:, b])
    cf[np.linalg.norm(cf, axis=2) < SHAPE_ZERO_M] = 0.0
    carried_x = np.concatenate([carried, cf[:, n0:]], axis=1)
    carried_x[:, sk] = cf[:, :n0]
    regions = {}
    for name, ids in c.regions.items():
        m = np.zeros(N, bool)
        m[ids] = True
        both = m[a] & m[b]
        regions[name] = np.concatenate([np.asarray(ids, np.int64), N + np.flatnonzero(both[n0:])])
    dense = 0.5 * (weights[a].astype(np.float64) + weights[b].astype(np.float64))
    top = -np.sort(-dense, axis=1)[:, :4].sum(axis=1) / dense.sum(axis=1)
    moving = (np.abs(cf).max(axis=2) > 0)
    headish = np.zeros(N, bool)
    headish[np.concatenate([c.regions["head"], c.regions.get("neck", np.zeros(0, np.int64))])] = True
    off_head = int((moving & ~(headish[a] & headish[b])[None]).any(axis=0).sum())
    off_head_base = int(((np.linalg.norm(carried, axis=2) >= SHAPE_ZERO_M) & ~headish[None]).any(axis=0)[sk].sum())
    held = fine.seat >= 1.0
    lin = relief.carry(src, V[sk])
    seated = float(np.abs(P[held] - lin[held]).max()) if held.any() else 0.0
    for k in range(len(cf)):
        if held.any():
            seated = max(seated, float(np.abs((P + cf[k])[held] - relief.carry(src, V[sk] + carried[k, sk])[held]).max()))
    keep = np.isin(c.faces, sk).all(axis=1)
    local = np.full(N, -1, np.int64)
    local[sk] = np.arange(n0)
    counts = moving.sum(axis=1)
    return {"V": Vx, "carried": carried_x, "faces": g[fine.faces], "regions": regions, "P": P, "fine_faces": fine.faces,
            "fine_carried": cf, "dense": dense, "sk": sk, "source": src, "F_local": local[np.asarray(c.faces, np.int64)[keep]],
            "FUV_local": np.asarray(c.face_uvs, np.int64)[keep],
            "cut": {"mean": float((1 - top).mean()), "max": float((1 - top).max())},
            "moving": {"median": int(np.median(counts)), "max": int(counts.max()), "offHead": off_head, "offHeadBase": off_head_base},
            "seatedMoved": seated}


def clear_fine_lids(drawn: dict[str, Any], placed: dict[str, Any], N: int) -> float:
    """The fine skin's lid vertices between two of the base's (an edge's middle on the lid) moved out onto each placed eye,
    CLEARANCE off its surface, at rest and with every face shape at full weight, as eyes.conform and eyes.clear do for the base's
    own (a chord between two vertices on the globe sags inside it). Updates `drawn` in place; returns the largest move."""
    from anatomy.grow import eyes as E

    Vx, carried_x, P, cf, sk = drawn["V"], drawn["carried"], drawn["P"], drawn["fine_carried"], drawn["sk"]
    n0 = len(sk)
    worst = 0.0
    for eye in placed.values():
        lids = np.zeros(N, bool)
        lids[eye.lids] = True
        a, b = sk[drawn["source"][:, 0]], sk[drawn["source"][:, 1]]
        fine_ids = np.flatnonzero(lids[a] & lids[b] & (np.arange(len(P)) >= n0))
        if not len(fine_ids):
            continue
        g = np.array([0.0, 0.0, 1.0])

        def out_onto(p: np.ndarray) -> np.ndarray:
            d = p - eye.centre
            dist = np.linalg.norm(d, axis=-1)
            theta = np.arccos(np.clip(d @ g / np.maximum(dist, 1e-12), -1, 1))
            want = E.radius_at(theta, eye.radius, eye.bulge, eye.limbus) + E.CLEARANCE
            return np.where((dist < want)[..., None], eye.centre + d / np.maximum(dist, 1e-12)[..., None] * want[..., None], p)

        rest = out_onto(P[fine_ids])
        worst = max(worst, float(np.linalg.norm(rest - P[fine_ids], axis=1).max()))
        P[fine_ids] = rest
        shaped = out_onto(P[fine_ids][None] + cf[:, fine_ids])
        moved = shaped - P[fine_ids][None]
        worst = max(worst, float(np.linalg.norm(moved - cf[:, fine_ids], axis=2).max()))
        cf[:, fine_ids] = np.where(np.abs(cf[:, fine_ids]).max(axis=2, keepdims=True) > 0, moved, cf[:, fine_ids])
        Vx[N + fine_ids - n0] = P[fine_ids]
        carried_x[:, N + fine_ids - n0] = cf[:, fine_ids]
    return worst


def fine_mesh(c: Any, drawn: dict[str, Any], carried: np.ndarray, names: list[str], fine: Any, hi: np.ndarray | None
              ) -> tuple[Any, np.ndarray, np.ndarray, Any]:
    """The fine skin as the file's skin (G.SkinMesh: split per vertex and UV, four weights, the carried shapes, and with skin.hi
    its normal map's normals and tangents) and per glTF vertex the carrier vertex pair it is the mean of, its dense weights
    and the map (None without skin.hi)."""
    from anatomy.grow import relief, rig as R, rig_glb as G

    P = drawn["P"]
    src_f, uv_f, faces = R.split(fine.faces, fine.face_uv)
    skin_map = None
    tangents = None
    normals = R.vertex_normals(P, fine.faces)[src_f]
    if hi is not None:
        drawn_skin = relief.FineSkin(P, fine.faces, fine.uv, fine.face_uv, fine.source, fine.face_parent, fine.allowed, fine.seat)
        skin_map = relief.fine_normal_map(drawn_skin, drawn["F_local"], np.asarray(c.uvs, np.float64), drawn["FUV_local"], hi,
                                          flat_held=True)
        normals = skin_map.normals[src_f]
        tangents = skin_map.tangents[uv_f]
    dense = drawn["dense"][src_f]
    ids, w = R.top_weights(dense)
    pair = drawn["sk"][fine.source[src_f]]
    mesh = G.SkinMesh(vertices=P[src_f], normals=normals, uv=fine.uv[uv_f], faces=faces, joint_ids=ids, weights=G.weights32(w),
                      morph_names=names, morphs=drawn["fine_carried"][:, src_f], tangents=tangents)
    return mesh, pair, dense, skin_map


def _skeleton_heads(doc: Any, bones: tuple[str, ...]) -> dict[str, np.ndarray]:
    """skeleton.json's joint heads by carrier bone name: {"bones": [{name, head}, ...]} or {"bones": {name: {head}}}."""
    rows = doc.get("bones") if isinstance(doc, dict) else None
    if isinstance(rows, dict):
        rows = [{"name": k, **v} for k, v in rows.items() if isinstance(v, dict)]
    out = {}
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and r.get("name") in bones and r.get("head") is not None:
            out[r["name"]] = np.asarray(r["head"], np.float64)
    return out


def run(job: Job) -> dict[str, Any]:
    from PIL import Image

    from anatomy.grow import carrier, clips as C, deform as DF, eyes as E, look, relief, rig as R, rig_face as RF, rig_glb as G, skin_pbr
    from anatomy.grow.meshio import Part

    started = time.monotonic()
    feed = Feed(job)
    p = params(job.params)
    metrics: list[dict] = []
    gates: list[dict] = []

    job.progress("Reading the inputs", 0, 1)
    c = carrier.load()
    with np.load(job.input("skin.npz")) as data:
        V = np.asarray(data["vertices"], np.float64)
    N = len(c.weights)
    if V.shape != (N, 3) or not np.all(np.isfinite(V)):
        raise ValueError(f"skin.npz's vertices must be ({N}, 3) finite numbers on the carrier's topology, not {V.shape}.")
    fit = json.loads(job.input("fit.json").read_text())
    skeleton = json.loads(job.input("skeleton.json").read_text())
    fine, fine_hi = read_fine(job, c, V)
    if fine is None:
        feed.log("No skin.fine.npz (a skin run from before the fine skin): the base skin is rigged.")
    else:
        feed.log(f"The fine skin from skin.fine.npz: {len(fine.vertices):,} vertices, {len(fine.faces):,} triangles (the base subdivided "
                 "once and moved onto the sculpt's forms); it is the surface rigged, the face shapes and weights carried onto it from "
                 "the base" + ("; skin.hi.glb gives its normal map." if fine_hi is not None else
                               "; no skin.hi.glb: it gets no normal map."))
    V_skin = V.copy()  # skin.npz's, as the fine skin was made on it
    albedo = None
    if "albedo.png" in job.inputs:
        albedo = np.asarray(Image.open(job.input("albedo.png")).convert("RGB"))
        feed.log(f"Base colour from albedo.png ({albedo.shape[1]}×{albedo.shape[0]}).")
    else:
        feed.log("No albedo.png: the skin gets a neutral skin tone.")
    face_normal_img = None
    if "face.normal.png" in job.inputs:
        face_normal_img = np.asarray(Image.open(job.input("face.normal.png")).convert("RGB"))
        feed.log(f"AI portrait facial normal detail from face.normal.png ({face_normal_img.shape[1]}×{face_normal_img.shape[0]}).")
    colours = eye_colours(p["irisColor"], json.loads(job.input("eyes.json").read_text()) if "eyes.json" in job.inputs else None)
    for note in colours["notes"]:
        feed.log(note)
    feed.log(f"Eyes: iris {colours['iris']}, white {colours['sclera'] or 'the default'}"
             + (f", iris {colours['share']:.2f} of the opening's width" if colours["share"] is not None else "") + f" ({colours['used']}).")
    lump = [n for n in LUMP if n in job.inputs]
    if lump:
        feed.log(f"{' and '.join(lump)} (the sculpt's own hair) {'are' if len(lump) > 1 else 'is'} not the character's hair: not read.")
    hair = read_hair(job)
    if hair is not None:
        wear, hair_doc = hair
        feed.log(f"Hair from the hair stage: {hair_doc['cards']} cards ({len(wear.faces)} triangles), {len(hair_doc['chains'])} chains "
                 f"with {len(wear.names) - 1} joints, {len(hair_doc['spheres'])} collision spheres; "
                 + ("the hair model's colours along the cards" if wear.hair.colors is not None else "no colours")
                 + (f", and the scalp layer ({len(wear.scalp.faces)} triangles)." if wear.scalp is not None else ", and no scalp layer."))
    else:
        feed.log("No hair.cards.glb and hair.rig.json from the hair stage: the character has no hair.")
    posed = carrier.pose(fit)
    F = np.asarray(c.faces, np.int64)
    job.progress("Reading the inputs", 1, 1)

    # the lids' opening given the portrait's shape (the margins' curves over the corners' line, as shares of its width), before the eyes
    # are seated on it and the face shapes are carried to it: the fine skin follows (its delta from skin.npz). The lids' margins hang over
    # the opening the rim loop draws (their thickness hides more of the iris than the portrait's flat margin does), so the upper margin is
    # raised until the share of the iris the lids hide is the portrait's (SHAPE_ROUNDS tries).
    lid_feats = carrier.features()
    lid_faces = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    reference = carrier.pose(carrier.default_fit(pose="t")).vertices  # the carrier as designed: its lids sit on its eyeballs
    V_start = V.copy()
    bump = {"R": 0.0, "L": 0.0}

    def place_eyes(bump: dict[str, float]) -> tuple[np.ndarray, dict[str, Any], float, float, dict[str, dict[str, Any]]]:
        V_ = V_start.copy()
        made: dict[str, dict[str, Any]] = {}
        if "shape" in colours:
            for side_ in "RL":
                up_, low_ = colours["shape"][side_]
                V_, made[side_] = E.shape_opening(V_, lid_faces, c.regions["skin"], lid_feats[f"eye_opening_{side_}"], up_ + bump[side_] * np.sin(np.pi * np.linspace(E.OPENING_SHAPE_FROM, 1.0 - E.OPENING_SHAPE_FROM, len(up_))), low_)
        seated_ = {side: E.place(side, V_, reference, F, c.regions[f"eye_{side}"], c.regions["skin"], c.regions[f"eyeball_{side}"],
                                 shrink_after=False) for side in "lr"}
        limbus_ = E.LIMBUS_DEG
        if colours["share"] is not None:  # one iris size for both eyes (one texture serves both)
            limbus_ = float(np.mean([E.iris_limbus(colours["share"], V_[e.rim], e.centre, e.radius) for e in seated_.values()]))
        placed_, conformed_ = {}, 0.0
        for side in "lr":
            eye_ = E.Eye(**{**seated_[side].__dict__, "limbus": limbus_})
            V_, eye_, laid_ = E.conform(V_, eye_, F)
            placed_[side] = E.shrink(eye_, V_)
            conformed_ = max(conformed_, laid_)
        return V_, placed_, limbus_, conformed_, made

    job.progress("Placing the eyes", 0, 2)
    for attempt in range(SHAPE_ROUNDS):
        V, placed, limbus, conformed, shaped = place_eyes(bump)
        if "shape" not in colours or "seat" not in colours or colours.get("covered") is None:
            break
        worst = 0.0
        for side in "lr":
            S_ = side.upper()
            o_ = E.opening(V, lid_feats[f"eye_opening_{S_}"])
            axis_ = E.iris_axis(placed[side], o_, colours["seat"][S_])
            gv_, gf_, _ = E.globe(placed[side].radius, placed[side].bulge, limbus=limbus)
            hidden = E.look_through(placed[side], gv_, gf_, V, lid_faces, o_, axis_)["covered"]
            excess = hidden - colours["covered"]
            worst = max(worst, excess)
            if excess > SHAPE_COVERED_TOL:
                bump[S_] += min(excess * float(colours["share"] or 0.5) * SHAPE_RAISE, SHAPE_RAISE_MAX)
        feed.log(f"Opening round {attempt + 1}: the lids hide {100 * worst + 100 * colours['covered']:.0f}% of the iris (the portrait's {100 * colours['covered']:.0f}%).")
        if worst <= SHAPE_COVERED_TOL:
            break
    for side_, sh in shaped.items():
        feed.log(f"Eye {side_}: the opening's height over its width {sh['before']:.2f} -> {sh['after']:.2f} (the portrait's margins, the upper raised "
                 f"{100 * bump[side_]:.1f}% of the width), the lids moved by up to {1000 * sh['moved']:.1f} mm, {100 * sh['share']:.0f}% of the way, "
                 f"{sh['turned']} triangles turned over.")
    for side in "lr":
        eye = placed[side]
        feed.log(f"Eye {side.upper()}: radius {eye.radius * 1000:.1f} mm, moved back {eye.sink * 1000:.1f} mm"
                 + (f", made {100 * (1 - eye.shrink):.0f}% smaller" if eye.shrink < 1 else "")
                 + f" (least lid clearance {eye.rest_clearance * 1000:.2f} mm).")
    job.progress("Placing the eyes", 2, 2)

    # face shapes, on the skin with its lids on the eyes and its lips sealed
    job.progress("Carrying the face shapes", 0, 1)
    feats = carrier.features()
    V, seal = RF.seal_lips(V, F, feats)
    feed.log(f"Lips sealed at rest: their lines stood {1000 * seal['gapMedian']:.1f} mm apart ({1000 * seal['gapMax']:.1f} at most), "
             f"{100 * seal['sealed']:.0f}% of them closed, moved at most {1000 * seal['moved']:.1f} mm, {seal['turned']} triangles turned.")
    names, offsets = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    rest = carrier.pose({**fit, "bones": {}, "scale": 1.0, "translation": [0.0, 0.0, 0.0]}).vertices
    carried = RF.transfer(offsets, rest, V, F)
    jaw_size = RF.mouth_size(V, reference, c.regions)
    for a, shape in RF.jaw_shapes(V, reference, offsets, names, c.regions, feats, jaw_size).items():
        carried[a] = shape  # the jaw's own motion, shared out as the carrier shares it: lips part whatever their triangles
    job.progress("Carrying the face shapes", 1, 1)

    # a blink that closes the opening whatever its shape: the carrier's blink is carried by the local frames of a lid of its own height,
    # so on an opening the portrait made taller it may stop short; its margins are carried to the middle line between them
    blinks = [a for a, nm in enumerate(names) if nm.startswith("eyeBlink")]
    blink_gap: dict[str, tuple[float, float, float]] = {}
    blink_idx: dict[str, int] = {}
    for side_ in "RL":
        rim_ = feats[f"eye_opening_{side_}"]
        if not blinks:
            continue
        a_ = max(blinks, key=lambda k: float(np.linalg.norm(carried[k][rim_], axis=1).sum()))
        rest_h, shut_h = E.blink_closure(V, carried[a_], rim_)
        first_h = shut_h
        for _ in range(2):
            if shut_h > BLINK_OPEN_M:
                carried[a_] = E.close_blink(V, carried[a_], c.regions["skin"], rim_)
                shut_h = E.blink_closure(V, carried[a_], rim_)[1]
        blink_idx[side_] = a_
        blink_gap[side_] = (rest_h, first_h, shut_h)
        feed.log(f"Eye {side_}'s blink ({names[a_]}): the opening's height {1000 * rest_h:.1f} mm at rest, {1000 * first_h:.1f} mm with the carried blink"
                 + (f", {1000 * shut_h:.1f} mm once its margins are carried to the middle line." if first_h > BLINK_OPEN_M else "."))
    # each shape: new folds smoothed out, then the lids kept outside the eyes, again if the one undoes the other
    skin_faces = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    pushed = 0.0
    untangled: list[str] = []
    for a, name in enumerate(names):
        job.progress("Fitting the shapes to the face and eyes", a, len(names))
        allowed = RF.own_folds(rest, offsets[a], skin_faces)
        before = int((RF.turned(V, carried[a], skin_faces) & ~allowed).sum())
        shape_a = carried[a]
        for _ in range(3):
            shape_a, _ = RF.untangle(shape_a, V, skin_faces, allowed)
            for side in "lr":
                cleared, moved = E.clear(shape_a[None], V, placed[side])
                shape_a = cleared[0]
                pushed = max(pushed, moved)
            left = int((RF.turned(V, shape_a, skin_faces) & ~allowed).sum())
            if not left:
                break
        carried[a] = shape_a
        if before or left:
            untangled.append(f"{name} ({before} to {left})")
    for side_, a_ in blink_idx.items():   # what the blink closes to once the lids are kept off the eyes
        blink_gap[side_] = (blink_gap[side_][0], blink_gap[side_][1], E.blink_closure(V, carried[a_], feats[f"eye_opening_{side_}"])[1])
    feed.log(f"Lid vertices the shapes would put inside the eyes moved out onto them, at most {pushed * 1000:.1f} mm.")
    if untangled:
        feed.log("Folds the carried shapes make that the carrier's own do not, smoothed out: " + ", ".join(untangled) + ".")
    job.progress("Fitting the shapes to the face and eyes", len(names), len(names))
    worst = {"stretch": 1.0, "own": 1.0, "flips": 0, "ownFlips": 0, "shape": None}
    over: list[str] = []
    hidden_folds = 0
    eye_meshes = []  # what can hide a fold: the eyes' globes
    for eye in placed.values():
        v_, f_, _ = E.globe(eye.radius, eye.bulge, limbus=eye.limbus)
        eye_meshes.append((v_ + eye.centre, f_))
    n_skin, _ = R.face_normals(V, skin_faces)
    for a, name in enumerate(names):
        mine = RF.tear(V, carried[a], skin_faces)
        own = RF.tear(rest, offsets[a], skin_faces)
        if mine["stretch"] > worst["stretch"]:
            worst.update(stretch=mine["stretch"], shape=name)
        worst["own"] = max(worst["own"], own["stretch"])
        worst["flips"] += mine["flipped"]
        worst["ownFlips"] += own["flipped"]
        new = RF.turned(V, carried[a], skin_faces) & ~RF.own_folds(rest, offsets[a], skin_faces)
        if new.any():
            seen = int(R.seen(V + carried[a], skin_faces, new, n_skin, eye_meshes).sum())
            hidden_folds += int(new.sum()) - seen
            if seen:
                over.append(f"{name} ({seen})")
    feed.log(f"{len(names)} face shapes carried; the most stretched edge is {worst['stretch']:.2f}× in {worst['shape']} "
             f"(the carrier's own shapes reach {worst['own']:.2f}×).")

    # the drawn surface: the fine skin following what the rig did to the base (the lids laid on the eyes, the lips sealed: the
    # seated parts, where the fine skin is the base's own surface), as one vertex array on the carrier's numbering with the fine
    # skin's edge vertices after it, so every check of what is seated against the skin uses what is drawn
    # the joints, and the weights that belong to this body (deform.body_weights): the arm off the chest's side, each finger its own
    joints = R.joints(c.bones, c.parents, posed.matrices, {"eye.L": placed["l"].centre, "eye.R": placed["r"].centre})
    body_w, weight_info = DF.body_weights(V, c.weights.astype(np.float64), joints, F)
    feed.log(f"Weights made this body's: the arm's reach on the trunk cut from {weight_info['armReachCmBefore']:.0f} cm under the shoulder "
             f"to {weight_info['armReachCm']:.0f} cm (a trunk vertex gave up at most {100 * weight_info['armMoved']:.0f}% of arm weight), and "
             f"each finger's skin past its web its own (at most {100 * weight_info['fingerMoved']:.0f}% taken back from a neighbour).")
    drawn = drawn_surface(c, V, V_skin, carried, F, fine, body_w)
    if fine is not None:
        lifted = drawn["lidLift"] = clear_fine_lids(drawn, placed, len(V))
        feed.log(f"The fine skin's lids between the base's lid vertices laid out onto the eyes, at rest and in every shape: at most "
                 f"{1000 * lifted:.2f} mm (a chord between two vertices on the globe sags inside it).")
    Vx, carried_x, faces_x, regions_x = drawn["V"], drawn["carried"], drawn["faces"], drawn["regions"]

    # the mouth: teeth seated in the bag (the lower riding the jaw shapes), the tongue its own part, the bag coloured by depth
    job.progress("Seating the teeth", 0, 1)
    chin = RF.chin(V, c.regions, feats)
    chin_x = RF.chin(Vx, regions_x, feats)  # the teeth are seated in the surface drawn (the base's, without the fine skin)
    jaws = [(Vx + carried_x[a], *RF.kabsch(Vx[chin_x], Vx[chin_x] + carried_x[a, chin_x])) for a, n in enumerate(names)
            if n in RF.JAW_SHAPES]
    teeth = RF.seat_teeth(Vx, faces_x, regions_x, feats, jaw_size, jaws)
    lower = np.where(teeth["lower"])[0]
    teeth_morphs = np.zeros((len(names), len(teeth["vertices"]), 3))
    teeth_morphs[:, lower] = RF.jaw_motion(Vx, carried_x, names, chin_x, teeth["vertices"][lower])
    tongue_v, tongue_morphs = RF.seat_tongue(V, reference, offsets, c.regions, feats, jaw_size, teeth)
    jaw = RF.tongue_motion(V, carried, names, chin, tongue_v, teeth["origin"], teeth["axes"])
    for a, name in enumerate(names):
        if name in RF.JAW_SHAPES:
            tongue_morphs[a] = jaw[a]
    feed.log(f"Mouth: the jaw {jaw_size:.2f} times the carrier's (the head's size); teeth {teeth['scale']:.2f} of a set that size, set "
             f"{teeth['backMm']:.1f} mm behind the lips' line ({teeth['widthMm']:.0f} mm wide), {100 * teeth['frontInAir']:.0f}% of the "
             f"front teeth in the mouth's opening; the lower teeth and the tongue ride the jaw shapes by the chin's motion "
             f"({len(chin)} chin vertices).")
    if albedo is not None:
        bag = np.setdiff1d(c.regions["mouth"], feats["lip_seam"])
        albedo, painted_texels = RF.paint_mouth(albedo, V, F, np.asarray(c.uvs, np.float64), np.asarray(c.face_uvs, np.int64), bag,
                                                teeth["origin"], teeth["axes"], jaw_size * RF.REAL_MOUTH_M)
        feed.log(f"The mouth's inside coloured by its depth behind the lips ({painted_texels} texels of albedo.png).")
    job.progress("Seating the teeth", 1, 1)

    hair_mesh = hair_chains = None
    if hair is not None:
        joints, hair_mesh, hair_chains = hair_rig(joints, wear, hair_doc)
        feed.log(f"Hair joints under the head: {len(joints.names) - len(c.bones)} on {len(hair_chains.chains)} chains; the cards "
                 f"skinned to them and the head as the hair stage skinned them." if hair_chains.chains else
                 "The hair has no chains: its cards are skinned to the head alone.")
    eye_parts, shade_parts, socket_parts, tearline_parts, shaded, seen, eye_tex, viewed, openings, axes = [], [], [], [], {}, {}, {}, {}, {}, {}
    sclera = None if colours["sclera"] is None else E.hex_rgb(colours["sclera"])
    for side, name in (("l", "eye_L"), ("r", "eye_R")):
        eye = placed[side]
        o = openings[side] = E.opening(Vx, feats[f"eye_opening_{side.upper()}"])
        # the iris sits where the portrait's does in its lids' opening: the texture is seated about that axis, the eye looks ahead
        axes[side] = None if "seat" not in colours else E.iris_axis(eye, o, colours["seat"][side.upper()])
        eye_tex[side] = E.texture(E.hex_rgb(colours["iris"]), sclera_rgb=sclera, limbus=limbus, profile=colours.get("profile"),
                                  glow=colours.get("glow", 0.0), pupil=colours.get("pupil"), axis=axes[side])
        gv, gf, guv = E.globe(eye.radius, eye.bulge, segments=EYE_SEGMENTS, limbus=limbus, rows=EYE_ROWS)
        lift = E.lift_map(eye, Vx, faces_x, o, axes[side])
        joint = joints.index(f"eye.{side.upper()}")
        material = "eye_R" if side == "r" and "seat" in colours else "eye"
        eye_parts.append(G.EyePart(name=name, joint=joint, centre=eye.centre, primitives=[(gv, gf, guv, material)]))
        inner_c = E.margin_sides(Vx, feats[f"eye_opening_{side.upper()}"])["corners"][1 if side == "r" else 0]   # the subject's right eye: the higher-x corner is inner
        socket = E.socket_part(eye, gv, gf, lift, E.SCLERA if sclera is None else sclera, Vx[inner_c], colours.get("caruncle"))
        if socket is not None:
            sk_v, sk_f, sk_c, sk_a = socket
            rgba = np.concatenate([G._linear(sk_c), sk_a[:, None]], axis=1)
            # the conjunctiva belongs to the lids' socket, not to the ball: it hangs from the eye joint's parent, as the shade does, and
            # stays where it is when the eye turns (the iris goes under it toward a corner)
            socket_parts.append(G.EyePart(name=f"{name}_socket", joint=int(joints.parents[joint]), centre=eye.centre,
                                          primitives=[(sk_v, sk_f, None, "eyeSocket", rgba)]))
        tear = E.tearline_part(eye, Vx, feats[f"eye_opening_{side.upper()}"])
        if tear is not None:
            tl_v, tl_f, tl_rgba = tear
            tearline_parts.append(G.EyePart(name=f"{name}_tearline", joint=int(joints.parents[joint]), centre=eye.centre,
                                            primitives=[(tl_v, tl_f, None, "eyeTearline", tl_rgba)]))
        sv, sf, rgba, shaded[side] = E.shade(eye, Vx, faces_x)
        shade_parts.append(G.EyePart(name=f"{name}_shade", joint=int(joints.parents[joint]), centre=eye.centre,
                                     primitives=[(sv, sf, None, "eyeShade", rgba)]))
        seen[side] = E.seen_share(eye, Vx, faces_x, Vx[feats[f"eye_opening_{side.upper()}"]])
        viewed[side] = E.look_through(eye, E.lifted(gv, lift), gf, Vx, faces_x, o, np.array([0.0, 0.0, 1.0]) if axes[side] is None else axes[side])
        viewed[side]["cornerGap"] = E.corner_gaps(eye, o, lift)
        viewed[side]["cornerGapPlain"] = E.corner_gaps(eye, o, None)
        feed.log(f"Eye {side.upper()}: seen through {100 * seen[side]:.0f}% of its lid opening; the lids leave "
                 f"{100 * shaded[side]['open']:.0f}% of its front open, shaded toward them over {E.SHADE_REACH * shaded[side]['depthDeg']:.0f}°; "
                 f"its white lifted by up to {1000 * float(lift.max()):.1f} mm to meet the lids; iris at "
                 f"({viewed[side]['iris'][0]:.2f}, {viewed[side]['iris'][1]:.2f}) of the opening"
                 + ("" if "seat" not in colours else f" (the portrait's: {colours['seat'][side.upper()][0]:.2f}, {colours['seat'][side.upper()][1]:.2f})") + ".")

    # the skin's glTF vertices (the eyeballs and the tongue are parts of their own), plus AAA skin PBR maps (ORM + micro-pore normals)
    skin_map = None
    skin_normal_img = None
    skin_orm_img = None
    orm_info: dict[str, float] = {}
    if fine is None:
        eyeballs = np.union1d(c.regions["eyeball_l"], c.regions["eyeball_r"])
        keep = ~np.isin(F, np.union1d(eyeballs, c.regions["tongue"])).any(axis=1)
        source, uv_index, faces = R.split(F[keep], np.asarray(c.face_uvs, np.int64)[keep])
        pair = np.stack([source, source], axis=1)  # the carrier vertices each glTF vertex is the mean of
        dense_skin = body_w[source]
        ids, w = R.top_weights(dense_skin)
        w32 = G.weights32(w)
        nrm_base = R.vertex_normals(V, F[keep])[source]
        uv_base = np.asarray(c.uvs, np.float64)[uv_index]
        mesh = G.SkinMesh(vertices=V[source], normals=nrm_base, uv=uv_base, faces=faces, joint_ids=ids, weights=w32,
                          morph_names=names, morphs=carried[:, source],
                          tangents=relief.tangents(V[source], faces, uv_base, faces, nrm_base))
        drawn_v = V[source]
        job.progress("Baking skin PBR maps (cavity AO, roughness, micro-pores)", 0, 1)
        skin_orm_img, orm_info = skin_pbr.bake_orm(V, F[keep], np.asarray(c.uvs, np.float64), np.asarray(c.face_uvs, np.int64)[keep],
                                                   c.regions, feats, albedo=albedo, occluders=eye_meshes)
        skin_normal_img = skin_pbr.enhance_normal_map(None, V, F[keep], np.asarray(c.uvs, np.float64), np.asarray(c.face_uvs, np.int64)[keep],
                                                      c.regions, albedo=albedo, face_normal=face_normal_img)
        job.output("skin.orm.png").write_bytes(G._png(skin_orm_img))
        job.output("skin.normal.png").write_bytes(G._png(skin_normal_img))
        job.progress("Baking skin PBR maps (cavity AO, roughness, micro-pores)", 1, 1)
    else:
        job.progress("Baking the fine skin's normal and PBR maps", 0, 1)
        mesh, pair, dense_skin, skin_map = fine_mesh(c, drawn, carried, names, fine, fine_hi)
        ids, w32, faces = mesh.joint_ids, mesh.weights, mesh.faces
        drawn_v = mesh.vertices
        # Map carrier regions & eyelid rim features directly to fine-skin vertex indices (0..len(P)-1)
        sk_f = drawn["sk"]
        a_f, b_f = sk_f[fine.source[:, 0]], sk_f[fine.source[:, 1]]
        regions_fine: dict[str, np.ndarray] = {}
        for rname, rids in c.regions.items():
            m = np.zeros(N, bool)
            m[rids] = True
            regions_fine[rname] = np.flatnonzero(m[a_f] & m[b_f])
        feats_fine: dict[str, np.ndarray] = {}
        for fname in ("eye_opening_L", "eye_opening_R"):
            if fname in feats:
                m = np.zeros(N, bool)
                m[feats[fname]] = True
                feats_fine[fname] = np.flatnonzero(m[a_f] & m[b_f])
        skin_orm_img, orm_info = skin_pbr.bake_orm(drawn["P"], drawn["fine_faces"], fine.uv, fine.face_uv,
                                                   regions_fine, feats_fine, albedo=albedo, occluders=eye_meshes)
        skin_normal_img = skin_pbr.enhance_normal_map(None if skin_map is None else skin_map.image,
                                                      drawn["P"], drawn["fine_faces"], fine.uv, fine.face_uv,
                                                      regions_fine, albedo=albedo, face_normal=face_normal_img)
        if mesh.tangents is None:
            mesh.tangents = relief.tangents(mesh.vertices, mesh.faces, mesh.uv, mesh.faces, mesh.normals)
        job.output("skin.orm.png").write_bytes(G._png(skin_orm_img))
        job.output("skin.normal.png").write_bytes(G._png(skin_normal_img))
        job.progress("Baking the fine skin's normal and PBR maps", 1, 1)
        cut = drawn["cut"]
        feed.log(f"Fine skin rigged: {len(mesh.vertices):,} vertices in the file, {len(faces):,} triangles; weights carried from the base "
                 f"and cut to four (the cut drops {100 * cut['mean']:.2f}% of a vertex's weight on average, {100 * cut['max']:.0f}% at "
                 f"most); face shapes carried, moving {drawn['moving']['median']:,} vertices (median of the shapes, "
                 f"{drawn['moving']['max']:,} at most).")
        if skin_map is not None:
            feed.log(f"Normal map (skin.normal.png, {skin_map.info['sizePx']} px): sculpt relief + anatomical micro-pores & lip creases; "
                     f"macro tilt mean {skin_map.info['tiltMeanDeg']:.2f}°, 99.9th percentile {skin_map.info['tiltP999Deg']:.1f}°.")
    feed.log(f"Skin PBR ORM map (skin.orm.png, {orm_info.get('sizePx', 0)} px): ray-traced cavity AO mean {orm_info.get('aoMean', 1.0):.2f} "
             f"(min {orm_info.get('aoMin', 1.0):.2f}), anatomical roughness {orm_info.get('roughMin', 0.5):.2f}–{orm_info.get('roughMax', 0.5):.2f}.")
    # the correctives (deform.correctives): made on the base, carried to the file's vertices as the face shapes are (the mean of
    # each one's pair), after the 52 face shapes
    job.progress("Making the corrective shapes", 0, 1)
    started_c = time.monotonic()
    b_ids, b_w = R.top_weights(body_w)
    head_base = np.zeros(N, bool)
    head_base[np.concatenate([c.regions["head"], c.regions.get("neck", np.zeros(0, np.int64))])] = True
    corr_names, corr_base, corr_info = DF.correctives(V, skin_faces, b_ids, b_w, body_w, joints, np.flatnonzero(~head_base))
    corr = 0.5 * (corr_base[:, pair[:, 0]] + corr_base[:, pair[:, 1]])
    corr[np.linalg.norm(corr, axis=2) < DF.CORR_ZERO_M] = 0.0
    all_names = list(names) + corr_names
    mesh.morph_names, mesh.morphs = all_names, np.concatenate([mesh.morphs, corr])
    rest_angles = {k: float(v) for k, v in DF.angles(joints, np.broadcast_to(np.eye(3), (len(joints.names), 3, 3))).items()}
    job.progress("Making the corrective shapes", 1, 1)
    feed.log(f"{len(corr_names)} corrective shapes made in {time.monotonic() - started_c:.1f} s (" + ", ".join(
        f"{k[len(DF.CORR_PREFIX):]} {v['movedMm']:.0f} mm" for k, v in corr_info.items() if k.endswith("_L")) + " on the left, "
        "the most each moves as posed), driven by their joints' angles in every clip.")
    tongue = c.regions["tongue"]
    tongue_f = F[np.isin(F, tongue).all(axis=1)]
    remap = np.full(N, -1, np.int64)
    remap[tongue] = np.arange(len(tongue))
    t_ids, t_w = R.top_weights(c.weights[tongue])
    head_joint = joints.index("head")
    teeth_n = len(teeth["vertices"])
    teeth["colors"], tongue_rgb, shade = RF.shade_mouth(
        Vx, carried_x, names, faces_x, regions_x, teeth, teeth_morphs, tongue_v, remap[tongue_f], tongue_morphs,
        RF.tongue_colours(tongue_v, np.arange(len(tongue)), teeth["origin"], teeth["axes"], jaw_size * RF.REAL_MOUTH_M))
    feed.log(f"The mouth's shadow baked into the teeth and the tongue (jaw open): the sky the upper front teeth see "
             f"{100 * shade['openFront']:.0f}%, the last molars {100 * shade['openMolars']:.0f}%, the tongue {100 * shade['openTongue']:.0f}%.")
    one = np.zeros((teeth_n, 4))
    one[:, 0] = 1.0
    inner = [
        G.SkinMesh(vertices=teeth["vertices"], normals=R.vertex_normals(teeth["vertices"], teeth["faces"]), uv=None, faces=teeth["faces"],
                   joint_ids=np.tile([head_joint, 0, 0, 0], (teeth_n, 1)), weights=G.weights32(one), morph_names=names,
                   morphs=teeth_morphs, name="teeth", colors=teeth["colors"], material="teeth"),
        G.SkinMesh(vertices=tongue_v, normals=R.vertex_normals(tongue_v, remap[tongue_f]), uv=None, faces=remap[tongue_f],
                   joint_ids=t_ids, weights=G.weights32(t_w), morph_names=names, morphs=tongue_morphs, name="tongue",
                   colors=tongue_rgb, material="tongue"),
    ]

    lash_colour = None
    if hair_mesh is not None and hair_mesh.colors is not None and len(hair_mesh.colors):
        # Softly tint lashes toward a dark version of the character's hair colour, clamped to natural lash darkness
        hc = np.median(hair_mesh.colors, axis=0)
        lash_colour = np.clip(0.28 * hc + 0.72 * E.LASH_RGB, 0.03, 0.22)
    lashes_mesh = E.lashes_mesh(V, carried, names, body_w, feats, placed, colour=lash_colour)
    if lashes_mesh is not None:
        inner.append(lashes_mesh)
        feed.log(f"3D curved eyelashes bound to the eyelid margins: {len(lashes_mesh.vertices)} vertices, {len(lashes_mesh.faces)} triangles, "
                 "following eyeBlink and every face shape.")

    brow_colour = None
    if hair_mesh is not None and hair_mesh.colors is not None and len(hair_mesh.colors):
        hc = np.median(hair_mesh.colors, axis=0)
        brow_colour = np.clip(0.55 * hc + 0.45 * E.BROW_RGB, 0.04, 0.42)
    brows_mesh = E.brows_mesh(V, F, carried, names, body_w, c.regions, feats,
                              albedo=albedo, uvs=c.uvs, face_uvs=c.face_uvs, colour=brow_colour,
                              drawn_surface=(drawn["P"], drawn["fine_faces"]) if fine is not None else None)
    if brows_mesh is not None:
        inner.append(brows_mesh)
        feed.log(f"3D curved 2-layer eyebrow hair cards bound to forehead brow ridge: {len(brows_mesh.vertices)} vertices, "
                 f"{len(brows_mesh.faces)} triangles, following every brow expression.")

    scalp_mesh = None
    if hair is not None and wear.scalp is not None:
        scalp_mesh = scalp_part(wear, hair_doc, V, body_w, names, carried, drawn if fine is not None else None)
        inner.append(scalp_mesh)
        feed.log(f"The scalp layer bound to the skin: each of its {len(scalp_mesh.vertices)} vertices takes the joints, weights and face "
                 "shapes of the skin vertex it lies over.")

    for part in inner:  # every part with the face shapes carries the correctives too (none of them moves it)
        part.morph_names = all_names
        part.morphs = np.concatenate([part.morphs, np.zeros((len(corr_names),) + part.morphs.shape[1:])])

    # clips
    clip_list, clip_metrics, hair_motion = [], {}, {}
    if p["clips"]:
        tries = len(C.ARMS) * (len(C.IDLE_ELBOWS) + len(C.SWINGS) * len(C.WALK_ELBOWS)) + len(C.STRIDES) + len(C.HEAD_RANGES)  # the most the search tries
        tried = [0]
        job.progress("Building the clips", 0, tries)
        w64 = w32.astype(np.float64)
        # the search runs on the base, as before the fine skin: the fine skin takes the base's weights (each of its vertices the
        # mean of two), and on its four times smaller triangles in the armpit and the groin it found folds "seen" at every arm
        # angle and stride it tried (the orc and the goblin walked with 0.16 of the leg instead of 0.34); the folds of the fine
        # skin in the poses chosen are what the `flips` gate counts, from the file
        if fine is None:
            s_v, s_f, s_ids, s_w = mesh.vertices, faces, ids, w64
        else:
            eyeballs = np.union1d(c.regions["eyeball_l"], c.regions["eyeball_r"])
            keep_b = ~np.isin(F, np.union1d(eyeballs, c.regions["tongue"])).any(axis=1)
            src_b, _, s_f = R.split(F[keep_b], np.asarray(c.face_uvs, np.int64)[keep_b])
            s_ids, s_wt = R.top_weights(body_w[src_b])
            s_v, s_w = V[src_b], G.weights32(s_wt).astype(np.float64)

        corr_s = corr_base[:, src_b] if fine is not None else corr_base[:, source]  # the correctives on the searched surface
        owner = R.holder(s_f, s_ids, s_w, len(joints.names))
        searched = R.Skinned(s_v, s_f, s_ids, s_w, len(joints.names))
        # the arms' skin (held at least half by arm bones) that does not touch the body at the bind: where it goes into the body
        # past a press, the arms back off as for a fold
        arm_joints = [k for k, n in enumerate(joints.names) if n.startswith(DF.ARM_BONES)]
        arm_rows = np.flatnonzero((s_w * np.isin(s_ids, arm_joints)).sum(axis=1) >= 0.5)
        arm_rows = arm_rows[DF.crossings(s_v, s_f, arm_rows) == 0]
        arm_owner = np.asarray(joints.names)[s_ids[np.arange(len(s_ids)), np.argmax(s_w, axis=1)]]

        stopped: set[str] = set()  # the joints whose folds sent the search on

        def folds(deltas: np.ndarray) -> list[str]:
            tried[0] += 1
            job.progress("Building the clips", tried[0], tries)
            look = np.unique(np.linspace(0, len(deltas) - 1, min(len(deltas), SEARCH_FRAMES)).round().astype(int))
            deltas = DF.spread_twist(joints, deltas[look])  # as the file plays them: the twist spread, the correctives driven
            driven = DF.weights_of(joints, deltas, rest_angles)
            for f, (d, wc) in enumerate(zip(deltas, driven)):  # the first frame that folds settles it
                skin_m = R.pose(joints, d)
                maps = searched.maps(skin_m)
                posed_v = searched.lbs(s_v + np.tensordot(wc, corr_s, axes=1) if wc.any() else s_v, maps)
                bad = searched.turned_over(posed_v, maps)
                if bad.any():  # only a fold seen from outside (skin alone hiding it), and more of it than a crease, sends the search on
                    bad = R.seen(posed_v, s_f, bad, searched.carried_normals(maps))
                    if 1e4 * 0.5 * float(searched.a0[bad].sum()) <= SEARCH_FOLD_CM2:
                        bad[:] = False
                if bad.any():
                    stopped.update(joints.names[k] for k in owner[bad])
                    return sorted({joints.names[k] for k in owner[bad]})
                if f % SEARCH_CROSS_EVERY == 0:
                    deep = DF.crossings(posed_v, s_f, arm_rows) > SEARCH_CROSS_MM / 1000
                    if deep.any():
                        stopped.update(f"{n} (into the body)" for n in arm_owner[arm_rows[deep]])
                        return sorted(set(arm_owner[arm_rows[deep]]))
            return []

        # the feet, the floor and the arms' clearance from the surface drawn (the fine skin when there is one: its soles stand on
        # the studio's floor and its flanks are what an arm must clear); the folds of the search on the base, as above
        clip_list, clip_metrics = C.build(joints, names, folds, skin=(mesh.vertices, ids, w64), contact=True)
        # every clip as the file plays it: the twist spread along the limbs, the correctives' weights keyed after the face shapes'
        played = []
        for k in clip_list:
            spread = DF.spread_twist(joints, k.deltas)
            played.append(C.Clip(k.name, k.times, spread, np.concatenate([k.morphs, DF.weights_of(joints, spread, rest_angles)], axis=1),
                                 k.offsets, k.extras))
        clip_list = played
        if stopped:
            feed.log("The arms' and the stride's search backed off for folds seen from outside at " + ", ".join(sorted(stopped)) + ".")
        job.progress("Building the clips", tries, tries)
        if hair_chains is not None and not hair_chains.chains:
            feed.log("Hair: no chains, every card rides the head in every clip.")
        elif hair_chains is not None:
            job.progress("Moving the hair in the clips", 0, 1)
            clip_list, hair_motion = C.hair(clip_list, joints, hair_chains, cards=hair_mesh, skin=(mesh.vertices, faces, ids, w64))
            job.progress("Moving the hair in the clips", 1, 1)
            feed.log("Hair: the chains' spring bones simulated against the head's motion in every clip; the tips swing from riding "
                     "the head by " + ", ".join(f"{k} {v['tipMm']:.0f} mm" for k, v in hair_motion.items())
                     + f" (the loops close within {max(v['loopDeg'] for v in hair_motion.values()):.1f}°).")
        feed.log("Clips: " + ", ".join(f"{k.name} ({len(k.times)} keys)" for k in clip_list) + ".")
        feed.log(f"Arms: idle {clip_metrics['idleArmDeg']:.0f}° from hanging (elbows {clip_metrics['idleElbowDeg']:.0f}°), walk "
                 f"{clip_metrics['walkArmDeg']:.0f}° swinging {clip_metrics['walkSwingDeg']:.0f}° (elbows {clip_metrics['walkElbowDeg']:.0f}°), "
                 f"step {clip_metrics['walkStride']:.2f} of the leg, head turn {clip_metrics['headTurnRange']:.2f} of its range: the most that four "
                 "weights skin without a fold seen from outside.")
        feed.log(f"Walk: {clip_metrics['walkCadence']:.2f} steps/s at {clip_metrics['walkSpeed']:.2f} m/s (the floor's speed, in the clip's "
                 "extras groundSpeed), in place.")

    job.progress("Writing character.glb", 0, 1)
    out = job.output("character.glb")
    extras = {"aistudioRig": {"schema": "aistudio.grow.rig/1", "carrier": c.name, "morphs": names,
                             "clips": [k.name for k in clip_list], "eyes": {"L": "eye_L", "R": "eye_R"}, "irisColor": colours["iris"],
                             "eyeColours": colours["used"], "mouth": {"teeth": "teeth", "tongue": "tongue"}}}
    if hair_mesh is not None:
        extras["aistudioRig"]["hair"] = {"node": "hair", "joints": list(joints.names[len(c.bones):]), "chains": len(hair_chains.chains),
                                        "source": "hair.cards.glb", "scalp": None if scalp_mesh is None else "scalp"}
    extras["aistudioRig"]["surface"] = "fine" if fine is not None else "base"
    rest_by = {(d.kind, s_): rest_angles[(d.kind, s_)] for d in DF.DRIVERS for s_ in "LR"}
    extras["aistudioRig"]["correctives"] = {  # how another runtime drives them (the file has no drivers)
        "rule": DF.CORRECTIVE_RULE,
        "shapes": [{"name": n, "kind": d.kind, "side": s_, "keyDeg": key,
                    "keysDeg": [round(rest_by[(d.kind, s_)], 3) if d.start is None else d.start] + list(d.keys)} for n, d, key, s_ in DF.corrective_names(joints)]}
    extras["aistudioRig"]["twist"] = {"rule": DF.TWIST_RULE, "chains": [
        {"parent": a, "segments": list(b), "end": e, "shares": list(sh)} for a, b, e, sh in DF.TWIST_CHAINS]}
    size = G.write(out, joints, mesh, eye_parts + socket_parts + tearline_parts + shade_parts, clip_list, albedo, eye_tex["l"], extras, hair_mesh, inner,
                   normal_map=skin_normal_img, sparse=True,
                   eye_texture_r=eye_tex["r"] if "seat" in colours else None, orm_map=skin_orm_img)
    job.progress("Writing character.glb", 1, 1)
    feed.log(f"character.glb: {size / 1e6:.1f} MB.")

    # the proof
    job.progress("Checking the file", 0, len(clip_list) + 2)
    issues = G.problems(out)
    try:
        import trimesh

        scene = trimesh.load(str(out), force="scene", process=False)
        if not scene.geometry:
            issues.append("trimesh reads no geometry from the file.")
    except Exception as error:  # noqa: BLE001 - any failure to read is the finding
        issues.append(f"trimesh cannot read the file ({error}).")
    loaded = G.read(out)
    if loaded.morph_names != all_names or [n.name for n in (loaded.gltf.nodes[j] for j in loaded.joints)] != list(joints.names):
        issues.append("The file's joint or shape names are not the rig's.")
    for issue in issues:
        feed.log(f"File problem: {issue}")
    job.progress("Checking the file", 1, len(clip_list) + 2)
    base0 = loaded.positions
    dense = np.zeros((len(drawn_v), len(joints.names)))  # the hair's joints, after the carrier's, weigh nothing on the skin
    dense[:, :len(c.bones)] = dense_skin
    bind_pose, worlds0, _ = G.pose_at(loaded, None, 0.0)
    eye_nodes = {loaded.gltf.nodes[i].name: i for i in loaded.rigid}
    if hair_mesh is not None and "hair" not in loaded.inner:
        issues.append("The hair is missing from the file.")
    hair_in = hair_mesh is not None and "hair" in loaded.inner
    deep: dict[str, int] = {}  # per clip, the most hair vertices deeper than HAIR_DEEP_MM inside the posed skin at a key looked at

    def hair_error(worlds: np.ndarray, skin_m: np.ndarray) -> float:
        """The file's hair against the rig's own skinning of it."""
        want = R.lbs(hair_mesh.vertices, hair_mesh.joint_ids, hair_mesh.weights.astype(np.float64), skin_m)
        return float(np.linalg.norm(G.pose_part(loaded, "hair", worlds, np.zeros(0)) - want, axis=1).max())

    def hair_deep(skin_v: np.ndarray, worlds: np.ndarray) -> int:
        from anatomy.grow import hair as H

        posed_hair = G.pose_part(loaded, "hair", worlds, np.zeros(0))
        return int((H.Solid(skin_v, faces).signed(posed_hair) < -HAIR_DEEP_MM / 1000).sum())

    scalp_in = scalp_mesh is not None and "scalp" in loaded.inner
    under: dict[str, float] = {}  # per clip (and the face shapes), the scalp layer's deepest vertex under the posed skin, mm

    def scalp_under(skin_v: np.ndarray, worlds: np.ndarray, weights: np.ndarray) -> float:
        from anatomy.grow import hair as H

        posed_scalp = G.pose_part(loaded, "scalp", worlds, np.pad(weights, (0, len(all_names) - len(weights))))  # the face shapes' weights
        return max(0.0, -1000.0 * float(H.Solid(skin_v, faces).signed(posed_scalp).min()))

    eye_error = max(float(np.linalg.norm(worlds0[eye_nodes[e.name], :3, 3] - e.centre)) for e in eye_parts)
    file_err = float(np.linalg.norm(bind_pose - drawn_v, axis=1).max())
    for part in inner:
        if part.name not in loaded.inner:
            issues.append(f"The {part.name} are missing from the file.")
    inner = [part for part in inner if part.name in loaded.inner]
    for part in inner:
        file_err = max(file_err, float(np.linalg.norm(G.pose_part(loaded, part.name, worlds0, np.zeros(len(names))) - part.vertices,
                                                      axis=1).max()))
    if hair_in:
        file_err = max(file_err, hair_error(worlds0, np.broadcast_to(np.eye(4), (len(joints.names), 4, 4))))
        deep["bind"] = hair_deep(bind_pose, worlds0)
    if scalp_in:
        under["bind"] = scalp_under(bind_pose, worlds0, np.zeros(len(names)))
        moving = np.abs(loaded.inner["scalp"]["morphs"]).max(axis=(1, 2)) > 0  # the face shapes that move the scalp
        worst_shape = 0.0
        for a in np.where(moving)[0]:
            wts = np.zeros(len(names))
            wts[a] = 1.0
            skin_a = R.lbs(base0 + loaded.morphs[a], loaded.joint_ids, loaded.weights, worlds0[loaded.joints] @ loaded.inverse_bind)
            worst_shape = max(worst_shape, scalp_under(skin_a, worlds0, wts))
        under["face shapes"] = worst_shape
    dense_err: dict[str, float] = {}
    flips: dict[str, int] = {}
    flip_area: dict[str, float] = {}  # per clip, the worst key's area of seen folds (m²)
    folds_all: dict[str, int] = {}
    keys_checked = 0
    A_face = len(names)  # the face shapes come first; a fold is judged against the rest with the face shapes alone (a corrective
    # is a move of the posed surface, its offset at the bind no shape the body has)
    skinned = R.Skinned(base0, faces, ids, w32.astype(np.float64), len(joints.names), dense,  # held once for every key
                        np.abs(loaded.morphs[:A_face]).max(axis=(0, 2)) > 0 if A_face else np.zeros(len(base0), bool))
    half_area = 0.5 * skinned.a0  # each rest triangle's area (m²)
    fold_areas: list[np.ndarray] = []  # the rest areas of every triangle any key turns over, seen or not
    for k, clip in enumerate(clip_list):
        times = G.key_times(loaded, clip.name)
        worst_dense, worst_flips, all_flips, worst_area = 0.0, 0, 0, 0.0
        looked = set(np.linspace(0, len(times) - 1, min(len(times), HAIR_KEYS)).round().astype(int).tolist())
        for key, t in enumerate(times):
            frame = int(np.argmin(np.abs(clip.times - t)))
            if abs(clip.times[frame] - t) > 1e-6:
                issues.append(f"The clip {clip.name} has a key at {t:.4f} s the rig did not make.")
                continue
            got, worlds_t, weights = G.pose_at(loaded, clip.name, float(t))
            skin_m = R.pose(joints, clip.deltas[frame])
            skin_m[:, :3, 3] += clip.root()[frame]  # the root joints' offset: every joint moves with it
            morphing = bool(np.any(clip.morphs[frame]))
            base = base0 + np.tensordot(clip.morphs[frame], loaded.morphs, axes=1) if morphing else base0
            maps = skinned.maps(skin_m)
            want = skinned.lbs(base, maps)
            if not np.all(np.isfinite(got)):
                issues.append(f"The clip {clip.name} gives NaN vertices at {t:.3f} s.")
                continue
            file_err = max(file_err, float(np.linalg.norm(got - want, axis=1).max()))
            for part in inner:
                want_p = R.lbs(part.vertices + np.tensordot(clip.morphs[frame], part.morphs, axes=1) if morphing else part.vertices,
                               part.joint_ids, part.weights.astype(np.float64), skin_m)
                file_err = max(file_err, float(np.linalg.norm(G.pose_part(loaded, part.name, worlds_t, weights) - want_p, axis=1).max()))
            if hair_in:
                file_err = max(file_err, hair_error(worlds_t, skin_m))
                if key in looked:
                    deep[clip.name] = max(deep.get(clip.name, 0), hair_deep(got, worlds_t))
            if scalp_in and key in looked:
                under[clip.name] = max(under.get(clip.name, 0.0), scalp_under(got, worlds_t, weights))
            worst_dense = max(worst_dense, skinned.dense_error(base, skin_m, maps))
            face_w = clip.morphs[frame][:A_face]
            rest_k = base0 + np.tensordot(face_w, loaded.morphs[:A_face], axes=1) if np.any(face_w) else None
            folded = skinned.turned_over(got, maps, rest_k)
            if folded.any():
                all_flips = max(all_flips, int(folded.sum()))
                fold_areas.append(half_area[folded])
                posed_eyes = [(pv @ worlds_t[n_, :3, :3].T + worlds_t[n_, :3, 3], pf) for n_, prims in loaded.rigid.items()
                              for pv, pf, _, m_, _ in prims if loaded.gltf.materials[m_].name not in ("eyeShade", "eyeTearline")]  # the shade and tearline hide nothing
                outward = skinned.carried_normals(maps, rest_k)
                seen_k = R.seen(got, faces, folded, outward, posed_eyes)
                worst_flips = max(worst_flips, int(seen_k.sum()))
                worst_area = max(worst_area, float(half_area[seen_k].sum()))
            keys_checked += 1
        dense_err[clip.name] = worst_dense
        flips[clip.name] = worst_flips
        flip_area[clip.name] = worst_area
        folds_all[clip.name] = all_flips
        job.progress("Checking the file", k + 2, len(clip_list) + 2)
    job.progress("Checking the file", len(clip_list) + 2, len(clip_list) + 2)

    # the range a person moves in (deform.POSES), from the file's own data: folds seen, crossings, girth at the bent joints, the
    # chest's side with the arms down and up, the twist along the limbs
    job.progress("Measuring the range of motion", 0, 1)
    started_r = time.monotonic()
    headish = np.zeros(N, bool)
    headish[np.concatenate([c.regions["head"], c.regions.get("neck", np.zeros(0, np.int64))])] = True
    body_rows = np.flatnonzero(~headish[pair].any(axis=1))
    hang = C.ARMS[0]  # the arms as low as the clips may hang them
    bent_hang = max(hang, clip_metrics.get("armFloorDeg", hang))  # the bent arms as far out as this body's clearance
    rom = DF.evaluate(joints, base0, faces, loaded.joint_ids, loaded.weights, dense, loaded.morphs[A_face:], body_rows, hang=hang,
                      bent_hang=bent_hang)
    feed.log(f"Range of motion measured in {time.monotonic() - started_r:.0f} s (arms hanging at {hang:.0f}°): "
             + "; ".join(f"{k} " + ", ".join(f"{m} {v:.2f}" for m, v in row.items() if m in DF.ROM_SHOWN) for k, row in rom.items()) + ".")
    job.progress("Measuring the range of motion", 1, 1)

    # numbers
    sum_err = float(np.abs(loaded.weights.sum(axis=1) - 1).max())
    lids_l, lids_r = placed["l"], placed["r"]
    lid_clear = np.inf  # every lid vertex, open and under every face shape at full weight, against the eye as the file places it
    for e, part in ((lids_l, eye_parts[0]), (lids_r, eye_parts[1])):
        rows = np.where(np.isin(pair, e.lids).all(axis=1))[0]
        centre = worlds0[eye_nodes[part.name], :3, 3]
        gaze = worlds0[eye_nodes[part.name], :3, 2]
        for offset in [np.zeros((len(rows), 3))] + [m[rows] for m in loaded.morphs]:
            lid_clear = min(lid_clear, float(E.clearance(loaded.positions[rows] + offset, centre, e.radius, e.bulge, gaze, e.limbus).min()))
    outside = sum(E.exposed(part.primitives[0][0] + part.centre, e, Vx, faces_x, Vx[e.rim])
                  for e, part in ((lids_l, eye_parts[0]), (lids_r, eye_parts[1])))
    mouth = RF.teeth_checks(Vx, carried_x, names, faces_x, regions_x, np.concatenate([teeth["vertices"], tongue_v]),
                            np.concatenate([teeth_morphs, tongue_morphs], axis=1),
                            np.concatenate([teeth["front"], np.zeros(len(tongue_v), bool)]), teeth["axes"][2])
    inside = RF.mouth_checks(Vx, carried_x, names, faces_x, teeth, teeth_morphs, tongue_v, tongue_morphs)
    sk = _skeleton_heads(skeleton, c.bones)
    skel_err = max((float(np.linalg.norm(posed.heads[c.bones.index(n)] - h)) for n, h in sk.items()
                    if not n.startswith("eye.")), default=None)

    _metric(metrics, "fineSurface", "Surface rigged: the fine skin (1) or the base (0)", 1 if fine is not None else 0, "", "rig")
    _metric(metrics, "joints", "Joints", len(joints.names), "", "rig")
    _metric(metrics, "vertices", "Skin vertices in the file", int(len(mesh.vertices)), "", "rig")
    _metric(metrics, "triangles", "Skin triangles", int(len(faces)), "", "rig")
    _metric(metrics, "morphs", "Face shapes", len(names), "", "face")
    _metric(metrics, "faceStretch", "Most stretched edge in a face shape", worst["stretch"], "×", "face")
    _metric(metrics, "faceStretchCarrier", "The carrier's own most stretched edge", worst["own"], "×", "face")
    _metric(metrics, "faceFlips", "Triangles turned over by the face shapes (all shapes)", worst["flips"], "", "face")
    _metric(metrics, "faceFlipsCarrier", "Triangles the carrier's own shapes turn over", worst["ownFlips"], "", "face")
    _metric(metrics, "faceUntangled", "Shapes whose new folds were smoothed out", len(untangled), "", "face")
    _metric(metrics, "faceHiddenFolds", "New folds in the shapes that nothing outside can see (all shapes)", hidden_folds, "", "face")
    for name, value in folds_all.items():
        _metric(metrics, f"folds_{name}", f"Triangles turned over, seen or not, {name} (worst key)", value, "", "clips")
    for e in (lids_l, lids_r):
        s = e.side.upper()
        _metric(metrics, f"eyeRadius{s}", f"Eye {s} radius", 1000 * e.radius, "mm", "eyes")
        _metric(metrics, f"eyeSink{s}", f"Eye {s} moved back to clear the lids", 1000 * e.sink, "mm", "eyes")
        _metric(metrics, f"eyeShrink{s}", f"Eye {s}: radius kept to clear the lids", e.shrink, "×", "eyes")
        _metric(metrics, f"eyeSeat{s}", f"Eye {s}: lid rim's mean distance from the globe", 1000 * e.seat, "mm", "eyes")
        _metric(metrics, f"eyeOpen{s}", f"Eye {s}: least lid clearance, open", 1000 * e.rest_clearance, "mm", "eyes")
    for side in "lr":
        s = side.upper()
        _metric(metrics, f"eyeSeen{s}", f"Eye {s}: share of its lid opening it is seen through", seen[side], "", "eyes")
        k = viewed[e.side]
        _metric(metrics, f"irisU{s}", f"Eye {s}: iris centre across its opening (share of the width)", k["iris"][0], "", "eyes")
        _metric(metrics, f"irisV{s}", f"Eye {s}: iris centre down its opening (share of the height)", k["iris"][1], "", "eyes")
        if "seat" in colours:
            du, dv = k["iris"][0] - colours["seat"][s][0], k["iris"][1] - colours["seat"][s][1]
            _metric(metrics, f"irisSeatOff{s}", f"Eye {s}: iris centre from the portrait's seat (share of the opening's width)",
                    float(np.hypot(du, dv * k["height"] / max(k["width"], 1e-9))), "", "eyes")
        _metric(metrics, f"whiteAbove{s}", f"Eye {s}: white over the iris (share of the opening's height)", k["white"][0], "", "eyes")
        _metric(metrics, f"whiteBelow{s}", f"Eye {s}: white under the iris (share of the opening's height)", k["white"][1], "", "eyes")
        if "white" in colours:
            _metric(metrics, f"whiteAbovePortrait{s}", "The portrait's white over the iris (share of the opening's height)", colours["white"][0], "", "eyes")
            _metric(metrics, f"whiteBelowPortrait{s}", "The portrait's white under the iris (share of the opening's height)", colours["white"][1], "", "eyes")
        _metric(metrics, f"irisCovered{s}", f"Eye {s}: share of the iris's width the lids hide", k["covered"], "", "eyes")
        h_rest, w_rest = E.opening_height(Vx, feats[f"eye_opening_{s}"])
        _metric(metrics, f"openingShare{s}", f"Eye {s}: the opening's height over its width", h_rest / max(w_rest, 1e-9), "", "eyes")
        if "shape" in colours:
            up_, low_ = colours["shape"][s]
            _metric(metrics, f"openingSharePortrait{s}", "The portrait's opening height over its width", float(up_[len(up_) // 2] + low_[len(low_) // 2]), "", "eyes")
        if s in blink_gap:
            _metric(metrics, f"blinkRest{s}", f"Eye {s}: the opening's height at rest", 1000 * blink_gap[s][0], "mm", "eyes")
            _metric(metrics, f"blinkShut{s}", f"Eye {s}: the opening's height with its blink at full weight", 1000 * blink_gap[s][2], "mm", "eyes")
            _metric(metrics, f"blinkCarried{s}", f"Eye {s}: the opening's height with the carrier's blink, before its margins were carried to the middle line", 1000 * blink_gap[s][1], "mm", "eyes")
        low, high = ("outer", "inner") if s == "R" else ("inner", "outer")
        _metric(metrics, f"cornerGap{low.capitalize()}{s}", f"Eye {s}: the {low} corner's gap to the white (lids' margin outside it)", 1000 * k["cornerGap"][0], "mm", "eyes")
        _metric(metrics, f"cornerGap{high.capitalize()}{s}", f"Eye {s}: the {high} corner's gap to the white (lids' margin outside it)", 1000 * k["cornerGap"][1], "mm", "eyes")
        _metric(metrics, f"cornerGapPlain{low.capitalize()}{s}", f"Eye {s}: the {low} corner's gap to a plain globe (before the white is lifted)", 1000 * k["cornerGapPlain"][0], "mm", "eyes")
        _metric(metrics, f"cornerGapPlain{high.capitalize()}{s}", f"Eye {s}: the {high} corner's gap to a plain globe (before the white is lifted)", 1000 * k["cornerGapPlain"][1], "mm", "eyes")
        _metric(metrics, f"eyeShadeDepth{s}", f"Eye {s}: the opening's depth the lids' shade fades over", E.SHADE_REACH * shaded[side]["depthDeg"],
                "°", "eyes")
    _metric(metrics, "lidConform", "Lids laid onto the eyes at rest, at most", 1000 * conformed, "mm", "eyes")
    _metric(metrics, "lidPush", "Lid vertices moved out onto the eyes by the shapes, at most", 1000 * pushed, "mm", "eyes")
    _metric(metrics, "irisLimbusDeg", "Iris edge from the gaze", limbus, "°", "eyes")
    _metric(metrics, "jawSize", "Jaw against the carrier's (the head's size)", jaw_size, "×", "mouth")
    _metric(metrics, "teethScale", "Teeth: share of a set that size that fits", teeth["scale"], "×", "mouth")
    _metric(metrics, "teethBackMm", "Teeth: set behind the lips' line", teeth["backMm"], "mm", "mouth")
    _metric(metrics, "teethFrontInAir", "Teeth: front teeth in the mouth's opening at rest", 100 * teeth["frontInAir"], "%", "mouth")
    _metric(metrics, "teethSeenRest", "Front teeth vertices seen from the front at rest", mouth["seenRest"], "", "mouth")
    if "seenOpen" in mouth:
        _metric(metrics, "teethSeenOpen", "Front teeth vertices seen from the front, jaw open", mouth["seenOpen"], "", "mouth")
    _metric(metrics, "lipGap", "Lips' lines apart at rest before the seal, at most", 1000 * seal["gapMax"], "mm", "mouth")
    _metric(metrics, "lipSealed", "Lips' lines sealed at rest", 100 * seal["sealed"], "%", "mouth")
    _metric(metrics, "lipSealMove", "The seal's largest move", 1000 * seal["moved"], "mm", "mouth")
    _metric(metrics, "shadeFront", "Sky the upper front teeth see, jaw open", 100 * shade["openFront"], "%", "mouth")
    _metric(metrics, "shadeMolars", "Sky the last molars see, jaw open", 100 * shade["openMolars"], "%", "mouth")
    _metric(metrics, "teethInViewRest", "Rays from the front and three quarters meeting a tooth at rest", inside["restSeen"], "", "mouth")
    _metric(metrics, "lowerSeenOpen", "Lower front teeth vertices seen from the front, jaw open", inside.get("lowerSeen"), "", "mouth")
    _metric(metrics, "chinVertices", "Chin vertices the lower teeth ride", int(len(chin)), "", "mouth")
    _metric(metrics, "tongueVertices", "Tongue vertices", int(len(tongue)), "", "mouth")
    _metric(metrics, "seconds", "Time", time.monotonic() - started, "s", "file")
    _metric(metrics, "eyeNodeMm", "Eye node against the placed eye centre", 1000 * eye_error, "mm", "file")
    _metric(metrics, "keysChecked", "Clip keys posed from the file", keys_checked, "", "file")
    _metric(metrics, "sizeMb", "File size", size / 1e6, "MB", "file")
    if fine is not None:
        _metric(metrics, "fineVertices", "Fine skin vertices", int(len(fine.vertices)), "", "fine")
        _metric(metrics, "fineTriangles", "Fine skin triangles", int(len(fine.faces)), "", "fine")
        _metric(metrics, "weightCutMean", "Weight the cut to four drops, mean", 100 * drawn["cut"]["mean"], "%", "fine")
        _metric(metrics, "weightCutMax", "Weight the cut to four drops, most", 100 * drawn["cut"]["max"], "%", "fine")
        _metric(metrics, "shapeVerticesMedian", "Vertices a face shape moves (median of the shapes)", drawn["moving"]["median"], "", "fine")
        _metric(metrics, "shapeVerticesMax", "Vertices a face shape moves (most)", drawn["moving"]["max"], "", "fine")
        _metric(metrics, "shapeOffFace", "Fine vertices away from the head and neck a face shape moves", drawn["moving"]["offHead"], "", "fine")
        _metric(metrics, "shapeOffFaceBase", "Base vertices away from the head and neck the base's shapes move", drawn["moving"]["offHeadBase"],
                "", "fine")
        _metric(metrics, "fineLidLift", "Fine lid vertices laid out onto the eyes, at most", 1000 * drawn["lidLift"], "mm", "fine")
        _metric(metrics, "seatedMovedMm", "Lids, lips and mouth: the fine skin from the base's own surface, rest and every shape",
                1000 * drawn["seatedMoved"], "mm", "fine")
        if skin_map is not None:
            _metric(metrics, "mapTiltMean", "Normal map: mean tilt kept", skin_map.info["tiltMeanDeg"], "°", "fine")
            _metric(metrics, "mapTiltP999", "Normal map: tilt kept, 99.9th percentile", skin_map.info["tiltP999Deg"], "°", "fine")
    for name, value in dense_err.items():
        _metric(metrics, f"dense_{name}", f"Four weights against dense, {name}", 1000 * value, "mm", "weights")
    _metric(metrics, "armReachCmCarrier", "The carrier's arm weight on the trunk: lowest 5% under the shoulder joint", weight_info["armReachCmBefore"],
            "cm", "weights")
    _metric(metrics, "armReachCm", "This body's arm weight on the trunk: lowest 5% under the shoulder joint", weight_info["armReachCm"], "cm",
            "weights")
    _metric(metrics, "fingerTakenBack", "Most weight a finger vertex took back from a neighbouring finger", 100 * weight_info["fingerMoved"], "%",
            "weights")
    _metric(metrics, "correctives", "Corrective shapes", len(corr_names), "", "deform")
    for name, row in corr_info.items():
        _metric(metrics, f"{name}Mm", f"Corrective {name[len(DF.CORR_PREFIX):]}: its largest move as posed", row["movedMm"], "mm", "deform")
    limits = {m: (c, lim) for _, m, c, lim, _ in DF.ROM_CHECKS}
    for pose_name, row in rom.items():
        for m, value in row.items():
            if m not in DF.ROM_LABELS:
                continue
            label = f"{pose_name}: {DF.ROM_LABELS[m][0]}"
            if pose_name in DF.DEEP_POSES and m in limits:  # the engine's known fault, shown here and not gated
                cmp_, lim = limits[m]
                label = (f"Deep bends, {pose_name}: {DF.ROM_LABELS[m][0]}, not gated (a clean result is "
                         f"{'under' if cmp_ == '<=' else 'over'} {lim:g} {DF.ROM_LABELS[m][1]})")
            _metric(metrics, f"rom_{pose_name}_{m}", label, value, DF.ROM_LABELS[m][1], "deform")
    for name, value in clip_metrics.items():
        _metric(metrics, name, C.LABELS[name][0], value, C.LABELS[name][1], "clips")
    _metric(metrics, "skeletonJoints", "Joints compared with skeleton.json", len(sk), "", "rig")
    if hair_mesh is not None:
        _metric(metrics, "hairCards", "Hair cards", int(hair_doc["cards"]), "", "hair")
        _metric(metrics, "hairFaces", "Hair triangles", int(len(hair_mesh.faces)), "", "hair")
        _metric(metrics, "hairChains", "Hair chains", len(hair_chains.chains), "", "hair")
        _metric(metrics, "hairJoints", "Hair joints", len(joints.names) - len(c.bones), "", "hair")
        _metric(metrics, "hairSpheres", "Collision spheres", len(hair_chains.radii), "", "hair")
        if scalp_mesh is not None:
            _metric(metrics, "scalpVertices", "Scalp layer vertices", int(len(scalp_mesh.vertices)), "", "hair")
            _metric(metrics, "scalpTriangles", "Scalp layer triangles", int(len(scalp_mesh.faces)), "", "hair")
        for name, value in under.items():
            _metric(metrics, f"scalpUnder_{name}", f"Scalp layer's deepest vertex under the skin, {name}", value, "mm", "hair")
        for name, value in hair_motion.items():
            _metric(metrics, f"hairTip_{name}", f"Hair tips' swing from riding the head, {name}", value["tipMm"], "mm", "hair")
            _metric(metrics, f"hairLoop_{name}", f"Hair's turn hidden where {name} loops", value["loopDeg"], "°", "hair")
        for name, value in deep.items():
            _metric(metrics, f"hairDeep_{name}", f"Hair vertices over {HAIR_DEEP_MM:g} mm inside the skin, {name} (worst key looked at)",
                    value, "", "hair")

    _gate(gates, "file", "The file reads cleanly (strict glTF checks and trimesh)", not issues, float(len(issues)), 0, "problems", "<=",
          "; ".join(issues[:4]) or "Accessors, bounds, alignment, weights, morphs and channels all check.")
    _gate(gates, "fileSkinning", "Skinning from the file's own data against the rig", 1000 * file_err <= FILE_ERROR_MM, 1000 * file_err,
          FILE_ERROR_MM, "mm", "<=", "Every key of every clip, morphs then skinning as glTF defines them.")
    _gate(gates, "weightsSum", "Weights sum to one", sum_err <= 1e-6, sum_err, 1e-6, "", "<=", "Per vertex, as stored (float32).")
    _gate(gates, "influences", "Influences per vertex within glTF's first set", True, float(R.TOP), 4, "", "<=",
          "JOINTS_0/WEIGHTS_0: what three.js reads.")
    total_flips = int(sum(flips.values()))
    total_area = 1e4 * float(sum(flip_area.values()))  # cm²
    _metric(metrics, "flipsSeen", "Triangles turned over in the test poses, seen from outside (worst key of each clip, summed)",
            total_flips, "", "clips")
    if fold_areas:
        _metric(metrics, "foldTriangleMm2", "Turned-over triangles' rest area, median", 1e6 * float(np.median(np.concatenate(fold_areas))),
                "mm²", "clips")
    _gate(gates, "flips", "Surface turned over in the test poses, seen from outside", total_area <= FLIPS_SEEN_CM2, total_area, FLIPS_SEEN_CM2,
          "cm²", "<=", (", ".join(f"{k} {1e4 * v:.2f} cm² ({flips[k]} triangles)" for k, v in flip_area.items() if v)
                        or "None in any key of any clip.")
          + " The rest area of the triangles turned over at the worst key of each clip, summed; a fold counts when a ray from it "
          "along its outside meets no skin and no eye.")
    _gate(gates, "faceShapes", "Face shapes fold nothing seen from outside that the carrier's own shapes do not", not over,
          float(len(over)), 0, "shapes", "<=", ("New folds seen: " + "; ".join(over[:4])) if over else
          "Every fold of a carried shape is where the carrier's own folds (closing lids, pressed lips) or tucked out of sight.")
    _gate(gates, "lids", "Lids stay outside the eyes, open and in every face shape", lid_clear >= 0, 1000 * lid_clear, 0, "mm", ">=",
          "From the file: every lid vertex at rest and with each shape at full weight against the globe and the cornea.")
    _gate(gates, "eyesInside", "Eyeballs inside the head, seen only through the lids", outside == 0, float(outside), 0, "vertices",
          "<=", "Globe vertices with no skin over them outside the lid opening.")
    least_seen = min(seen.values())
    _gate(gates, "eyesSeen", "Eyes seen through their lid openings", least_seen >= EYE_SEEN, least_seen, EYE_SEEN, "", ">=",
          "Rays along the gaze through the lid margin's loop that meet the eye before skin; less means the solved lids lie across "
          "the eye (the skin stage's lids), not open on it.")
    if skel_err is not None:
        _gate(gates, "skeleton", "Joints where skeleton.json put them", 1000 * skel_err <= SKELETON_MM, 1000 * skel_err, SKELETON_MM, "mm",
              "<=", "carrier.pose(fit) against the skeleton stage's report (the eyes are moved on purpose).")
    if hair_mesh is not None:
        through = max(deep.values(), default=0)
        _gate(gates, "hairThrough", "Hair stays out of the body in the test poses", through <= HAIR_THROUGH, float(through), HAIR_THROUGH,
              "vertices", "<=", f"Hair vertices more than {HAIR_DEEP_MM:g} mm inside the posed skin, at rest and at up to {HAIR_KEYS} "
              "keys of every clip, from the file.")
    if scalp_mesh is not None:
        deepest = max(under.values(), default=0.0)
        feed.log("The scalp layer against the posed skin, from the file: " + (
            "outside it at rest, at every key looked at and in every face shape that moves it." if deepest <= 0 else
            "under it by up to " + ", ".join(f"{v:.2f} mm ({k})" for k, v in under.items() if v > 0) + "."))
        _gate(gates, "scalpOut", "The scalp layer stays on the skin in the test poses and face shapes", deepest <= SCALP_UNDER_MM, deepest,
              SCALP_UNDER_MM, "mm", "<=", "The deepest scalp-layer vertex under the posed skin, from the file: at rest, at up to "
              f"{HAIR_KEYS} keys of every clip and with every face shape that moves it at full weight.")
    out_count = int(sum(mouth["outside"].values()))
    _gate(gates, "teethInside", "Teeth and tongue vertices outside the head, at rest and in the jaw shapes", out_count == 0,
          float(out_count), 0, "", "<=", ", ".join(f"{k} {v}" for k, v in mouth["outside"].items() if v) or
          "Every tooth and the tongue inside the head (the skin with the mouth closed across its opening) at rest and at full weight of "
          "every jaw shape.")
    if "seenOpen" in mouth:
        _gate(gates, "teethSeen", "Front teeth seen with the jaw open", mouth["seenOpen"] > 0, float(mouth["seenOpen"]), 1, "vertices",
              ">=", "With jawOpen at full weight a ray straight out of the face from a front tooth meets no skin: the open mouth shows them.")
    sealed_seen = inside["restSeen"] if seal["sealed"] >= 1.0 else 0
    _gate(gates, "lipsSealed", "No tooth seen between the lips at rest once they are sealed", sealed_seen == 0 and seal["turned"] == 0,
          float(sealed_seen + seal["turned"]), 0, "", "<=", f"{inside['restSeen']} rays from the front and three quarters meet a tooth "
          f"at rest, {seal['turned']} triangles the seal turned over (a mouth left open shows its teeth: sealed {100 * seal['sealed']:.0f}%).")
    if "upperSeen" in inside:
        _gate(gates, "upperTeethSeen", "Upper front teeth seen with the jaw open", inside["upperSeen"] > 0, float(inside["upperSeen"]), 1,
              "vertices", ">=", "With jawOpen at full weight a ray straight out of the face from an upper front crown meets no skin.")
        _gate(gates, "tongueLow", "The tongue's front under the lower incisors' edge with the jaw open", inside["tongueUnder"] >= 0,
              1000 * inside["tongueUnder"], 0, "mm", ">=", "A tongue over the lower teeth fills the opened mouth.")
    for name, comparison, limit, why in (C.CHECKS if clip_metrics else ()):
        _gate(gates, f"{name}{'Max' if comparison == '<=' else 'Min'}", C.LABELS[name][0], C.check(comparison, limit, clip_metrics[name]),
              clip_metrics[name], limit, C.LABELS[name][1], comparison, why)
    for gid, m, comparison, limit, why in DF.ROM_CHECKS:
        gated = {k: row for k, row in rom.items() if k in DF.GATED_POSES}  # the deep bends are reported above, not gated
        values = [row[m] for row in gated.values() if m in row and np.isfinite(row[m])]
        worst = (max(values) if comparison == "<=" else min(values)) if values else 0.0
        at = next((k for k, row in gated.items() if m in row and row[m] == worst), "")
        _gate(gates, gid, f"Range of motion: {DF.ROM_LABELS[m][0]}", C.check(comparison, limit, worst), worst, limit, DF.ROM_LABELS[m][1],
              comparison, f"Worst: {at}. {why}")
    _gate(gates, "size", "File size", size / 1e6 <= MAX_MB, size / 1e6, MAX_MB, "MB", "<=", "The viewer's budget.")
    job.output("rig.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=1))

    # the look, from the file's own data
    job.progress("Drawing the look", 0, 1)
    _look(job.output("look.png"), loaded, mesh, eye_tex, albedo, clip_list, np.where(np.isin(pair, c.regions["face"]).all(axis=1))[0], look, Part,
          gates, None if scalp_mesh is None else scalp_mesh.surface.base, None if lashes_mesh is None else lashes_mesh.surface.base,
          None if brows_mesh is None else brows_mesh.surface.base)
    job.progress("Drawing the look", 1, 1)
    failed = [g["label"] for g in gates if not g["ok"]]
    feed.log("Gates passed." if not failed else f"Failed: {', '.join(failed)}.")
    feed.flush()
    return {"joints": len(joints.names), "vertices": int(len(mesh.vertices)), "morphs": names, "clips": [k.name for k in clip_list],
            "sizeMb": round(size / 1e6, 2), "failed": failed, "seconds": round(time.monotonic() - started, 1)}


def _srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(linear, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


FACES = (("face, rest", {}, (0.0, 0.0, 1.0)),
         ("face, smile", {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}, (0.0, 0.0, 1.0)),
         ("face, jaw open", {"jawOpen": 0.8}, (0.0, 0.05, 1.0)),
         ("jaw open, three quarters", {"jawOpen": 0.8, "mouthSmileLeft": 0.3, "mouthSmileRight": 0.3}, (0.7, 0.05, 1.0)))


def _look(path, loaded, mesh, eye_tex, albedo, clip_list, face_rows, look, Part, gates, scalp_tex, lash_tex=None, brow_tex=None) -> None:
    """Two rows from the file's own data, each pose set apart in space: the body (rest front and side, the a-pose, a walk stride)
    and the face close up (at rest with the eyes open, smiling, the jaw open from the front and from three quarters, the teeth
    and tongue drawn in their own colours)."""
    from anatomy.grow import rig_glb as G
    from anatomy.grow.rig import lbs

    shape = {n: k for k, n in enumerate(loaded.morph_names)}
    uv = mesh.uv
    tiles: list[tuple] = []  # (label, skin vertices, node worlds, morph weights, view)

    def posed(clip, t, morphs=None):
        v, worlds, wts = G.pose_at(loaded, clip, t)
        if morphs:
            wts = np.zeros(len(loaded.morph_names))
            for n, x in morphs.items():
                if n in shape:
                    wts[shape[n]] = x
            base = loaded.positions + np.tensordot(wts, loaded.morphs, axes=1)
            v = lbs(base, loaded.joint_ids, loaded.weights, worlds[loaded.joints] @ loaded.inverse_bind)
        return v, worlds, wts

    clips = {k.name for k in clip_list}
    v, wd, wt = posed(None, 0.0)
    tiles.append(("rest, front", v, wd, wt, "front"))
    tiles.append(("rest, side", v, wd, wt, "side"))
    if "a-pose" in clips:
        tiles.append(("a-pose", *posed("a-pose", 0.0), "front"))
    if "walk" in clips:
        tiles.append(("walk stride", *posed("walk", 0.0), "stride"))
    for label, morphs, direction in FACES:
        tiles.append((label, *posed(None, 0.0, morphs), direction))

    parts, styles, focus, views = [], {}, {}, []
    skin_style = look.Style(color=(0.80, 0.63, 0.53))
    for k, (label, v, wd, wt, view) in enumerate(tiles):
        shift = np.array([3.0 * k, 0.0, -3.0 * k])
        name = f"skin{k}"
        parts.append(Part(name, v + shift, loaded.faces, uv=uv, face_uv=loaded.faces, texture=albedo))
        styles[name] = skin_style
        for part_name, part in loaded.inner.items():
            pv = G.pose_part(loaded, part_name, wd, wt)
            pname = f"{part_name}_{k}"
            if part_name == "scalp":  # its picture through its UVs, where it is opaque
                centre_uv = part["uv"][part["faces"]].mean(axis=1)
                opaque = look.sample(scalp_tex, centre_uv)[:, 3] >= 0.5
                parts.append(Part(pname, pv + shift, part["faces"][opaque], uv=part["uv"], face_uv=part["faces"][opaque],
                                  texture=scalp_tex[..., :3]))
                styles[pname] = look.Style(color=tuple(G.HAIR_RGB))
                continue
            if part_name == "lashes":
                if lash_tex is not None and part["uv"] is not None:
                    centre_uv = part["uv"][part["faces"]].mean(axis=1)
                    opaque = look.sample(lash_tex, centre_uv)[:, 3] >= 0.25
                    if opaque.any():
                        parts.append(Part(pname, pv + shift, part["faces"][opaque], uv=part["uv"], face_uv=part["faces"][opaque],
                                          texture=lash_tex[..., :3]))
                        styles[pname] = look.Style(color=(0.08, 0.06, 0.05))
                continue
            if part_name == "brows":
                if brow_tex is not None and part["uv"] is not None:
                    centre_uv = part["uv"][part["faces"]].mean(axis=1)
                    opaque = look.sample(brow_tex, centre_uv)[:, 3] >= 0.28
                    if opaque.any():
                        parts.append(Part(pname, pv + shift, part["faces"][opaque], uv=part["uv"], face_uv=part["faces"][opaque],
                                          texture=brow_tex[..., :3]))
                        styles[pname] = look.Style(color=(0.14, 0.10, 0.08))
                continue
            col = None if part["colors"] is None else _srgb(part["colors"][:, :3])
            parts.append(Part(pname, pv + shift, part["faces"], colors=col))
            styles[pname] = look.Style(color=(0.9, 0.88, 0.84))
        for node, prims in loaded.rigid.items():
            for j, (pv, pf, puv, mat, pcol) in enumerate(prims):
                world = wd[node]
                ev = pv @ world[:3, :3].T + world[:3, 3] + shift
                pname = f"{loaded.gltf.nodes[node].name}_{j}_{k}"
                if loaded.gltf.materials[mat].name in ("eyeShade", "eyeSocket", "eyeTearline"):
                    continue  # a shade per vertex the sheet cannot draw (its opacity is one per part)
                parts.append(Part(pname, ev, pf, uv=np.stack([puv[:, 0], 1 - puv[:, 1]], 1), face_uv=pf, texture=eye_tex["r" if pname.startswith("eye_R") else "l"]))
                styles[pname] = look.Style(color=(0.9, 0.9, 0.9))
        lo, hi = v.min(axis=0), v.max(axis=0)
        centre = 0.5 * (lo + hi) + shift
        half = 0.55 * float(np.max(hi - lo))
        if isinstance(view, tuple):  # a face close up
            fv = v[face_rows]
            flo, fhi = fv.min(axis=0), fv.max(axis=0)
            focus[label] = (0.5 * (flo + fhi) + shift, 0.58 * float(np.max(fhi - flo)), view)
        elif view == "stride":
            focus[label] = (centre, half, (1.0, 0.0, 0.25))
        else:
            focus[label] = (centre, half, look.DIRECTIONS[view])
        views.append(label)
    failed = [g["label"] for g in gates if not g["ok"]]
    title = "Rig: " + ("all gates pass" if not failed else "failed: " + "; ".join(failed))
    look.contact_sheet(parts, path, views=views, size=LOOK_SIZE, mode="color", styles=styles, focus=focus, title=title,
                       columns=min(len(views), 4))
