"""grow_hair: the hair the hair model drew put on the solved head, on the CPU (docs/grow.md, Hair; the method is anatomy/grow/hair.py,
the mass and the wisps anatomy/grow/hair_mass.py, the picture anatomy/grow/hair_picture.py, the look anatomy/grow/hair_look.py).

Inputs (flat names): `hair_rig.npz` (HairDeck's cards, chains and skinning in its own head frame), `head.glb` (HairDeck's hair on
its own head: the part `head_proxy` is the head its hair was drawn on), `skin.npz` (`vertices` on the carrier's topology, metres,
character frame), `fit.json` (read only through `carrier.pose`), `skeleton.json` (the fitted joints: the head joint is checked
against them), optionally `skin.fine.npz` (the skin stage's fine skin, the surface the rig draws: the mass, the wisps and the
chains are seated against it; the base skin without it), optionally `sculpt-hair.glb` (the hair solid the skin stage cut from the sculpt:
where the hair grows in front of the ears when there is no picture) and optionally `hair-picture.png` with `hair-picture.vision.json`
(the design's portrait with the hair on, which the hair model drew its cards from, and the vision service's reading of it: the eyes and
mouth place it over the character; without them its hair's outline against the cards' does). No params.

1. Registration: HairDeck's head onto the solved cranium (one scale and a translation; both heads upright facing +z).
2. The cards narrowed at both ends and made locks; every hanging lock given a chain to follow (the nearest chain, or one of its own
   from its centre line); seated: no card vertex inside the skin. The cards are the mass's evidence (its volume, its flow, its colours
   and its chains' skinning); none is written.
3. Where hair grows (the picture where it faces its camera, else the sculpt's hair in front of the ears, else the cards' roots; the
   bounds elsewhere), and the mass: the cards thickened and a cap over the scalp, cut to the picture's hair, closed, smoothed and kept
   off the skin and the body the clips sweep out (hair_mass.build), with the wisps along its free lower edge and the outer side of its
   curtains (hair_mass.wisps).
4. The chains, the skinning (a mass vertex takes the cards' near it, its chains' share by its height over the head: on the scalp it
   rides the head, hanging free of it it follows fully) and collision spheres for the head, the neck and the shoulders' top.
5. The scalp layer where hair grows (with its pictures); the mass's strands (the cards' direction), UVs and colours.
6. Measures (`hair.metrics.json`): what was always measured, and with a picture the hair's overlap with the picture's (front, intersection
   over union) and the hairline's distance from the picture's; the mass's holes, handles, triangles, crown lumps and vertices inside the skin.

Outputs: `hair.cards.glb` (the skinned mesh `hair`: the mass's vertices and triangles first, then the wisps', with smooth normals,
UVs, colours and one strand material; the mesh `scalp` riding `head`, blended; joints `head` and `hair_<c>_<k>`; character frame,
metres: a wearable on its own), `hair.rig.json` (the similarity, the head joint's bind matrix, the chains, the collision spheres, the
mass: its vertices and triangles at the start of `hair`; the gloss; the scalp: the skin vertex under each of its vertices, or null),
`hair.metrics.json` and `look.png`. Result {cards, chains, cardsOnChains, scale, residualMm, failed, seconds}.
"""
from __future__ import annotations

import json
import time
import types
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_hair"
SCHEMA = "aistudio.grow.hair/1"
STEPS = ("read", "register", "seat", "spheres", "scalp", "write", "measure", "look")
LOOK_SIZE = 384
SKELETON_MM = 1.0        # the head joint against skeleton.json's
# the cranium's RMS distance from HairDeck's head once placed: an ellipsoid on a real skull; the fixtures measured 3.4 and 3.7 mm
RESIDUAL_MM = 6.0
# where bare scalp is looked for: the front, the side and the back, from above, and three quarters from the front and a little above
BARE_VIEWS = (("front", (0.0, 0.0, 1.0)), ("side", (1.0, 0.0, 0.0)), ("back", (0.0, 0.0, -1.0)), ("top", (0.0, 1.0, 0.3)),
              ("threeQuarter", (0.7, 0.3, 0.8)))
SHARD_AREA = 1e-8        # m2 (0.01 mm2): a triangle with less area than this draws no pixel
SHARD_UV_AREA = 1e-12    # (the atlas shrinks every UV area: it is 1e-9 on the old tile) a triangle with less texture-coordinate area than this has no strand frame
HAIRLINE_RAGGED = 1.25   # the outline over its smoothed length: a real fault is a zig-zag of flames (1.45 and more)
HAIRLINE_PATCHES = 3     # bare patches the hair may enclose (a parting), none larger than ...
HAIRLINE_PATCH_MM2 = 200.0
HAIRLINE_HARD = 0.25     # the most of the outline where opaque hair meets the skin
FACE_COVER_MORE = 0.05   # the share of the face the hair may cover beyond the cards as the hair model drew them
ROOTS_OUTSIDE = 0.25     # the most cards that may root outside the footprint (the fixtures: 0.08 to 0.11)
BROW_ABOVE_EYES_M = 0.022    # without the picture's brow points the brows' top is this far over the eyes
BROW_MARGIN_M = 0.008       # the hairline over the forehead stays this far above the brows' top, between the eyes' outer corners (and a little past)
BROW_PAST_M = 0.03
PICTURE_FACING = 0.45    # the hair picture decides where hair grows on skin whose normal is this much toward the camera (the cosine)
HANG_FOLLOW = 0.99       # hair free of the head (HEAD_FREE_M from it) on a hanging lock follows its chain at least this much


def _metric(rows, id_, label, value, unit, group):
    rows.append({"id": id_, "label": label, "value": None if value is None or (isinstance(value, float) and not np.isfinite(value)) else
                 (round(float(value), 4) if isinstance(value, float) else value), "unit": unit, "group": group})


def _gate(rows, id_, label, ok, value, limit, unit, comparison, hint):
    rows.append({"id": id_, "label": label, "ok": bool(ok), "value": None if value is None or not np.isfinite(value) else round(float(value), 4),
                 "limit": limit, "unit": unit, "comparison": comparison, "hint": hint})


def run(job: Job) -> dict[str, Any]:
    from anatomy.grow import carrier, clips as C, hair as H, hair_look, hair_mass as M, hair_picture as HP, look, meshio, rig as R
    from anatomy.grow.errors import step

    started = time.monotonic()
    feed = Feed(job)
    if job.params:
        raise ValueError(f"grow_hair has no params; it was given {', '.join(sorted(job.params))}.")
    total = len(STEPS)
    metrics: list[dict] = []
    gates: list[dict] = []

    def say(name: str, label: str, done: float = 0.0) -> None:
        k = STEPS.index(name)
        feed.step(name, label, k + done, total)
        job.progress(label, k + done, total)

    say("read", "Reading the hair and the head")
    with step("Reading the hair model's files"):
        drawn = H.read_drawn(job.input("hair_rig.npz"))
        proxy = next((p for p in meshio.read_parts(job.input("head.glb")) if p.name == "head_proxy"), None)
        if proxy is None:
            raise ValueError("The hair model's head.glb has no part head_proxy (the head the hair was drawn on).")
    c = carrier.load()
    with np.load(job.input("skin.npz")) as data:
        V = np.asarray(data["vertices"], np.float64)
    if V.shape != (len(c.weights), 3) or not np.all(np.isfinite(V)):
        raise ValueError(f"The vertices of skin.npz must be ({len(c.weights)}, 3) finite numbers on the carrier's topology, not {V.shape}.")
    fit = json.loads(job.input("fit.json").read_text())
    skeleton = json.loads(job.input("skeleton.json").read_text())
    posed = carrier.pose(fit)
    fine = None
    if "skin.fine.npz" in job.inputs:
        from anatomy.grow import relief

        sk = c.regions["skin"]
        with np.load(job.input("skin.fine.npz")) as data:
            fine = relief.fine_from_npz(data, sk, V[sk])
    sculpt = None
    if "sculpt-hair.glb" in job.inputs:
        v_s, f_s, _ = meshio.read_mesh(job.input("sculpt-hair.glb"))
        sculpt = (v_s, f_s)
    cards = int(drawn.card.max()) + 1
    card_chain = np.array([drawn.chain[drawn.card == k].max() for k in range(cards)])
    on_chains = int((card_chain >= 0).sum())
    shine = hair_look.gloss(H.colours_along(drawn) if drawn.atlas is not None else None)
    feed.log(f"The hair model drew {cards} cards ({len(drawn.vertices)} vertices, {len(drawn.faces)} triangles) and "
             f"{len(drawn.chains)} chains; {on_chains} cards hang on a chain, the rest ride the head. "
             + ("Its colours are an atlas." if drawn.atlas is not None else "It gave no colours: the cards take one dark brown."))
    feed.log("The hair is seated against " + ("the fine skin (skin.fine.npz: the surface the rig draws, the base subdivided once "
             f"and laid on the sculpt's forms; {len(fine.faces)} triangles)." if fine is not None else
             "the base skin (skin.npz; no skin.fine.npz given)."))
    feed.log("The sculpt's hair is " + (f"given ({len(sculpt[1])} triangles): it says where the hairline runs in front of the ears "
                                         "(its hairstyle, tied back by the design, is not the character's)." if sculpt else
                                         "not given: the scalp where the cards root."))
    if shine["peak"] is not None:
        feed.log(f"The hair's gloss from the portrait (HairDeck's colours along the cards): its highlight {shine['peak']:.2f}× the "
                 f"hair's own colour, {100 * shine['wide']:.0f}% of the hair in it: roughness {shine['roughness']:.2f}, reflection "
                 f"{shine['specular']:.2f}.")

    # 1. the head
    say("register", "Placing the hair model's head on the solved head")
    with step("Placing the hair model's head on the solved head"):
        ids = H.cranium(V, c.regions)
        skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
        sim, reg = H.register(proxy.vertices, proxy.faces, V, skin_f, ids)
    head_i = c.bones.index("head")
    joints = R.joints(c.bones, c.parents, posed.matrices)
    head_bind = joints.bind[head_i]
    width_hd = float(np.ptp(proxy.vertices[:, 0]))
    feed.log(f"HairDeck's head: an ellipsoid {1000 * width_hd:.0f} mm wide ({H.SKULL_WIDTH:.2f} of its face width "
             f"{1000 * drawn.width:.0f} mm), its face's top at {np.round(1000 * drawn.anchor).astype(int).tolist()} mm. The solved "
             f"cranium (above the eyes, no ears): {reg['points']} vertices, {reg['craniumWidthMm']:.0f} mm wide.")
    feed.log(f"Start: scale {reg['startScale']:.3f} (the widths), the tops and the backs together. Registered in {reg['rounds']} "
             f"rounds: scale {sim.scale:.3f}, the cranium {reg['residualMm']:.1f} mm from the placed head (RMS; 90% within "
             f"{reg['p90Mm']:.1f} mm). Rotation none: both heads stand upright facing forward.")
    anchor = sim.apply(drawn.anchor)
    feed.log(f"HairDeck's face top lands at {np.round(1000 * anchor).astype(int).tolist()} mm, "
             f"{1000 * (anchor[1] - head_bind[1, 3]):.0f} mm above the carrier's head joint.")
    chains = [sim.apply(J) for J in drawn.chains]
    head = H.Head(V[np.intersect1d(c.regions["head"], c.regions["skin"])], V[np.setdiff1d(c.regions["skin"], c.regions["head"])])
    back = lambda P: ((np.asarray(P) - sim.translation) / sim.scale) @ sim.rotation  # noqa: E731  a placed point in HairDeck's frame
    placed = sim.apply(drawn.vertices)
    placed_drawn, drawn_faces = placed.copy(), drawn.faces.copy()  # the hair model's cards as placed: the face's reference
    matte, pic_info, brow = None, None, None
    if "hair-picture.png" in job.inputs:
        with step("Reading the hair picture"):
            matte, pic_info = _picture(job, c, posed, V, placed, drawn, HP)
        feed.log(pic_info["said"])
        brow = (pic_info["brow"] + BROW_MARGIN_M, abs(float(posed.heads[c.bones.index("eye.L")][0])) + BROW_PAST_M)
    if brow is None:   # without a picture the brows' top is the eyes' height plus the usual: the hairline still stays above it
        brow = (eyes_y(posed, c) + BROW_ABOVE_EYES_M + BROW_MARGIN_M, abs(float(posed.heads[c.bones.index("eye.L")][0])) + BROW_PAST_M)
    room = carrier.scalp_room()
    skin_ids = np.intersect1d(np.union1d(c.regions["head"], c.regions["neck"]), c.regions["skin"])
    line_f = skin_f[np.isin(skin_f, skin_ids).any(axis=1)]
    head_v = V[np.intersect1d(c.regions["head"], c.regions["skin"])]
    head_centre = 0.5 * (head_v.min(axis=0) + head_v.max(axis=0))
    solid = H.head_solid(V, c.faces, c.regions, fine)
    base_solid = solid if fine is None else H.head_solid(V, c.faces, c.regions)
    with step("Sweeping the body over the clips' poses"):
        sweep = H.swept_bodies(V, c, joints)
        arms, swept = H.sweep_union(sweep, joints, head)
        every = H.Union([solid] + swept.solids, [None] + swept.only)
    feed.log(f"The body is swept over the rig's own poses ({sweep['keys']} keys of the idle, the walk, the head-turn and the a-pose; the "
             f"idle hangs the arms {sweep['armDeg']:.0f}° from straight down, the lowest that clears the body in a front view is "
             f"{sweep['armFloorDeg']:.0f}°): hair carried with the chest must stay outside the body as the chest carries it, hair riding the "
             "head outside the body as the head sees it. Hair is seated outside the bind pose and these.")
    front_head = np.intersect1d(c.regions["head"], c.regions["skin"])
    front_head = front_head[V[front_head, 2] > float(V[c.regions["eye_l"], 2].mean()) - H.FACE_FRONT_M]  # the forehead, the temples and the cheeks too
    face_ids = np.unique(np.concatenate([c.regions[k] for k in ("face", "eye_l", "eye_r", "lips")] + [front_head]))
    face = H.Face(V[face_ids[np.isin(face_ids, c.regions["skin"])]])
    with step("Finding where the hair grows"):
        grows = _grows(V, skin_f, line_f, room, sculpt, placed, drawn, c.regions, solid, matte, brow)
    _say_grows(feed, grows, room)
    with step("Adding locks between the hanging locks that stand too far apart"):
        drawn, placed, locks = H.add_locks(drawn, placed, head, back, lambda P: grows["hairline"].signed(solid.nearest(P)[0]) > 0, face)
    feed.log(f"{locks['added']} locks added between {locks['pairs']} pairs of neighbouring hanging locks more than "
             f"{1000 * H.LOCK_GAP_M:.0f} mm apart, where hair grows (their cross-sections and colours the first's, no chain yet).")
    with step("Laying an under layer beneath the long hanging locks"):
        drawn, placed, under, n_under = H.under_layer(drawn, placed, head, lambda P: -solid.nearest(P)[1] / np.maximum(
            np.linalg.norm(solid.nearest(P)[1], axis=1, keepdims=True), 1e-20), back, face,
            lambda P: grows["hairline"].signed(solid.nearest(P)[0]) > 0)
    feed.log(f"{n_under} under-layer locks laid beneath the locks that hang {1000 * H.UNDER_LENGTH_M:.0f} mm or more free of the head: "
             f"copies {1000 * H.UNDER_DEPTH_M:.0f} mm nearer the skin and {H.UNDER_WIDEN:g} times wider (at most {1000 * H.UNDER_WIDE_M:.0f} "
             "mm), so the gaps between the locks above are covered.")
    wide = np.where(under[drawn.ring_card], H.UNDER_WIDE_M, H.CARD_WIDE_M)
    cards_v = H.min_size(H.flatten(H.taper(placed, drawn), drawn, wide=wide), drawn)  # made locks: the body is the hair's volume
    say("register", "Placing the hair model's head on the solved head", 1.0)

    # 2. chains, seating, the footprint and the body
    say("seat", "Chaining the hanging locks, seating the cards and building the hair's body")
    with step("Seating the cards outside the skin"):
        clear = np.maximum(np.where(head.share(cards_v) > 0.5, H.SWING_CLEARANCE_M, H.CLEARANCE_M),
                           np.where(H.over_the_body(cards_v, solid, head), H.NECK_CLEAR_M, 0.0))
        seated, seat = H.seat(cards_v, drawn.ring, drawn.ring_card, solid, clear)  # outside the bind pose's body first
        side = H.arm_sides(seated, drawn, arms, float(posed.heads[c.bones.index("upperarm01.L")][2]))
        seated, arm_fit = H.seat_arms(seated, drawn.ring, drawn.ring_card, arms, side)  # then out of the hanging arms, front or back
        seated, seat = H.seat(seated, drawn.ring, drawn.ring_card, every, clear)  # then outside them all, and the turned head's body
        moved_joints = 0
        for k, J in enumerate(chains):
            rest, n = H.seat_points(J[1:], every, np.where(H.over_the_body(J[1:], every, head), H.NECK_CLEAR_M, H.CLEARANCE_M))
            chains[k] = np.concatenate([J[:1], rest])
            moved_joints += n
    feed.log(f"Hair in the swept body: {arm_fit['insideBefore']} card vertices inside it after the first seating, "
             f"{arm_fit['insideAfter']} after being carried out along their side (front {int((side > 0).sum())} cards, behind "
             f"{int((side < 0).sum())}; {arm_fit['moved']} rings moved, at most {arm_fit['mostMovedMm']:.0f} mm).")
    with step("Giving the hanging locks a chain to follow"):  # from the cards as seated: a chain through the shoulders would not be theirs
        drawn, chains, given = H.give_chains(drawn, seated, chains, head, back)
    feed.log(f"{given['hanging']} cards hang free of the head (the tip {1000 * H.HANG_DROP_M:.0f} mm under the root, some of it "
             f"farther than {1000 * H.HEAD_FREE_M:.0f} mm from the head's skin), {given['hanging'] - given['needed']} of them on "
             f"{given['hairdeck']} of HairDeck's own chains; {given['needed']} had none: {given['bound']} follow the nearest chain "
             f"(their hanging rings within {1000 * H.BIND_M:.0f} mm of it), {given['made']} got a chain of their own from their "
             f"centre line (joints {1000 * H.JOINT_M:.0f} mm apart). {len(chains)} chains in all.")
    caps = H.inner_caps(drawn)
    card_f, turned = H.outward(seated, drawn.faces[~caps], drawn)
    body_v, body_f, built, dropped = np.zeros((0, 3)), np.zeros((0, 3), np.int64), None, 0
    sh_l = posed.heads[c.bones.index("upperarm01.L")]
    sh_r = posed.heads[c.bones.index("upperarm01.R")]
    shoulder = (float(max(abs(sh_l[0]), abs(sh_r[0]))), float(0.5 * (sh_l[1] + sh_r[1])))
    with step("Building the hair's mass"):
        body_v, body_f, built = M.build((seated, card_f), solid, every, grows["hairline"], head, face, matte, shoulder=shoulder)
    if len(body_f):
        feed.log(f"The hair's mass: the cards thickened {2000 * M.SPLAT_M:.0f} mm and a cap {1000 * M.CAP_M:.0f} mm thick over the scalp where hair "
                 f"grows (thinning to nothing across {1000 * M.RAMP_M:.0f} mm inside the hairline), "
                 + (f"cut to the hair picture ({built['cut']} cells outside its hair seen from the front taken away, {built['filled']} columns "
                    f"it shows hair in and the cards leave empty filled ({built.get('need')} wanted, {built.get('behind')} as a layer over the skin) from the nearest cards' depth), " if matte is not None else
                    "the face's front left empty (no hair picture), ")
                 + f"closed by {1000 * M.CLOSE_M:.1f} mm (locks within {2000 * M.CLOSE_M:.0f} mm merge, wider gaps stay open), smoothed, kept "
                 f"{1000 * M.BODY_GAP_M:.1f} mm off the scalp, {1000 * M.SWING_CLEAR_M:.0f} mm off the rest of the head's skin, "
                 f"{1000 * M.NECK_CLEAR_M:.0f} mm off the neck and the shoulders and {1000 * M.BODY_CLEAR_M:.0f} mm off the body the clips sweep out: "
                 f"{built['triangles']} triangles, {built['volumeL']:.2f} L, {built['pieces']} piece(s), {built['handles']} handles, "
                 f"{built['open']} open edges, {built['pushed']} vertices pushed off the skin ({built['cells'] / 1e6:.1f} million cells).")
    else:
        raise ValueError("The hair model's cards leave no mass (nothing of them stands off the skin where hair grows): there is no hair to fit.")
    cards_left = int(np.unique(drawn.card).size)
    card_chain = np.full(int(drawn.card.max()) + 1, -1)
    np.maximum.at(card_chain, drawn.card, drawn.chain)
    feed.log(f"Card vertices inside the skin: {100 * seat['insideBefore']:.1f}% as placed, {100 * seat['insideAfter']:.2f}% after "
             f"seating ({seat['movedRings']} rings moved in {seat['rounds']} rounds, at most {seat['mostMovedMm']:.1f} mm, "
             f"{seat['forcedVertices']} vertices pushed on their own at the end); {moved_joints} chain joints moved out of the skin.")
    feed.log(f"Cards cleaned: the {int(caps.sum())} triangles HairDeck closes every ring with inside its tubes dropped "
             f"({len(card_f)} of {len(drawn.faces)} left, each card still closed at its root and its tip; {turned} cards wound inside out "
             f"turned to face out); the roots narrowed to "
             f"{100 * H.TAPER_ROOT:.0f}% of their drawn width and thickness, full {1000 * H.TAPER_M:.0f} mm along each card; "
             f"made locks no thicker than {1000 * H.CARD_THICK_M:.0f} mm and no wider than {1000 * H.CARD_WIDE_M:.0f} mm.")
    roots = H.root_heights(solid, seated, drawn.roots)
    lift = H.ROOT_LIFT * drawn.width * sim.scale
    feed.log(f"Card roots over the skin: median {1000 * np.median(roots):.1f} mm (HairDeck's own sit {1000 * lift:.1f} mm over its "
             f"head), {int((roots > 3 * lift).sum())} of {cards_left} more than {1000 * 3 * lift:.0f} mm off it.")
    # how each vertex follows its chains: by its height over the head
    followed = H.follow_head(drawn, seated, head)

    # 3. spheres and joints
    say("spheres", "Measuring the head's collision spheres")
    with step("Measuring the head's collision spheres"):
        named = set(H.SPHERE_JOINTS) | set(H.BODY_SPHERE_JOINTS)
        heads = {n: posed.heads[c.bones.index(n)] for n in named}
        tails = {n: posed.tails[c.bones.index(n)] for n in named}
        targets = H.sphere_targets(V, c.regions, heads, np.concatenate([seated, body_v]))
        spheres = H.spheres(solid, V, targets, heads, tails)
        coverage = H.sphere_coverage(V, targets, spheres)
        swinging = np.concatenate([seated[followed.weight > 0.5]] + [J[1:] for J in chains])
        below = H.swing_targets(V, c.regions, heads, swinging)
        body_spheres = H.spheres(solid, V, below, heads, tails, H.BODY_SPHERE_JOINTS, H.MAX_BODY_SPHERES)
        body_coverage = H.sphere_coverage(V, below, body_spheres)
        spheres = spheres + body_spheres
    feed.log(f"{len(spheres)} collision spheres (" + ", ".join(f"{s['joint']} {1000 * s['radius']:.0f} mm" for s in spheres)
             + f"); {100 * coverage:.0f}% of the skin the hair comes within {1000 * H.SPHERE_HAIR_M:.0f} mm of ({len(targets)} vertices) "
             f"lies within {1000 * H.SPHERE_REACH_M:.0f} mm of one; {len(body_spheres)} more for the body the chains hang over (the "
             f"upper back, the shoulders, the chest's top within {1000 * H.SWING_M:.0f} mm of what swings: {len(below)} vertices, "
             f"{100 * body_coverage:.0f}% within reach of one).")
    names = ["head"] + H.joint_names(chains)
    parents = [-1]
    for ci, J in enumerate(chains):
        for k in range(len(J) - 1):
            parents.append(0 if k == 0 else len(parents) - 1)
    bind = np.concatenate([head_bind[None], H.bind_matrices(chains)])
    ids_w, w = H.weights(followed)
    colours = hair_look.as_drawn(hair_look.delit(H.colours_along(drawn)))
    colours = colours * np.where(under[drawn.card], H.UNDER_SHADE, 1.0)[:, None]  # the under layer a little darker: depth under the locks above
    centre_r = H.ring_centres(seated, drawn.ring)
    tangent = np.gradient(centre_r, axis=0)
    first = np.r_[True, drawn.ring_card[1:] != drawn.ring_card[:-1]]
    last = np.r_[drawn.ring_card[1:] != drawn.ring_card[:-1], True]
    tangent[first] = (centre_r[np.minimum(np.where(first)[0] + 1, len(centre_r) - 1)] - centre_r[first])
    tangent[last] = centre_r[last] - centre_r[np.maximum(np.where(last)[0] - 1, 0)]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    ring_colour = colours[::4]

    # 4. the scalp layer
    say("scalp", "Laying the hair's roots on the scalp")
    with step("Laying the hair's roots on the scalp"):
        foot = grows["foot"]
        sample = (solid.signed(centre_r) <= H.NEAR_SCALP_M) | first
        layer, made, layer_out = None, None, np.zeros(0)
        if foot.any():
            layer, made = H.scalp_layer(V, c.faces, c.face_uvs, c.uvs, skin_f, foot, room, grows["hairline"], centre_r[sample],
                                        tangent[sample], ring_colour[sample])
            layer_out = base_solid.signed(layer.vertices)  # on the base skin: the rig lays it on the fine skin itself
            if (layer_out < 0).any():  # a vertex the lift carried across a crease: out, to where the layer's edge lies
                import dataclasses

                moved = layer.vertices.copy()
                for _ in range(3):  # along the skin's normal to the edge's lift (a few tens of micrometres at the worst)
                    need, vec = H._push(base_solid, moved, H.EDGE_LIFT_M)
                    moved[need > 1e-6] += vec[need > 1e-6]
                layer = dataclasses.replace(layer, vertices=moved)
                layer_out = base_solid.signed(moved)
    if layer is None:
        feed.log("Nowhere on the scalp does hair grow (no skin under the sculpt's hair or near the cards' roots): no scalp layer.")
    else:
        feed.log(f"The scalp layer: {made['triangles']} of the skin's triangles ({made['core']} where hair grows, the rest the "
                 f"hairline's fade), {made['vertices']} vertices lifted {1000 * H.LIFT_M:.1f} mm off the skin ({1000 * H.EDGE_LIFT_M:.1f} mm "
                 f"at its outer edge; the nearest {1000 * layer_out.min():.2f} mm outside it), its pictures {made['texture'][0]}×"
                 f"{made['texture'][1]} at {made['texelMm']:.2f} mm a texel, the strands combed along the {int(sample.sum())} card rings "
                 f"within {1000 * H.NEAR_SCALP_M:.0f} mm of the scalp and the roots, in their colour; the hairline fades from "
                 f"{1000 * H.FADE_IN_M:.0f} mm inside where hair grows to {1000 * H.FADE_OUT_M:.1f} mm outside it, along the skin.")

    # the mass's strands, colours, UVs and skinning, and the wisps
    hair_v, hair_f, hair_uv, hair_rgb = np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2)), np.zeros((0, 3))
    hair_ids, hair_w, hair_n = np.zeros((0, 4), np.int64), np.zeros((0, 4)), np.zeros((0, 3))
    body_out, grooved, body_n_tri, surf_n, surf_v_n, surf_f_n, wisp_n, wisp_v_n = np.zeros(0), 0.0, 0, 0, 0, 0, 0, 0
    if len(body_f):
        with step("Combing and skinning the hair's mass"):
            from scipy.spatial import cKDTree

            body_n = H.body_normals(body_v, body_f, solid)
            card_dir, body_rgb = H.field(body_v, body_f, np.arange(len(body_v)), body_n, centre_r, tangent, ring_colour)
            sample = np.random.default_rng(0).permutation(len(body_v))[:4000]
            pole = H.crown(np.concatenate([body_v[sample], centre_r]), np.concatenate([card_dir[sample], tangent]),
                           np.r_[np.full(len(sample), 1.0 / len(sample)), np.full(len(centre_r), 1.0 / len(centre_r))], head_centre)
            src, body_uvf, body_uv = H.body_uv(body_v, body_f, card_dir, head_centre, pole)
            body_out = solid.signed(body_v)
            b_ids, b_w = H.body_weights(body_v, body_f, seated, ids_w, w, len(names), head.share(body_v))
            near_d, near_i = cKDTree(centre_r).query(body_v, k=min(6, len(centre_r)))
            near_d, near_i = near_d.reshape(len(body_v), -1), near_i.reshape(len(body_v), -1)
            wt = 1.0 / (near_d + H.FIELD_SOFT_M) ** 2
            flow3 = np.einsum("nk,nkj->nj", wt, tangent[near_i]) / wt.sum(axis=1, keepdims=True)
            flow3 /= np.maximum(np.linalg.norm(flow3, axis=1, keepdims=True), 1e-12)
        chained = float((b_w * (b_ids > 0)).sum(axis=1).mean())
        feed.log(f"The mass's strands run along the cards' own direction (the nearest cards' tangents, root to tip, spread smoothly over it; "
                 f"the hair's crown {np.degrees(np.arcsin(np.clip(pole[1], -1, 1))):.0f}° up, {np.degrees(np.arctan2(pole[0], pole[2])):.0f}° "
                 f"round from the face); its UVs follow them ({len(src) - len(body_v)} vertices split along the meridian behind the head); its "
                 f"colours the cards' near each place; skinned as the cards near it are (on average {100 * chained:.0f}% on the chains), riding "
                 "the head on the scalp.")
        with step("Layering outer strand cards over the mass"):
            locks_surf = M.surface_locks(seated, card_f, drawn, under, (body_v, body_f), solid, every, face, matte=matte)
            surf_n = locks_surf["count"]
            surf_v_n = len(locks_surf["vertices"])
            surf_f_n = len(locks_surf["faces"])
            if surf_n:
                surf_strand = types.SimpleNamespace(ring=locks_surf["ring"], ring_card=locks_surf["ring_card"], card=locks_surf["card"])
                surf_uv = H.strand_uv(locks_surf["vertices"], surf_strand, np.zeros(surf_n, bool))
                surf_src = locks_surf["source"]
                surf_rgb = colours[surf_src]
                at_s = cKDTree(body_v).query(locks_surf["vertices"])[1]
                surf_ids, surf_w = b_ids[at_s].copy(), b_w[at_s].copy()
                # Drop rigid head weight smoothly on hanging outer strand cards as they descend past jaw/neck
                s_max_head = np.clip(1.0 - head.share(locks_surf["vertices"]), 0.0, 1.0)
                s_is_head = surf_ids == 0
                s_is_chain = (surf_ids > 0) & (surf_w > 0)
                s_has_chain = s_is_chain.any(axis=1)
                s_head_w = (surf_w * s_is_head).sum(axis=1)
                s_new_head = np.where(s_has_chain, np.minimum(s_head_w, s_max_head), s_head_w)
                s_chain_sum = (surf_w * s_is_chain).sum(axis=1)
                s_adj = s_has_chain & (s_new_head < s_head_w - 1e-6) & (s_chain_sum > 1e-9)
                if s_adj.any():
                    s_sh = np.where(s_head_w > 1e-9, s_new_head / np.maximum(s_head_w, 1e-9), 0.0)
                    s_sc = (1.0 - s_new_head) / np.maximum(s_chain_sum, 1e-9)
                    surf_w[s_adj] = np.where(
                        s_is_head[s_adj], surf_w[s_adj] * s_sh[s_adj, None],
                        np.where(s_is_chain[s_adj], surf_w[s_adj] * s_sc[s_adj, None], surf_w[s_adj]),
                    )
                surf_w = np.clip(surf_w, 0.0, 1.0)
                s_tot = surf_w.sum(axis=1, keepdims=True)
                s_bad = (s_tot[:, 0] <= 1e-9) | ~np.all(np.isfinite(surf_w), axis=1)
                if s_bad.any():
                    surf_ids[s_bad] = 0
                    surf_w[s_bad] = [1.0, 0.0, 0.0, 0.0]
                    s_tot = surf_w.sum(axis=1, keepdims=True)
                surf_w /= s_tot
                surf_nrm = H.smooth_normals((body_v, body_f), locks_surf["vertices"])
        feed.log(f"{surf_n} outer strand cards ({surf_v_n // 4} rings) layered over the mass for alpha-feathered lock breakup.")
        with step("Laying the wisps"):
            ear_y = float(posed.heads[c.bones.index("eye.L")][1]) - M.EAR_BELOW_EYES_M
            wis = M.wisps((body_v, body_f), flow3, solid, every, ear_y, face, matte=matte)
            wisp_n = wis["count"]
            wisp_v_n = len(wis["vertices"])
            if wisp_n:
                at = cKDTree(body_v).query(wis["vertices"])[1]
                strand = types.SimpleNamespace(ring=wis["ring"], ring_card=wis["ring_card"], card=wis["card"])
                wisp_uv = H.strand_uv(wis["vertices"], strand, np.zeros(wisp_n, bool))
                wisp_rgb = body_rgb[at]
                wisp_ids = b_ids[wis["root"]][wis["card"]].copy()
                wisp_w = b_w[wis["root"]][wis["card"]].copy()
                # Wisps hanging down past the jaw/neck must drop rigid head weight as they descend (head.share is the chain share: 1 = free of head)
                max_head = np.clip(1.0 - head.share(wis["vertices"]), 0.0, 1.0)
                is_head = wisp_ids == 0
                is_chain = (wisp_ids > 0) & (wisp_w > 0)
                has_chain = is_chain.any(axis=1)
                head_w = (wisp_w * is_head).sum(axis=1)
                new_head = np.where(has_chain, np.minimum(head_w, max_head), head_w)
                chain_sum = (wisp_w * is_chain).sum(axis=1)
                need_adj = has_chain & (new_head < head_w - 1e-6) & (chain_sum > 1e-9)
                if need_adj.any():
                    scale_h = np.where(head_w > 1e-9, new_head / np.maximum(head_w, 1e-9), 0.0)
                    scale_c = (1.0 - new_head) / np.maximum(chain_sum, 1e-9)
                    wisp_w[need_adj] = np.where(
                        is_head[need_adj], wisp_w[need_adj] * scale_h[need_adj, None],
                        np.where(is_chain[need_adj], wisp_w[need_adj] * scale_c[need_adj, None], wisp_w[need_adj]),
                    )
                wisp_w = np.clip(wisp_w, 0.0, 1.0)
                w_tot = wisp_w.sum(axis=1, keepdims=True)
                w_bad = (w_tot[:, 0] <= 1e-9) | ~np.all(np.isfinite(wisp_w), axis=1)
                if w_bad.any():
                    wisp_ids[w_bad] = 0
                    wisp_w[w_bad] = [1.0, 0.0, 0.0, 0.0]
                    w_tot = wisp_w.sum(axis=1, keepdims=True)
                wisp_w /= w_tot
                wisp_nrm = H.smooth_normals((body_v, body_f), wis["vertices"])
        feed.log(f"{wisp_n} wisps ({wisp_v_n // 4} rings): alpha strands {1000 * M.WISP_MIN_M:.0f} to {1000 * M.WISP_MAX_M:.0f} mm long rooted "
                 f"{1000 * M.WISP_ROOT_M:.0f} mm inside the mass along its free lower edge and the outer side of its curtains, running with the "
                 "strands, each on its root's chain.")
        # the colour: the picture's hair mean (else the cards') is the albedo; the mass is drawn from the atlas' opaque block, whose brightness
        # is not the whole atlas' mean the file's colours are divided by, so its colours are scaled by the one over the other
        lin = hair_look._linear
        cards_de = None
        if pic_info is not None:
            # the albedo that draws as the picture's hair does under the studio's light (as_drawn: the light and the sheen draw a colour about
            # twice as saturated as its albedo, a little lighter), not the picture's own colour: that drew Emi's dark brown as a light chestnut
            target = hair_look.as_drawn(np.asarray(pic_info["colour"])[None])[0]
            cards_de = HP.lab_distance(hair_look._srgb(lin(body_rgb).mean(axis=0)), pic_info["colour"])
            gain = np.clip(lin(target) / np.maximum(lin(body_rgb).mean(axis=0), 1e-6), 0.2, 5.0)
            body_rgb = hair_look._srgb(lin(body_rgb) * gain)
            if surf_n:
                surf_rgb = hair_look._srgb(lin(surf_rgb) * gain)
            if wisp_n:
                wisp_rgb = hair_look._srgb(lin(wisp_rgb) * gain)
        albedo = hair_look._srgb(lin(body_rgb).mean(axis=0))
        colour_de = HP.lab_distance(albedo, target) if pic_info is not None else None
        tile_fix = hair_look.strand_atlas()[2] / hair_look.opaque_mean()
        # Deepen and recess the inner anti-baldness core cleanly underneath the outer silky HairDeck cards so it never pokes through
        core_depth = 0.50 if surf_n else 1.0
        body_drawn = hair_look._srgb(lin(body_rgb) * tile_fix * core_depth)
        body_draw_v = body_v
        if surf_n >= 16:
            skin_c = solid.signed(body_v)
            every_c = every.signed(body_v)
            safe_margin = np.minimum(skin_c - M.BODY_GAP_M - 0.0020, every_c - M.BODY_CLEAR_M - 0.0020)
            pull = np.clip(safe_margin, 0.0, 0.0036) * np.clip((skin_c - 0.004) / 0.010, 0.0, 1.0)
            cand = body_v - body_n * pull[:, None]
            # Never flip any triangle of the inner core during recession
            n0 = np.cross(body_v[body_f[:, 1]] - body_v[body_f[:, 0]], body_v[body_f[:, 2]] - body_v[body_f[:, 0]])
            n1 = np.cross(cand[body_f[:, 1]] - cand[body_f[:, 0]], cand[body_f[:, 2]] - cand[body_f[:, 0]])
            flipped_f = np.einsum("ij,ij->i", n0, n1) <= 0
            if flipped_f.any():
                pull[np.unique(body_f[flipped_f])] = 0.0
                cand = body_v - body_n * pull[:, None]
            body_draw_v = cand
            body_out = solid.signed(body_draw_v)
            # Re-cap recessed inner core skinning against its final distance from the skull with Lipschitz-smooth edge transitions
            share_re = head.share(body_draw_v).copy()
            e0, e1 = body_f[:, [0, 1, 2]].ravel(), body_f[:, [1, 2, 0]].ravel()
            for _ in range(4):
                np.minimum.at(share_re, e0, share_re[e1] + 0.35)
                np.minimum.at(share_re, e1, share_re[e0] + 0.35)
            b_ids, b_w = H.limit_chains(b_ids, b_w, share_re)
        off_surf = len(src)
        off_wisp = off_surf + surf_v_n
        hair_v = np.concatenate([body_draw_v[src]] + ([locks_surf["vertices"]] if surf_n else []) + ([wis["vertices"]] if wisp_n else []))
        hair_f = np.concatenate([body_uvf] + ([locks_surf["faces"] + off_surf] if surf_n else []) + ([wis["faces"] + off_wisp] if wisp_n else []))
        hair_uv = np.concatenate([H.body_strand_uv(body_uv)] + ([surf_uv] if surf_n else []) + ([wisp_uv] if wisp_n else []))
        hair_rgb = np.concatenate([body_drawn[src]] + ([surf_rgb] if surf_n else []) + ([wisp_rgb] if wisp_n else []))
        hair_ids = np.concatenate([b_ids[src]] + ([surf_ids] if surf_n else []) + ([wisp_ids] if wisp_n else []))
        hair_w = np.concatenate([b_w[src]] + ([surf_w] if surf_n else []) + ([wisp_w] if wisp_n else []))
        hair_n = np.concatenate([body_n[src]] + ([surf_nrm] if surf_n else []) + ([wisp_nrm] if wisp_n else []))
        body_n_tri = len(body_uvf)

    # 5. the files
    say("write", "Writing the hair")
    extras = {"aistudioHair": {"schema": SCHEMA, "head": "head", "chains": len(chains), "cards": cards,
                              "scalp": None if layer is None else "scalp",
                              "body": None if not body_n_tri else {"vertices": int(len(src)), "triangles": body_n_tri}}}
    size = H.write_wearable(job.output("hair.cards.glb"), H.Cards(vertices=hair_v, faces=hair_f, uv=hair_uv, colours=hair_rgb,
                                                                  joint_ids=hair_ids, weights=hair_w, normals=hair_n,
                                                                  body=len(src) if body_n_tri else None),
                            layer, names, parents, bind, extras, shine)
    chain_rows = []
    at = 1
    for ci, J in enumerate(chains):
        rows = []
        for k in range(len(J) - 1):
            rows.append({"name": names[at], "parent": names[parents[at]], "head": J[k].tolist()})
            at += 1
        chain_rows.append({"name": f"hair_{ci}", "joints": rows, "tip": J[-1].tolist(), "stiffness": float(drawn.stiffness[ci]),
                           "drag": H.DRAG, "gravity": H.GRAVITY, "hitRadius": H.HIT, "unit": float(sim.scale),
                           "cards": int((card_chain == ci).sum())})
    doc = {"schema": SCHEMA, "similarity": sim.as_dict(), "head": {"joint": "head", "bind": head_bind.tolist()},
           "units": "lengths in metres, character frame; stiffness, gravity and hitRadius in HairDeck's units (times unit: metres)",
           "chains": chain_rows, "spheres": spheres, "cards": cards, "vertices": int(len(hair_v)), "simFps": H.SIM_FPS,
           "body": extras["aistudioHair"]["body"], "gloss": shine,
           "scalp": None if layer is None else {"node": "scalp", "source": layer.source.tolist(), "liftMm": 1000 * H.LIFT_M}}
    job.output("hair.rig.json").write_text(json.dumps(doc, indent=1))
    feed.log(f"hair.cards.glb: {size / 1e6:.2f} MB, {len(names)} joints (head and {len(names) - 1} on {len(chains)} chains); the mesh "
             f"hair holds the body ({body_n_tri} triangles) and the cards ({len(card_f)}), one material.")

    # 5. measures
    say("measure", "Measuring the hair")
    sk = {}
    for r in (skeleton.get("bones") if isinstance(skeleton, dict) else None) or []:
        if isinstance(r, dict) and r.get("name") == "head" and r.get("head") is not None:
            sk["head"] = np.asarray(r["head"], np.float64)
    skel_mm = None if "head" not in sk else 1000 * float(np.linalg.norm(posed.heads[head_i] - sk["head"]))
    every = np.concatenate([hair_v] + ([sculpt[0]] if sculpt else []) + [V[np.intersect1d(c.regions["head"], c.regions["skin"])]])
    lo, hi = every.min(axis=0), every.max(axis=0)
    centre, half = 0.5 * (lo + hi), 0.55 * float(np.max(hi - lo))
    size_c = np.ptp(hair_v, axis=0)
    # how much of the hair hangs free of the head and how much of that follows a chain (cards, and the body's vertices)
    free_c = head.height(seated) >= H.HEAD_FREE_M
    share_c = (w * (ids_w > 0)).sum(axis=1)
    hangs = np.isin(drawn.card, given["hangingCards"])
    rigid_c = int((free_c & hangs & (share_c < HANG_FOLLOW)).sum())
    free_b = head.height(body_v) >= H.HEAD_FREE_M if len(body_v) else np.zeros(0, bool)
    share_b = (b_w * (b_ids > 0)).sum(axis=1)[src] if len(body_f) else np.zeros(0)
    free_b = free_b[src] if len(body_f) else free_b
    feed.log(f"{100 * free_c.mean():.0f}% of the card vertices ({int(free_c.sum())}) hang free of the head (farther than "
             f"{1000 * H.HEAD_FREE_M:.0f} mm from its skin): they follow their chains {100 * (share_c[free_c].mean() if free_c.any() else 0):.0f}% "
             f"on average, {rigid_c} of those on hanging locks less than {100 * HANG_FOLLOW:.0f}%"
             + (f"; of the body's {int(free_b.sum())} such vertices {100 * share_b[free_b].mean():.0f}% on average." if free_b.any() else "."))
    # where hair grows wholly: the footprint's triangles past the hairline's fade (skin shows through the fade by design)
    full = grows["hairline"].signed(V) >= H.FADE_IN_M + H.HAIRLINE_WAVER_M
    foot_f = (foot & full)[skin_f].all(axis=1)
    bare = {}
    for name, direction in BARE_VIEWS:
        seen, by_cards = H.bare((V, skin_f), foot_f, [(hair_v, hair_f)], direction, centre, half)
        _, by_both = H.bare((V, skin_f), foot_f, [(hair_v, hair_f)] + ([] if layer is None else [(layer.vertices, layer.faces)]),
                            direction, centre, half)
        bare[name] = {"seen": seen, "cards": by_cards, "layer": by_both}
    feed.log("Bare scalp where hair grows, seen with the body and the cards alone: " + ", ".join(
        f"{k} {100 * v['cards'] / max(v['seen'], 1):.0f}%" for k, v in bare.items()) + " of what shows of it on the bare head; "
        + ("with the scalp layer none." if not any(v["layer"] for v in bare.values()) else "with the scalp layer still "
           + ", ".join(f"{k} {v['layer']} texels" for k, v in bare.items() if v["layer"]) + "."))

    _metric(metrics, "fineSkin", "Seated against the fine skin (1) or the base (0)", int(fine is not None), "", "seat")
    _metric(metrics, "cards", "Hair cards", cards, "", "hair")
    _metric(metrics, "chains", "Chains", len(chains), "", "hair")
    _metric(metrics, "cardsOnChains", "Cards on chains", on_chains, "", "hair")
    _metric(metrics, "vertices", "Card vertices", int(len(seated)), "", "hair")
    _metric(metrics, "joints", "Hair joints", len(names) - 1, "", "hair")
    _metric(metrics, "coloured", "Coloured by the hair model", int(drawn.atlas is not None), "", "hair")
    _metric(metrics, "scale", "Registration scale", sim.scale, "×", "head")
    _metric(metrics, "startScale", "Scale from the widths alone", reg["startScale"], "×", "head")
    _metric(metrics, "residualMm", "Cranium from the placed head (RMS)", reg["residualMm"], "mm", "head")
    _metric(metrics, "residualP90Mm", "Cranium from the placed head (90%)", reg["p90Mm"], "mm", "head")
    _metric(metrics, "insideBefore", "Card vertices inside the skin as placed", 100 * seat["insideBefore"], "%", "seat")
    _metric(metrics, "insideAfter", "Card vertices inside the skin after seating", 100 * seat["insideAfter"], "%", "seat")
    _metric(metrics, "seatMostMm", "Most a card vertex moved in seating", seat["mostMovedMm"], "mm", "seat")
    _metric(metrics, "seatForced", "Vertices pushed on their own at the end", seat["forcedVertices"], "", "seat")
    _metric(metrics, "jointsSeated", "Chain joints moved out of the skin", moved_joints, "", "seat")
    _metric(metrics, "rootMedianMm", "Card roots over the skin (median)", 1000 * float(np.median(roots)), "mm", "seat")
    _metric(metrics, "rootHairDeckMm", "HairDeck's roots over its head (median, scaled)", 1000 * lift, "mm", "seat")
    _metric(metrics, "spheres", "Collision spheres", len(spheres), "", "spheres")
    _metric(metrics, "sphereCoverage", "Skin near the hair within reach of a sphere", 100 * coverage, "%", "spheres")
    _metric(metrics, "bodySpheres", "Spheres for the body the chains swing over", len(body_spheres), "", "spheres")
    _metric(metrics, "bodySphereCoverage", "Body a chain may swing into within reach of a sphere", 100 * body_coverage, "%", "spheres")
    for axis, k in (("Width", 0), ("Height", 1), ("Depth", 2)):
        _metric(metrics, f"hair{axis}Mm", f"Hair {axis.lower()}", 1000 * float(size_c[k]), "mm", "hair")
    _metric(metrics, "chainsMade", "Chains made here for hanging locks HairDeck gave none", given["made"], "", "chains")
    _metric(metrics, "cardsBound", "Hanging locks bound to the nearest chain", given["bound"], "", "chains")
    _metric(metrics, "underLocks", "Under-layer locks laid beneath the long hanging locks", n_under, "", "hair")
    _metric(metrics, "locksAdded", "Locks added between hanging locks that stood too far apart", locks["added"], "", "hair")
    _metric(metrics, "cardsHanging", "Cards that hang free of the head", given["hanging"], "", "chains")
    _metric(metrics, "hangFree", "Card vertices farther than HEAD_FREE_M from the head", 100 * float(free_c.mean()), "%", "chains")
    _metric(metrics, "hangFollow", "... the share of their chains' motion they follow (mean)",
            100 * float(share_c[free_c].mean()) if free_c.any() else 100.0, "%", "chains")
    _metric(metrics, "hangRigid", "Vertices of hanging locks free of the head following their chain less than HANG_FOLLOW", rigid_c, "", "chains")
    if free_b.any():
        _metric(metrics, "bodyHangFree", "Body vertices farther than HEAD_FREE_M from the head", int(free_b.sum()), "", "chains")
        _metric(metrics, "bodyHangFollow", "... the share of their chains' motion they follow (mean)", 100 * float(share_b[free_b].mean()), "%", "chains")
    _metric(metrics, "capsDropped", "Triangles inside the cards dropped (HairDeck's caps)", int(caps.sum()), "", "hair")
    _metric(metrics, "triangles", "Card triangles", int(len(card_f)), "", "hair")
    _metric(metrics, "footBelowRoots", "Skin vertices of the footprint lower than the cards' lowest root near them by more than "
            f"{1000 * H.ROOT_BELOW_M:.0f} mm", grows["roots_below"], "", "scalp")
    _metric(metrics, "footprint", "Skin vertices where hair grows", int(foot.sum()), "", "scalp")
    on_root, _ = solid.nearest(centre_r[first])
    outside_roots = int((grows["hairline"].signed(on_root) < 0).sum())
    line = H.hairline_measures(grows["hairline"], H.Solid(body_v, body_f) if len(body_f) else None, face)
    feed.log(f"The hairline ({line['outline']:.0f} mm of outline): {line['ragged']:.2f} times its smoothed length, {line['patches']:.0f} bare "
             f"patches enclosed by hair (the largest {line['largestMm2']:.0f} mm2), {100 * line['hard']:.0f}% of the outline with opaque hair "
             f"within {1000 * H.HARD_M:.0f} mm of the skin.")
    _metric(metrics, "hairlineMm", "Hairline's outline", line["outline"], "mm", "scalp")
    _metric(metrics, "hairlineRagged", "Hairline's outline over its smoothed length", line["ragged"], "×", "scalp")
    _metric(metrics, "hairlinePatches", "Bare patches the hair encloses", line["patches"], "", "scalp")
    _metric(metrics, "hairlineLargestMm2", "Largest bare patch the hair encloses", line["largestMm2"], "mm²", "scalp")
    _metric(metrics, "hairlineHard", "Share of the hairline where opaque hair meets the skin", 100 * line["hard"], "%", "scalp")
    _metric(metrics, "footShare", "Share of the scalp's room where hair grows", 100 * float(foot.sum()) / max(len(room), 1), "%", "scalp")
    _metric(metrics, "rootsOutside", "Cards rooted outside where hair grows", outside_roots, "", "scalp")
    _metric(metrics, "footNear", "... of them where the sculpt's hair says hair grows in front of the ears (or near the roots)", grows["found"]["near"], "", "scalp")
    _metric(metrics, "footClosed", "... of them in holes closed", grows["found"]["closed"], "", "scalp")
    _metric(metrics, "footHidden", "... of them hidden by hair standing off the skull", grows["hidden"], "", "scalp")
    if built is not None:
        _metric(metrics, "bodyTriangles", "Mass triangles", built["triangles"], "", "body")
        _metric(metrics, "bodyVolumeL", "Mass volume", built["volumeL"], "L", "body")
        _metric(metrics, "bodyOpenEdges", "Mass edges not between two triangles", built["open"], "", "body")
        _metric(metrics, "bodyHandles", "Holes through the mass (handles)", built["handles"], "", "body")
        _metric(metrics, "bodyPieces", "Pieces of the mass", built["pieces"], "", "body")
        _metric(metrics, "surfaceCards", "Outer alpha-strand cards layered over the mass", surf_n, "", "body")
        _metric(metrics, "surfaceTriangles", "Outer alpha-strand card triangles", surf_f_n, "", "body")
        _metric(metrics, "wisps", "Wisp cards", wisp_n, "", "body")
    if len(body_out):
        _metric(metrics, "bodyNearestMm", "Body's nearest vertex outside the skin", 1000 * float(body_out.min()), "mm", "body")
        _metric(metrics, "bodyGrooved", "Body where its grooves say the strands' direction", 100 * grooved, "%", "body")
    if built is not None:
        _metric(metrics, "bodyCells", "Cells the mass was made on", built["cells"], "", "body")
    if len(body_out):
        _metric(metrics, "crownUpDeg", "The hair's crown, up from the head's centre", float(np.degrees(np.arcsin(np.clip(pole[1], -1, 1)))),
                "°", "body")
    _metric(metrics, "roughness", "Hair roughness (from the portrait's highlight)", shine["roughness"], "", "look")
    _metric(metrics, "specular", "Hair reflection (KHR_materials_specular, from the portrait's highlight)", shine["specular"], "", "look")
    if shine["peak"] is not None:
        _metric(metrics, "glossPeak", "Portrait's highlight over the hair's own colour", shine["peak"], "×", "look")
        _metric(metrics, "glossWide", "Portrait's hair in its highlight", 100 * shine["wide"], "%", "look")
    if layer is not None:
        _metric(metrics, "scalpTriangles", "Scalp layer triangles", made["triangles"], "", "scalp")
        _metric(metrics, "scalpOutMm", "Scalp layer's nearest vertex outside the skin", 1000 * float(layer_out.min()), "mm", "scalp")
        _metric(metrics, "scalpTexelMm", "Scalp layer's texel", made["texelMm"], "mm", "scalp")
    for name, v in bare.items():
        _metric(metrics, f"bareCards_{name}", f"Bare scalp seen with the body and cards alone, {name}", 100 * v["cards"] / max(v["seen"], 1), "%",
                "scalp")
        _metric(metrics, f"bareLayer_{name}", f"Bare scalp seen with the scalp layer, {name}", v["layer"], "texels", "scalp")
    _metric(metrics, "sizeMb", "hair.cards.glb", size / 1e6, "MB", "file")

    _gate(gates, "inside", "No card vertex inside the skin after seating", seat["insideAfterCount"] == 0, float(seat["insideAfterCount"]),
          0, "vertices", "<=", "The skin with the mouth closed as a solid; every card vertex at least "
          f"{1000 * H.CLEARANCE_M:.1f} mm outside it.")
    _gate(gates, "registration", "The hair model's head fits the solved cranium", reg["residualMm"] <= RESIDUAL_MM, reg["residualMm"],
          RESIDUAL_MM, "mm", "<=", "RMS distance of the cranium (above the eyes, no ears) from HairDeck's head once placed. "
          "More is a head the hair cannot sit on as drawn.")
    ua, ub, uc = (hair_uv[hair_f[:, i]] for i in range(3))
    pa, pb, pc = (hair_v[hair_f[:, i]] for i in range(3))
    drawn_area = 0.5 * np.linalg.norm(np.cross(pb - pa, pc - pa), axis=1) > SHARD_AREA  # a triangle with no area draws nothing
    flat_uv = int(((0.5 * np.abs((ub - ua)[:, 0] * (uc - ua)[:, 1] - (ub - ua)[:, 1] * (uc - ua)[:, 0]) < SHARD_UV_AREA) & drawn_area).sum())
    _metric(metrics, "shardTriangles", "Hair triangles whose texture coordinates have no area (a white or black shard)", flat_uv, "", "look")
    _gate(gates, "noShards", "No hair triangle draws as a shard", flat_uv == 0, float(flat_uv), 0, "triangles", "<=",
          "Every triangle of the hair mesh (the body's and the cards') has texture coordinates with an area: a viewer builds the strand "
          "frame from them, and a triangle with none draws as a white or black shard. HairDeck draws tips down to nothing; each ring is "
          f"kept at least {1000 * H.MIN_WIDTH_M:.1f} mm wide.")
    _gate(gates, "hangingChained", "Every hanging lock follows a chain where it hangs free of the head", rigid_c == 0, float(rigid_c), 0,
          "vertices", "<=", f"Vertices of cards that hang (the tip {1000 * H.HANG_DROP_M:.0f} mm under the root) farther than "
          f"{1000 * H.HEAD_FREE_M:.0f} mm from the head's skin: each follows its chain at least {100 * HANG_FOLLOW:.0f}%. A hanging lock "
          "without a chain is given one, or the nearest's.")
    if layer is not None:
        under = int((layer_out < 0).sum())
        _gate(gates, "scalpOut", "The scalp layer lies outside the skin", under == 0, float(under), 0, "vertices", "<=",
              f"Every vertex of the layer outside the skin with the mouth closed (it is lifted {1000 * H.LIFT_M:.1f} mm along the "
              "skin's normals; one inside is a crease the lift crossed).")
    if built is not None and len(body_f):
        under_b = int((body_out < 0).sum())
        _gate(gates, "bodyOut", "The hair's body lies outside the skin", under_b == 0, float(under_b), 0, "vertices", "<=",
              f"Every vertex of the body outside the skin with the mouth closed (its inner side {1000 * H.BODY_GAP_M:.1f} mm off the "
              "scalp).")
        _gate(gates, "bodyClosed", "The hair's body is closed", built["open"] == 0, float(built["open"]), 0, "edges", "<=",
              "Every edge of the body between exactly two of its triangles: one surface, nothing to see into.")
    outside_share = outside_roots / max(len(on_root), 1)
    _metric(metrics, "rootsOutsideShare", "Cards rooted outside where hair grows (share)", outside_share, "", "scalp")
    if matte is None:
        _gate(gates, "rootsGrow", "Cards root where hair grows", outside_share <= ROOTS_OUTSIDE, outside_share, ROOTS_OUTSIDE, "", "<=",
          "The share of cards whose root ring's nearest skin lies outside the footprint (the hairline is the hair model's own: where its "
          "cards root and lie on the scalp, and the scalp they cover). A few fringe roots stand on the forehead or by an ear, outside "
          "the scalp's room (0.08 to 0.11 on the fixtures); most outside means the cards and the head do not belong together.")
    covered = H.face_cover(face, (hair_v, hair_f))
    drawn_cover = H.face_cover(face, (placed_drawn, drawn_faces))
    shows = hair_look.atlas_cover(hair_uv, hair_f) >= 0.5  # the triangles whose strands cover (the tips thin out: a card's last stretch does not)
    for view in H.VIEWS:
        sil = H.silhouette_cover((placed_drawn, drawn_faces), (hair_v, hair_f[shows]), view, (V, skin_f))
        _metric(metrics, f"silhouette_{view}", f"The hair model's own silhouette from the {view} covered by the made hair", 100 * sil["cover"], "%", "look")
        _metric(metrics, f"silhouetteProud_{view}", f"... the made hair outside that silhouette from the {view}, as a share of it", 100 * sil["proud"], "%", "look")
        _metric(metrics, f"holes_{view}", f"See-through regions over {1e4 * H.HOLE_MIN_M2:g} cm2 inside the hair mass from the {view}", sil["holes"], "", "look")
        _metric(metrics, f"holesLargest_{view}", f"... the largest from the {view}", sil["largestCm2"], "cm2", "look")
    _metric(metrics, "faceCover", "Face skin with hair in front of it seen from the front", 100 * covered, "%", "look")
    _metric(metrics, "faceCoverDrawn", "... with the hair model's own cards as placed (nothing added, seated or shaped)", 100 * drawn_cover, "%", "look")
    eye_y = float(posed.heads[c.bones.index("eye.L")][1])
    if matte is not None:
        seen_hair, seen_matte, front_iou = M.front_cover((hair_v, hair_f), solid, matte)
        line_err = M.hairline_error((body_v, body_f), solid, matte, eye_y)
        feed.log(f"Seen from the picture's camera the hair overlaps the picture's hair {front_iou:.2f} (intersection over union; the hair model's "
                 f"cards alone {pic_info['cardsIou']:.2f}); the mass's hairline lies {line_err['meanMm']:.1f} mm on average and at most "
                 f"{line_err['worstMm']:.1f} mm from the picture's ({line_err['samples']} samples on the forehead and the temples).")
        _metric(metrics, "pictureIou", "Hair seen from the picture's camera over the picture's hair (intersection over union)", front_iou, "", "picture")
        _metric(metrics, "pictureCardsIou", "... the hair model's cards alone, closed", pic_info["cardsIou"], "", "picture")
        _metric(metrics, "hairlineMeanMm", "The mass's hairline from the picture's (mean)", line_err["meanMm"], "mm", "picture")
        _metric(metrics, "hairlineWorstMm", "The mass's hairline from the picture's (worst)", line_err["worstMm"], "mm", "picture")
    if matte is not None:
        _metric(metrics, "hairColourDeltaE", "The mass's mean albedo from the albedo that draws as the picture's hair (CIE Lab distance)", colour_de, "", "picture")
        _metric(metrics, "cardsColourDeltaE", "The cards' own mean colour from the picture's hair mean, before the mass is set to it (CIE Lab distance)", cards_de, "", "picture")
        _metric(metrics, "browLineMm", "The brows' top, the hairline's lowest allowed height less the margin", 1000 * pic_info["brow"], "mm", "picture")
    mass_n = R.vertex_normals(body_v, body_f)   # a triangle turned against its own corners' normals draws magenta in the contact sheet (look.BACKFACE)
    a_, b_, c_ = (body_v[body_f[:, i]] for i in range(3))
    flipped = int((np.einsum("ij,ij->i", np.cross(b_ - a_, c_ - a_), mass_n[body_f].sum(axis=1)) < 0).sum())
    inward = 0
    if wisp_n:
        per = len(M.ring_faces(M.WISP_RINGS))
        for w_ in range(wisp_n):
            f_ = wis["faces"][w_ * per:(w_ + 1) * per]
            p_ = [wis["vertices"][f_[:, i]] - wis["vertices"][f_].reshape(-1, 3).mean(axis=0) for i in range(3)]
            inward += int(np.einsum("ij,ij->i", p_[0], np.cross(p_[1], p_[2])).sum() < 0)
    _metric(metrics, "flippedTriangles", "Mass triangles wound against their corners' normals (drawn magenta in the preview)", flipped, "", "look")
    _metric(metrics, "wispsInward", "Wisps wound inside out", inward, "", "look")
    lumps = M.crown_lumps((body_v, body_f), head_centre)
    _metric(metrics, "crownLumpP95Mm", "The crown's height over its own form (95th percentile of its size)", lumps["p95Mm"], "mm", "body")
    _metric(metrics, "crownLumpRangeMm", "The crown's lumps, 5th to 95th percentile", lumps["rangeMm"], "mm", "body")
    _metric(metrics, "massInSkin", "Mass vertices inside the skin", int((body_out < 0).sum()), "", "body")
    face_ref = float(matte.inside(face.points[:, :2]).mean()) if matte is not None else drawn_cover   # what the picture's hair (else the cards) covers of it
    if matte is not None:
        _metric(metrics, "faceCoverPicture", "... the share of that skin the hair picture shows under hair", 100 * face_ref, "%", "look")
    drawn_cover = face_ref
    _gate(gates, "faceClear", "The hair does not cover the face more than the picture (else the hair model) drew it", covered <= drawn_cover + FACE_COVER_MORE, covered, drawn_cover + FACE_COVER_MORE,
          "", "<=", "The share of the face's skin (face, eyes, lips) with a hair triangle in front of it along +z: the cards as the hair model "
          f"drew them, placed, plus at most {FACE_COVER_MORE:g} for what seating and the body add. Locks added between a centre parting's two sides "
          "once fell over the whole face (49% against the drawn 8%).")
    in_arms = int((swept.signed(hair_v) < 0).sum())
    in_head = 0
    _metric(metrics, "armsInside", "Hair vertices inside the body the clips sweep out, as the motion carries them", in_arms, "", "seat")
    _metric(metrics, "armDeg", "Arms' angle from hanging in the idle the hair was fitted against", sweep["armDeg"], "°", "seat")
    _gate(gates, "armsClear", "No hair inside the body the clips sweep out", in_arms == 0 and in_head == 0, float(in_arms + in_head), 0, "vertices", "<=",
          "Every vertex of the body and the cards outside the skin over 24 keys of the rig's idle, walk, head-turn and a-pose clips: in the "
          "chest's frame for hair carried with the chest (the arms hanging, swinging, the trunk turning), in the head's frame for hair "
          "riding the head: the hair is fitted outside them all, so no clip starts with hair inside an arm or the neck.")
    _gate(gates, "hairlineSmooth", "The hairline reads as a line", line["ragged"] <= HAIRLINE_RAGGED, line["ragged"], HAIRLINE_RAGGED, "×", "<=",
          f"The outline of where hair grows over the same outline smoothed (closed and opened by {1000 * H.SMOOTH_M:.0f} mm): a zig-zag of "
          "flames is more (the earlier hairline measured 1.45 to 1.57, the fixtures now 1.02 to 1.07).")
    # with the hair picture the bare skin inside the hair is the picture's (a parting, a forehead between two curtains): measured, not gated
    _gate(gates, "hairlineNoPatches", "No bare skin inside the hair", matte is not None or (line["patches"] <= HAIRLINE_PATCHES and line["largestMm2"] <= HAIRLINE_PATCH_MM2),
          line["largestMm2"], HAIRLINE_PATCH_MM2, "mm²", "<=",
          f"Bare skin enclosed by hair after the hairline closes patches and slits narrower than {1000 * H.PARTING_M:.0f} mm: at most "
          f"{HAIRLINE_PATCHES} left and none larger than this (a real parting is left, its floor the root-coloured scalp layer; "
          "the earlier hairline left 10 to 18 patches up to 1127 mm²).")
    _gate(gates, "hairlineSoft", "The hairline is a soft edge", line["hard"] <= HAIRLINE_HARD, line["hard"], HAIRLINE_HARD, "", "<=",
          f"The share of the outline where the opaque body stands within {1000 * H.HARD_M:.0f} mm of the skin: the body begins "
          f"{1000 * H.EDGE_M:.0f} mm inside the outline and the scalp layer's strands thin out across it (the earlier hairline measured "
          "0.74 to 0.77).")
    left = sum(v["layer"] for v in bare.values())
    _gate(gates, "scalpCovered", "No bare scalp shows where hair grows", left == 0, float(left), 0, "texels", "<=",
          f"Skin of the footprint (past the hairline's fade) seen past the body, the cards and the scalp layer from the {', '.join(k for k, _ in BARE_VIEWS)} "
          f"({H.BARE_PX} texels across the head).")
    if skel_mm is not None:
        _gate(gates, "skeleton", "The head joint where skeleton.json put it", skel_mm <= SKELETON_MM, skel_mm, SKELETON_MM, "mm", "<=",
              "carrier.pose(fit) against the skeleton stage's report: fit.json and skeleton.json from the same run.")
    job.output("hair.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=1))

    # 6. the look
    say("look", "Drawing the hair on the head")
    _look(job.output("look.png"), V, c, hair_v, hair_f, hair_rgb, layer, sculpt, centre, half, gates, look, meshio)
    failed = [g["label"] for g in gates if not g["ok"]]
    feed.log("Gates passed." if not failed else f"Failed: {', '.join(failed)}.")
    feed.step("look", "Done", total, total)
    feed.flush()
    return {"cards": cards, "chains": len(chains), "cardsOnChains": on_chains, "scale": round(sim.scale, 4),
            "residualMm": round(reg["residualMm"], 2), "failed": failed, "seconds": round(time.monotonic() - started, 1)}


def _picture(job, c, posed, V, placed, drawn, HP) -> tuple[Any, dict[str, Any]]:
    """The hair picture (`hair-picture.png`, with `hair-picture.vision.json` when the vision service read it): its matte and the front
    camera over the character frame (hair_picture): by the face's eyes and mouth, else by the hair's own outline against the placed
    cards'. Returns the Matte and what was measured."""
    from anatomy.grow import hair as H

    vision = job.input("hair-picture.vision.json") if "hair-picture.vision.json" in job.inputs else None
    pic = HP.read(job.input("hair-picture.png"), vision)
    # Fallback: if hair-picture.vision.json missed the close-up face but the design's portrait + vision were supplied
    # (same framing as hair.png), borrow the portrait's eyes/mouth/brows when the pixel dimensions match.
    fallback_used = False
    if pic.eyes is None and "portrait.png" in job.inputs and "portrait.vision.json" in job.inputs:
        p_pic = HP.read(job.input("portrait.png"), job.input("portrait.vision.json"))
        if p_pic.eyes is not None and p_pic.rgb.shape[:2] == pic.rgb.shape[:2]:
            import dataclasses
            pic = dataclasses.replace(pic, eyes=p_pic.eyes, mouth=p_pic.mouth, brows=p_pic.brows)
            fallback_used = True
    mask = HP.matte(pic)
    cloud = H.surface_points(placed, drawn.faces, 0.003)
    if pic.eyes is not None:
        eyes = np.array([posed.heads[c.bones.index(n)] for n in ("eye.L", "eye.R")])
        camera = HP.from_face(pic, eyes[np.argsort(eyes[:, 0])], V[c.regions["lips"]].mean(axis=0))
        how = "the portrait fallback's eyes and mouth" if fallback_used else "the face's eyes and mouth"
    else:
        camera = HP.from_outline(mask, cloud)
        how = "the hair's outline against the cards' (the vision service gave no face)"
    close = max(int(round(0.012 * camera.scale)), 1)
    cards_iou = HP.iou(HP.splat(cloud, camera, mask.shape, close), mask)
    said = (f"The hair picture ({mask.shape[1]}x{mask.shape[0]} px): {100 * mask.mean():.0f}% of it hair; placed by {how}, {camera.scale / 1000:.2f} px a "
            f"millimetre; the hair model's cards over it overlap the hair by {cards_iou:.2f} (intersection over union, front).")
    brow = float(camera.ground(pic.brows)[:, 1].max()) if pic.brows is not None else eyes_y(posed, c) + BROW_ABOVE_EYES_M
    said += f" The brows' top lies at {1000 * brow:.0f} mm height" + (" (their points)." if pic.brows is not None else " (the eyes' height plus the usual).")
    return HP.Matte(mask, camera), {"brow": brow, "colour": HP.hair_colour(pic, mask), "said": said, "how": how, "scale": camera.scale, "cardsIou": cards_iou, "hairShare": float(mask.mean())}


def eyes_y(posed, c) -> float:
    return float(posed.heads[c.bones.index("eye.L")][1])


def _grows(V, skin_f, line_f, room, sculpt, seated, drawn, regions, solid, matte=None, brow=None) -> dict[str, Any]:
    """Where hair grows on the skin: {foot (the footprint over V), found (footprint's counts), hidden (vertices hidden by hair
    standing off the skull), hairline (hair.Hairline), by (words for the log)}. Only on the scalp, inside the anatomical
    hairline (hair.ScalpBounds: round the ears, the sideburns, the nape); in front of the ears, where the design's pictures show
    the hairline, the sculpt's hair says where it runs: the skin inside its solid (FOOT_M, a signed distance) or hidden under it
    (hair.hidden: HIDE_SHARE of HIDE_RAYS within HIDE_REACH_M) or under a card of the hair model lying on it (within COVER_M: the sculpt's hair is tied back, the hair model's is not); behind them the hair hides it and the bounds alone say. Without
    the sculpt's hair (a bald design: always, for a new character), within COVER_REACH_M of where a card roots or lies within COVER_M of the skin, or under the cards (COVER_SHARE of the rays about the skin's normal meet one within COVER_HIDE_M), closed and smoothed as the hairline: the forehead, the temples, the ears and the nape are bare as the cards leave them."""
    from anatomy.grow import hair as H, rig as R

    bounds = H.ScalpBounds(V, regions)
    if sculpt is not None:
        import open3d as o3d

        from scipy.spatial import cKDTree

        sv, sf, _ = H.solid_part(*sculpt)
        scene = H._scene(sv, sf)
        lying = cKDTree(np.asarray(seated, np.float64))

        def design(P: np.ndarray) -> np.ndarray:
            inside = scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(P, np.float32)), nsamples=3
                                                   ).numpy().astype(np.float64)
            return np.minimum(inside, lying.query(np.asarray(P, np.float64))[0] - H.COVER_M + H.FOOT_M)  # or under a lock lying on it

        limit, by = H.FOOT_M, "on the scalp, in front of the ears inside the sculpt's hair or under a card lying on it"
    else:
        from scipy.spatial import cKDTree

        P = np.asarray(seated, np.float64)
        first = np.repeat(np.r_[True, drawn.ring_card[1:] != drawn.ring_card[:-1]], 4)
        lying = (solid.signed(P) < H.COVER_M) | first  # the roots, and every card vertex lying within COVER_M of the skin
        tree = cKDTree(P[lying])

        def design(P: np.ndarray) -> np.ndarray:
            return tree.query(np.asarray(P, np.float64))[0]

        limit, by = H.COVER_REACH_M, (f"on the scalp within {1000 * H.COVER_REACH_M:.0f} mm of where the hair model's cards root or lie "
                                      f"within {1000 * H.COVER_M:.0f} mm of the skin (the hairline is the hair model's)")

    def seen(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """With the hair picture: (which skin points the picture decides: facing its camera (the skin's normal at least PICTURE_FACING toward
        +z) and on the picture, which of them it shows under hair)."""
        none = np.zeros(len(P), bool)
        if matte is None or not len(P):
            return none, none
        _, normal = solid.nearest(P)
        facing = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-20) >= PICTURE_FACING
        return facing, facing & matte.inside(P[:, :2])

    def reach(P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, np.float64)
        allowed, front = bounds(P)
        r = np.full(len(P), np.inf)
        if allowed.any():
            r[allowed] = design(P[allowed])
            if sculpt is not None:
                r[allowed & ~front] = limit - 1.0  # behind the ears the hair hides the hairline: the scalp's bounds say
            decided, hairy = seen(P[allowed])
            r[np.flatnonzero(allowed)[decided]] = np.where(hairy[decided], limit - 1.0, np.inf)  # in front the picture says where hair is
        if brow is not None:  # never down to the brows: the forehead's hairline stays above their top by a margin, whatever grew there
            r[allowed & front & (P[:, 1] < brow[0]) & (np.abs(P[:, 0]) < brow[1])] = np.inf
        return r

    d = reach(V)
    allowed, front = bounds(V)
    hide = np.zeros(len(V), bool)
    in_room = np.zeros(len(V), bool)
    in_room[room] = True
    decided = np.zeros(len(V), bool)
    if matte is not None:
        decided[allowed] = seen(V[allowed])[0]
    ask = np.where(in_room & allowed & ~decided & (front if sculpt is not None else True) & (d > limit))[0]
    normals = R.vertex_normals(V, skin_f)
    if sculpt is not None:
        hide[ask] = H.hidden(V[ask], normals[ask], (sv, sf)) >= H.HIDE_SHARE
    else:  # the hair model's own cards hide the scalp: hair grows where they cover it, the parting and the temples left bare as they leave them
        hide[ask] = H.hidden(V[ask], normals[ask], (np.asarray(seated, np.float64), drawn.faces), H.COVER_HIDE_M, lean=H.COVER_LEAN) >= H.COVER_SHARE
    if sculpt is None:  # the layer's edge is the cards' roots': skin well below every root near it is not the hair's, whatever lies on it
        below = H.below_roots(V, np.asarray(seated, np.float64)[first], np.flatnonzero(in_room & allowed & front))
        hide[below & ~decided] = False
        d = np.where(below & ~decided, np.inf, d)
    if brow is not None:
        hide &= ~((V[:, 1] < brow[0]) & (np.abs(V[:, 0]) < brow[1]) & front)
    foot, found = H.footprint(V, skin_f, room, np.where(hide, -np.inf, d), limit)
    grown = foot & (d > limit)
    hairline = H.Hairline(V, line_f, foot, grown, reach, limit)
    roots = np.asarray(seated, np.float64)[np.repeat(np.r_[True, drawn.ring_card[1:] != drawn.ring_card[:-1]], 4)]
    return {"roots_below": int(H.below_roots(V, roots, np.flatnonzero(foot & front)).sum()), "foot": foot, "found": found, "hidden": int((hide & foot).sum()), "hairline": hairline, "by": by}


def _say_grows(feed, grows, room) -> None:
    from anatomy.grow import hair as H

    found = grows["found"]
    feed.log(f"Where hair grows: {int(grows['foot'].sum())} skin vertices of the {len(room)} where a scalp can be (the head and the "
             f"nape, no face, ears, eyes or lips; in front of the ears no lower than them): {found['near']} {grows['by']}, "
             f"{grows['hidden']} hidden by hair standing off the skull, {found['specks']} in specks dropped, {found['closed']} in "
             f"holes the hair surrounds closed. The hairline found on {len(grows['hairline'].points)} samples of the skin "
             f"{1000 * H.HAIRLINE_SAMPLE_M:.0f} mm apart.")


def _look(path, V, c, seated, card_f, colours, layer, sculpt, centre, half, gates, look, meshio) -> None:
    """Two rows framed on the head: the hair (the body and the cards in their colours, the scalp layer where hair grows in its) on the solved
    skin, and the sculpt's hair solid on it (when given), each from the front, three quarters, the side and the back."""
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    skin = meshio.Part("skin", V, skin_f)
    cards = meshio.Part("cards", seated, card_f, colors=colours)
    scalp = meshio.Part("scalp", layer.vertices, layer.faces[layer.core], colors=layer.colour) if layer is not None else \
        meshio.Part("scalp", np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    skin_style = look.Style(color=(0.80, 0.66, 0.58))
    views = ("front", "threeQuarter", "side", "back")
    focus = {v: (centre, half, look.DIRECTIONS[v]) for v in views}
    rows = [("hair", [skin, scalp, cards], views, {"skin": skin_style})]
    if sculpt is not None:
        rows.append(("sculpt's hair", [skin, meshio.Part("sculpt", *sculpt)], views,
                     {"skin": skin_style, "sculpt": look.Style(color=(0.35, 0.27, 0.22))}))
    failed = [g["label"] for g in gates if not g["ok"]]
    title = "Hair: " + ("all gates pass" if not failed else "failed: " + "; ".join(failed))
    look.contact_rows(rows, path, size=LOOK_SIZE, mode="color", focus=focus, title=title)
