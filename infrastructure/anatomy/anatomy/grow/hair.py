"""The hair model's hair on the solved head (docs/grow.md, Hair). HairDeck draws hair cards and spring-bone chains from one picture
on its own canonical head; `grow_hair` puts them on the character's head and `grow_rig` moves the chains in the test clips.

HairDeck's file (`hair_rig.npz`, made by its `hairdeck/vrm/prep.py` and the engine's run.py), every position in Blender's axes
(Z up, the face toward -Y) in HairDeck's head frame: `V`/`F`/`UV` the cards as one mesh (four vertices a ring, one ring a control
point, each card's rings root first, cards one after another), `vcard`, `vchain` (-1: the vertex rides the head), `vseg`,
`vseg2`, `valpha` (the chain segment a vertex follows, its neighbour and the blend between them), `vw` (the weight on the chain,
1 - vw on the head), `chain_ptr`/`chain_J` (every chain's joints, root first), `stiffness` (per chain), `W` (the face width),
`canon_anchor` (the top of its face), and, when the cards have colours, `atlas` (one column of 8 px per card, root at the bottom)
with `UV` into it. `y_up` turns a position into the character frame's axes (Y up, the face toward +Z): (x, z, -y).

1. Registration (`register`): the similarity (one scale, a rotation, a translation) taking HairDeck's head onto the solved head.
   HairDeck's head (`head.glb`, part `head_proxy`) is an ellipsoid standing for the skull (radii 0.405, 0.5, 0.5 face widths,
   hairdeck/vis/head_proxy.py; HairDeck's hair roots sit about 0.047 face widths outside it) with no face, jaw or ears, so it is
   matched to the solved skin's cranium: the head above the eyes' line, without the ears, the eyes and the mouth. The rotation is
   the identity: both heads stand upright facing +z, and an ellipsoid whose height and depth radii are equal cannot show a pitch.
   Start: the cranium's width over the ellipsoid's, the tops and the backs of the heads together. Then trimmed closest points
   both ways (the cranium to the ellipsoid, the ellipsoid's upper half to the cranium, the worst TRIM of each dropped) solve the
   scale and the translation, REGISTER_ROUNDS times or until they stop moving. The residual is the cranium's RMS distance from
   the placed ellipsoid.
2. Seating (`seat`, after the taper, the locks and the chains): no card vertex inside the skin (the head as a solid, its mouth closed). A
   ring of a card is moved as one piece (its four vertices) and the moves are smoothed along the card, so a card keeps its curve: each round every ring with a
   vertex closer to the skin than CLEARANCE_M (or inside) takes the push its worst vertex needs (along the skin's normal at the
   nearest point), and the pushes are averaged with the neighbouring rings'. After SEAT_ROUNDS what is still too close is
   pushed vertex by vertex (counted). A root that was inside lands on the scalp, CLEARANCE_M above it (a vertex that mostly
   follows a chain SWING_CLEARANCE_M: it swings).
3. Skinning (`weights`, `follow_head`): a vertex on chain c follows segment k by w × alpha and segment k2 by w × (1 - alpha), the
   head by 1 - w (HairDeck's seg, seg2 and alpha), where w is the share its height over the head's skin says (`Head.share`: 0
   within HEAD_RIDE_M, 1 from HEAD_FREE_M): on the scalp it rides the head, hanging free of it it follows its chain fully, wherever
   the shoulders are. Chain c's segment k is the joint `hair_<c>_<k>` at the chain's joint k, turning about it; joint 0 hangs
   from the head joint, joint k from k - 1. The chains' joints are moved out of the skin as the cards are.
4. Spring bones (`simulate`): HairDeck's update (hairdeck/spring/sim.py, the VRM 0.x spring bone of UniVRM: verlet with DRAG,
   stiffness toward the parent-turned rest direction, gravity, the length kept), at SIM_FPS, with the collision of UniVRM's
   spring bones (blender/springbone.py) against the head's and neck's spheres (`spheres`), each riding its joint, repeated
   (COLLIDE_ROUNDS) while the joint, put back at its length, is still inside one. HairDeck's
   export sets drag 0.4, gravity 0 and a hit radius of 0.02 for every chain (blender/vrm_hair.py); its stiffness, hit radius
   and gravity are lengths in HairDeck's frame, so they are scaled by the registration's scale. A joint that lies closer to a
   sphere at rest than its hit radius has its hit radius cut to that distance, so the rest pose is the simulation's rest.
5. Spheres (`spheres`): collision spheres inside the skin where the hair is (the head without the ears, the neck and the
   shoulders' top, where the seated cards come within SPHERE_HAIR_M), each riding the carrier joint nearest its centre:
   candidates on a SPHERE_GRID_M grid inside the solid, each as large as fits (SPHERE_MARGIN_M inside the skin), taken greedily
   by how much of that skin they come within SPHERE_REACH_M of, at most MAX_SPHERES, none smaller than SPHERE_MIN_M.
6. Measures: the share of card vertices inside the skin before and after seating, the roots' height over the skin, how much of the
   hair hangs free of the head and how much of that follows a chain, and the bare scalp seen where hair grows (`bare`).
7. The cards (`inner_caps`, `outward`, `taper`, `card_uv`, `colours_along`, `card_normals`): HairDeck closes every ring of its
   tubes with a cap; those inside a tube are dropped (the root's and the tip's kept: still closed), a card wound inside out is
   turned; the cards narrow at both ends (TAPER_ROOT of the drawn size at the root, full TAPER_M along; TAPER_TIP at the tip, full
   TIP_M before it); UVs give the strand tile one width in millimetres on every card; HairDeck's colours are read along each
   card; the normals are smooth, bent CARD_NORMAL_OUT toward the head's outward normal by how much each faces out or in.
8. The hairstyle is the hair model's (nothing is shaped toward the sculpt's hair: every design ties the hair back so the sculptor
   can read the skull, so the sculpt's hair is a cap and a knot whatever the character's hair is). The sculpt's hair keeps the two
   jobs it can do: the skin stage's paint takes it for where hair hides the scalp, and `grow_hair` takes it, in front of the ears,
   for where the hairline runs. Hanging locks (`hanging_cards`: the tip HANG_DROP_M under the root, some of it HEAD_FREE_M from the
   head) the hair model drew too far apart to read as hair over the body get locks between them (`add_locks`), and every one
   gets a chain to follow (`give_chains`: the nearest chain, or one of its own from its centre line).
9. The scalp layer (`footprint`, `hidden`, `Hairline`, `field`, `scalp_layer`): where hair grows, measured (inside the sculpt's
   hair or hidden under it, or COVER_REACH_M from where the cards root or lie within COVER_M of the skin, within carrier.scalp_room, specks dropped, holes closed), its
   hairline found along the skin, the skin's own triangles there lifted LIFT_M, with its pictures (hair_look.scalp_pictures) in
   the carrier's UVs.
10. The mass (`hair_mass.build`; here `crown`, `meridians`, `body_uv`, `body_weights`, `limit_chains`, the flow and look): the closed,
   smooth surface of the hairstyle, its strands along the cards' own direction, UVs fitted to them, skinned as the cards near it are,
   its chains' share by its height over the head (`hair_mass.head_share`); the wisps (`hair_mass.wisps`) break its edge.
11. The cards as the mass's evidence (`flatten`, `pointless`, `keep_cards`, `keep_rings`): made locks; none is written, the mass and
   the wisps are the hair; the cards give the mass its volume, its flow, its colours and its chains' skinning.

`write_wearable` / `read_wearable` are `hair.cards.glb`: the mass and the wisps as the skinned mesh `hair` (the mass's vertices and
triangles first; their normals, colours, UVs and one material) with the joints `head` and `hair_<c>_<k>`, and the scalp layer as
the mesh `scalp` riding `head`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REQUIRED = ("V", "F", "UV", "vcard", "vchain", "vseg", "vseg2", "valpha", "vw", "chain_ptr", "chain_J", "stiffness", "W",
            "canon_anchor")
DRAG = 0.4               # HairDeck's export of its chains (blender/vrm_hair.py)
GRAVITY = 0.0
HIT = 0.02               # HairDeck's frame units, scaled by the registration
SIM_FPS = 60
COLLIDE_ROUNDS = 4       # UniVRM pushes a joint out once, and putting it back at its length can sink it again: up to this often
SKULL_WIDTH = 0.81       # the proxy's width in face widths (2 × 0.405)
ROOT_LIFT = 0.047        # face widths: HairDeck's median root height over its proxy
REGISTER_ROUNDS = 40
TRIM = 0.1
CLEARANCE_M = 0.0015
SWING_CLEARANCE_M = 0.004  # a card vertex that mostly follows a chain is seated this far out: it swings (a chain's tip seated
#                            1.5 mm off Mara's nape went 5.3 mm through it in the idle)
SEAT_ROUNDS = 40
SPHERE_GRID_M = 0.006
SPHERE_MARGIN_M = 0.002
SPHERE_REACH_M = 0.012
SPHERE_MIN_M = 0.012
MAX_SPHERES = 24          # the head, the jaw and the neck (16 left the jaw under Mara's swinging bob bare)
SPHERE_HAIR_M = 0.03
SPHERE_JOINTS = ("head", "neck01", "neck02", "neck03", "spine01", "clavicle.L", "clavicle.R")
# the body the chains hang over: the walk's sway and a 45° head turn swing a chain 35 to 50 mm into the upper back
SWING_M = 0.07           # torso skin this near a swinging card vertex or a chain joint is what a chain may swing into ...
SWING_DROP_M = 0.15      # ... no lower than this under the clavicles
MAX_BODY_SPHERES = 8
BODY_SPHERE_JOINTS = ("spine01", "spine02", "spine03", "clavicle.L", "clavicle.R", "shoulder01.L", "shoulder01.R")
DEFAULT_RGB = (0.23, 0.16, 0.13)  # the cards' colour when HairDeck gave none (sRGB)
# the cards
TAPER_M = 0.015          # a card reaches its drawn width and thickness this far from its root (HairDeck's rings are ~8 mm apart)
TAPER_ROOT = 0.2         # ... from this share of them at the root
TIP_M = 0.03             # and keeps it until this far before its tip ...
CARD_THICK_M = 0.004     # on a body a card is a lock lying on it: no thicker than this (HairDeck's are 8 to 14 mm on the solved head)
CARD_WIDE_M = 0.03       # ... and no wider than this (Yuki's are 35 mm; at 15 mm the locks read as ropes: the strands' alpha now breaks a card up)
TAPER_TIP = 0.1          # ... where it is this share of it (the ends thin out: square ends read as dark teeth under a bob)
NORMAL_NEAR_M = 0.008    # a card takes the body's normal within this of it, the skin's from twice this, by distance between
NORMAL_SIDE = 0.35      # the dot of a card's smooth normal with the outward one at which it counts as lying on a side (below: toward the outward one)
CARD_NORMAL_OUT = 1.0    # the share of a card's normal turned toward the head's outward normal (by eye in the studio's viewer)
TILE_U_M = 0.012         # the strand tile spans this much across a card
UV_SKEW_M = 0.001        # (card_uv)
TILE_V_M = 0.06          # ... and this much along it
# the sculpt's hair: the two jobs it keeps (where hair grows in front of the ears, what hides the scalp from the paint)
SCULPT_CRUMB = 0.02      # a piece of the sculpt's hair with fewer of its triangles is a crumb
# the scalp layer
FOOT_M = 0.0             # hair grows where the skin lies inside the sculpt's hair solid (it closes 2 mm under the scalp it covers:
#                          the solved scalp under its hair measured 0.6 to 3.0 mm inside it, its bare forehead outside); measured
#                          as the distance to its surface (4 mm, the earlier rule, took 4 mm of forehead and 8 more of fade beside
#                          Yuki's parted fringe for stubble, and left out the skin under hair standing off the skull)
COVER_M = 0.006          # in front of the ears hair grows too under a card of the hair model lying this near the skin (the sculpt's hair is tied back)
PARTING_M = 0.02      # a bare patch or slit of the skin with hair round it narrower than this is hair, not a parting: the hairline closes it
COVER_LEAN = 0.8         # the cards' cover is looked for along the skin's normal tipped this much toward straight up (a lock hangs over a temple)
COVER_HIDE_M = 0.05      # ... or under the cards: this share of the rays about the skin's normal meet a card within this
COVER_SHARE = 0.3
COVER_REACH_M = 0.008    # without the sculpt's hair (a bald design): the scalp within this of where a card roots or lies within COVER_M of it
FOOT_SPECK = 12          # a part of the footprint with fewer vertices is a lock touching the skin, not a scalp
HIDE_RAYS = 48           # skin outside the sculpt's hair is still hair's where the hair hides it: of this many rays about its normal
HIDE_SHARE = 0.6         # ... (cosine weighted) at least this share meets the sculpt's hair ...
HIDE_REACH_M = 0.04      # ... within this (Mara's skin above and behind the ear, under hair standing off the skull)
FADE_IN_M = 0.004        # the hairline's coverage rises from 0 at the hairline to 1 this far inside it, along the skin ...
FADE_OUT_M = 0.003       # ... from this far outside it (the scalp layer's strands thin out over 7 mm: a hairline, not a cut; the footprint is the
#                          hair model's own, so no skin the design shows bare lies out there)
EDGE_M = 0.006           # the opaque body begins this far inside the hairline: its floor grows from nothing there to BODY_FLOOR_M, and what stands
#                          over the skin lifts off it from BODY_GAP_M inside to SWING_CLEARANCE_M at the hairline (an overhang, never a cut face)
HAIRLINE_SAMPLE_M = 0.001  # the hairline is found on samples of the skin this far apart
# the scalp by the head's proportions (ScalpBounds): hair grows on the scalp only, inside an anatomical hairline
EAR_MARGIN_M = 0.002     # never this near the ear (the carrier's ear region, which the scalp's room leaves out, already takes the skin
#                          just round it: the hairline goes round the ear there)
SIDEBURN = 0.35          # in front of the ear down to this share of the ear's height below its top (no strip down the cheek)
EAR_FRONT_M = 0.015      # the design's pictures say where the hairline runs this far and more in front of an ear (the forehead,
#                          the temples); nearer and behind, the bounds alone (no notch above an ear where the hair stands off)
NAPE_BELOW_EAR_M = 0.01  # behind the ears down to this below the ear's lowest point (the nape's hairline; no tail down the neck)
HAIRLINE_WAVE_M = 0.012  # the hairline wavers over this wavelength ...
HAIRLINE_WAVER_M = 0.0015  # ... by about this much
LIFT_M = 0.001           # the layer lies this far out along the skin's normals: drawn over the skin, under every card (1.5 mm)
EDGE_LIFT_M = 0.0002     # ... and its outer edge (where nothing shows of it) this far, so no gap opens between it and the skin
SCALP_TEXEL_M = 0.0004   # its pictures' texel on the skin ...
SCALP_PX = 2048          # ... with at most this many a side
NEAR_SCALP_M = 0.015     # card rings within this of the skin (and every card's root ring) give the scalp its strands and colour
FIELD_REACH_M = 0.03     # a scalp vertex takes the card samples within this
FIELD_SOFT_M = 0.004     # ... weighted 1 / (distance + this)^2
FIELD_SMOOTH = 1.0       # the field's smoothness against the samples (graph Laplacian weight)
FIELD_PRIOR = 1e-3       # its pull down the head (the direction) and toward the samples' mean (the colour) where no card is near
BARE_PX = 384
BARE_GRAZE = 0.25        # cosine: skin turned more than ~75° from a view is edge on to it, not seen
# the body: the closed mass of the hair model's own cards (their envelope), the hair's solid under the locks
BODY_GAP_M = 0.0005      # its inner side this far off the scalp; SWING_CLEARANCE_M off the rest of the skin (hair hanging past
#                          the face, the neck and the shoulders swings with its chains)
BODY_SKIN_REACH_M = 0.02  # a body vertex takes the skinning of the card vertices within this (spread smoothly over the rest)
BODY_SKIN_NEAR = 12      # ... of at most this many of them
HEAD_RIDE_M = 0.02       # hair this near the head's skin rides the head ...
HEAD_FREE_M = 0.05       # ... hair this far from it follows its chains fully, wherever the shoulders are (the rig's chains collide by
#                          what they carry, so the cap near the body is not what keeps hair out of it); between, by the height
HANG_DROP_M = 0.04       # a card hangs (and needs a chain) when its tip is this far under its root and some of it is free of the head
BIND_M = 0.03            # a hanging card without a chain follows the nearest chain when its hanging rings lie this near it (mean) ...
JOINT_M = 0.03           # ... else it gets a chain of its own: joints this far apart along its centre line (HairDeck's are 20 to 35 mm
#                          in its frame), the last no nearer the tip than half of this
LOCK_GAP_M = 0.03        # hanging locks whose centre lines lie farther apart than this (mean over where both hang free) get locks between them:
#                          a lock is 15 mm wide, so the body's closing (BODY_CLOSE_M both sides) joins locks no farther apart than this
LOCK_AZIMUTH_DEG = 40.0  # neighbours: their roots within this many degrees round the head's vertical axis (farther is another side of it)
NECK_NEAR_M = 0.025      # hair inside, or this near, the skin of the neck, the shoulders or the torso (whose nearest part it is) ...
NECK_CLEAR_M = 0.016     # ... is seated this far off the skin: a 45 degree turn and a nod of the head carry hair that rides it 5 to 9 mm into
#                          the skin below, which turns less (a card at 1.5 mm went through the neck, the shoulder, the throat)
UNDER_DEPTH_M = 0.012    # long hair has an under layer: a copy of each hanging lock this far nearer the skin ...
UNDER_SHADE = 0.8        # the under layer's colours' share: a little darker than the locks above it
UNDER_WIDEN = 3.5        # ... this much wider (the strands beneath cover the gaps between the locks above, the way a head of hair does)
UNDER_WIDE_M = 0.06      # ... but no wider than this (the locks above are CARD_WIDE_M)
UNDER_LENGTH_M = 0.06    # only locks hanging at least this far free of the head get one
MIN_WIDTH_M = 0.0008     # no ring of a card is narrower than this across its width ...
MIN_THICK_M = 0.0004     # ... or thicker than this (HairDeck draws tips down to nothing: a ring of no size gives its triangles no area, and
#                          a viewer's strand frame from them is a white or black shard)
BODY_BLEND = 80          # rounds the body's weights are averaged with its neighbours' (about 20 mm): a body triangle between two chains
#                          follows them by a gentle blend, so chains that move 10 mm apart stretch the body between them by a fifth, not by three times
SWEEP_SHARES = (0.0, 1 / 3, 2 / 3, 1.0)  # the shares of the chest's motion the body is swept in (the rest the head's)
SWEEP_KEYS = 12          # keys of each clip (idle, walk, head-turn) the body is swept over
GRID_VOXEL_M = 0.004     # the swept body's grid; it is rasterised a voxel fatter than the skin
GRID_SAMPLE_M = 0.004    # the skin's surface sampled this far apart for it
FACE_FRONT_M = 0.02      # the face's skin is the head's skin from this far behind the eyes' depth forward: the forehead and the temples with it
FACE_BEHIND_M = 0.03     # ... and a lock this far inside it too: the seating brings it out onto the face (a wide copy moved toward the skin)
FACE_DEPTH_M = 0.08      # the body leaves the space this deep in front of the face empty
FACE_REACH_M = 0.02      # a lock added between two hanging locks may not lie in front of the face within this across it
ARM_SIDE_NEAR_M = 0.03   # a card's side of the arm is where its rings are within this of the hanging arms
ARM_SIDE_NEIGHBOURS = 6  # ... then the vote of this many nearest cards by root
ARM_MARCH_M = 0.002      # a ring inside an arm is carried out along its side in steps of this ...
ARM_MARCH_STEPS = 200    # ... at most this many (0.4 m)
STIFFNESS_NEW = 0.45     # a chain made here: the median of HairDeck's chains' (0.28 to 0.57 in its frame) when it drew any, else this
BODY_SKIN_PRIOR = 0.05   # past them it fades to the head over a few of its edges (about 10 mm): a part of the body far from every
#                          card rides the head
GROOVE_FORM = 50         # rounds of averaging that take the body's grooves and ridges off it (its form: about 15 mm on its 2 to 3 mm
#                          edges; the grooves are 10 to 20 mm wide): its relief is its height over that form
GROOVE_SMOOTH = 12       # rounds the relief's slopes (and then the strands' direction) are averaged with the neighbours'
GROOVE_SURE = 0.5        # where the relief's slopes are this one-sided, (l1 - l2) / (l1 + l2), the grooves alone say the strands'
#                          direction; less, the meridian from the hair's crown decides with them
POLE_STEP_DEG = 5.0      # the hair's crown (where its strands part from or gather to) is sought on directions this far apart
UV_PRIOR_M = 0.03        # the body's UVs keep to the meridians' (u round the crown, v down from it) beyond about this
# the cards and the body
INSIDE_M = 0.001         # a card wholly this deep inside the body is pointless (the body is that hair): left out (a card with a chain stays:
#                          the rig's chains collide by what their cards carry)


def y_up(p: np.ndarray) -> np.ndarray:
    """Blender's axes (Z up, the face toward -Y) to the character frame's (Y up, the face toward +Z)."""
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


@dataclass(frozen=True)
class Drawn:
    """The hair as HairDeck drew it, in the character frame's axes, HairDeck's head frame and units."""
    vertices: np.ndarray       # (n, 3)
    faces: np.ndarray          # (m, 3) without degenerate triangles
    uv: np.ndarray             # (n, 2) v up, into the atlas
    card: np.ndarray           # (n,)
    ring: np.ndarray           # (n,) global ring index (4 vertices a ring)
    ring_card: np.ndarray      # (R,)
    chain: np.ndarray          # (n,) -1: rides the head
    seg: np.ndarray
    seg2: np.ndarray
    alpha: np.ndarray
    weight: np.ndarray
    chains: list[np.ndarray]   # per chain (k, 3) joints, root first
    stiffness: np.ndarray      # (C,)
    width: float               # HairDeck's face width
    anchor: np.ndarray         # (3,) the top of its face
    atlas: np.ndarray | None   # (h, w, 3) uint8 sRGB

    @property
    def roots(self) -> np.ndarray:
        """Each card's first ring (its vertex ids, (cards, 4))."""
        first = np.r_[True, self.card[1:] != self.card[:-1]]
        start = np.where(first)[0]
        return start[:, None] + np.arange(4)[None]


def read_drawn(path: str | Path) -> Drawn:
    """`hair_rig.npz` read and checked; a file that is not HairDeck's says what is wrong."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in REQUIRED if k not in z.files]
        if missing:
            raise ValueError(f"The hair model's hair_rig.npz is not HairDeck's: it has no {', '.join(missing)}.")
        d = {k: np.asarray(z[k]) for k in z.files}
    V = y_up(d["V"])
    n = len(V)
    F = np.asarray(d["F"], np.int64)
    if V.ndim != 2 or n == 0 or not np.all(np.isfinite(V)):
        raise ValueError("The hair model's hair_rig.npz has no cards, or vertices that are not numbers.")
    if F.ndim != 2 or F.shape[1] != 3 or F.min() < 0 or F.max() >= n:
        raise ValueError("The hair model's hair_rig.npz: its triangles point at vertices it does not have.")
    per = {k: np.asarray(d[k]) for k in ("UV", "vcard", "vchain", "vseg", "vseg2", "valpha", "vw")}
    if any(len(a) != n for a in per.values()):
        raise ValueError("The hair model's hair_rig.npz: its per-vertex arrays do not all have one row per vertex.")
    card = per["vcard"].astype(np.int64)
    if np.any(np.diff(card) < 0):
        raise ValueError("The hair model's hair_rig.npz: its cards are not one after another.")
    first = np.r_[True, card[1:] != card[:-1]]
    start = np.where(first)[0]
    sizes = np.diff(np.r_[start, n])
    if np.any(sizes % 4) or np.any(sizes < 8):
        raise ValueError("The hair model's hair_rig.npz: its cards are not rings of four vertices, at least two a card.")
    ring = (np.arange(n) - np.repeat(start, sizes)) // 4 + np.repeat(np.r_[0, np.cumsum(sizes // 4)[:-1]], sizes)
    ring_card = card[::4]
    ptr = np.asarray(d["chain_ptr"], np.int64)
    J = y_up(np.asarray(d["chain_J"], np.float64).reshape(-1, 3))
    chains = [J[a:b] for a, b in zip(ptr[:-1], ptr[1:])]
    stiffness = np.asarray(d["stiffness"], np.float64).reshape(-1)
    if len(stiffness) != len(chains) or any(len(c) < 2 for c in chains) or ptr[-1] != len(J):
        raise ValueError("The hair model's hair_rig.npz: its chains do not match their stiffness or have fewer than two joints.")
    chain = per["vchain"].astype(np.int64)
    seg, seg2 = per["vseg"].astype(np.int64), per["vseg2"].astype(np.int64)
    on = chain >= 0
    if on.any():
        if chain.max() >= len(chains):
            raise ValueError("The hair model's hair_rig.npz binds vertices to a chain it does not have.")
        segs = np.array([len(c) - 1 for c in chains])[chain[on]]
        if np.any(seg[on] >= segs) or np.any(seg2[on] >= segs) or np.any(seg[on] < 0) or np.any(seg2[on] < 0):
            raise ValueError("The hair model's hair_rig.npz binds vertices to chain segments that do not exist.")
    a, b, c = (V[F[:, i]] for i in range(3))
    keep = (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-14) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    atlas = d.get("atlas")
    if atlas is not None:
        atlas = np.asarray(atlas, np.uint8)
        if atlas.ndim != 3 or atlas.shape[2] < 3:
            raise ValueError("The hair model's hair_rig.npz: its atlas is not a colour picture.")
        atlas = atlas[..., :3]
    return Drawn(vertices=V, faces=F[keep], uv=np.asarray(per["UV"], np.float64), card=card, ring=ring, ring_card=ring_card,
                 chain=chain, seg=seg, seg2=seg2, alpha=np.clip(per["valpha"].astype(np.float64), 0, 1),
                 weight=np.clip(per["vw"].astype(np.float64), 0, 1), chains=chains, stiffness=stiffness, width=float(d["W"]),
                 anchor=y_up(np.asarray(d["canon_anchor"], np.float64)), atlas=atlas)


# ---------------------------------------------------------------------------------------------------------------- the cards


def inner_caps(d: Drawn, faces: np.ndarray | None = None) -> np.ndarray:
    """Which triangles are the caps HairDeck closes every ring with inside its tube (all three corners on one ring that is
    neither its card's first nor its last); each card's root and tip caps stay, so the tube is still closed."""
    F = d.faces if faces is None else np.asarray(faces, np.int64)
    r = d.ring[F]
    one = (r[:, 0] == r[:, 1]) & (r[:, 1] == r[:, 2])
    first = np.r_[True, d.ring_card[1:] != d.ring_card[:-1]]
    last = np.r_[d.ring_card[1:] != d.ring_card[:-1], True]
    return one & ~first[r[:, 0]] & ~last[r[:, 0]]


def outward(V: np.ndarray, faces: np.ndarray, d: Drawn) -> tuple[np.ndarray, int]:
    """The cards' triangles each wound to face out of its card: a card whose closed tube encloses a negative volume (HairDeck
    winds a mirrored card the other way round) has all its triangles turned. Returns the faces and how many cards were turned."""
    F = np.asarray(faces, np.int64).copy()
    a, b, c = (np.asarray(V, np.float64)[F[:, k]] for k in range(3))
    card = d.card[F[:, 0]]
    volume = np.zeros(int(d.card.max()) + 1)
    np.add.at(volume, card, np.einsum("ij,ij->i", a - a.mean(axis=0), np.cross(b - a.mean(axis=0), c - a.mean(axis=0))))
    turn = volume < 0
    F[turn[card]] = F[turn[card]][:, ::-1]
    return F, int(turn.sum())


def ring_centres(V: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Each ring's centre (the mean of its four vertices)."""
    centre = np.zeros((int(ring.max()) + 1, 3))
    np.add.at(centre, ring, np.asarray(V, np.float64) / 4.0)
    return centre


def ring_arc(centre: np.ndarray, ring_card: np.ndarray) -> np.ndarray:
    """Each ring's distance from its card's root along the card (through the rings' centres)."""
    first = np.r_[True, ring_card[1:] != ring_card[:-1]]
    step = np.r_[0.0, np.linalg.norm(np.diff(centre, axis=0), axis=1)]
    step[first] = 0.0
    total = np.cumsum(step)
    return total - total[np.maximum.accumulate(np.where(first, np.arange(len(step)), 0))]


def taper(V: np.ndarray, d: Drawn, length: float = TAPER_M, root: float = TAPER_ROOT, tip_length: float = TIP_M,
          tip: float = TAPER_TIP) -> np.ndarray:
    """The cards narrowed at both ends (width and thickness about the ring's centre): `root` of the drawn size at the root, full
    `length` along the card, so no blunt end stands on the head; and `tip` of it at the tip, full `tip_length` before it, so the
    ends thin out like hair instead of stopping square. Smoothly between."""
    V = np.asarray(V, np.float64)
    centre = ring_centres(V, d.ring)
    arc = ring_arc(centre, d.ring_card)
    total = np.zeros(int(d.ring_card.max()) + 1)
    np.maximum.at(total, d.ring_card, arc)

    def ease(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    f = (root + (1.0 - root) * ease(arc / length)) * (tip + (1.0 - tip) * ease((total[d.ring_card] - arc) / tip_length))
    return centre[d.ring] + (V - centre[d.ring]) * f[d.ring, None]


def flatten(V: np.ndarray, d: Drawn, most: float = CARD_THICK_M, wide=CARD_WIDE_M) -> np.ndarray:
    """The cards made no thicker than `most` (each ring's middle vertices, 1 and 3, brought toward its centre) and no wider than
    `wide` (its edges, 0 and 2): with the body under them a card is a lock lying on the hair, not a tube or a panel standing off
    it. Each ring keeps its centre, so each card its curve."""
    R4 = np.asarray(V, np.float64).reshape(-1, 4, 3).copy()
    centre = R4.mean(axis=1)
    for pair, limit in (((1, 3), most), ((0, 2), wide)):  # `wide` one for all, or one a ring
        size = np.linalg.norm(R4[:, pair[0]] - R4[:, pair[1]], axis=1)
        f = np.minimum(1.0, limit / np.maximum(size, 1e-12))[:, None]
        for k in pair:
            R4[:, k] = centre + (R4[:, k] - centre) * f
    return R4.reshape(-1, 3)


def min_size(V: np.ndarray, d: Drawn) -> np.ndarray:
    """The cards with no ring narrower than MIN_WIDTH_M across (vertices 0 and 2) or thinner than MIN_THICK_M (1 and 3): a ring
    that small takes the offsets of the nearest ring of its card that is not, at the least size. Each ring keeps its centre."""
    R4 = np.asarray(V, np.float64).reshape(-1, 4, 3).copy()
    centre = R4.mean(axis=1)
    off = R4 - centre[:, None]
    for pair, least in (((0, 2), MIN_WIDTH_M), ((1, 3), MIN_THICK_M)):
        size = np.linalg.norm(off[:, pair[0]] - off[:, pair[1]], axis=1)
        small = np.where(size < least)[0]
        if not len(small):
            continue
        good = np.where(size >= least)[0]
        for r in small:
            same = good[d.ring_card[good] == d.ring_card[r]]
            if not len(same):
                continue
            k = same[np.argmin(np.abs(same - r))]
            unit = off[k][list(pair)] / np.maximum(size[k], 1e-12)
            for j, q in enumerate(pair):
                off[r, q] = unit[j] * least
    return (centre[:, None] + off).reshape(-1, 3)


def card_normals(V: np.ndarray, faces: np.ndarray, solid: "Solid", out: float = CARD_NORMAL_OUT,
                 around: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """The cards' normals: smooth over their triangles (R.vertex_normals), bent `out` of the way toward the outward normal
    under them (the body's smooth normal at its nearest point when `around` is the body and the point is within NORMAL_NEAR_M, the
    skin's where the lock hangs beyond the body: a lock hanging past the body's edge took the body's edge normal and read as a
    silver ribbon: it takes its own smooth normal, turned to its outer side; between, by distance), every side alike: the
    cards shade as one head of hair with the body under them, not as tubes whose edges catch the light as thin bright lines; their
    side toward the head is turned out too (seen from below or behind it lies in the hair's own shade instead of catching the
    room's light as grey glints); unit length."""
    from anatomy.grow import rig as R

    own = R.vertex_normals(V, faces)
    _, up = solid.nearest(V)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-20)
    # a ribbon's smooth normal, on its outer side: turned over by how far it lies against the outward one, through the outward one
    # where it lies across it (a hard turn at a right angle gave the neighbouring vertices of a card's edge opposite normals)
    side = np.clip(np.einsum("ij,ij->i", own, up) / NORMAL_SIDE, -1.0, 1.0)[:, None]
    own = own * side + up * (1.0 - np.abs(side))
    own /= np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-20)
    if around is not None and len(around[1]):
        body, far = smooth_normals(around, V, distance=True)
        near = np.clip(1.0 - (far - NORMAL_NEAR_M) / NORMAL_NEAR_M, 0.0, 1.0)[:, None]
        up = near * body + (1.0 - near) * own
    else:
        up = own
    n = (1.0 - out) * own + out * up
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def colours_along(d: Drawn) -> np.ndarray:
    """HairDeck's colours along each card as one sRGB colour a ring (its atlas read at the ring's vertices' UVs, the four
    averaged), per vertex (n, 3) 0..1; DEFAULT_RGB without an atlas."""
    if d.atlas is None:
        return np.tile(DEFAULT_RGB, (len(d.vertices), 1))
    h, w = d.atlas.shape[:2]
    px = np.clip(np.floor(d.uv[:, 0] * w), 0, w - 1).astype(np.int64)
    py = np.clip(np.floor((1.0 - d.uv[:, 1]) * h), 0, h - 1).astype(np.int64)
    rgb = d.atlas[py, px, :3].astype(np.float64) / 255.0
    per = np.zeros((int(d.ring.max()) + 1, 3))
    np.add.at(per, d.ring, rgb / 4.0)
    return per[d.ring]


def card_uv(V: np.ndarray, d: Drawn) -> np.ndarray:
    """UVs for the strand tile (v up): v the arc length from the card's root over TILE_V_M, u the place across the card's width
    (its vertices 0 and 2 the two edges, 1 and 3 the middle) over TILE_U_M plus a phase per card, so the streaks have one width in
    millimetres on every card and run along it. Vertices 1 and 3 sit UV_SKEW_M along and back, so a cap's triangles have UVs
    with an area (a viewer builds the strands' tangent frame from them: a cap with none draws as a white or black shard)."""
    V = np.asarray(V, np.float64)
    centre = ring_centres(V, d.ring)
    arc = ring_arc(centre, d.ring_card)
    ring_v = V.reshape(-1, 4, 3)
    half = 0.5 * np.linalg.norm(ring_v[:, 0] - ring_v[:, 2], axis=1)
    side = np.tile([-1.0, 0.0, 1.0, 0.0], len(half))
    phase = (d.card * 0.6180339887) % 1.0
    skew = np.tile([0.0, 1.0, 0.0, -1.0], len(half)) * UV_SKEW_M  # a cap's corners never share one v: its UVs have an area
    return np.stack([phase + side * half[d.ring] / TILE_U_M, (arc[d.ring] + skew) / TILE_V_M], axis=1)


def strand_uv(V: np.ndarray, d: Drawn, opaque: np.ndarray) -> np.ndarray:
    """UVs onto hair_look.strand_atlas (v up): u across the card inside one pattern's block (a card takes pattern `card` golden-ratio
    steps in ATLAS_PATTERNS, the `opaque` cards, a mask over card ids, the opaque block), v the share of the card's length from its root
    (0 at the root, 1 at the tip: the strands end where they end, whatever the card's length). Vertices 1 and 3 sit a hair along and back
    (UV_SKEW), so a cap's triangles have UVs with an area."""
    from anatomy.grow import hair_look as L

    V = np.asarray(V, np.float64)
    centre = ring_centres(V, d.ring)
    arc = ring_arc(centre, d.ring_card)
    last = np.zeros(int(d.ring_card.max()) + 1)
    np.maximum.at(last, d.ring_card, arc)
    along = arc / np.maximum(last[d.ring_card], 1e-6)
    ring_v = along[d.ring] + np.tile([0.0, 1.0, 0.0, -1.0], len(centre))[: len(d.ring)] * 0.002
    x = 0.5 + 0.5 * np.tile([-1.0, 0.0, 1.0, 0.0], len(centre))[: len(d.ring)]
    k = L.ATLAS_PATTERNS
    block = np.where(np.asarray(opaque, bool)[d.card], k, np.floor(((d.card * 0.6180339887) % 1.0) * k)).astype(np.float64)
    u = (block * L.ATLAS_COLS + L.ATLAS_GUTTER + (L.ATLAS_COLS - 2 * L.ATLAS_GUTTER) * x) / (L.ATLAS_COLS * (k + 2))
    return np.stack([u, ring_v], axis=1)


def body_strand_uv(uv: np.ndarray) -> np.ndarray:
    """The body's UVs (body_uv's, tile units) into the atlas' last block, mirrored (a cosine of them, so continuous across the whole
    body and never off the block): the body is opaque, dark, with soft streaks."""
    from anatomy.grow import hair_look as L

    k = L.ATLAS_PATTERNS
    # (each a cosine of one coordinate, the other's sine added a little: a triangle on a turn of one still has an area in the other)
    u = 0.5 - 0.45 * np.cos(np.pi * uv[:, 0] / 2.0) + 0.05 * np.sin(np.pi * uv[:, 1] / 3.0)
    v = 0.5 - 0.45 * np.cos(np.pi * uv[:, 1] / 8.0) + 0.05 * np.sin(np.pi * uv[:, 0] / 1.7)
    inner = L.ATLAS_COLS - 2 * L.ATLAS_GUTTER
    return np.stack([((k + 1) * L.ATLAS_COLS + L.ATLAS_GUTTER + inner * u) / (L.ATLAS_COLS * (k + 2)), 0.02 + 0.96 * v], axis=1)


# ---------------------------------------------------------------------------------------------------------------- the head


@dataclass(frozen=True)
class Similarity:
    scale: float
    rotation: np.ndarray     # (3, 3)
    translation: np.ndarray  # (3,)

    def apply(self, p: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(p, np.float64) @ self.rotation.T + self.translation

    def as_dict(self) -> dict[str, Any]:
        return {"scale": float(self.scale), "rotation": self.rotation.tolist(), "translation": self.translation.tolist(),
                "from": "HairDeck's head frame in the character frame's axes (hair_rig.npz's (x, z, -y))"}


def cranium(V: np.ndarray, regions: dict[str, np.ndarray]) -> np.ndarray:
    """The solved head's vertices above the eyes' line, without the ears, the eyes, the lids and the mouth."""
    out = np.intersect1d(regions["head"], regions["skin"])
    for name in ("ear_l", "ear_r", "eye_l", "eye_r", "eyeball_l", "eyeball_r", "mouth", "lips"):
        out = np.setdiff1d(out, regions.get(name, np.zeros(0, np.int64)))
    eye_y = float(np.mean([V[regions[f"eyeball_{s}"], 1].mean() for s in "lr"]))
    return out[V[out, 1] > eye_y]


def _scene(V: np.ndarray, F: np.ndarray):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return scene


def _closest(scene, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    hit = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(P, np.float32)))
    return hit["points"].numpy().astype(np.float64), hit["primitive_normals"].numpy().astype(np.float64)


def _trimmed(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(src - dst, axis=1)
    return d <= np.quantile(d, 1.0 - TRIM)


def register(proxy_v: np.ndarray, proxy_f: np.ndarray, skin_v: np.ndarray, skin_f: np.ndarray, ids: np.ndarray
             ) -> tuple[Similarity, dict[str, Any]]:
    """The similarity taking HairDeck's head (the proxy, character axes, HairDeck's units) onto the solved cranium (`ids` of
    `skin_v`, the skin `skin_f`), and what was measured: {startScale, scale, translation, residualMm, rounds, ...}."""
    P = np.asarray(skin_v, np.float64)[ids]
    if len(P) < 50:
        raise ValueError("The solved head has too little cranium above the eyes to place the hair on.")
    q = np.asarray(proxy_v, np.float64)
    q_lo, q_hi = q.min(axis=0), q.max(axis=0)
    p_lo, p_hi = P.min(axis=0), P.max(axis=0)
    s = float((p_hi[0] - p_lo[0]) / max(q_hi[0] - q_lo[0], 1e-9))
    start = s
    t = np.array([0.5 * (p_lo[0] + p_hi[0]) - s * 0.5 * (q_lo[0] + q_hi[0]), p_hi[1] - s * q_hi[1], p_lo[2] - s * q_lo[2]])
    upper = q[q[:, 1] >= 0.5 * (q_lo[1] + q_hi[1])]
    keep_f = np.asarray(skin_f, np.int64)[np.isin(skin_f, ids).all(axis=1)]
    skin_scene = _scene(skin_v, keep_f)
    rounds = 0
    for rounds in range(1, REGISTER_ROUNDS + 1):
        proxy_scene = _scene(s * q + t, proxy_f)
        on_proxy, _ = _closest(proxy_scene, P)
        a = _trimmed(P, on_proxy)
        src_a, dst_a = (on_proxy[a] - t) / s, P[a]          # proxy-frame points and where they should go
        moved = s * upper + t
        on_skin, _ = _closest(skin_scene, moved)
        b = _trimmed(moved, on_skin)
        src = np.concatenate([src_a, upper[b]])
        dst = np.concatenate([dst_a, on_skin[b]])
        sm, dm = src.mean(axis=0), dst.mean(axis=0)
        s_new = float(np.sum((src - sm) * (dst - dm)) / max(np.sum((src - sm) ** 2), 1e-18))
        t_new = dm - s_new * sm
        step = abs(s_new - s) * float(np.ptp(q, axis=0).max()) + float(np.linalg.norm(t_new - t))
        s, t = s_new, t_new
        if step < 1e-6:
            break
    on_proxy, _ = _closest(_scene(s * q + t, proxy_f), P)
    dist = np.linalg.norm(P - on_proxy, axis=1)
    sim = Similarity(scale=s, rotation=np.eye(3), translation=t)
    return sim, {"startScale": start, "scale": s, "translation": t.tolist(), "rounds": rounds,
                 "residualMm": 1000.0 * float(np.sqrt(np.mean(dist ** 2))), "p90Mm": 1000.0 * float(np.quantile(dist, 0.9)),
                 "points": int(len(P)), "craniumWidthMm": 1000.0 * float(p_hi[0] - p_lo[0])}


class Solid:
    """The skin as a solid (the mouth closed across its opening): signed distances (negative inside) and the outward normal at
    the nearest point."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V, self.F = np.asarray(V, np.float64), np.asarray(F, np.int64)
        self.scene = _scene(self.V, self.F)

    def signed(self, P: np.ndarray) -> np.ndarray:
        import open3d as o3d

        if not len(P):
            return np.zeros(0)
        return self.scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(P, np.float32)), nsamples=3
                                                  ).numpy().astype(np.float64)

    def nearest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _closest(self.scene, P)


def head_solid(V: np.ndarray, faces: np.ndarray, regions: dict[str, np.ndarray], fine: Any = None) -> Solid:
    """The skin with the mouth's bag closed (rig_face.closed_body): what no hair may enter. With the fine skin (relief.FineSkin,
    the surface the rig draws: the base subdivided once and laid on the sculpt's forms, up to millimetres off it), that surface,
    its mouth closed as the base's is (each fine vertex moved as the mean of its two base vertices' closing moves)."""
    from anatomy.grow.rig_face import closed_body

    skin_f = np.asarray(faces, np.int64)[np.isin(faces, regions["skin"]).all(axis=1)]
    closed = closed_body(V, skin_f, regions)
    if fine is None:
        return Solid(closed, skin_f)
    sk = np.asarray(regions["skin"], np.int64)
    move = (closed - np.asarray(V, np.float64))[sk]
    return Solid(fine.vertices + 0.5 * (move[fine.source[:, 0]] + move[fine.source[:, 1]]), fine.faces)


def _push(solid: Solid, P: np.ndarray, clearance) -> tuple[np.ndarray, np.ndarray]:
    """Per point: how far it must move out (0 when it is clearance or more outside: one for all, or one a point) and the vector
    that does it."""
    sd = solid.signed(P)
    clearance = np.broadcast_to(np.asarray(clearance, np.float64), sd.shape)
    need = np.maximum(clearance - sd, 0.0)
    vec = np.zeros_like(P)
    bad = need > 1e-7
    if bad.any():
        near, normal = solid.nearest(P[bad])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        vec[bad] = near + clearance[bad, None] * normal - P[bad]
        # a point outside but too near goes straight out along the normal
        out = sd[bad] >= 0
        vec[np.where(bad)[0][out]] = normal[out] * need[bad][out, None]
    return need, vec


def _smooth_along(D: np.ndarray, ring_card: np.ndarray) -> np.ndarray:
    """Each ring's move averaged with its neighbours' on the same card (1/4, 1/2, 1/4; a card's ends with themselves)."""
    prev = np.r_[0, np.arange(len(D) - 1)]
    nxt = np.r_[np.arange(1, len(D)), len(D) - 1]
    prev = np.where(ring_card[prev] == ring_card, prev, np.arange(len(D)))
    nxt = np.where(ring_card[nxt] == ring_card, nxt, np.arange(len(D)))
    return 0.25 * D[prev] + 0.5 * D + 0.25 * D[nxt]


def seat(V: np.ndarray, ring: np.ndarray, ring_card: np.ndarray, solid: Solid, clearance=CLEARANCE_M,
         rounds: int = SEAT_ROUNDS) -> tuple[np.ndarray, dict[str, Any]]:
    """The cards moved out of the skin (see the module docstring, 2) to `clearance` (one for all, or one a vertex):
    (vertices, {insideBefore, closeBefore, rounds, movedRings, forcedVertices, insideAfter, insideAfterCount, mostMovedMm,
    meanMovedMm})."""
    V = np.asarray(V, np.float64)
    before = solid.signed(V)
    D = np.zeros((int(ring.max()) + 1, 3))
    used = 0
    for used in range(1, rounds + 1):
        P = V + D[ring]
        need, vec = _push(solid, P, clearance)
        if not (need > 1e-6).any():
            used -= 1
            break
        worst = np.full(len(D), -1.0)
        np.maximum.at(worst, ring, need)
        pick = np.zeros(len(D), np.int64)
        is_worst = (need > 1e-6) & (need >= worst[ring])
        pick[ring[is_worst]] = np.where(is_worst)[0]
        rows = worst > 1e-6
        D[rows] += vec[pick[rows]]
        D = _smooth_along(D, ring_card)
    P, forced = _out(solid, V + D[ring], clearance)
    P, pulled = _pull_back(solid, P, ring, ring_card, clearance)
    forced |= pulled
    after = solid.signed(P)
    moved = np.linalg.norm(P - V, axis=1)
    return P, {"insideBefore": float((before < 0).mean()), "closeBefore": float((before < clearance).mean()),
               "rounds": used, "movedRings": int((np.linalg.norm(D, axis=1) > 1e-5).sum()), "forcedVertices": int(forced.sum()),
               "insideAfter": float((after < 0).mean()), "insideAfterCount": int((after < 0).sum()),
               "mostMovedMm": 1000.0 * float(moved.max()), "meanMovedMm": 1000.0 * float(moved.mean())}


PULL_SHARES = (0.25, 0.5, 0.75, 1.0)  # how far toward the ring before it a stuck vertex is drawn, shortest first
PULL_RINGS = 3  # ... and toward the ring before that, up to this many rings back


def _pull_back(solid: Solid, P: np.ndarray, ring: np.ndarray, ring_card: np.ndarray, clearance) -> tuple[np.ndarray, np.ndarray]:
    """Vertices the pushes left inside (a pit the swept body's filled slices left, where the way out along the gradient only goes
    deeper: a fringe tip against Rina's brow, 4 mm in) drawn toward the same vertex of the ring before them on the card (the one after
    for a card's first ring): the card there is shorter, never moved across the face. Returns the points and which moved."""
    P = np.asarray(P, np.float64).copy()
    moved = np.zeros(len(P), bool)
    want = np.broadcast_to(np.asarray(clearance, np.float64), (len(P),))
    stuck = np.flatnonzero(solid.signed(P) < want - 1e-6)
    if not len(stuck):
        return P, moved
    r = ring[stuck]
    todo = np.ones(len(stuck), bool)
    for back in range(1, PULL_RINGS + 1):  # the ring `back` before (the cards' first rings: after), nearer and nearer to the root
        other = np.clip(np.where(ring_card[np.clip(r - back, 0, len(ring_card) - 1)] == ring_card[r], r - back, r + back), 0, len(ring_card) - 1)
        goal = P[np.searchsorted(ring, other) + stuck - np.searchsorted(ring, r)]
        for share in PULL_SHARES:
            Q = P[stuck] + share * (goal - P[stuck])
            ok = todo & (solid.signed(Q) >= want[stuck] - 1e-6)
            P[stuck[ok]] = Q[ok]
            moved[stuck[ok]] = True
            todo &= ~ok
    return P, moved


def _out(solid: Solid, P: np.ndarray, clearance) -> tuple[np.ndarray, np.ndarray]:
    """Points pushed out to `clearance` one by one, again where a push at a crease landed short (three times at most); returns
    them and which moved."""
    P = np.asarray(P, np.float64).copy()
    moved = np.zeros(len(P), bool)
    for _ in range(3):
        need, vec = _push(solid, P, clearance)
        bad = need > 1e-6
        if not bad.any():
            break
        P[bad] += vec[bad]
        moved |= bad
    return P, moved


def over_the_body(P: np.ndarray, solid: Solid, head: "Head") -> np.ndarray:
    """Which points lie inside the skin, or within NECK_NEAR_M of it, with the skin's nearest part the neck, the shoulders or the
    torso rather than the head, or anywhere within NECK_NEAR_M of the rest of the skin (the chin and the jaw lie nearer, over the
    throat): hair there is seated NECK_CLEAR_M off the skin."""
    P = np.asarray(P, np.float64)
    on, _ = solid.nearest(P)
    return (solid.signed(P) < NECK_NEAR_M) & (head.over_rest(on) | head.near_rest(P, NECK_NEAR_M))


def seat_points(P: np.ndarray, solid: Solid, clearance) -> tuple[np.ndarray, int]:
    """Points moved out of the skin to `clearance` (one for all, or one a point: the chains' joints); returns them and how many moved."""
    out, moved = _out(solid, P, clearance)
    return out, int(moved.sum())


def root_heights(solid: Solid, V: np.ndarray, roots: np.ndarray) -> np.ndarray:
    """Each card's root (its first ring's centre) above the skin, metres."""
    return solid.signed(V[roots].mean(axis=1))


# ---------------------------------------------------------------------------------------------------------------- the sculpt's hair


def solid_part(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The sculpt's hair without its crumbs: its connected pieces with at least SCULPT_CRUMB of its triangles. Returns the faces
    kept and how many pieces were dropped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    F = np.asarray(F, np.int64)
    n = len(V)
    m = coo_matrix((np.ones(3 * len(F)), (np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]])), shape=(n, n))
    _, label = connected_components(m, directed=False)
    sizes = np.bincount(label[F[:, 0]], minlength=label.max() + 1)
    keep = sizes >= SCULPT_CRUMB * len(F)
    return np.asarray(V), F[keep[label[F[:, 0]]]], int((sizes > 0).sum() - keep.sum())


# ---------------------------------------------------------------------------------------------------------------- the scalp


def skin_graph(V: np.ndarray, faces: np.ndarray):
    """The skin's edges as a sparse symmetric matrix of their lengths (n, n)."""
    from scipy.sparse import coo_matrix

    F = np.asarray(faces, np.int64)
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    n = len(V)
    return coo_matrix((np.r_[length, length], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def _parts(graph, mask: np.ndarray) -> np.ndarray:
    """Connected parts of the vertices in `mask` (labels; -1 outside it)."""
    from scipy.sparse import diags
    from scipy.sparse.csgraph import connected_components

    keep = diags(mask.astype(np.float64))
    _, label = connected_components(keep @ graph @ keep, directed=False)
    return np.where(mask, label, -1)


def footprint(V: np.ndarray, skin_f: np.ndarray, room: np.ndarray, reach: np.ndarray, limit: float) -> tuple[np.ndarray, dict]:
    """Where hair grows on the skin (a mask over V): the vertices of `room` (where a scalp can be, carrier.scalp_room) whose
    `reach` (per vertex of V: the distance to the sculpt's hair solid, or to the nearest card root) is within `limit`, without
    specks (parts of fewer than FOOT_SPECK vertices: a lock touching the skin), with holes closed (a part of the skin wholly
    surrounded by it and wholly inside `room` is hair). Returns the mask and {near, specks,
    closed}."""
    graph = skin_graph(V, skin_f)
    used = np.zeros(len(V), bool)
    used[np.unique(skin_f)] = True
    in_room = np.zeros(len(V), bool)
    in_room[room] = True
    near = in_room & used & (np.asarray(reach) <= limit)
    foot = near.copy()
    label = _parts(graph, foot)
    sizes = np.bincount(label[foot]) if foot.any() else np.zeros(0, np.int64)
    specks = foot & (sizes[np.maximum(label, 0)] < FOOT_SPECK)
    foot &= ~specks
    rest = used & ~foot
    label = _parts(graph, rest)
    closed = 0
    for k in np.unique(label[rest]):
        part = label == k
        if in_room[part].all():
            foot |= part
            closed += int(part.sum())
    return foot, {"near": int(near.sum()), "specks": int(specks.sum()), "closed": closed}


def _hemisphere(n: int) -> np.ndarray:
    """`n` directions over the upper hemisphere (z up), cosine weighted (a Fibonacci spiral on the disc lifted to the sphere)."""
    k = np.arange(n) + 0.5
    r = np.sqrt(k / n)
    a = np.pi * (3.0 - np.sqrt(5.0)) * k
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(np.maximum(1.0 - r * r, 0.0))], 1)


def hidden(P: np.ndarray, N: np.ndarray, hair: tuple[np.ndarray, np.ndarray], reach: float = HIDE_REACH_M,
           rays: int = HIDE_RAYS, lean: float = 0.0) -> np.ndarray:
    """Per skin point (`P`, its outward normal `N`) the share of what it sees (rays cosine weighted about its normal) that the
    sculpt's hair hides within `reach`: skin under hair standing off the skull is hidden, a forehead between parted hair is not.
    `lean` tips the rays' axis up (the normal plus `lean` of straight up): hair hangs, so what covers a temple or a forehead
    comes from above it."""
    import open3d as o3d

    P, N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    if not len(P):
        return np.zeros(0)
    if lean:
        N = N + lean * np.array([0.0, 1.0, 0.0])
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
    scene = _scene(*hair)
    local = _hemisphere(rays)
    helper = np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    a = np.cross(N, helper)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(N, a)
    d = local[None, :, :1] * a[:, None] + local[None, :, 1:2] * b[:, None] + local[None, :, 2:] * N[:, None]
    origin = np.broadcast_to((P + 1e-4 * N)[:, None], d.shape)
    t = scene.cast_rays(o3d.core.Tensor(np.concatenate([origin, d], -1).reshape(-1, 6).astype(np.float32)))["t_hit"].numpy()
    return (t.reshape(len(P), rays) <= reach).mean(axis=1)


class ScalpBounds:
    """Where a scalp can be by the head's own proportions, as smooth bounds on any point (not the skin's triangles): never within
    EAR_MARGIN_M of an ear; in front of an ear (its frontmost point) no lower than SIDEBURN of its height below its top; behind
    it no lower than NAPE_BELOW_EAR_M below its lowest point. `front`: EAR_FRONT_M and more in front of the ears, where the
    design's pictures show the hairline (the forehead, the temples) and the sculpt's hair says where it runs; nearer and behind,
    the hair hides it and these bounds alone say."""

    def __init__(self, V: np.ndarray, regions: dict[str, np.ndarray]):
        from scipy.spatial import cKDTree

        self.ears = []
        for side in ("ear_l", "ear_r"):
            E = np.asarray(V, np.float64)[regions[side]]
            self.ears.append({"centre": E.mean(axis=0), "top": float(E[:, 1].max()), "bottom": float(E[:, 1].min()),
                              "front": float(E[:, 2].max()), "tree": cKDTree(E)})

    def __call__(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(allowed, front) per point."""
        P = np.asarray(P, np.float64)
        d = np.stack([np.abs(P[:, 0] - e["centre"][0]) for e in self.ears], 1)
        side = np.argmin(d, axis=1)
        allowed, front = np.ones(len(P), bool), np.zeros(len(P), bool)
        for k, e in enumerate(self.ears):
            on = side == k
            Q = P[on]
            ahead = Q[:, 2] > e["front"]
            low = np.where(ahead, Q[:, 1] < e["top"] - SIDEBURN * (e["top"] - e["bottom"]), Q[:, 1] < e["bottom"] - NAPE_BELOW_EAR_M)
            allowed[on] = ~low & (e["tree"].query(Q)[0] >= EAR_MARGIN_M)
            front[on] = Q[:, 2] > e["front"] + EAR_FRONT_M
        return allowed, front


PATCH_MAX_M2 = 0.0025    # a bare part larger than this (25 cm2) is the face, the neck, the rest of the body outside: not a patch in the hair
FACE_PATCH_M = 0.01      # a bare part within this of the face's skin is the face
OUTLINE_M = 0.0015       # a sample of the hairline is on its outline when a sample of the other kind lies this near
SMOOTH_M = 0.003         # the outline's smoothed form: the hair closed and opened by a ball this big
HARD_M = 0.002           # opaque hair this near the skin at the outline is a hard edge: the soft edge is a layer of strands thinning out


SILHOUETTE_PIXEL_M = 0.003  # silhouette_cover's raster: a pixel's side
SILHOUETTE_CLOSE_M = 0.006  # the raw cards' projection is closed by this (the slits between neighbouring ribbons are the model's mass)
SILHOUETTE_TIPS_M = 0.08    # the hair's lowest part, this much above its lowest card, is left out: the tips keep their strands


HOLE_CLOSE_M = 0.02       # the hair mass's silhouette for `holes`: the cards' projection closed by this (the gaps between locks are inside it)
HOLE_MIN_M2 = 0.0001      # a see-through region inside the mass larger than this (1 cm2) is a hole
VIEWS = {"front": 0.0, "threeQuarter": 45.0, "side": 90.0, "back": 180.0}  # the camera's azimuth about the vertical axis from +z toward +x


def _project(V: np.ndarray, azimuth: float) -> tuple[np.ndarray, np.ndarray]:
    """(picture coordinates (u right, v up), depth toward the camera) of points seen from the camera at `azimuth` degrees round the
    vertical axis from +z toward +x (orthographic)."""
    a = np.radians(azimuth)
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    toward = np.array([np.sin(a), 0.0, np.cos(a)])
    V = np.asarray(V, np.float64)
    return np.stack([V @ right, V[:, 1]], 1), V @ toward


def silhouette_masks(raw: tuple[np.ndarray, np.ndarray], made: tuple[np.ndarray, np.ndarray], view: str, close: float = SILHOUETTE_CLOSE_M,
                     skin: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(silhouette, made) as boolean pictures at SILHOUETTE_PIXEL_M, seen from `view` (VIEWS, y up): the hair model's own cards
    (`raw`: vertices, triangles, both faces count) projected and closed by `close` (the face they frame stays open: nothing is
    filled), and the made hair's triangles that face the viewer (the hair is one sided), with `skin` (vertices, triangles) drawn too
    the hair that shows: nearer than the skin and than the rest of the hair (a painter's order by depth). Both without the lowest
    SILHOUETTE_TIPS_M above the lowest card (the tips keep their strands)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi

    az = VIEWS[view]
    rv, rf = np.asarray(raw[0], np.float64), np.asarray(raw[1], np.int64)
    mv, mf = np.asarray(made[0], np.float64), np.asarray(made[1], np.int64)
    ru, _ = _project(rv, az)
    mu, md = _project(mv, az)
    both = np.concatenate([ru, mu])
    lo = both.min(axis=0) - 0.04
    size = np.ceil((both.max(axis=0) + 0.04 - lo) / SILHOUETTE_PIXEL_M).astype(int)

    toward = np.array([np.sin(np.radians(az)), 0.0, np.cos(np.radians(az))])

    def facing(V: np.ndarray, F: np.ndarray) -> np.ndarray:
        return F[np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) @ toward > 0]

    def raster(uv: np.ndarray, F: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
        """Triangles `F` of the picture points `uv` filled in the order given, each with its label (1 when none): the picture."""
        img = Image.new("L", (int(size[0]), int(size[1])), 0)
        draw = ImageDraw.Draw(img)
        px = (uv - lo) / SILHOUETTE_PIXEL_M
        px[:, 1] = size[1] - 1 - px[:, 1]
        for k, tri in enumerate(px[F]):
            draw.polygon([tuple(p) for p in tri], fill=1 if labels is None else int(labels[k]))
        return np.array(img)

    if skin is None:
        flat = raster(ru, rf) > 0
    else:  # the cards as the model drew them, as much as shows past the skin and each other
        sv0, sf0 = np.asarray(skin[0], np.float64), np.asarray(skin[1], np.int64)
        sf0 = sf0[np.cross(sv0[sf0[:, 1]] - sv0[sf0[:, 0]], sv0[sf0[:, 2]] - sv0[sf0[:, 0]]) @ toward > 0]
        su0, sd0 = _project(sv0, az)
        _, rd = _project(rv, az)
        F0 = np.concatenate([rf, sf0 + len(rv)])
        order0 = np.argsort(np.concatenate([rd, sd0])[F0].mean(axis=1))
        flat = raster(np.concatenate([ru, su0]), F0[order0], np.where(order0 < len(rf), 1, 2)) == 1
    hair_f = facing(mv, mf)
    if skin is None:
        shown = raster(mu, hair_f) == 1
    else:
        sv, sf = np.asarray(skin[0], np.float64), facing(np.asarray(skin[0], np.float64), np.asarray(skin[1], np.int64))
        su, sd = _project(sv, az)
        F = np.concatenate([hair_f, sf + len(mv)])
        uvs, dep = np.concatenate([mu, su]), np.concatenate([md, sd])
        order = np.argsort(dep[F].mean(axis=1))  # far first
        shown = raster(uvs, F[order], np.where(order < len(hair_f), 1, 2)) == 1
    reach = max(int(round(close / SILHOUETTE_PIXEL_M / 2)), 1)
    sil, over = ndi.binary_closing(flat, structure=np.ones((2 * reach + 1,) * 2)), shown
    tips = int(round(size[1] - 1 - (rv[:, 1].min() + SILHOUETTE_TIPS_M - lo[1]) / SILHOUETTE_PIXEL_M))  # the picture's rows from here down
    sil[tips:], over[tips:] = False, False
    return sil, over


def silhouette_cover(raw: tuple[np.ndarray, np.ndarray], made: tuple[np.ndarray, np.ndarray], view: str,
                     skin: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, float]:
    """How much of the hair model's own silhouette the made hair covers (silhouette_masks): {cover (the silhouette's share the made
    hair covers), area (m2), proud (the made hair's pixels outside the silhouette, as a share of it), holes (the see-through regions
    of more than HOLE_MIN_M2 inside the mass silhouette, closed by HOLE_CLOSE_M: how many), largestCm2}."""
    from scipy import ndimage as ndi

    sil, over = silhouette_masks(raw, made, view, skin=skin)
    mass, over2 = silhouette_masks(raw, made, view, HOLE_CLOSE_M, skin)
    labels, n = ndi.label(mass & ~over2)
    area = np.bincount(labels.ravel(), minlength=n + 1)[1:] * SILHOUETTE_PIXEL_M ** 2 if n else np.zeros(0)
    big = area[area > HOLE_MIN_M2]
    return {"cover": float((sil & over).sum() / max(sil.sum(), 1)), "area": float(sil.sum() * SILHOUETTE_PIXEL_M ** 2),
            "proud": float((over & ~sil).sum() / max(sil.sum(), 1)), "holes": int(len(big)),
            "largestCm2": float(1e4 * big.max()) if len(big) else 0.0}


ROOT_SEEK_M = 0.03      # the roots a skin vertex is judged against lie within this of it
ROOT_BELOW_M = 0.008    # skin lower than the lowest of them by more than this is below the hair's roots


def below_roots(V: np.ndarray, roots: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Which of the skin vertices `rows` of V lie below the cards' roots (`roots`, (n, 3)): lower (y up) than the lowest root within
    ROOT_SEEK_M of them by more than ROOT_BELOW_M. A vertex with no root that near is not judged (the parting between roots, the
    cards' own cover far from one). Returns a mask over V's vertices. Hair lying on the skin below where it roots (a lock hanging over
    the forehead or the temple) read as the layer's brown cap below the hair, with a peak at the parting."""
    from scipy.spatial import cKDTree

    out = np.zeros(len(V), bool)
    if not len(roots) or not len(rows):
        return out
    P = np.asarray(V, np.float64)[rows]
    near = cKDTree(roots).query_ball_point(P, ROOT_SEEK_M)
    lowest = np.array([roots[i, 1].min() if len(i) else np.inf for i in near])
    out[rows] = np.isfinite(lowest) & (P[:, 1] < lowest - ROOT_BELOW_M)
    return out


def hairline_measures(hairline: "Hairline", body: Solid | None, face: "Face | None" = None) -> dict[str, float]:
    """What a hairline reads like, measured on the samples of the skin it was found on (HAIRLINE_SAMPLE_M apart):
    `ragged` the outline's length over its smoothed length (OUTLINE_M samples of each: 1 is a smooth line, a zig-zag of flames
    is more); `patches` and `largestMm2` the bare skin enclosed by hair (the parts of the bare samples apart from the largest,
    which is the rest of the body outside; a part holding skin of the face is the face, framed by hair, not a patch: what the closing at
    PARTING_M left, a real parting or a hole), their
    number and the largest's area; `hard` the share of the outline where the opaque body stands within HARD_M of the skin."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    P, inside = hairline.points, hairline.inside
    if len(P) == 0 or not inside.any() or inside.all():
        return {"ragged": 1.0, "patches": 0.0, "largestMm2": 0.0, "hard": 0.0, "outline": 0.0}

    def outline(mask: np.ndarray) -> np.ndarray:
        other = cKDTree(P[~mask]).query(P[mask])[0] < OUTLINE_M
        out = np.zeros(len(P), bool)
        out[np.where(mask)[0][other]] = True
        return out

    def dilate(mask: np.ndarray, r: float) -> np.ndarray:
        return cKDTree(P[mask]).query(P)[0] <= r if mask.any() else mask

    def erode(mask: np.ndarray, r: float) -> np.ndarray:
        return mask & (cKDTree(P[~mask]).query(P)[0] > r) if (~mask).any() else mask

    base = outline(inside)
    shut = erode(dilate(inside, SMOOTH_M), SMOOTH_M)           # closed, then opened: the outline without its flames and notches
    smoothed = dilate(erode(shut | inside, SMOOTH_M), SMOOTH_M)
    n_smooth = int(outline(smoothed).sum()) if smoothed.any() and not smoothed.all() else 0
    bare = np.where(~inside)[0]
    tree = cKDTree(P[bare])
    pairs = tree.query_pairs(OUTLINE_M * 1.5, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(bare), len(bare)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label)
    order = np.argsort(sizes)[::-1]
    is_face = np.zeros(len(sizes), bool)
    if face is not None:
        near = cKDTree(face.points).query(P[bare])[0] <= FACE_PATCH_M
        is_face[np.unique(label[near])] = True
    island = np.array([sizes[k] for k in range(len(sizes)) if not is_face[k] and sizes[k] * HAIRLINE_SAMPLE_M ** 2 <= PATCH_MAX_M2])
    island = island[island >= 4]                      # a few samples are not a patch
    area = float(island.max()) * HAIRLINE_SAMPLE_M ** 2 * 1e6 if len(island) else 0.0
    hard = 0.0
    if body is not None and base.any():
        hard = float((np.abs(body.signed(P[base])) < HARD_M).mean())
    return {"ragged": float(base.sum()) / max(n_smooth, 1), "patches": float(len(island)), "largestMm2": area, "hard": hard,
            "outline": float(base.sum()) * HAIRLINE_SAMPLE_M * 1000.0}


class Hairline:
    """Where hair grows on the skin, found on samples of it HAIRLINE_SAMPLE_M apart, and how far a point lies from its edge along
    the skin: a sample is hair's where `reach` there is within `limit` (a smooth function of the point: so is the hairline), or
    where its triangle is mostly footprint (`foot`) and has a corner the footprint grew past that (`grown`: holes the hair
    surrounds closed, hair standing off the skull). `signed` is the distance to the nearest sample of the other kind (positive where hair grows), `coverage` the
    hairline's (FADE_IN_M inside to FADE_OUT_M outside, wavering inward)."""

    def __init__(self, V: np.ndarray, faces: np.ndarray, foot: np.ndarray, grown: np.ndarray,
                 reach: Callable[[np.ndarray], np.ndarray], limit: float):
        from scipy.spatial import cKDTree

        F = np.asarray(faces, np.int64)
        V = np.asarray(V, np.float64)
        edge = np.max([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)
        steps = np.clip(np.ceil(edge / HAIRLINE_SAMPLE_M), 1, 24).astype(int)
        P, flags = [], []
        for n in np.unique(steps):
            rows = F[steps == n]
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
            keep = i + j <= n
            bary = np.stack([n - i[keep] - j[keep], i[keep], j[keep]], 1) / n  # (s, 3)
            P.append(np.einsum("sk,fkj->fsj", bary, V[rows]).reshape(-1, 3))
            flags.append(np.stack([np.einsum("sk,fk->fs", bary, foot[rows].astype(np.float64)).reshape(-1),
                                   np.repeat(grown[rows].any(axis=1), len(bary))], 1))
        self.points = np.concatenate(P) if P else np.zeros((0, 3))
        g = np.concatenate(flags) if flags else np.zeros((0, 2))
        near = np.asarray(reach(self.points), np.float64) <= limit if len(self.points) else np.zeros(0, bool)
        self.inside = near | ((g[:, 0] >= 0.5) & (g[:, 1] > 0))
        if self.inside.any() and (~self.inside).any():  # a bare patch or slit narrower than PARTING_M with hair round it is hair
            half = 0.5 * PARTING_M
            grown = cKDTree(self.points[self.inside]).query(self.points)[0] <= half
            self.closed = grown & (cKDTree(self.points[~grown]).query(self.points)[0] > half) & ~self.inside if (~grown).any() else grown & ~self.inside
            self.inside = self.inside | self.closed
        else:
            self.closed = np.zeros(len(self.points), bool)
        self._in = cKDTree(self.points[self.inside]) if self.inside.any() else None
        self._out = cKDTree(self.points[~self.inside]) if (~self.inside).any() else None
        self._all = cKDTree(self.points) if len(self.points) else None

    def signed(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, np.float64)
        if self._all is None:
            return np.full(len(P), -np.inf)
        _, k = self._all.query(P)
        inside = self.inside[k]
        out = np.empty(len(P))
        out[inside] = self._out.query(P[inside])[0] if self._out is not None else np.inf
        out[~inside] = -self._in.query(P[~inside])[0] if self._in is not None else -np.inf
        return out

    def coverage(self, P: np.ndarray, waver: bool = True) -> np.ndarray:
        """0..1 at points on the skin; the waver only ever moves the hairline in (never onto skin the design shows bare)."""
        s = self.signed(P)
        if waver:
            s = s - HAIRLINE_WAVER_M * 0.5 * (1.0 + np.clip(_wave(np.asarray(P, np.float64)), -1.0, 1.0))
        return np.clip((s + FADE_OUT_M) / (FADE_IN_M + FADE_OUT_M), 0.0, 1.0)


@dataclass(frozen=True)
class Scalp:
    """The scalp layer (the hair's roots): the skin's own triangles where hair grows and a ring about them, lifted off the skin."""
    source: np.ndarray       # (n,) the skin vertex each layer vertex lies over (carrier ids)
    vertices: np.ndarray     # (n, 3) lifted LIFT_M along the skin's normals
    uv: np.ndarray           # (n, 2) v up, into its own pictures
    faces: np.ndarray        # (m, 3)
    core: np.ndarray         # (m,) the footprint's own triangles (drawn opaque)
    colour: np.ndarray       # (n, 3) sRGB: the hair's colour at its roots there
    pictures: dict[str, np.ndarray]  # hair_look.scalp_pictures: base (RGBA), normal, strands


def field(V: np.ndarray, faces: np.ndarray, ids: np.ndarray, normals: np.ndarray, at: np.ndarray, tangent: np.ndarray,
          colour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The strands' direction (unit, tangent to the skin) and the roots' colour (sRGB) at the skin vertices `ids`: from the card
    samples (`at` positions, `tangent` the card's direction there root to tip, `colour`) within FIELD_REACH_M of a vertex
    (weighted 1 / (distance + FIELD_SOFT_M)^2), spread smoothly over the rest of `faces` (a graph Laplacian against them), the
    direction pulled weakly down the head where no card comes near, the colour toward the samples' mean."""
    from scipy.sparse import diags, identity
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree

    n = len(ids)
    where = np.full(len(V), -1, np.int64)
    where[ids] = np.arange(n)
    P, N = V[ids], normals[ids]
    t_sum, c_sum, w_sum = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    if len(at):
        tree = cKDTree(at)
        for i, near in enumerate(tree.query_ball_point(P, FIELD_REACH_M)):
            if not near:
                continue
            near = np.asarray(near)
            w = 1.0 / (np.linalg.norm(at[near] - P[i], axis=1) + FIELD_SOFT_M) ** 2
            t = tangent[near] - np.outer(tangent[near] @ N[i], N[i])
            t_sum[i] = (w[:, None] * t).sum(axis=0)
            c_sum[i] = (w[:, None] * colour[near]).sum(axis=0)
            w_sum[i] = w.sum()
    seen = w_sum > 0
    data = np.where(seen, 1.0, 0.0)
    F = np.asarray(faces, np.int64)
    F = where[F[(where[F] >= 0).all(axis=1)]]
    graph = skin_graph(P, F)
    adjacent = (graph > 0).astype(np.float64)
    L = diags(np.asarray(adjacent.sum(axis=1)).ravel()) - adjacent
    A = (diags(data) + FIELD_SMOOTH * L + FIELD_PRIOR * identity(n)).tocsc()
    down = np.array([0.0, -1.0, 0.0]) - np.outer(N @ [0.0, -1.0, 0.0], [1.0, 1.0, 1.0]) * N
    target_t = np.where(seen[:, None], t_sum / np.maximum(np.linalg.norm(t_sum, axis=1, keepdims=True), 1e-12), 0.0)
    mean = colour.mean(axis=0) if len(colour) else np.array(DEFAULT_RGB)
    target_c = np.where(seen[:, None], c_sum / np.maximum(w_sum, 1e-20)[:, None], 0.0)
    t = np.stack([spsolve(A, data * target_t[:, k] + FIELD_PRIOR * down[:, k]) for k in range(3)], 1)
    c = np.stack([spsolve(A, data * target_c[:, k] + FIELD_PRIOR * mean[k]) for k in range(3)], 1)
    t -= (t * N).sum(axis=1, keepdims=True) * N
    length = np.linalg.norm(t, axis=1, keepdims=True)
    t = np.where(length > 1e-9, t / np.maximum(length, 1e-12), down / np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-12))
    return t, np.clip(c, 0.0, 1.0)


def _wave(P: np.ndarray, seed: int = 5) -> np.ndarray:
    """A smooth irregular field (-1..1 about 0) with a wavelength of HAIRLINE_WAVE_M: the hairline's waver."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(6, 3))
    k *= 2.0 * np.pi / HAIRLINE_WAVE_M / np.linalg.norm(k, axis=1, keepdims=True)
    return np.sin(P @ k.T + rng.random(6) * 2.0 * np.pi).sum(axis=1) / np.sqrt(3.0)


FRINGE_M = 0.012         # the layer takes the skin's triangles with a corner this near the hairline outside it (the carrier's head
#                          triangles are about 8 mm across: one crossing the hairline has a corner within this)


def scalp_layer(V: np.ndarray, faces: np.ndarray, face_uvs: np.ndarray, uvs: np.ndarray, skin_f: np.ndarray, foot: np.ndarray,
                room: np.ndarray, hairline: Hairline, at: np.ndarray, tangent: np.ndarray,
                colour: np.ndarray) -> tuple[Scalp, dict[str, Any]]:
    """The scalp layer (docs/grow.md, Hair): the skin triangles (`faces` of the carrier with their `face_uvs` into `uvs`) with a
    corner where hair grows (`foot`), lifted LIFT_M along the skin's normals (of `skin_f`), its pictures in the carrier's UVs of
    those triangles (their box, at SCALP_TEXEL_M a texel, at most SCALP_PX a side). Per texel: the coverage is the `hairline`'s at
    the texel's point on the skin (1 from FADE_IN_M inside the hairline, 0 from FADE_OUT_M outside it, along the skin: its smooth
    bounds, not the room's triangles, decide it); the strands follow `field` of the card samples; the colour is the roots'
    colour there. Returns the layer and {vertices, triangles, core, texture: [w, h], texelMm}. The layer's triangles are those
    with a corner where hair grows or within FRINGE_M outside the hairline (in `room` or a ring of triangles past it); its outer
    corners are lifted only
    EDGE_LIFT_M, and so is its every edge vertex (where it stops short of the head's edge too). `core`: the footprint's own triangles."""
    from anatomy.grow import hair_look as L, rig as R

    F = np.asarray(faces, np.int64)
    skin = np.zeros(len(V), bool)
    skin[np.unique(skin_f)] = True
    near_room = np.zeros(len(V), bool)
    near_room[room] = True
    near_room[np.unique(F[near_room[F].any(axis=1)])] = True  # and a ring past it: the hairline's bounds, not the room's
    #                                                           triangles (round the ears), say where it ends
    fringe = foot | (near_room & skin & (hairline.signed(V) >= -FRINGE_M))  # where the hairline can still show
    pick = skin[F].all(axis=1) & fringe[F].any(axis=1)
    lf, lfu = F[pick], np.asarray(face_uvs, np.int64)[pick]
    core = foot[lf].all(axis=1)
    source, uv_index, lfaces = R.split(lf, lfu)
    normals = R.vertex_normals(V, np.asarray(skin_f, np.int64))
    ids = np.unique(lf)
    direction3, colour3 = field(V, lf, ids, normals, at, tangent, colour)
    where = np.full(len(V), -1, np.int64)
    where[ids] = np.arange(len(ids))
    uv = np.asarray(uvs, np.float64)[uv_index]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    a3 = np.linalg.norm(np.cross(V[lf[:, 1]] - V[lf[:, 0]], V[lf[:, 2]] - V[lf[:, 0]]), axis=1).sum()
    u_, v_ = uv[lfaces[:, 1]] - uv[lfaces[:, 0]], uv[lfaces[:, 2]] - uv[lfaces[:, 0]]
    a2 = np.abs(u_[:, 0] * v_[:, 1] - u_[:, 1] * v_[:, 0]).sum()
    metres = float(np.sqrt(a3 / max(a2, 1e-12)))  # metres a UV unit
    texel = max(SCALP_TEXEL_M, metres * float((hi - lo).max()) / (SCALP_PX - 2 * L.DILATE_PX))
    width = int(np.ceil(metres * (hi[0] - lo[0]) / texel)) + 2 * L.DILATE_PX
    height = int(np.ceil(metres * (hi[1] - lo[1]) / texel)) + 2 * L.DILATE_PX
    pad = L.DILATE_PX * texel / metres
    own = (uv - lo + pad) / np.array([(width * texel) / metres, (height * texel) / metres])  # v up, into the pictures
    st = np.stack([own[:, 0] * width, (1.0 - own[:, 1]) * height], 1)
    tri, bary = L.rasterize(st, lfaces, width, height)
    mask = tri >= 0
    rows = tri[mask]
    b = bary[mask]
    corner = lfaces[rows]                                     # layer vertices
    P = np.einsum("nk,nkj->nj", b, V[source[corner]])          # the texel's point on the skin
    coverage = np.zeros((height, width))
    coverage[mask] = hairline.coverage(P)
    # the strands' direction in texels, per corner through its triangle's map from the skin to the picture
    e1 = V[source[lfaces[:, 1]]] - V[source[lfaces[:, 0]]]
    e2 = V[source[lfaces[:, 2]]] - V[source[lfaces[:, 0]]]
    E = np.stack([e1, e2], -1)                                 # (m, 3, 2)
    D = np.stack([st[lfaces[:, 1]] - st[lfaces[:, 0]], st[lfaces[:, 2]] - st[lfaces[:, 0]]], -1)  # (m, 2, 2)
    J = D @ np.linalg.pinv(E)                                  # (m, 2, 3)
    t_corner = direction3[where[source[lfaces]]]               # (m, 3, 3)
    d_corner = np.einsum("mij,mkj->mki", J, t_corner)          # (m, 3, 2)
    d_corner /= np.maximum(np.linalg.norm(d_corner, axis=2, keepdims=True), 1e-12)
    dirs = np.einsum("nk,nkj->nj", b, d_corner[rows])
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    direction = np.zeros((height, width, 2))
    direction[mask] = dirs
    col = np.zeros((height, width, 3))
    col[mask] = np.einsum("nk,nkj->nj", b, colour3[where[source[corner]]])
    pictures = L.scalp_pictures(mask, coverage, col, direction)
    e = np.sort(np.concatenate([lf[:, [0, 1]], lf[:, [1, 2]], lf[:, [2, 0]]]), axis=1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    rim = np.zeros(len(V), bool)
    rim[edges[count == 1].reshape(-1)] = True  # its own edge: no ray slips under it
    lifted = V[source] + np.where(fringe[source] & ~rim[source], LIFT_M, EDGE_LIFT_M)[:, None] * normals[source]
    return Scalp(source=source, vertices=lifted, uv=own, faces=lfaces, core=core, colour=colour3[where[source]],
                 pictures=pictures), {"vertices": int(len(source)), "triangles": int(len(lfaces)), "core": int(core.sum()),
                                      "texture": [width, height], "texelMm": 1000.0 * texel}


def bare(skin: tuple[np.ndarray, np.ndarray], foot_faces: np.ndarray, cover: list[tuple[np.ndarray, np.ndarray]], direction,
         centre: np.ndarray, half: float, size: int = BARE_PX) -> tuple[int, int]:
    """What shows of the scalp where hair grows (`foot_faces`: the skin triangles of the footprint) from a direction
    (orthographic, the skin hiding what is behind it), counting skin that faces the view more than edge on (BARE_GRAZE: a ray
    along the skin slips between it and anything 1 mm over it): (texels where the skin alone shows them, texels where they still
    show with `cover` in front: the cards, the layer)."""
    import open3d as o3d

    from anatomy.grow.look import _basis

    forward, right, up = _basis(direction)
    span = np.linspace(-half, half, size)
    gx, gy = np.meshgrid(span, -span)
    origin = centre[None, None, :] - forward * (4.0 * half + 10.0) + gx[..., None] * right + gy[..., None] * up
    rays = o3d.core.Tensor(np.concatenate([origin.reshape(-1, 3), np.broadcast_to(forward, (size * size, 3))], 1).astype(np.float32))
    counts = []
    for parts in ([], cover):
        scene = o3d.t.geometry.RaycastingScene()
        skin_id = scene.add_triangles(o3d.core.Tensor(np.asarray(skin[0], np.float32)), o3d.core.Tensor(np.asarray(skin[1], np.uint32)))
        for v, f in parts:
            scene.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)), o3d.core.Tensor(np.asarray(f, np.uint32)))
        hit = scene.cast_rays(rays)
        on = np.isfinite(hit["t_hit"].numpy()) & (hit["geometry_ids"].numpy() == skin_id)
        prim = np.where(on, hit["primitive_ids"].numpy().astype(np.int64), 0)
        facing = -(hit["primitive_normals"].numpy().astype(np.float64) @ forward) > BARE_GRAZE
        counts.append(int((on & facing & foot_faces[prim]).sum()))
    return counts[0], counts[1]


# ---------------------------------------------------------------------------------------------------------------- the body


def surface_points(V: np.ndarray, F: np.ndarray, step: float) -> np.ndarray:
    """Points on the triangles' surfaces no farther than `step` apart (each triangle's corners, its edges and inside on a
    lattice, and its centre)."""
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    edge = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=0)
    steps = np.clip(np.ceil(edge / step), 1, 64).astype(int)
    out = [(a + b + c) / 3.0]
    for n in np.unique(steps):
        rows = steps == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = (i[keep] / n)[None, :, None], (j[keep] / n)[None, :, None]
        out.append((a[rows][:, None] * (1.0 - u - v) + b[rows][:, None] * u + c[rows][:, None] * v).reshape(-1, 3))
    return np.concatenate(out)


def _grid_signed(solid: Solid, lo: np.ndarray, size: float, dims: np.ndarray) -> np.ndarray:
    """The solid's signed distance at every point of the grid (lo + size * index), slab by slab."""
    out = np.empty(tuple(dims), np.float32)
    yz = np.stack(np.meshgrid(lo[1] + size * np.arange(dims[1]), lo[2] + size * np.arange(dims[2]), indexing="ij"), -1).reshape(-1, 2)
    for i in range(dims[0]):
        P = np.concatenate([np.full((len(yz), 1), lo[0] + size * i), yz], 1)
        out[i] = solid.signed(P).reshape(dims[1], dims[2])
    return out


def smooth_normals(mesh: tuple[np.ndarray, np.ndarray], P: np.ndarray, distance: bool = False):
    """The mesh's smooth normal (its vertex normals across the triangle) at the point of it nearest each of `P`; with `distance`
    also how far that point is (metres)."""
    import open3d as o3d
    from anatomy.grow import rig as R

    V, F = np.asarray(mesh[0], np.float64), np.asarray(mesh[1], np.int64)
    N = R.vertex_normals(V, F)
    hit = _scene(V, F).compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(P, np.float32)))
    f = F[hit["primitive_ids"].numpy().astype(np.int64)]
    uv = hit["primitive_uvs"].numpy().astype(np.float64)
    n = (1.0 - uv[:, :1] - uv[:, 1:]) * N[f[:, 0]] + uv[:, :1] * N[f[:, 1]] + uv[:, 1:] * N[f[:, 2]]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    if not distance:
        return n
    return n, np.linalg.norm(hit["points"].numpy().astype(np.float64) - np.asarray(P, np.float64), axis=1)


def _mean_matrix(V: np.ndarray, F: np.ndarray):
    from scipy.sparse import diags

    adjacent = (skin_graph(V, F) > 0).astype(np.float64)
    return diags(1.0 / np.maximum(np.asarray(adjacent.sum(axis=1)).ravel(), 1.0)) @ adjacent


def body_normals(V: np.ndarray, F: np.ndarray, skin: Solid) -> np.ndarray:
    """The body's normals: smooth, and on its inner side (facing the head: the inside of a bob beside the face, its underside)
    turned out by how much they face in (n + 2 max(0, -n.u) u, u the skin's outward normal at the nearest point), so that side
    lies in the hair's own shade instead of catching the studio's rim light as a silver band beside the face."""
    from anatomy.grow import rig as R

    n = R.vertex_normals(V, F)
    _, u = skin.nearest(V)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-20)
    n = n + 2.0 * np.maximum(0.0, -np.einsum("ij,ij->i", n, u))[:, None] * u
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def grooves(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The strands' line on a surface from its grooves and ridges, which run along the strands: its relief (each vertex's height
    over its form, the surface averaged GROOVE_FORM rounds, along the normal) slopes across the grooves, so the slopes' structure
    tensor (per triangle, area weighted, averaged GROOVE_SMOOTH rounds) has its greatest direction across them: the strands run
    at right angles to it in the surface. Returns that line (unit, sign free) and how sure it is, (l1 - l2) / (l1 + l2) of the
    tensor in the surface (0 where the relief slopes every way or not at all, 1 along clean grooves). The form's own bulges
    (the back of a head) are not grooves."""
    import igl

    from anatomy.grow import rig as R

    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    mean = _mean_matrix(V, F)
    form = V.copy()
    for _ in range(GROOVE_FORM):
        form = mean @ form
    N = R.vertex_normals(V, F)
    height = np.einsum("ij,ij->i", V - form, N)
    g = (igl.grad(V, F) @ height).reshape(3, -1).T                    # per triangle, the relief's slope
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    T = np.zeros((len(V), 3, 3))
    per = np.einsum("f,fi,fj->fij", area, g, g)
    for k in range(3):
        np.add.at(T, F[:, k], per)
    for _ in range(GROOVE_SMOOTH):
        T = 0.5 * T + 0.5 * (mean @ T.reshape(len(V), 9)).reshape(-1, 3, 3)
    P = np.eye(3)[None] - np.einsum("ni,nj->nij", N, N)                # into the surface
    T = P @ T @ P
    w, e = np.linalg.eigh(T)
    across = e[..., -1]
    sure = (w[:, -1] - w[:, -2]) / np.maximum(w[:, -1] + w[:, -2], 1e-30)
    line = np.cross(N, across)
    return line / np.maximum(np.linalg.norm(line, axis=1, keepdims=True), 1e-12), np.clip(sure, 0.0, 1.0)


def meridians(V: np.ndarray, centre: np.ndarray, pole: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points about `centre` in the frame of the hair's crown (`pole`, a unit direction from the centre): their angle from it
    (theta), round it (phi: 0 toward the face, ±pi behind) and the meridian's direction down from the crown at each, in the
    tangent plane of the sphere through it (unit)."""
    d = np.asarray(V, np.float64) - centre
    r = np.linalg.norm(d, axis=1)
    front = np.array([0.0, 0.0, 1.0]) - pole[2] * pole
    front = front / np.linalg.norm(front) if np.linalg.norm(front) > 1e-6 else np.cross(pole, [1.0, 0.0, 0.0])
    side = np.cross(pole, front)
    theta = np.arccos(np.clip(d @ pole / np.maximum(r, 1e-12), -1.0, 1.0))
    phi = np.arctan2(d @ side, d @ front)
    down = (d / np.maximum(r, 1e-12)[:, None]) * np.cos(theta)[:, None] - pole[None]
    down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-12)
    return theta, phi, down


def crown(points: np.ndarray, lines: np.ndarray, weights: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """The hair's crown: the direction from `centre` (on the upper half, POLE_STEP_DEG apart) whose meridians best follow the
    strands' `lines` at `points` (sign free, each counted by its weight): where the strands part from or gather to (Yuki's crown,
    Mara's bun)."""
    best, score = np.array([0.0, 1.0, 0.0]), -np.inf
    lines = lines / np.maximum(np.linalg.norm(lines, axis=1, keepdims=True), 1e-12)
    for el in np.radians(np.arange(30.0, 90.0 + 1e-9, POLE_STEP_DEG)):
        for az in np.radians(np.arange(-180.0, 180.0, POLE_STEP_DEG if el < np.radians(89.0) else 360.0)):
            pole = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
            _, _, down = meridians(points, centre, pole)
            s = float((weights * np.abs(np.einsum("ij,ij->i", down, lines))).sum())
            if s > score:
                best, score = pole, s
    return best


def strands(V: np.ndarray, F: np.ndarray, groove: np.ndarray, sure: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The strands' direction on the body (unit, tangent, down from the crown): the grooves' line where its relief says it
    (`sure` / GROOVE_SURE), the meridian from the hair's crown (`down`) where it does not, as line tensors averaged with the
    neighbours' GROOVE_SMOOTH rounds; turned to run down from the crown."""
    from anatomy.grow import rig as R

    N = R.vertex_normals(V, F)
    s = np.clip(sure / GROOVE_SURE, 0.0, 1.0)[:, None, None]
    T = s * np.einsum("ni,nj->nij", groove, groove) + (1.0 - s) * np.einsum("ni,nj->nij", down, down)
    mean = _mean_matrix(V, F)
    for _ in range(GROOVE_SMOOTH):
        T = 0.5 * T + 0.5 * (mean @ T.reshape(len(V), 9)).reshape(-1, 3, 3)
    d = np.linalg.eigh(T)[1][..., -1]
    d -= np.einsum("ij,ij->i", d, N)[:, None] * N
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return d * np.where(np.einsum("ij,ij->i", d, down) < 0, -1.0, 1.0)[:, None]


def body_uv(V: np.ndarray, F: np.ndarray, direction: np.ndarray, centre: np.ndarray, pole: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UVs on the body for the cards' strand tile: v along the strands (TILE_V_M a tile), u across them (TILE_U_M): the
    least-squares fit of their gradients to the strands' frame on every triangle (a Poisson solve), held to the meridians' own
    UVs (u the angle round the crown, v the angle down from it, times the body's median radius) beyond about UV_PRIOR_M, so the
    streaks follow the grooves where they turn and never close into rings where the strands' frame cannot be one function's
    gradient. Round the crown a function cannot come back to itself: the body is cut along the meridian behind the head (phi =
    ±pi), where the streaks jump, along them. Returns the vertex each UV vertex is (`source`), the faces on the UV vertices and
    the UVs (v up)."""
    import igl
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    theta, phi, _ = meridians(V, centre, pole)
    radius = float(np.median(np.linalg.norm(V - centre, axis=1)))
    cut = np.ptp(phi[F], axis=1) > np.pi                        # triangles across the meridian behind the head
    low = cut[:, None] & (phi[F] < 0)
    copy = np.full(len(V), -1)
    lows = np.unique(F[low])
    copy[lows] = len(V) + np.arange(len(lows))
    F2 = np.where(low, copy[F], F)
    source = np.r_[np.arange(len(V)), lows]
    V2 = V[source]
    phi2 = np.r_[phi, phi[lows] + 2.0 * np.pi]
    prior = np.stack([radius * phi2 / TILE_U_M, radius * theta[source] / TILE_V_M], 1)
    n_f = np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]])
    area = 0.5 * np.linalg.norm(n_f, axis=1)
    n_f /= np.maximum(2.0 * area[:, None], 1e-20)
    t = direction[F].sum(axis=1)
    t -= np.einsum("ij,ij->i", t, n_f)[:, None] * n_f
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    across = np.cross(n_f, t)                                   # u grows toward phi's way round (as the prior's)
    mass = np.zeros(len(V2))
    for k in range(3):
        np.add.at(mass, F2[:, k], area / 3.0)
    G = igl.grad(V2, F2)
    W = diags(np.tile(area, 3))
    M = diags(np.maximum(mass, 1e-3 * mass.mean()) / UV_PRIOR_M ** 2)  # a vertex only on slivers still has a place
    A = (G.T @ W @ G + M).tocsc()
    uv = np.stack([spsolve(A, G.T @ (W @ (target / tile).T.reshape(-1)) + M @ prior[:, k])
                   for k, (target, tile) in enumerate(((across, TILE_U_M), (t, TILE_V_M)))], 1)
    return source, F2, uv - uv.min(axis=0)


def soft_cut(w: np.ndarray, keep: int) -> np.ndarray:
    """Weights (n, joints) cut to at most `keep` nonzero a row without a jump: each less the first one left out (the `keep`+1-th
    largest), so two joints that swap places in the ranking between neighbouring vertices are both about 0 there, then renormalised
    (a hard cut gave neighbours different fourth joints at 0.1 to 0.2 each: a card edge of 3 mm stretched to 50)."""
    if w.shape[1] <= keep:
        return w
    cut = np.sort(w, axis=1)[:, ::-1][:, keep]
    out = np.maximum(w - cut[:, None], 0.0)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def body_weights(V: np.ndarray, F: np.ndarray, cards: np.ndarray, ids: np.ndarray, w: np.ndarray, joints: int,
                 share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The body's skinning, the cards' own: each body vertex takes the cards' weights (head and chain segments, as HairDeck shares
    them along a chain) of the card vertices within BODY_SKIN_REACH_M (the BODY_SKIN_NEAR nearest, weighted 1 / (distance +
    FIELD_SOFT_M)^2), spread smoothly over the body (a graph Laplacian against them, fading to the head past them, BODY_SKIN_PRIOR); on the
    scalp it rides the head: its chains' share at most `share` (Head.share, its height over the head), so what hangs free of the
    head follows its chains fully and its side on the scalp never swings. R.TOP influences a vertex, by a soft cut (the weights less
    the first one left out) so neighbours' joints differ only where a weight is near zero: (ids, weights)."""
    from scipy.sparse import diags, identity
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    from anatomy.grow import rig as R

    n = len(V)
    dense = np.zeros((len(cards), joints))
    np.add.at(dense, (np.repeat(np.arange(len(cards)), ids.shape[1]), ids.reshape(-1)), w.reshape(-1))
    d, k = cKDTree(cards).query(V, k=min(BODY_SKIN_NEAR, len(cards)), distance_upper_bound=BODY_SKIN_REACH_M)
    d, k = d.reshape(n, -1), k.reshape(n, -1)
    valid = np.isfinite(d)
    wt = np.where(valid, 1.0 / (np.where(valid, d, 0.0) + FIELD_SOFT_M) ** 2, 0.0)
    seen = wt.sum(axis=1) > 0
    target = np.einsum("nk,nkj->nj", wt, dense[np.where(valid, k, 0)]) / np.maximum(wt.sum(axis=1), 1e-20)[:, None]
    adjacent = (skin_graph(V, F) > 0).astype(np.float64)
    L = diags(np.asarray(adjacent.sum(axis=1)).ravel()) - adjacent
    solve = splu((diags(seen.astype(np.float64)) + FIELD_SMOOTH * L + BODY_SKIN_PRIOR * identity(n)).tocsc())
    out = np.zeros((n, joints))
    for j in np.where(dense.any(axis=0) | (np.arange(joints) == 0))[0]:
        out[:, j] = solve.solve(seen * target[:, j] + BODY_SKIN_PRIOR * float(j == 0))
    out = np.clip(out, 0.0, None)
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    mean = _mean_matrix(V, F)
    for _ in range(BODY_BLEND):
        out = mean @ out
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    out = soft_cut(out, R.TOP)
    ids, w = R.top_weights(out)
    pad = ((0, 0), (0, R.TOP - ids.shape[1]))  # fewer joints than influences (no chains): the empty slots weigh nothing
    share_s = np.asarray(share, np.float64).copy()
    e0, e1 = F[:, [0, 1, 2]].ravel(), F[:, [1, 2, 0]].ravel()
    for _ in range(4):
        np.minimum.at(share_s, e0, share_s[e1] + 0.35)
        np.minimum.at(share_s, e1, share_s[e0] + 0.35)
    return limit_chains(np.pad(ids, pad), np.pad(w, pad), share_s)


# ---------------------------------------------------------------------------------------------------------------- the cards and the body


def keep_rings(d: Drawn, keep: np.ndarray) -> tuple[Drawn, np.ndarray]:
    """The hair with only the rings `keep` (a mask over ring ids; a card's kept rings one run), the cards' ids and phases kept,
    its rings renumbered; HairDeck closed every ring with a cap, so a card cut short is still closed (inner_caps keeps its new
    ends' caps). Returns it and which vertices of `d` it kept. The chains stay."""
    from dataclasses import replace

    rk = np.asarray(keep, bool)
    vm = rk[d.ring]
    new = np.cumsum(vm) - 1
    F = d.faces[vm[d.faces].all(axis=1)]
    ring = (np.cumsum(rk) - 1)[d.ring[vm]]
    return replace(d, vertices=d.vertices[vm], faces=new[F], uv=d.uv[vm], card=d.card[vm], ring=ring, ring_card=d.ring_card[rk],
                   chain=d.chain[vm], seg=d.seg[vm], seg2=d.seg2[vm], alpha=d.alpha[vm], weight=d.weight[vm]), vm


def keep_cards(d: Drawn, keep: np.ndarray) -> tuple[Drawn, np.ndarray]:
    """The hair with only the cards `keep` (a mask over card ids): keep_rings of their rings."""
    return keep_rings(d, np.asarray(keep, bool)[d.ring_card])


def pointless(V: np.ndarray, card: np.ndarray, body: Solid, depth: float = INSIDE_M) -> np.ndarray:
    """Per card id, whether the card lies wholly inside the body (every vertex deeper than `depth`): the body is that hair."""
    sd = body.signed(V)
    deepest = np.full(int(card.max()) + 1, -np.inf)
    np.maximum.at(deepest, card, sd)
    return deepest < -depth


# ---------------------------------------------------------------------------------------------------------------- the body in its poses


class Union:
    """Several solids as one body: a point is inside when it is inside any; its nearest surface is its nearest solid's. `only`
    gives each solid an optional test of where it counts (a head-frame body counts only for hair riding the head)."""

    def __init__(self, solids: list[Solid], only: list[Callable[[np.ndarray], np.ndarray] | None] | None = None):
        self.solids = list(solids)
        self.only = list(only) if only is not None else [None] * len(self.solids)
        self.V, self.F = getattr(self.solids[0], "V", None), getattr(self.solids[0], "F", None)

    def _all(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, np.float64)
        d = np.stack([s.signed(P) for s in self.solids])
        for k, test in enumerate(self.only):
            if test is not None:
                d[k] = np.where(test(P), d[k], np.inf)
        return d

    def signed(self, P: np.ndarray) -> np.ndarray:
        return self._all(P).min(axis=0) if len(P) else np.zeros(0)

    def nearest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = np.asarray(P, np.float64)
        pick = self._all(P).argmin(axis=0)
        on, normal = np.zeros_like(P), np.zeros_like(P)
        for k, s in enumerate(self.solids):
            rows = pick == k
            if rows.any():
                on[rows], normal[rows] = s.nearest(P[rows])
        return on, normal


class Grid:
    """A solid as a signed-distance grid (GRID_VOXEL_M, negative inside): `signed` interpolated, `nearest` along the gradient. What the
    body sweeps out over many poses, rasterised and filled."""

    def __init__(self, lo: np.ndarray, size: float, sdf: np.ndarray):
        self.lo, self.size, self.sdf = np.asarray(lo, np.float64), float(size), sdf.astype(np.float32)
        self.hi = self.lo + self.size * (np.array(sdf.shape) - 1)

    def signed(self, P: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        P = np.asarray(P, np.float64)
        if not len(P):
            return np.zeros(0)
        inside = np.clip(P, self.lo, self.hi)
        at = ((inside - self.lo) / self.size).T
        return map_coordinates(self.sdf, at, order=1, mode="nearest").astype(np.float64) + np.linalg.norm(P - inside, axis=1)

    def nearest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = np.asarray(P, np.float64)
        h = self.size
        grad = np.stack([self.signed(P + h * e) - self.signed(P - h * e) for e in np.eye(3)], 1)
        n = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)
        return P - self.signed(P)[:, None] * n, n


def follow_share(joints: Any, y: np.ndarray) -> np.ndarray:
    """How much of the chest's motion (the rest the head's) a chain joint at height y is carried by in the rig's carried hair: 0 at
    the head joint's height and above, 1 at clips.follow_run's low and below, by height between (clips `_prepare`'s `follow`, a smooth
    step: the same run, the same curve)."""
    from anatomy.grow import clips as C

    top, low = C.follow_run(joints)
    s = np.clip((top - np.asarray(y, np.float64)) / max(top - low, 1e-6), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def swept_bodies(V: np.ndarray, c: Any, joints: Any) -> dict[str, Any]:
    """The skin over the poses of the rig's own clips (clips.build on this skin: the arms where the rig's idle hangs them, the idle's
    breathing and looks, the walk, the head-turn, the a-pose; nothing copied), SWEEP_KEYS keys of each, as what the hair must stay
    outside. The hair is carried (clips, carried hair) by the head's motion and the chest's in shares by its height, so the body is
    swept in the frame of each share in SWEEP_SHARES (0: the head's frame, 1: the chest's; the shares between: the two
    frames' matrices blended), the head included: its swing against a lock carried by the chest is what turns it into the lock: `sweeps` is [(share, Grid)], each Grid the union over the poses
    of the skin in that frame, rasterised at GRID_VOXEL_M (every horizontal slice's rings filled), a voxel fatter than the skin.
    Also `armDeg` (the arms' angle from hanging the idle took), `armFloorDeg` and `keys`."""
    from scipy import ndimage as ndi

    from anatomy.grow import clips as C, rig as R

    ids, w = R.top_weights(np.asarray(c.weights, np.float64))
    # the clips as the rig builds them with `contact` (every arm angle tried from the first of ARMS: the rig settles on 8°, an arm against
    # the hip, not the front view's clearance), a judge that finds no fold: the greatest swing and stride, the widest envelope the search can take
    clips, measured = C.build(joints, [], lambda deltas: [], skin=(V, ids, w), contact=True)
    chest, head = int(joints.parents[joints.index("clavicle.L")]), joints.index("head")
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    pick = [(k.name, C.posed(joints, k)) for k in clips if k.name in ("idle", "walk", "head-turn", "a-pose")]
    frames: dict[float, list[np.ndarray]] = {share: [] for share in SWEEP_SHARES}
    keys = 0
    for name, M in pick:
        for k in np.unique(np.linspace(0, len(M) - 1, min(len(M), SWEEP_KEYS)).round().astype(int)):
            Vp = R.lbs(V, ids, w, M[k])
            for share in SWEEP_SHARES:
                F4 = C.carried_matrix(M[k][head], M[k][chest], share)
                q = (Vp - F4[:3, 3]) @ F4[:3, :3] if share == 0.0 or share == 1.0 else np.linalg.solve(F4[:3, :3], (Vp - F4[:3, 3]).T).T
                frames[share].append(q)
            keys += 1
    out: dict[str, Any] = {"armDeg": float(measured.get("idleArmDeg", 0.0)), "armFloorDeg": float(measured.get("armFloorDeg", 0.0)),
                           "keys": keys, "sweeps": []}
    for share, group in frames.items():
        every = np.concatenate([surface_points(q, skin_f, GRID_SAMPLE_M) for q in group])
        lo, hi = every.min(axis=0) - 4 * GRID_VOXEL_M, every.max(axis=0) + 4 * GRID_VOXEL_M
        dims = np.ceil((hi - lo) / GRID_VOXEL_M).astype(int) + 1
        occ = np.zeros(tuple(dims), bool)
        at = np.floor((every - lo) / GRID_VOXEL_M + 0.5).astype(int)
        occ[at[:, 0], at[:, 1], at[:, 2]] = True
        occ = ndi.binary_dilation(occ, iterations=1)
        for j in range(dims[1]):  # every horizontal slice's rings filled: the body, arms apart or against it
            occ[:, j, :] = ndi.binary_fill_holes(occ[:, j, :])
        sdf = ndi.distance_transform_edt(~occ, sampling=GRID_VOXEL_M) - ndi.distance_transform_edt(occ, sampling=GRID_VOXEL_M)
        out["sweeps"].append((share, Grid(lo, GRID_VOXEL_M, sdf)))
    return out


def sweep_union(sweep: dict[str, Any], joints: Any, head: "Head") -> tuple["Union", "Union"]:
    """(arms, every's sweeps) as unions masked to the hair each frame is for: hair riding the head (Head.share under 0.5) the
    head's frame; hair carried by the chains the sweep of the share nearest follow_share at its height (SWEEP_SHARES)."""
    shares = np.array(SWEEP_SHARES)

    def mine(k: int, rides: bool) -> Callable[[np.ndarray], np.ndarray]:
        def test(P: np.ndarray) -> np.ndarray:
            carried = head.share(P) >= 0.5
            nearest = np.argmin(np.abs(follow_share(joints, P[:, 1])[:, None] - shares[None]), axis=1) == k
            return (~carried | nearest) if rides else (carried & nearest)
        return test

    grids = [g for _, g in sweep["sweeps"]]
    every = Union(grids, [mine(k, k == 0) for k in range(len(grids))])
    arms = Union(grids, [mine(k, False) for k in range(len(grids))])
    return arms, every


def arm_sides(V: np.ndarray, d: Drawn, arms: Union, shoulder_z: float, near: float = ARM_SIDE_NEAR_M) -> np.ndarray:
    """Per card: +1 when it falls in front of the arm, -1 behind. Where its rings come within `near` of the hanging arms the side
    of `shoulder_z` (the upper arm's centre) they lie on; a card that never comes near takes its roots'. Then each takes the
    vote of its ARM_SIDE_NEIGHBOURS nearest cards by root, so neighbours fall on the same side (a lock beside another does not
    pass the other's arm)."""
    from scipy.spatial import cKDTree

    centre = ring_centres(V, d.ring)
    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(centre)]
    close = arms.signed(centre) < near
    side = np.zeros(len(starts))
    for k, (a, b) in enumerate(zip(starts, ends)):
        z = centre[a:b, 2]
        use = close[a:b] if close[a:b].any() else np.arange(b - a) < max((b - a) // 3, 1)
        side[k] = 1.0 if float(np.mean(z[use])) >= shoulder_z else -1.0
    roots = centre[starts]
    k = min(ARM_SIDE_NEIGHBOURS, len(starts))
    _, nn = cKDTree(roots).query(roots, k=k)
    vote = side[nn.reshape(len(starts), -1)].sum(axis=1)
    return np.where(vote >= 0, 1.0, -1.0)


def seat_arms(V: np.ndarray, ring: np.ndarray, ring_card: np.ndarray, arms: Union, side: np.ndarray, clearance: float = CLEARANCE_M,
              rounds: int = SEAT_ROUNDS) -> tuple[np.ndarray, dict[str, Any]]:
    """The cards moved out of the arms' space in the direction of their side (front: +z, behind: -z), not out of the nearest
    surface: a ring inside an arm in any of its poses is carried straight out along z to where the arms are cleared by
    `clearance`, and the moves are smoothed along the card so it keeps its curve and lies on what it falls on (the shoulder's
    slope, the chest, the back). Returns the vertices and {moved, inside before/after (vertices), most moved (mm)}."""
    V = np.asarray(V, np.float64)
    rings = int(ring.max()) + 1
    dz = np.zeros((rings, 3))
    dz[:, 2] = side[ring_card]
    before = int((arms.signed(V) < clearance).sum())
    D = np.zeros((rings, 3))
    for _ in range(rounds):
        P = V + D[ring]
        need = np.maximum(clearance - arms.signed(P), 0.0)
        worst = np.full(rings, -1.0)
        np.maximum.at(worst, ring, need)
        rows = np.where(worst > 1e-6)[0]
        if not len(rows):
            break
        pick = np.zeros(rings, np.int64)
        hit = (need > 1e-6) & (need >= worst[ring])
        pick[ring[hit]] = np.where(hit)[0]
        at = P[pick[rows]]
        t = np.zeros(len(rows))
        for _step in range(ARM_MARCH_STEPS):  # along its side until the arms are cleared
            probe = at + dz[rows] * t[:, None]
            still = arms.signed(probe) < clearance
            if not still.any():
                break
            t[still] += ARM_MARCH_M
        D[rows] += dz[rows] * t[:, None]
        D = _smooth_along(D, ring_card)
    P = V + D[ring]
    return P, {"moved": int((np.linalg.norm(D, axis=1) > 1e-5).sum()), "insideBefore": before, "insideAfter": int((arms.signed(P) < clearance).sum()),
               "mostMovedMm": 1000.0 * float(np.linalg.norm(P - V, axis=1).max())}


# ---------------------------------------------------------------------------------------------------------------- hanging hair


class Head:
    """The head's skin (its vertices: the carrier's head region, the face, the ears and the scalp, not the neck or the shoulders): how far a point
    is from it, and from the rest of the skin. Hair on the scalp rides the head; hair that hangs free of it follows its chain fully, wherever the shoulders are."""

    def __init__(self, points: np.ndarray, rest: np.ndarray | None = None):
        from scipy.spatial import cKDTree

        self.points = np.asarray(points, np.float64)
        self.tree = cKDTree(self.points)
        self.rest = None if rest is None or not len(rest) else cKDTree(np.asarray(rest, np.float64))

    def over_rest(self, P: np.ndarray) -> np.ndarray:
        """Which points (on the skin) lie on the rest of the skin rather than the head: the rest's vertices are nearer than the head's."""
        if self.rest is None:
            return np.zeros(len(P), bool)
        return self.rest.query(np.asarray(P, np.float64))[0] < self.tree.query(np.asarray(P, np.float64))[0]

    def near_rest(self, P: np.ndarray, within: float) -> np.ndarray:
        """Which points lie within `within` of the rest of the skin's vertices."""
        if self.rest is None:
            return np.zeros(len(P), bool)
        return self.rest.query(np.asarray(P, np.float64))[0] < within

    def height(self, P: np.ndarray) -> np.ndarray:
        return self.tree.query(np.asarray(P, np.float64))[0]

    def share(self, P: np.ndarray) -> np.ndarray:
        """The share of its chains' motion a point takes: 0 within HEAD_RIDE_M of the head, 1 from HEAD_FREE_M, by height between."""
        return np.clip((self.height(P) - HEAD_RIDE_M) / (HEAD_FREE_M - HEAD_RIDE_M), 0.0, 1.0)


def _polyline_param(P: np.ndarray, J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each point lies along the polyline J: (the distance to it, the parameter t: the segment's index plus the fraction along it)."""
    P, J = np.asarray(P, np.float64), np.asarray(J, np.float64)
    a, d = J[:-1], np.diff(J, axis=0)
    L2 = np.maximum((d * d).sum(axis=1), 1e-20)
    f = np.clip(np.einsum("nsj,sj->ns", P[:, None] - a[None], d) / L2[None], 0.0, 1.0)
    dist = np.linalg.norm(P[:, None] - (a[None] + f[..., None] * d[None]), axis=2)
    k = dist.argmin(axis=1)
    rows = np.arange(len(P))
    return dist[rows, k], k + f[rows, k]


def _blend(t: np.ndarray, segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A vertex at parameter t of a chain of `segments` segments follows the two nearest segments' centres: (seg, seg2, alpha) as
    HairDeck gives them (alpha on seg, 1 - alpha on seg2)."""
    u = np.asarray(t, np.float64) - 0.5
    seg = np.clip(np.floor(u).astype(np.int64), 0, segments - 1)
    seg2 = np.clip(seg + 1, 0, segments - 1)
    return seg, seg2, np.clip(1.0 - (u - seg), 0.0, 1.0)


class Face:
    """The face's skin (face, eyes, lips: its vertices): where something seen from the front lies in front of it."""

    def __init__(self, points: np.ndarray):
        from scipy.spatial import cKDTree

        self.points = np.asarray(points, np.float64)
        self.tree = cKDTree(self.points[:, :2])

    def covers(self, P: np.ndarray) -> np.ndarray:
        """Which points lie in front of the face (nearer the viewer along +z) within FACE_REACH_M across it, or inside the head up to
        FACE_BEHIND_M behind its surface (seating would bring them out onto it)."""
        P = np.asarray(P, np.float64)
        d, k = self.tree.query(P[:, :2])
        return (d <= FACE_REACH_M) & (P[:, 2] > self.points[k, 2] - FACE_BEHIND_M)

    def in_front(self, P: np.ndarray, depth: float) -> np.ndarray:
        """Which points lie in front of the face, no farther than `depth` from it."""
        P = np.asarray(P, np.float64)
        d, k = self.tree.query(P[:, :2])
        return (d <= FACE_REACH_M) & (P[:, 2] > self.points[k, 2]) & (P[:, 2] < self.points[k, 2] + depth)


def face_cover(face: Face, hair: tuple[np.ndarray, np.ndarray]) -> float:
    """The share of the face's skin with a hair triangle in front of it seen from the front (a ray along +z from each vertex meets one)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(hair[0], np.float32)), o3d.core.Tensor(np.asarray(hair[1], np.uint32)))
    origin = face.points + np.array([0.0, 0.0, 0.002])
    rays = np.concatenate([origin, np.tile([0.0, 0.0, 1.0], (len(origin), 1))], axis=1).astype(np.float32)
    return float(np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()).mean())


def hanging_cards(d: Drawn, V: np.ndarray, head: "Head") -> np.ndarray:
    """The ids of the cards that hang: the tip HANG_DROP_M under the root, and some of it farther than HEAD_FREE_M from the head."""
    centre = ring_centres(V, d.ring)
    free = head.height(centre) > HEAD_FREE_M
    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(centre)]
    return np.array([k for k, (a, b) in enumerate(zip(starts, ends))
                     if free[a:b].any() and centre[a, 1] - centre[b - 1, 1] >= HANG_DROP_M], np.int64)


def _append_cards(d: Drawn, V: np.ndarray, blocks: list[tuple[np.ndarray, int]], back: Callable[[np.ndarray], np.ndarray]
                  ) -> tuple[Drawn, np.ndarray]:
    """The hair with cards added: each block (the placed vertices of a card, the id of the card whose rings, triangles and UVs it
    takes) one chainless card with a new id. Returns it and the placed vertices of all."""
    from dataclasses import replace

    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(d.ring_card)]
    base_v, base_r, base_c = len(V), int(d.ring.max()) + 1, int(d.card.max()) + 1
    faces, uvs, rings, vertices = [], [], [], np.concatenate([b[0] for b in blocks])
    at = base_v
    for new, src in blocks:
        v0, v1 = 4 * starts[src], 4 * ends[src]
        local = d.faces[(d.faces >= v0).all(axis=1) & (d.faces < v1).all(axis=1)] - v0
        faces.append(local + at)
        uvs.append(d.uv[v0:v1])
        rings.append(len(new) // 4)
        at += len(new)
    rings = np.array(rings)
    n_v = 4 * rings
    cards = base_c + np.arange(len(blocks))
    ring_of = np.concatenate([base_r + np.r_[0, np.cumsum(rings)[:-1]][k] + np.arange(n_v[k]) // 4 for k in range(len(blocks))])
    out = replace(d, vertices=np.concatenate([d.vertices, back(vertices)]), faces=np.concatenate([d.faces] + faces),
                  uv=np.concatenate([d.uv] + uvs), card=np.concatenate([d.card, np.repeat(cards, n_v)]),
                  ring=np.concatenate([d.ring, ring_of]), ring_card=np.concatenate([d.ring_card, np.repeat(cards, rings)]),
                  chain=np.concatenate([d.chain, np.full(n_v.sum(), -1)]), seg=np.concatenate([d.seg, np.zeros(n_v.sum(), np.int64)]),
                  seg2=np.concatenate([d.seg2, np.zeros(n_v.sum(), np.int64)]), alpha=np.concatenate([d.alpha, np.ones(n_v.sum())]),
                  weight=np.concatenate([d.weight, np.zeros(n_v.sum())]))
    return out, np.concatenate([V, vertices])


def under_layer(d: Drawn, V: np.ndarray, head: "Head", inward: Callable[[np.ndarray], np.ndarray],
                back: Callable[[np.ndarray], np.ndarray], face: "Face | None" = None,
                grows: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[Drawn, np.ndarray, np.ndarray, int]:
    """Long hair has an under layer: for each hanging lock that hangs UNDER_LENGTH_M or more free of the head, a copy UNDER_DEPTH_M
    nearer the skin (`inward` gives the unit direction there, the skin's inward normal) and UNDER_WIDEN times wider, chainless
    (give_chains gives it one), so the strands beneath cover the gaps between the locks above and the hair reads as a mass that
    moves, not as ribbons with the back showing between them (in front of the head's middle only wider outward, and only where the root grows hair: a copy must not close across the throat). Returns the hair, its placed vertices, which cards are under
    layer (a mask over card ids; flatten lets them UNDER_WIDE_M) and how many were added."""
    hang = hanging_cards(d, V, head)
    centre = ring_centres(V, d.ring)
    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(centre)]
    free = head.height(centre) > HEAD_FREE_M
    mid = float(head.points[:, 2].mean())
    blocks = []
    for k in hang:
        a, b = starts[k], ends[k]
        arc = ring_arc(centre[a:b], d.ring_card[a:b])
        if not free[a:b].any() or arc[free[a:b]].max() - arc[free[a:b]].min() < UNDER_LENGTH_M:
            continue  # short
        R4 = np.asarray(V, np.float64)[4 * a:4 * b].reshape(-1, 4, 3)
        c = centre[a:b]
        off = R4 - c[:, None]
        off[:, [0, 2]] *= UNDER_WIDEN
        copy = c[:, None] + UNDER_DEPTH_M * inward(c)[:, None] + off
        if centre[b - 1, 2] > mid and grows is not None and not grows(c[:1])[0]:
            continue  # in front, and its root where no hair grows (the face's side: a copy there would root on bare skin)
        if centre[b - 1, 2] > mid:  # hanging in front of the head's middle (over the shoulders, beside the throat): wider outward only,
            side = np.sign(c[:, 0:1])  # never nearer the body's middle than the lock itself, so no copy closes across the throat
            nearest = (side * R4[:, :, 0]).min(axis=1, keepdims=True)
            copy[:, :, 0] = np.where(side != 0, side * np.maximum(side * copy[:, :, 0], nearest), R4[:, :, 0])  # on the middle: not wider
        if face is not None and face.covers(copy.reshape(-1, 3)).any():
            continue  # a wide copy beside the face would cover its edge
        blocks.append((copy.reshape(-1, 3), int(k)))
    if not blocks:
        return d, V, np.zeros(int(d.card.max()) + 1, bool), 0
    out, placed = _append_cards(d, V, blocks, back)
    under = np.zeros(int(out.card.max()) + 1, bool)
    under[int(d.card.max()) + 1:] = True
    return out, placed, under, len(blocks)


def add_locks(d: Drawn, V: np.ndarray, head: "Head", back: Callable[[np.ndarray], np.ndarray],
              grows: Callable[[np.ndarray], np.ndarray] | None = None, face: "Face | None" = None) -> tuple[Drawn, np.ndarray, dict[str, Any]]:
    """Locks between the hanging locks that stand too far apart to read as hair over the body: for each pair of neighbouring
    hanging cards (their roots within LOCK_AZIMUTH_DEG round the head's vertical axis, in the order round it) whose centre lines
    lie farther apart than LOCK_GAP_M (the mean over the rings of the first that hang free of the head, the second's line taken
    at the same share of its length), a card for every LOCK_GAP_M of the gap (never one that would hang over the face: a centre
    parting's two sides stand close at the roots, and a lock between them falls down the middle of the face): the first's own cross-sections (so the same width,
    thickness and narrowing) on the blend of the two centre lines, its UVs (so its colours), no chain (give_chains gives it
    one). A lock is added only where hair grows (`grows` says whether a placed root does: not on the cheek between two locks
    that frame the face). `V` the cards placed (metres, before the taper); `back` takes a placed point back to HairDeck's frame,
    `d` keeps its vertices there. Returns the hair with the cards added, their placed vertices and {added, pairs}."""
    hang = hanging_cards(d, V, head)
    centre = ring_centres(V, d.ring)
    arc = ring_arc(centre, d.ring_card)
    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(centre)]
    if len(hang) < 2:
        return d, V, {"added": 0, "pairs": 0}
    mid = head.points.mean(axis=0)
    roots = np.array([centre[starts[k]] for k in hang])
    azimuth = np.degrees(np.arctan2(roots[:, 0] - mid[0], roots[:, 2] - mid[2]))
    order = np.argsort(azimuth)
    blocks = []
    pairs = 0
    free = head.height(centre) > HEAD_FREE_M
    for i in range(len(order)):
        a, b = hang[order[i]], hang[order[(i + 1) % len(order)]]
        az_a, az_b = float(azimuth[order[i]]), float(azimuth[order[(i + 1) % len(order)]])
        turn = abs((az_b - az_a + 180.0) % 360.0 - 180.0)
        if a == b or turn > LOCK_AZIMUTH_DEG:
            continue
        # Never bridge across the front parting / face midline (azimuth ~0°) between left and right locks
        if abs(az_a) < 55.0 and abs(az_b) < 55.0 and (az_a * az_b <= 0.0):
            continue
        ra = np.arange(starts[a], ends[a])
        rb = np.arange(starts[b], ends[b])
        fa = arc[ra] / max(float(arc[ra[-1]]), 1e-9)
        fb = arc[rb] / max(float(arc[rb[-1]]), 1e-9)
        cb = np.stack([np.interp(fa, fb, centre[rb][:, j]) for j in range(3)], 1)
        hung = free[ra]
        if not hung.any():
            continue
        gap = float(np.linalg.norm(centre[ra] - cb, axis=1)[hung].mean())
        count = int(gap // LOCK_GAP_M)
        pairs += int(count > 0)
        va = np.asarray(V, np.float64)[4 * ra[0]:4 * ra[-1] + 4].reshape(-1, 4, 3)
        off = va - centre[ra][:, None]
        for j in range(1, count + 1):
            t = j / (count + 1)
            line = (1.0 - t) * centre[ra] + t * cb
            if grows is not None and not grows(line[:1])[0]:
                continue
            if face is not None and face.covers(line).any():
                continue
            blocks.append(((line[:, None] + off).reshape(-1, 3), int(a)))
    if not blocks:
        return d, V, {"added": 0, "pairs": pairs}
    out, placed = _append_cards(d, V, blocks, back)
    return out, placed, {"added": len(blocks), "pairs": pairs}


def give_chains(d: Drawn, V: np.ndarray, chains: list[np.ndarray], head: Head, back: Callable[[np.ndarray], np.ndarray]
                ) -> tuple[Drawn, list[np.ndarray], dict[str, Any]]:
    """Every hanging lock needs a chain to follow. A card hangs when its tip is HANG_DROP_M under its root and some of it is
    farther than HEAD_FREE_M from the head. One of those HairDeck gave no chain follows the nearest chain when its hanging rings
    lie within BIND_M of it (mean), else gets a chain of its own: joints JOINT_M apart along its centre line from its root,
    stiffness the median of HairDeck's (STIFFNESS_NEW when it drew none). `V` the cards placed (metres), `chains` HairDeck's
    joints placed, `back` takes a placed point back to HairDeck's frame (the new chains are kept there, as `Drawn.chains`).
    Returns the hair with its chain, seg, seg2, alpha and weight set for the cards given a chain (a vertex's weight is 1: how much
    of it follows is the height's, Head.share), the chains placed and {hanging, hangingCards (their ids), needed, bound, made, hairdeck}."""
    from dataclasses import replace

    centre = ring_centres(V, d.ring)
    arc = ring_arc(centre, d.ring_card)
    free = head.height(centre) > HEAD_FREE_M
    starts = np.r_[0, np.where(np.diff(d.ring_card) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(centre)]
    card_chain = np.full(len(starts), -1)
    np.maximum.at(card_chain, d.ring_card, d.chain[::4])
    chain, seg, seg2 = d.chain.copy(), d.seg.copy(), d.seg2.copy()
    alpha, weight = d.alpha.copy(), d.weight.copy()
    chains = [np.asarray(J, np.float64) for J in chains]
    stiff = list(d.stiffness)
    kept = list(d.chains)
    base = float(np.median(d.stiffness)) if len(d.stiffness) else STIFFNESS_NEW
    hanging = [k for k, (a, b) in enumerate(zip(starts, ends))
               if free[a:b].any() and centre[a, 1] - centre[b - 1, 1] >= HANG_DROP_M]
    need = [k for k in hanging if card_chain[k] < 0]
    need.sort(key=lambda k: -float(arc[ends[k] - 1]))  # the longest first: the others may follow its chain
    bound = made = 0
    for k in need:
        a, b = starts[k], ends[k]
        rings = np.arange(a, b)
        low = rings[free[a:b]]
        target = -1
        if chains:
            mean = [float(_polyline_param(centre[low], J)[0].mean()) for J in chains]
            best = int(np.argmin(mean))
            if mean[best] <= BIND_M:
                target, bound = best, bound + 1
        if target < 0:
            line = centre[a:b]
            at = np.arange(0.0, arc[b - 1] - 0.5 * JOINT_M + 1e-9, JOINT_M)
            at = np.r_[at, arc[b - 1]] if len(at) < 2 or arc[b - 1] - at[-1] > 0.5 * JOINT_M else np.r_[at[:-1], arc[b - 1]]
            J = np.stack([np.interp(at, arc[a:b], line[:, j]) for j in range(3)], 1)
            chains.append(J)
            kept.append(back(J))
            stiff.append(base)
            target, made = len(chains) - 1, made + 1
        _, t = _polyline_param(centre[a:b], chains[target])
        s1, s2, al = _blend(t, len(chains[target]) - 1)
        v = np.arange(4 * a, 4 * b)
        r = d.ring[v] - a
        chain[v], seg[v], seg2[v], alpha[v], weight[v] = target, s1[r], s2[r], al[r], 1.0
    out = replace(d, chain=chain, seg=seg, seg2=seg2, alpha=alpha, weight=weight, chains=kept, stiffness=np.asarray(stiff, np.float64))
    return out, chains, {"hanging": len(hanging), "hangingCards": np.asarray(hanging, np.int64), "needed": len(need), "bound": bound,
                          "made": made, "hairdeck": len(d.chains)}


def follow_head(d: Drawn, V: np.ndarray, head: Head) -> Drawn:
    """The cards' skinning with the chains' share (`weight`) of a vertex on a chain what its height over the head says (Head.share):
    on the scalp it rides the head, hanging free of it it follows its chain fully; which segments it follows is the chain's."""
    from dataclasses import replace

    return replace(d, weight=np.where(d.chain >= 0, head.share(V), 0.0))


def limit_chains(ids: np.ndarray, w: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Skinning (joint ids, 0 the head, and weights) whose chains' share is at most `share` (a number a vertex), the head taking the
    rest: the body's skinning is the cards' spread over it, and its side on the scalp rides the head."""
    ids, w = np.asarray(ids, np.int64), np.asarray(w, np.float64).copy()
    on = ids > 0
    total = (w * on).sum(axis=1)
    scale = np.where(total > share, share / np.maximum(total, 1e-12), 1.0)
    w = np.where(on, w * scale[:, None], w)
    full = on.all(axis=1) & (scale < 1.0)  # every slot a chain: the lightest becomes the head's
    if full.any():
        k = np.argmin(w[full], axis=1)
        rows = np.where(full)[0]
        ids[rows, k], w[rows, k], on[rows, k] = 0, 0.0, False
    first = np.argmax(~on, axis=1)  # the head's slot (an unused slot is joint 0 with weight 0)
    rows = np.where((~on).any(axis=1))[0]
    w[rows, first[rows]] += 1.0 - w[rows].sum(axis=1)
    return ids, w


# ---------------------------------------------------------------------------------------------------------------- joints


def joint_names(chains: list[np.ndarray]) -> list[str]:
    """`hair_<c>_<k>` for every segment k of every chain c."""
    return [f"hair_{c}_{k}" for c, J in enumerate(chains) for k in range(len(J) - 1)]


def weights(d: Drawn) -> tuple[np.ndarray, np.ndarray]:
    """HairDeck's skinning as joint ids and weights (n, 3): id 0 is the head, 1 + the segment's place in `joint_names`."""
    offset = np.r_[0, np.cumsum([len(J) - 1 for J in d.chains])].astype(np.int64)
    n = len(d.vertices)
    ids = np.zeros((n, 3), np.int64)
    w = np.zeros((n, 3))
    w[:, 0] = 1.0
    on = d.chain >= 0
    base = 1 + offset[np.maximum(d.chain, 0)]
    ids[on, 1] = base[on] + d.seg[on]
    ids[on, 2] = base[on] + d.seg2[on]
    w[on, 0] = 1.0 - d.weight[on]
    w[on, 1] = d.weight[on] * d.alpha[on]
    w[on, 2] = d.weight[on] * (1.0 - d.alpha[on])
    same = on & (d.seg == d.seg2)
    w[same, 1] += w[same, 2]
    w[same, 2] = 0.0
    ids[same, 2] = 0
    return ids, w


def swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation turning direction a onto direction b (UniVRM's FromToRotation)."""
    a = np.asarray(a, np.float64) / max(float(np.linalg.norm(a)), 1e-20)
    b = np.asarray(b, np.float64) / max(float(np.linalg.norm(b)), 1e-20)
    v = np.cross(a, b)
    s, c = float(np.linalg.norm(v)), float(a @ b)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = v / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * K @ K


def bind_matrices(chains: list[np.ndarray]) -> np.ndarray:
    """Each hair joint's bind matrix (world, rigid): at its chain joint, its +Y along its segment (a bone's axis in glTF
    viewers)."""
    out = []
    for J in chains:
        for k in range(len(J) - 1):
            m = np.eye(4)
            m[:3, :3] = swing(np.array([0.0, 1.0, 0.0]), J[k + 1] - J[k])
            m[:3, 3] = J[k]
            out.append(m)
    return np.array(out).reshape(-1, 4, 4)


# ---------------------------------------------------------------------------------------------------------------- spheres


def sphere_targets(V: np.ndarray, regions: dict[str, np.ndarray], heads: dict[str, np.ndarray], hair: np.ndarray) -> np.ndarray:
    """The skin the spheres stand for: the head (no ears), the neck and the shoulders' top, where the hair comes within
    SPHERE_HAIR_M of it (the hair's vertices `hair`)."""
    from scipy.spatial import cKDTree

    ears = np.union1d(regions["ear_l"], regions["ear_r"])
    head = np.setdiff1d(np.intersect1d(regions["head"], regions["skin"]), ears)
    neck = np.intersect1d(regions["neck"], regions["skin"])
    torso = np.intersect1d(regions["torso"], regions["skin"])
    shoulder_y = min(heads["clavicle.L"][1], heads["clavicle.R"][1]) - 0.03
    near = np.concatenate([head, neck, torso[V[torso, 1] > shoulder_y]])
    d, _ = cKDTree(np.asarray(hair, np.float64)).query(V[near])
    return near[d <= SPHERE_HAIR_M]


def swing_targets(V: np.ndarray, regions: dict[str, np.ndarray], heads: dict[str, np.ndarray], swinging: np.ndarray) -> np.ndarray:
    """The body a chain may swing into: the torso's skin (the upper back, the shoulders, the chest's top) within SWING_M of a
    point that swings (`swinging`: card vertices that mostly follow a chain, and the chains' joints), no lower than SWING_DROP_M
    under the clavicles."""
    from scipy.spatial import cKDTree

    if not len(swinging):
        return np.zeros(0, np.int64)
    torso = np.intersect1d(regions["torso"], regions["skin"])
    torso = torso[V[torso, 1] > min(heads["clavicle.L"][1], heads["clavicle.R"][1]) - SWING_DROP_M]
    d, _ = cKDTree(np.asarray(swinging, np.float64)).query(V[torso])
    return torso[d <= SWING_M]


def spheres(solid: Solid, V: np.ndarray, targets: np.ndarray, heads: dict[str, np.ndarray],
            tails: dict[str, np.ndarray], joints: tuple[str, ...] = SPHERE_JOINTS, most: int = MAX_SPHERES) -> list[dict[str, Any]]:
    """Collision spheres inside the skin where the hair is (module docstring, 5): [{joint, centre, radius, covers}], centres in
    the character frame at the bind pose, at most `most`, each riding the nearest of `joints`. `targets`: the skin vertices to
    come near (`sphere_targets`, `swing_targets`); `heads`/`tails`: the joints' bone ends."""
    if not len(targets):
        return []
    T = V[targets]
    lo, hi = T.min(axis=0), T.max(axis=0)
    axes = [np.arange(lo[i], hi[i] + SPHERE_GRID_M, SPHERE_GRID_M) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    sd = solid.signed(G)
    G, R = G[sd < -(SPHERE_MIN_M + SPHERE_MARGIN_M)], -sd[sd < -(SPHERE_MIN_M + SPHERE_MARGIN_M)] - SPHERE_MARGIN_M
    if not len(G):
        return []
    from scipy.spatial import cKDTree

    tree = cKDTree(T)
    covered = np.zeros(len(T), bool)
    reach = [np.asarray(tree.query_ball_point(g, r + SPHERE_REACH_M), np.int64) for g, r in zip(G, R)]
    out: list[dict[str, Any]] = []
    for _ in range(most):
        gain = np.array([int((~covered[r]).sum()) for r in reach])
        k = int(np.argmax(gain))
        if gain[k] == 0:
            break
        covered[reach[k]] = True
        c = G[k]
        best, joint = np.inf, joints[0]
        for name in joints:
            a, b = heads[name], tails[name]
            u = float(np.clip((c - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-12), 0, 1))
            dist = float(np.linalg.norm(c - (a + u * (b - a))))
            if dist < best:
                best, joint = dist, name
        out.append({"joint": joint, "centre": c.tolist(), "radius": float(R[k]), "covers": int(gain[k])})
    return out


def sphere_coverage(V: np.ndarray, targets: np.ndarray, found: list[dict[str, Any]]) -> float:
    """The share of the target skin within SPHERE_REACH_M of a sphere."""
    if not found or not len(targets):
        return 0.0
    gap = np.min([np.linalg.norm(V[targets] - np.asarray(s["centre"]), axis=1) - s["radius"] for s in found], axis=0)
    return float((gap <= SPHERE_REACH_M).mean())


# ---------------------------------------------------------------------------------------------------------------- springs


@dataclass(frozen=True)
class Chain:
    joints: np.ndarray       # (n, 3) at the bind pose, character frame, root first
    stiffness: float         # HairDeck's, in its frame's units per second
    unit: float              # metres a HairDeck unit (the registration's scale)
    drag: float = DRAG
    gravity: tuple[float, float, float] = (0.0, -GRAVITY, 0.0)
    hit: float = HIT         # HairDeck's units


def hit_radii(chain: Chain, centres: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Per simulated joint (1..n-1), its hit radius in metres: HairDeck's, cut to the room it has at rest."""
    hit = np.full(len(chain.joints) - 1, chain.hit * chain.unit)
    if len(radii):
        gap = np.linalg.norm(chain.joints[1:, None] - centres[None], axis=2) - radii[None]
        hit = np.minimum(hit, np.maximum(gap.min(axis=1) - 1e-9, 0.0))
    return hit


def simulate(chains: list[Chain], head: np.ndarray, sphere_frames: np.ndarray, centres: np.ndarray, radii: np.ndarray,
             dt: float = 1.0 / SIM_FPS, start: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """The spring bones over K steps: `head` (K, 4, 4) the head joint's skinning matrices (bind to posed), `sphere_frames`
    (K, S, 4, 4) each sphere's joint's, `centres`/`radii` (S, 3)/(S,) the spheres at the bind pose. Returns per chain its
    segments' world rotations from the bind pose (K, n - 1, 3, 3) (segment k's posed direction is rotation @ its rest
    direction; `chain_points` gives the joints). Starts still, at rest carried by the first head matrix, or with each chain's
    joints after the root where `start` puts them."""
    out = []
    K = len(head)
    for c in chains:
        J = np.asarray(c.joints, np.float64)
        d = np.diff(J, axis=0)
        L = np.linalg.norm(d, axis=1)
        D = d / L[:, None]
        hit = hit_radii(c, centres, radii)
        grav = np.asarray(c.gravity, np.float64) * c.unit
        stiff = c.stiffness * c.unit * dt
        cur = J[1:] @ head[0, :3, :3].T + head[0, :3, 3] if start is None else np.array(start[len(out)], np.float64)
        prev = cur.copy()
        rots = np.zeros((K, len(L), 3, 3))
        for f in range(K):
            Wp = head[f, :3, :3]
            root = head[f, :3, :3] @ J[0] + head[f, :3, 3]
            spheres_f = (np.einsum("sij,sj->si", sphere_frames[f, :, :3, :3], centres) + sphere_frames[f, :, :3, 3]) if len(radii) \
                else np.zeros((0, 3))
            for k in range(len(L)):
                rest = Wp @ D[k]
                nxt = cur[k] + (cur[k] - prev[k]) * (1.0 - c.drag) + rest * stiff + grav * dt
                v = nxt - root
                n = float(np.linalg.norm(v))
                nxt = root + (v / n if n > 1e-12 else rest) * L[k]
                for _ in range(COLLIDE_ROUNDS if len(radii) else 0):
                    near = np.linalg.norm(nxt - spheres_f, axis=1) < radii + hit[k]
                    if not near.any():
                        break
                    for s in np.where(near)[0]:  # in the spheres' order, as UniVRM's colliders
                        away = nxt - spheres_f[s]
                        dist = float(np.linalg.norm(away))
                        if 1e-12 < dist < radii[s] + hit[k]:
                            target = spheres_f[s] + away / dist * (radii[s] + hit[k]) - root
                            nxt = root + target / max(float(np.linalg.norm(target)), 1e-12) * L[k]
                prev[k], cur[k] = cur[k], nxt
                Wk = swing(rest, nxt - root) @ Wp
                rots[f, k] = Wk
                Wp, root = Wk, nxt
        out.append(rots)
    return out


def chain_points(J: np.ndarray, head: np.ndarray, rots: np.ndarray) -> np.ndarray:
    """A chain's joints (K, n, 3) posed by its segments' rotations `rots` (K, n - 1, 3, 3), its root riding `head` (K, 4, 4)."""
    J = np.asarray(J, np.float64)
    seg = np.diff(J, axis=0)
    out = np.zeros((len(rots), len(J), 3))
    out[:, 0] = np.einsum("kij,j->ki", head[:, :3, :3], J[0]) + head[:, :3, 3]
    for k in range(len(seg)):
        out[:, k + 1] = out[:, k] + np.einsum("kij,j->ki", rots[:, k], seg[k])
    return out


# ---------------------------------------------------------------------------------------------------------------- the file


@dataclass(frozen=True)
class Cards:
    """The cards as written: vertices, faces, UVs (v up, hair.card_uv), the colours HairDeck drew (sRGB per vertex) and the
    skinning (joint ids into the wearable's joints, weights)."""
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    colours: np.ndarray
    joint_ids: np.ndarray
    weights: np.ndarray
    normals: np.ndarray | None = None  # None: smooth over the triangles
    body: int | None = None  # the vertices before the cards' rings (the body's); None: the vertices are not rings (relief's tangents alone)


def card_tangents(V: np.ndarray, normals: np.ndarray, first: int, tangents: np.ndarray) -> np.ndarray:
    """The cards' TANGENT (+u, across the card), one for every vertex of a ring: the ring's own across (its vertex 2 from its
    vertex 0) made normal to each vertex's normal, so the strand normal map is read in one frame along a card. relief.tangents
    averages each vertex's triangles' u, and on a strand tube's thin side triangles with the normals turned out it came out
    turned a different way from vertex to vertex (40% of Mika's vertices disagreed with a neighbour by more than 60 degrees).
    Where the across lies along the normal, the card's own length direction crossed with the normal stands in. `tangents`
    (relief's, (n, 4)) gives the handedness and the body's own rows (before `first`)."""
    V = np.asarray(V, np.float64)
    n = (len(V) - first) // 4
    ring = V[first:first + 4 * n].reshape(n, 4, 3)
    across = ring[:, 2] - ring[:, 0]
    along = np.zeros_like(across)
    along[1:-1] = 0.5 * (ring[2:].mean(axis=1) - ring[:-2].mean(axis=1))
    along[0] = ring[1].mean(axis=0) - ring[0].mean(axis=0) if n > 1 else along[0]
    along[-1] = ring[-1].mean(axis=0) - ring[-2].mean(axis=0) if n > 1 else along[-1]
    N = np.asarray(normals, np.float64)[first:first + 4 * n].reshape(n, 4, 3)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)  # noqa: E731
    a = np.repeat(unit(across)[:, None], 4, axis=1)
    t = a - N * np.einsum("nkj,nkj->nk", a, N)[..., None]
    weak = np.linalg.norm(t, axis=-1) < 0.2
    if weak.any():
        b = np.cross(N, np.repeat(unit(along)[:, None], 4, axis=1))
        b = b * np.sign(np.einsum("nkj,nkj->nk", b, a) + 1e-30)[..., None]
        t = np.where(weak[..., None], b, t)
    out = np.array(tangents, np.float64)
    t = t.reshape(-1, 3)
    out[first:first + 4 * n, :3] = unit(t)
    return out


def write_wearable(path: str | Path, cards: Cards, scalp: Scalp | None, names: list[str], parents: list[int], bind: np.ndarray,
                   extras: dict[str, Any] | None = None, gloss: dict[str, Any] | None = None) -> int:
    """`hair.cards.glb`: joints `names` (parents first, bind world matrices `bind`), the skinned mesh node `hair` (the body and the
    cards: smooth normals, UVs v up, COLOR_0 the hair's colours divided by the strand tile's mean, material `hair`:
    hair_look.card_surface with the measured `gloss`, hair_look.gloss) and, with a scalp, the node `scalp` riding the `head`
    joint (material `scalp`: hair_look.scalp_surface); both with their TANGENT (relief.tangents: +u along the surface, every
    viewer reads the normal maps in one frame). Returns the size in bytes."""
    from anatomy.grow import hair_look as L, relief, rig as R, rig_glb as G

    joints = R.Joints(names=tuple(names), parents=np.asarray(parents, np.int64), bind=np.asarray(bind, np.float64))
    shine = {k: (gloss or {}).get(k, d) for k, d in (("roughness", L.HAIR_ROUGHNESS), ("specular", L.HAIR_SPECULAR))}
    surface, stored = L.card_surface(cards.colours, **shine)
    pad = ((0, 0), (0, 4 - cards.joint_ids.shape[1]))
    normals = R.vertex_normals(cards.vertices, cards.faces) if cards.normals is None else cards.normals
    tangents = relief.tangents(cards.vertices, cards.faces, cards.uv, cards.faces, normals)
    parts = [G.SkinMesh(vertices=cards.vertices, normals=normals, uv=cards.uv, faces=cards.faces,
                        joint_ids=np.pad(cards.joint_ids, pad), weights=G.weights32(np.pad(cards.weights, pad)), morph_names=[],
                        morphs=np.zeros((0, len(cards.vertices), 3)), name="hair", colors=stored, material="hair", surface=surface,
                        tangents=tangents if cards.body is None else card_tangents(cards.vertices, normals, cards.body, tangents))]
    if scalp is not None:
        n = len(scalp.vertices)
        one = np.zeros((n, 4))
        one[:, 0] = 1.0
        scalp_n = R.vertex_normals(scalp.vertices, scalp.faces)
        parts.append(G.SkinMesh(vertices=scalp.vertices, normals=scalp_n, uv=scalp.uv, faces=scalp.faces,
                                tangents=relief.tangents(scalp.vertices, scalp.faces, scalp.uv, scalp.faces, scalp_n), joint_ids=np.zeros((n, 4), np.int64), weights=G.weights32(one), morph_names=[],
                                morphs=np.zeros((0, n, 3)), name="scalp", material="scalp", surface=L.scalp_surface(scalp.pictures, **shine)))
    return G.write_wearable(path, joints, parts, extras)


@dataclass(frozen=True)
class Part:
    """A mesh of hair.cards.glb as the file holds it."""
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None        # v up
    colors: np.ndarray | None    # sRGB 0..1 as stored (the cards' are divided by the strand tile's mean)
    joint_ids: np.ndarray        # (n, 4) into the wearable's joints
    weights: np.ndarray
    surface: Any                 # rig_glb.Surface
    tangents: np.ndarray | None = None  # (n, 4) TANGENT


@dataclass(frozen=True)
class Wearable:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    names: list[str]          # joint names, the file's skin order
    parents: np.ndarray
    bind: np.ndarray          # (J, 4, 4)
    joint_ids: np.ndarray     # (n, k) into names
    weights: np.ndarray       # (n, k)
    hair: Part                # the cards
    scalp: Part | None


def read_wearable(path: str | Path) -> Wearable:
    """`hair.cards.glb` back as arrays: the joints, the cards (`hair`) and the scalp layer when it has one; one that is not a
    skinned hair mesh says so."""
    from anatomy.gltf_rig import accessor, load_gltf, node_parents
    from anatomy.grow import rig_glb as G
    from anatomy.grow.meshio import linear_to_srgb

    gltf, blob = load_gltf(path)
    nodes = {n.name: i for i, n in enumerate(gltf.nodes) if n.mesh is not None and n.skin is not None}
    if "hair" not in nodes:
        raise ValueError(f"{Path(path).name} has no skinned mesh hair.")

    def part(name: str) -> Part:
        node = gltf.nodes[nodes[name]]
        p = gltf.meshes[node.mesh].primitives[0]
        a = p.attributes
        uv = None if a.TEXCOORD_0 is None else accessor(gltf, blob, a.TEXCOORD_0)
        return Part(vertices=accessor(gltf, blob, a.POSITION), normals=accessor(gltf, blob, a.NORMAL), faces=accessor(gltf, blob, p.indices).reshape(-1, 3).astype(np.int64),
                    uv=None if uv is None else np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1),
                    colors=None if a.COLOR_0 is None else linear_to_srgb(accessor(gltf, blob, a.COLOR_0)[:, :3]),
                    joint_ids=accessor(gltf, blob, a.JOINTS_0).astype(np.int64), weights=accessor(gltf, blob, a.WEIGHTS_0),
                    surface=G.read_surface(gltf, blob, p.material),
                    tangents=None if getattr(a, "TANGENT", None) is None else accessor(gltf, blob, a.TANGENT))

    hair = part("hair")
    if hair.uv is None:
        raise ValueError("The hair in hair.cards.glb has no UVs.")
    skin = gltf.skins[gltf.nodes[nodes["hair"]].skin]
    joint_nodes = [int(j) for j in skin.joints]
    where = {n: i for i, n in enumerate(joint_nodes)}
    up = node_parents(gltf)
    return Wearable(vertices=hair.vertices, faces=hair.faces, uv=hair.uv, names=[gltf.nodes[j].name for j in joint_nodes],
                    parents=np.array([where.get(int(up[j]), -1) for j in joint_nodes], np.int64),
                    bind=np.linalg.inv(accessor(gltf, blob, skin.inverseBindMatrices)), joint_ids=hair.joint_ids,
                    weights=hair.weights, hair=hair, scalp=part("scalp") if "scalp" in nodes else None)


Progress = Callable[[str, float, float], None]
