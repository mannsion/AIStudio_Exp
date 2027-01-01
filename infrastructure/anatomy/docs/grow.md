# The grow engine

How a generated sculpt becomes a real character: a clean skin, a skeleton inside it, muscle and fat filling it, paint, eyes and a
rig. This is the design of `anatomy/grow/` and its ops (`grow_mold`, `grow_skeleton`, `grow_skin`, `grow_flesh`, `grow_paint`,
`grow_hair`, `grow_rig`). The app side is the Characters plugin (`apps/desktop/src/plugins/characters`).

## The one idea

**Appearance is generated; structure is solved.** An image model and a 3D model (Pixal3D, Hi3D) give the look as a sculpt. The
sculpt is never kept as geometry. It is the *mold*: evidence of where the skin is, trusted where sculpts are good (trunk, limbs,
head shape) and not where they are bad (fingers, toes, ears, lips, lids, armpits, crotch, under hair and cloth).
On the face the same rule holds at the size of a nose and a chin: the sculpt gives the face its shape, and the pictures only say
where its eyes, brows and mouth lie on it.

The earlier engine grew the skin outward from muscles and fat. Nothing held that surface to the mold or kept it fair, so it came
out bulging. Here the order of the solve is the reverse of the order of the story:

1. The **skin is the unknown** of one optimisation: clean topology, held to the mold where the mold is trusted, to a body prior
   where it is not, and fair everywhere.
2. The **skeleton** is placed inside from measured landmarks.
3. **Muscle** is grown on the skeleton and sized to fill the skin; **fat is the slack** between muscle and skin. The flesh never
   moves the skin, so it cannot bulge it.

The studio still plays it as bones → muscle → fat → skin, because that is what is inside what.

No model judges anything here. Every number is measured, every gate is a comparison.

## Frame and units

The character frame of `contracts/api.ts`: metres, +Y up, +Z toward the front camera, +X to the image's right in the front view
(the subject's left), origin on the floor between the heels. Sculpts arrive in the generator's frame (Y up, front +Z, longest side
about 1 unit) and are scaled to the brief's height.

## The carrier

The skin needs designed topology, UVs, joints, weights and face shapes. For the body plan `human` these come from a carrier:
NAVER's Anny (pip `anny` 0.6.2, MakeHuman CC0 assets): 13,718 vertices, 27,420 triangles, UVs, 104 bones (fingers, toes, eyes),
dense skin weights, phenotype and local-change blendshapes, facial actions, differentiable in torch. The carrier contributes
structure and a shape prior only. The look comes from the mold: the solved skin leaves the carrier's shape wherever the mold is
trusted.

`anatomy/grow/carrier.py` is the only module that knows the carrier (a second body plan adds a second carrier behind the same
interface; a procedural sweep carrier for plans with no base mesh is the intended next one):

```python
@dataclass(frozen=True)
class Carrier:
    name: str                      # "anny@0.6.2"
    faces: np.ndarray              # (F, 3) int32
    uvs: np.ndarray                # (T, 2) float32
    face_uvs: np.ndarray           # (F, 3) int32 into uvs
    bones: tuple[str, ...]         # bone names, parents before children
    parents: np.ndarray            # (B,) int32, -1 for the root
    weights: np.ndarray            # (N, B) float32, rows sum to 1
    regions: dict[str, np.ndarray] # vertex ids: head, face, scalp, ear_l/r, eye_l/r (lids), lips, neck, torso, breast_l/r,
                                   # arm_l/r, hand_l/r, fingers_l/r, leg_l/r, foot_l/r, toes_l/r, plus any inner parts the
                                   # topology has (eyeballs, teeth, tongue) under their own names
    mirror: np.ndarray             # (N,) the vertex mirrored across x = 0

@dataclass(frozen=True)
class Posed:
    vertices: np.ndarray           # (N, 3) float64, character frame
    heads: np.ndarray              # (B, 3) joint positions
    tails: np.ndarray              # (B, 3)
    matrices: np.ndarray           # (B, 4, 4) bone world matrices

def load() -> Carrier
def default_fit(height_m: float = 1.62, pose: str = "t") -> dict      # a fit.json value
def pose(fit: dict) -> Posed                                           # deterministic; the only reader of fit.json
def model()                                                            # the torch module, for the solvers
```

`anatomy/grow/meshio.py` reads and writes meshes (`read_mesh(path) -> (V, F, colors | None)`, `Part(name, vertices, faces, uv,
face_uv, colors, texture, material)`, `write_glb(path, parts)`: one named node per part). `anatomy/grow/look.py` draws a contact
sheet on the CPU (`contact_sheet(parts, path, views, size, mode)`, modes `clay`, `color`, `heat`): every op writes `look.png`, so
a person, Bit and a test can all see what it made without a 3D viewer. `python -m anatomy.grow.cli <op> --in <dir> --out <dir>
--params '<json>'` runs an op on a folder.

## Stages

Each op is a pure function of its input files and params. File names are flat (the job contract).

| Op | Reads | Writes |
|---|---|---|
| `grow_mold` | `sculpt.glb`; params `height_m` | `mold.glb` (character frame, rebuilt as one closed solid, at most 400k faces), `mold.json` (transform, scale, bounds, pose class and arm angle, sections, quality), `mold.metrics.json`, `look.png` |
| `grow_bust` | `guess.glb` (the views stage's quick guess, generator frame) | `bust.glb` (one closed part `bust` in the unit frame, coloured from the guess), `bust.json` (`aistudio.grow.bust/1`: the cuts, the similarity back to the guess, what was measured), `bust.metrics.json`, `bust.look.png` |
| `grow_graft` | `sculpt.glb` (the body's), `bust.sculpt.glb` (the head ring's, unit frame), `bust.json`, `bust.glb` | `sculpt.glb` (the grafted sculpt, generator frame: it replaces the input of that name), `graft.json` (`aistudio.grow.graft/1`), `graft.metrics.json`, `graft.look.png` |
| `grow_skeleton` | `mold.glb`, `mold.json`, optional `keypoints.json` with the view pictures it names (`views[].camera.file`); params `symmetric`, `sex`, `sexHint` | `landmarks.json` (points, levels, sizes, each view's alignment, the hair's faces by colour, the face's points on the mold), `fit.json`, `skeleton.json`, `skeleton.glb`, `proxy.glb`, `skeleton.metrics.json`, `look.png` |
| `grow_skin` | `mold.glb`, `fit.json`, `landmarks.json`, optional the front view's picture (its camera row's flat name) and `portrait.png` with `portrait.json` (the face's comparison) | `skin.glb`, `skin.npz` (vertices, trust, deviation), `skin.deviation.glb`, `skin.trust.glb`, `skin.hi.glb`, `hair.glb` (the mold's hair as a closed solid wearable, when it has hair), `skin.metrics.json`, `look.png` |
| `grow_flesh` | `skin.npz`, `fit.json`, `skeleton.json` | `bones.glb`, `muscles.glb`, `fat.glb`, `layers.glb` (nodes `bones`, `muscles`, `fat`, `skin`, at most 30 MB), `flesh.metrics.json`, `look.png` |
| `grow_paint` | `skin.npz`, `mold.glb`, `mold.json`, optional `view00.png`… with `cameras.json`, optional `landmarks.json` (the shared per-view and head alignments, the mold's hair faces), optional `hair.glb`, optional `portrait.png` with `portrait.json` | `albedo.png`, `painted.glb` (nodes `skin`, `hair`), `hair.painted.glb`, `eyes.json`, `paint.metrics.json`, `look.png` |
| `grow_hair` | `hair_rig.npz` and `head.glb` (the hair model's), `skin.npz`, `fit.json`, `skeleton.json`, optional `sculpt-hair.glb` | `hair.cards.glb` (the cards skinned to `head` and the chains' joints, the colour atlas), `hair.rig.json` (chains, spring settings, collision spheres, the similarity), `hair.metrics.json`, `look.png` |
| `grow_rig` | `skin.npz`, `fit.json`, `skeleton.json`, optional `albedo.png`, optional `eyes.json`, optional `hair.cards.glb` with `hair.rig.json` | `character.glb` (skin, joints, weights, face shapes, eyes, teeth, tongue, the hair on the head and its chains, clips), `rig.metrics.json`, `look.png` |

Every `*.metrics.json` is `{ "metrics": [{id, label, value, unit, group}], "gates": [{id, label, ok, value, limit, unit,
comparison, hint}] }`. A failed gate fails the stage; the app shows the numbers either way.

### Bust

`grow_bust` cuts the head, neck and shoulders' tops out of the views stage's guess (above the armpits, inside where the arms leave
the trunk, nothing above the neck cut) and sets it as the generator's unit figure (centred, longest side 1/1.1 of the views' frame),
so the ten cameras draw it with its face four to five times larger. The bust carries the guess's own colours as vertex colours (each
vertex the guess's texture at the nearest point of its surface), so the guide renderer draws it in colour as it draws the guess.
`grow_graft` registers the guess to the body's sculpt and the bust's sculpt's head to the body's head (trimmed similarities), cuts
in the neck where the body's sculpt shows the neck alone, eases the bust onto the body's neck over the band and zips the walls. A
loop on one side of the cut with no partner on the other fails the graft. The grafted `sculpt.glb` is what `grow_mold` reads. The
two ops write `bust.look.png` and `graft.look.png`, apart from the mold's `look.png`, which the sculpt stage keeps in the same run.

### Mold

A generated sculpt is not a closed solid (open walls, double shells, soup), so the mold is always rebuilt: a voxel shell of every
triangle, flooded from outside with no closing; where the flood got in through a hole, enclosure decides (a voxel is inside when
almost all of 26 rays from it hit the sculpt), so a holed wall fills while touching thighs, armpits and fingers stay apart.
That flood only says inside from outside; the surface is not its voxels'. A generated sculpt is the generator's sheet thickened
into a hollow double wall, each wall a half-wall off the sheet (0.86 to 1.37 mm on the five bodies, measured per run), and the
mold is the sheet, the middle of the wall. The half-wall is each face's own: a head the head ring sculpted on its own and
`grow_graft` set on the body was made about four times larger, so its wall is four times thinner (0.26 mm against 1.11 mm on the
first character made that way); a second thickness that at least 2 % of the area agrees on is found from the walls' own distances,
where each holds is counted on 14 mm cells, and the half-wall passes smoothly from one to the other at the neck (read with one
thickness, the head's sheet was looked for 0.86 mm too deep, its surface contoured where the field jumps, and every check of
the mold against the sculpt failed over the whole head). A signed distance to the sheet is read from the walls (each wall outer or inner by the
flood's voxels, or by rays along a gap narrower than a voxel) and contoured on a 0.6 mm grid near the walls, in bricks; far from
the walls the flood's 2.4 mm voxels give the sign. Rooms the sheet's walls close over (packed hair, gaps narrower than the wall)
are filled; a sheet with no inside of its own (a lash) keeps 1.2 mm. So toes the sculpt has apart stay apart, brows and lid rims
keep their edges, and nothing stands off the sculpt (an earlier rebuild placed its contour half a voxel off and left lumps where
the move back onto the sculpt could not reach). The largest solid is kept (the rest counted), decimated to the budget, put in the
character frame (floor at the lowest sole, x centred on the pelvis, front by the feet's and the face's direction) and scaled to
`height_m`. The pose class is measured (the arm axis against the horizon: `t` or `a`). Horizontal sections every 5 mm give the
girth curves the landmarks use.

Gates: closed, face budget, stray share, volume for the height (the floor is what only a hollow shell fails: a rake-thin alien
is a body), the front agreed by feet and face (a face with no nose to measure leaves it to the feet), the crotch at least 40 % of
the height, and the legs two separate sections from the ankles to the crotch (fused thighs fail), the share and the largest patch of the
mold standing off the true surface and of the true surface the mold misses. Toes or fingers the sculpt has apart and the mold
joins are counted and reported, not gated: nothing after the mold reads its digits yet (the skin keeps the carrier's).

### Landmarks and skeleton

Pictures first, rules always. With views, each view is aligned to the mold once (below), every joint the detector found is
triangulated across the ten cameras (left and right decided by geometry, outlier views dropped), and a joint a body cannot have
is turned down by name (an ankle above 9 % of the height, a hip outside the crotch's width, a knee or elbow outside 36 to 64 % of
its segment, a joint seen on one side only): detectors put knees on the shins of long drawn legs. A kept joint is trusted as far as
its views' rays agree (their spread, 1.4826 times their median distance from the point: fully within 22 mm, fading to the rule's
answer at 30 mm, where it is no longer kept: past the six bodies' 8 to 21 mm; both sides at the less trusted side's), so a
joint whose views agree a little less never jumps between the pictures' answer and the rule's. A kept joint is moved to the
centre of its limb's section; the limb walks follow the kept joints and never cross the middle line. The rules measure everything
else, and everything when there are no views: the sole plane, the vertex, the fingertips (extremes along the arm axes), the crotch
(where two leg sections become one, bisected below the 5 mm sections), the armpits (where an arm section joins the trunk), the neck (the middle of the stretch, between
shoulders and chin, whose girth stays within 3 % of the least), wrists (the least section before the hand flares), ankles (the crease, below), elbows and knees (a proportion of the
measured limb length, moved to the nearest kink or girth change inside a window; the walk along an arm follows the pictures' own
line of joints where there is one, since a drawn arm droops and bends and leaves a straight axis long before it reaches the
trunk), shoulder and hip joint centres (inside the trunk
on the limb axes; a shoulder as far out as the carrier's, scaled by the chest's half width at the bust, on the upper arm's
centre line, never from where the walk along the arm found it joining the trunk, a station thresholds decide and a thick arm
against a thick lat moved by 25 to 50 mm between molds a millimetre apart), bust, waist and hip levels (section extremes), nose tip, chin and brow (the head's profile), the eyes' line.
The chin is the profile's largest step that has a face above it; with views it is at the height where the front views' chin
points meet (triangulated, never a ray's first hit: at the jaw's outline a ray grazes the surface and its hit jumps between the
chin and the neck behind it), the profile's step nearest that height deciding the face above it (a heavy jaw's largest step is
its lip); the nose tip and the nasion are the profile's extremes to below its 5 mm sections (a parabola through three);
with views the nose tip is the profile's most forward point between the heights the front view shows the mouth and the eye
line at, and the nasion its deepest point from there to just over those eyes (a stylised head's round brow stands farther
forward than its small nose: by the profile alone the brow is the "nose", the face is measured half as tall again, and the
head is sized by it and not placed by its face),
and the neck is looked for below it (a bull neck's least section is up at the jaw); its depth is the chin's most forward point.
The skull's joint is the carrier's height above its chin scaled by the face's height (chin to nasion), never a share of the short
span from the neck's least section up to the chin. With views the eyes are where the front views' eye centres meet across and up, on the mold's surface in
depth; without, the two deepest recesses of the face where an eye can be, else the carrier's.
Each landmark records its `source` and a confidence, and each joint how far the picture's answer lies from the rule's: a
disagreement is reported, never averaged away silently. A rule that finds nothing fails in plain words unless the pictures have
that joint.

Where a joint sits inside its limb is anatomy, not the section's middle. The ankle is at its crease, where the leg's front turns
forward into the instep at 45°, lowered by the carrier's own ratio of ankle to crease and centred in the leg's column just above
it; it is never the leg's least section, which on a long thin leg is up the shin. Across its limb a knee sits at the section's
middle side to side and 0.2 of the half depth behind its middle (the femoral condyles' axis, with the patella in front), an elbow
0.25 behind (the trochlea's axis, with the olecranon close behind), and a shoulder on the upper arm's centre line, never at the
top of the shoulder where a picture's point is. With `symmetric`, both sides' limb joints take one place along their own limbs.
Each foot is stood flat on the floor: the ball's height and the foot's girth put its heel and forefoot on y = 0, and the toes'
girth puts the toes there.

The same step reads what only the pictures know and writes it to `landmarks.json` for the skin: the hair (the skin's colour is
learned from the trunk and legs; a head face is hair when its colour in the views leaves the skin's own hue or is far darker,
so a bald head's shine is skin, with the face's outline, piece size and highlights keeping brows, eyes and lips out, and too
little of it to cover a twentieth of the head is a bald head), and the face's 68 points of the front view cast onto the mold.

The fit moves the carrier onto the landmarks: joint rotations for the pose and a length scale per bone so every joint lands on
its landmark whatever the proportions (an anime leg, a goblin arm); with `symmetric` left and right share the mean of their
measured lengths. Then the build: the body's phenotype (gender, muscle, weight, proportions, cup size, firmness, age, never below
the adult age) is solved by bounded least squares on the distance both ways between the posed carrier and the mold where a sculpt
is reliable (trunk, chest, neck, arms, legs; point to plane where the normals agree, robust), every trial re-solving the bones and
keeping the measured hands, feet, head and limb girths at their world sizes, each region counted once, from one start: the middle
body of the stated sex (`sex`, else the brief's `sexHint`, whose side of 0.5 the gender then keeps), else the carrier's middle. A
prior holds every dial to the start (a dial goes half way to an end only where that buys about a twentieth of the robust mean
square distance), so a dial the mold barely shows stays put instead of wandering a flat valley; two starts settled in opposite
corners and the closer by hundredths of a millimetre won, so molds a millimetre apart got opposite builds. Between its rounds each
spine bone's width and depth step onto the mold, since a drawn trunk can be far slimmer or rounder than any phenotype makes it.
Only a fit that ends farther from the mold than the middle body is not kept. The joints stay where the start's carrier
placed them; the fitted carrier only sizes the hands, feet and head (placed again by the fitted build's carrier, the rules'
offsets moved with the build, and builds a few hundredths apart moved the hips 9 mm). The head keeps its own build (`headPhenotype`: the
carrier's middle with gender 1 or 0 from `sex`, else `sexHint`, else the body's fitted gender as it is): `carrier.pose` takes the head, its bones and the neck's upper part from it, blended across the neck, so
the face and ears the skin solves start from the same prior whatever the body. The head is placed by its face (the neck re-aimed so the carrier's nose, mouth and eyes land on the mold's) only
where the face was measured: the profile found a nasion above the nose and the nose tip stands 0.35 to 0.95 of the way from the
chin up to it (a face's 0.53 to 0.75; hair over the face leaves no nasion, or a "nose" on the lips or the hair's edge, near 0
or 1); never by the head's height, which is the skull's and the hair's. `fit.json` holds all of it; `carrier.pose(fit)` is
its only reader.

Gates: landmark residual, a limb whose sides differ by more than 15 % as measured (a broken side, named), bones inside the mold,
the armpits' distance from the middle line, legs joined below where the front picture shows them apart (one-sided: thighs that
touch close a picture's gap, so a mold that parts them higher is no fault), the head's height against the face's, the nose tip
between the mouth and the eye line the front view shows and the nasion by that eye line, limb joints
within 0.3 of their limb's radius from their anatomical places, the ankle's height at 0.2 to 0.5 of the foot's length, heels and
forefeet on the floor, and the two sides alike along their limbs.

### Skin

Unknown: the carrier's vertices `V`. Prior: `P = carrier.pose(fit).vertices`.

`E(V) = Σ wᵢ ρ(dist(vᵢ, mold)) + λ_pull Σ ρ(dist(mⱼ, skin)) + λ_shape ‖L(V − P)‖² + λ_fair ‖L(L(V − P))‖² + λ_sym ‖V − mirror(V)‖² + λ_lm Σ ‖v_lm − p_lm‖²`

- Data both ways: each skin vertex to the mold (point to plane, normals within a cone, Huber) and sampled mold points to the skin,
  so volume the prior lacks (a bust, a calf) is reached.
- The regularisers act on the *offset* from the prior: the offset field is smooth and fair, so the carrier's own detail (knuckles,
  nails, lids) survives where trust is low and the mold decides where trust is high.
- Trust `wᵢ` = a region base (hands, toes, lips, lids, ears near zero; face, armpits, crotch reduced; trunk and limbs full) × what
  is measured (normal agreement, distance sanity, thin-shell and ridge detection, robust reweighting of outliers). Hair is what
  the pictures' colours say it is (`landmarks.json` `hair`; with no views, where the mold lies far outside the head prior): trust
  zero under it, the cranium the fitted skull's own form (placed by one scale per axis and a shift fitted to the bare head about the
  hair's edge, at least 5 mm inside the hair where the fit allows, eased in by a broad dent elsewhere, and held there: the hair
  never shapes it, so a bun leaves no cone on the head), and the hair cut out as its own closed solid (`hair.glb`).
- The face (`grow/face.py`): the sculpt decides the face's shape, the pictures say where its features are. The pictures' 68
  points are the front view's, with the portrait's sharper layout carried in (a similarity on the eyes' corners and the nose's
  bridge, each feature then placed where the view has it). The carrier answers each point by its own geometry
  (`carrier.features`: the lids' rims, the lip line, each lip's vermilion border, the nose's bridge and base, the brows). The
  jaw's points hold nothing: under hair that hangs beside a face they trace the hair's edge, and held to them the head was
  squeezed to the strip of face the hair leaves; the head's outline is the sculpt's, and the jaw is only measured against it.
  Before the solve the mouth is seated on the sculpt as one piece: the lips, the bag behind them and the tongue take one
  similarity (the picture's width; the depth and the tip that put the lips where rays through the picture meet the sculpt's
  lips, a ray followed through a nose that hangs over the mouth), so nothing in them can turn over, and each lip is made as
  thick as the picture's (compared as the picture would show the carrier's own lip). The nose is aimed at the mold's tip, and
  a smooth warp of the head carries the face to the brows' points and about the placed mouth (a firm target, never eased).
  In the solve the mouth stays as placed (held firmly, but lightly within 4 mm of the lips' seam, where the rows that close
  the mouth bring the lips together), the brows' points hold the face across (x, y), and the mold, followed on bare skin, gives
  everything else, the face and the nose held to the fitted body only lightly, so a heavy brow or a hooked nose is taken (a nose
  that hangs below its base has its underside carried down to the sculpt's bulb). Each eye's opening is measured on the portrait
  itself (the detector's points trace a human eye about the iris, inside a large drawn eye; at least 0.38 of the eye's width), and
  the eye is seated in it as one piece: the rim on a ball of the rig's size, the margins with their rim, the socket with the
  ball, at the depth of the sculpt's lids, both eyes alike, only as far toward the picture's size as folds nothing about it. What
  the sculpt has inside the opening, its hair and its slabs thinner than 1.5 mm are not followed. The mouth's bag is pressed into the room the sculpt has behind the lips (back, up and down from the seam:
  a human throat is taller than a small face's jaw). The sculpt's ear is found as a region: what of its bare skin stands
  off the skull about the carrier's ear (the head beside the ear fitted as a quadric, moved onto the sculpt), its root where
  it leaves the head, its tip its farthest skin-coloured point. A long ear (a goblin's, an elf's: at least 1.5 times the
  carrier's length toward it, hair read from the pictures' colours) is shaped to it before the solve: scaled along, widened
  slice by slice to the sculpt's blade, bent onto its tip and turned toward its blade, each vertex by how far it stands off
  the skull (the ring where the ear joins the head and the lobe stay); in the solve the ear region then follows the sculpt
  (both faces of the blade have their own sculpt surface) and its tip is held on the sculpt's. Any other ear keeps the
  carrier's form, turned and scaled about its root toward a skin-coloured tip that rises above it; an ear under hair is
  never shaped. The contact sheet ends with the solved head beside the front view and the portrait
  through their cameras, the picture's points and the skin's drawn on both.
- Folds: a triangle is turned over when its normal opposes the fitted body's carried by the turn of the surface about it (an
  ear swung out by more than a right angle is turned, not turned over), looked for on what can be seen (never inside the
  mouth's bag). Where the solve folds the skin it stiffens there and solves again; what is left is eased back toward the
  solve's own start (the fitted body with the face placed), never toward the fitted body itself: a fold in a lip once sent the
  mouth and chin back to the carrier's, centimetres off the sculpt.
- Coarse to fine: stiff first, correspondences recomputed, stiffness relaxed; solved with sparse least squares.
- Then detail (`grow/relief.py`): subdivide twice; along each trusted vertex's normal (averaged over a few rings, so
  neighbours about a crease do not part or cross) a ray meets the mold within 8 mm of the base's own surface there (agreeing
  in normal, neither ridge nor hair; the window is centred on the base, since Loop subdivision pulls a coarse surface
  inward, and wide enough for a pectoral or a thigh's mass the solve left a few millimetres short), on the parts where relief is allowed (not the face, lids, lips, mouth, ears,
  fingers or toes: the solve shapes those itself or the carrier keeps them, and the sculpt's relief made every face worse).
  The height is one sparse least-squares fit (`relief.fit`): the measured offsets in full, a membrane that leaves the mold's
  grain under about 3 mm (its lumps and crumbs) unchased, and where nothing was measured a gentle pull back to the base's own
  surface, so an offset dies away over 12 mm with no step. A jump steeper than 45° across one edge (a ray that met another
  layer) is dropped before the fit, and a measurement more than 1.5 mm off the first fit (a crumb, a fold) before the second;
  where moving along the normals would turn a triangle over (a crease tighter than the move: the posterior armpit, the
  crotch) the measurements about it are let go and the surface held on the subdivided one, two rings wider a round.
  The skin moved so is `skin.hi.glb`. (`relief.clean`, which keeps only what is left after the height's 2 cm average, reads
  an older stepped `skin.hi.glb` for a normal map on the base.)
- The fine skin (`skin.fine.npz`, `skin.fine.glb`; `relief.fine_skin`): the base subdivided once (its vertices and one per
  edge, each base face four), every vertex on `skin.hi`'s surface where the line through its place on the base (a base vertex
  where the solve put it, an edge's at its middle) along that surface's normal meets it: Loop subdivision also slides
  vertices along the surface, up to 15 mm where the base is coarse and uneven, and the rig and the flesh need the base's
  vertices where the solve put them; where a fine triangle would still turn over against the base's own (a feature narrower
  than its edges), the offsets about it are averaged until none does. On the lids, eyes, lips and mouth (the rig seats the eyeballs, teeth and tongue against
  them) it stays on the base's own surface, blended into `skin.hi`'s over 6 mm. What the second level has beyond the fine
  skin goes in a normal map baked against it. Each fine vertex is the mean of two base vertices (`source_a`, `source_b`; one
  twice for a base vertex), so offsets, weights and ids made on the base carry onto it. `skin.npz`, `skin.glb` and
  `skin.hi.glb` keep their meaning.

Gates: deviation from the mold in trusted regions (mean, 95th percentile), roughness of the offset where the mold is not trusted
(where it is trusted the same measure is the mold's own relief, an orc's muscles, and is only reported), self-intersections (none),
flipped triangles (none, against the fitted carrier), five separate fingers and toes a side (by construction, checked), the
head's width against the face's height, the face's points against the front view's and the portrait's (a share of the eye
spacing; the jaw's are reported, not gated), each eye's opening and the mouth's width against the picture's, the nose's tip against the mold's, each part of
the head (brow, nose, cheeks, jaw, outline) at most 40 % more than 3 mm off the sculpt either way where the sculpt is real (not
hair or within a centimetre of it, not the eye, not a slab), each eye seen through at least half its rim, the cranium within 4 mm
of its placed form and inside the hair, and the share of the hair-coloured sculpt inside the hair solid (when there is one).

### Flesh

Bones: the plan's skeleton (`anatomy/plan`, 214 bones) placed bone by bone from the fitted joints (a similarity per bone: length
from the joints, girth from the limb's measured section), so a bone is always a real bone of the right length. A bone that runs
just under the skin is fitted under the skin offset inward by its tissue's depth (about 4 mm on the skull and brow, scaled with
the head; 3 mm on shin and elbow; 2.5 mm on the knuckles; 3.5 mm on collarbone and kneecap), so no head shape, bald ones included,
puts bone on or outside the skin. Each group of bones (a limb's segment, a shoulder girdle, the pelvis, the thorax, the head) is
settled inside the skin as one piece (`flesh_place.settle`): placed first, at its own size and never farther from its joints
than 1.1 % of the body's height or three quarters of its own width, then sized, only as far as the place leaves it short. So the
two sides of a body come out alike, and a group too large for its place is made smaller there, never moved to where there is
room (a shoulder blade into the chest).

Muscle: the plan's muscles ride their attachments onto the placed bones and are regrown along their paths. At each station of a
limb the skin's section is known; a fat thickness prior by region and body-fat dial leaves the area muscle and bone must fill; the
bellies are scaled to fill it and then packed (no muscle inside another, none outside the envelope).

Fat: what is left between the muscle envelope and the skin's inner face. `fat.glb` is its inner boundary; the skin carries the
thickness as a map. Muscle starts at least 3.5 mm under the skin and none grows in the ears; the thickness is measured to the
nearest real muscle or bone.

Gates: nothing outside the skin, least fat thickness by region, the tissue's depth over each family of bones that runs under the
skin, left/right volume difference, layer sizes within the viewer budget.

### Paint

Colour on the carrier's UVs, each drawn view projected with its exact camera and its shared alignment (the head's on the head).
A texel is seen when it faces the camera and is the skin's first hit; the hair solid (`hair.glb` and the mold's hair faces) hides
the skin behind it, and a picture's hair (hair-coloured pieces touching where the solid shows) never colours skin; the lids and
the brows are kept, the brows' zone measured about their lines carried onto the skin's front surface (on a solved face the
carrier's brow vertices can lie in the fold behind the ridge). What a picture's openings show (an eye's white, iris and the
lashes' shadow, the dark between the lips) never colours skin: the portrait's own eye and inner-mouth points, a view's
projected lid rims and lips' inner lines. Skin the solve does not trust (a hand, the scalp under hair) is
not projected; that trust is closed by one ring, so a lone untrusted vertex does not punch its ring of faces out of every view.
Each view's light is divided out against its lit skin (a spherical-harmonic shading of the normal, `delight` the share of its
variation removed), so the albedo sits at the pictures' lit level. The views are blended in three bands: the broad level over
centimetres, the middle over a ring or two, the finest detail from the view that sees best, faded at the edge of what was
seen (a view's detail comes in with the views' total weight there and with the distance from skin no view saw: with the weights
made to sum to one, a view with a sliver of say took over at full strength where the leading view's coverage ended, as a line); a view's say is smoothed so views hand over gradually, but never above its own say where it is, so a sharp view does not
claim skin it sees at a slant (a drawing's rim light), and a sample much lighter or darker than the views' weighted median
there (a highlight, a cast shadow, a view's drawn eye landing beside the skin's) gives way. The portrait, when its camera fits the face's points (eyes, nose, mouth,
jaw contour), is read through a warp that lands each drawn feature on the skin's. Its brows are carried by that warp onto the
skin's brow line (the carrier's brow vertices moved to the front surface), never into its camera: left out, they landed 9 to 17 %
of the eyes' spacing off the ridge. The lash line is drawn on the lid's rim in the liner's colour and thickness read from the
portrait, thicker on the upper lid; past 3 mm of the rim the lid is skin (the liner lies inside the opening the pictures leave
out, and filling the opening from it laid a grey band over the closed lid). It is a close-up drawn in its own light and
tone: a gain field (the views' level over its own, over open skin both see, a Gaussian a few centimetres wide) brings it to
the views' tone while its features keep their colour, and it is cross-faded in by its share, full where it sees the face
within 45° (on the eyes, brows and lips, where only it is placed feature by feature, from about 70°), fading out toward its
outline and at a slant, so the face shows no edge where the portrait ends. The rest is filled harmonically over the mesh. The
mouth's bag and the nostrils take a dark warm tone of the skin; the hair takes only hair-coloured samples. `painted.glb` carries
preview eyes (`eye_l`, `eye_r`: the iris, its fibres, the limbal edge and the pupil from `eyes.json`) over the carrier's white
eyeballs, so the paint's own picture shows a face. Gates: the skin's level against the pictures', the colour step across UV
seams and between views, hair colour on the skin near the hair, the lips against the portrait's, the portrait's brows against
the skin's brow line (6 % of the eyes' spacing), the closing lid darker than skin (10 %), and hard lines in the albedo outside
the face, the breasts and the crotch (0.6 % of the skin).

### Rig

The carrier's joints at the fitted positions, its weights, its facial actions carried to the solved face as shapes (the jaw's
from the carrier's own jaw rotation, so the lips part whatever shape the solved lips are) and made its own: each shape's largest
move set to a share of the eye opening's width (the brows) or the mouth's width (cheeks, nose, mouth); the lids turned about the
eye's centre (blink closes each column, squint and wide by shares of the opening, the looks following 0.9 of the eye's turn);
cheekSquint and the smile lift the lower lid as squint does; mouthClose made from jawOpen's parting, each lip moving whole and the
stretch eased into the chin and cheeks, so the lips meet at equal weights with the chin down; tongueOut opens the jaw half way
and brings the tongue out between the incisors over the lower lip; every shape's mouth kept off the teeth; eyes built as eyeballs (a sphere whose
front is the corneal bulge, sized from the lid opening and never smaller than its corners need, opaque and smooth so a viewer's
key light makes one small sharp highlight on the cornea; its texture holds only what turns with the ball: a black pupil, the
iris's fibres in the paint's colour and its dark edge ring, the white), with the lids' shade over each eye (a black shell just
inside the lids' clearance, hung from the eye joint's parent so it stays put when the eye turns, darkest under the upper lid and
fading toward the opening's middle, and dark only where the lids also cover the eye in the shapes that open them: the viewer
draws no shadows),
teeth (both arches with their gums, built and sized from the head, seated behind the lips; the carrier has none) and the
carrier's tongue moved into the solved mouth, the lower teeth and the tongue riding the jaw's shapes, the hair, and test clips.
At rest the lips are sealed: the carrier's own rest mouth is parted (0.091 of its width) and the solve seats it as one piece, so
where the lips' lines stand apart in the mouth's middle by up to 0.12 of its width both lines are brought to their middle, the
move eased over the lips and the bag and in from the corners (a mouth made open, from 0.20, is left), and the face shapes act on
the closed mouth. The tongue is seated low in the lower arch (under the lower incisors' edge, behind them, inside the crowns), its
body riding the jaw and its root, behind the jaw's hinge, not; the teeth are ivory, darker toward the gum and between the
crowns; the viewer casts no shadows, so how much of the sky each tooth and tongue vertex sees with the jaw open is baked into
their colours. One `character.glb` (nodes `skin`, `eye_L`, `eye_R`, `eye_L_shade`, `eye_R_shade`, `teeth`, `tongue`, `hair`,
`scalp`). A missing optional input (the albedo, the eye
colours or one of them) is a logged sentence and a default, never an error.

The surface rigged is the fine skin when `skin.fine.npz` is given (a skin run from before it has none: the base is rigged, as
before, and the log and `rig.metrics.json` say which, with its vertex and triangle counts). Everything is still made on the base
(the eyes and the lids laid on them, the sealed lips, the 52 shapes, the teeth and the tongue); the fine skin then follows what
the rig did to the base (on the lids, lips and mouth it is the base's own surface, so they stay where the base has them, at rest
and in every shape), and takes the base's dense weights and shape offsets through its operator (each fine vertex the mean of two
base vertices), cut to four weights and renormalised (what the cut costs is `dense_*` per clip and `weightCut*`); a shape's offset
under a micrometre is stored as none, and the shapes are written as glTF sparse accessors (only the vertices a shape moves). The
fine skin's lid vertices between two of the base's are laid out onto the eye like the base's (a chord on the globe sags inside
it). Every check of what sits against the skin uses the surface drawn: the eyes seen through their openings and inside the head,
the lids outside the eyes (every lid vertex of the file at rest and in every shape), the teeth and tongue inside the head and seen
with the jaw open, the mouth's baked shadow, the scalp layer (laid on the fine skin at its lift over the nearest point, with the
weights and shape offsets there) and the clips' folds. With `skin.hi.glb` too, the skin carries a normal map (`skin.normal.png`,
the skin material's normalTexture, with TANGENT): what the second level has beyond the fine skin, baked against the fine skin's
own normals and tangents, flat where relief is not allowed (the face, lids, lips, ears, fingers, toes).

The hair is `grow_hair`'s (`hair.cards.glb` with `hair.rig.json`, both or neither): the chains' joints are added under the head
joint, the cards are a skinned node `hair` on them and the head (their normals, colours, UVs and material as the hair stage made
them), the scalp layer a node `scalp` of its own whose every vertex takes the joints, four weights and face-shape offsets of the
skin vertex it lies over (`hair.rig.json`'s `scalp.source`), so it stays on the skin in every pose and expression and plays the
clips' face weights with the skin; and every clip moves the chains: the spring bones are simulated against the head's motion in that clip (the head's and the spheres' joints taken between
keys linearly, the clip run three times over from rest and the last pass kept, its first key repeated at its end) and the
joints' rotations baked into the clip, so any glTF viewer plays the hair. The hair must have been fitted to this rig's head
joint, or the rig says to fit it again. Without hair files the character has no hair, and the log says so; the sculpt's own
hair (`hair.painted.glb`, `hair.glb`) is never the character's hair, and is named in the log when it is sent. The test clips
are rest, a-pose, a 12 s idle (breathing, weight shifting over planted feet, the eyes leading the head about with the lids
following, uneven blinks), a walk in place scaled to the leg (step 0.75 × leg, cadence 1.85 × √(0.92 / leg) steps a second, heel
strike to toe off with the stance foot still against a floor moving at the clip's `extras.groundSpeed` in m/s, which the studio's
floor follows, the pelvis rising, listing, turning and swaying through the root joint's translation), the face shapes, and a
head-turn (45° each way and a 35° nod, the eyes leading); every clip but rest and a-pose holds a relaxed hand. The soles stay on
the bind's lowest sole point, where the studio's floor is, each foot levelled first. Arms, step and head range are the most the
four weights skin without a fold seen from outside (searched on the base skin, arms cleared against the surface that is drawn);
each clip measures itself and fails its gate only on a real fault (a foot off, through or sliding on the floor, both feet in the
air, a seam, a frozen idle, a finger past its range). The rig measures how far the hair tips swing from riding the head in each
clip.

Gates: weights sum to one, influences within glTF's limit, at most 2.3 cm² of surface turned over where it can be seen in the test poses (the worst key of each clip, summed: the old limit of eight of the base's triangles as area, so the base and the fine skin are held to the same physical fault; the arms' and stride's search still runs on the base), every
face shape at full weight and the pairs a face tracker sends together (jawOpen with mouthClose, the smiles with the squints,
the blinks with the looks down, the brows, funnel, pucker and tongueOut with jawOpen) turning over at most 0.05 cm² that is seen
from outside (the largest of any), keeping every lid vertex out of the eyes (the eye turned as a look turns it) and the mouth's skin, the teeth and the
tongue out of each other (tongueOut's tongue through the teeth no more than the seated tongue at rest), the
teeth inside the head at rest and in every jaw shape, and seen when the jaw opens, no ray from the front or three quarters
meeting a tooth at rest once sealed (and the seal turning nothing over), the upper front teeth seen with the jaw open, the
tongue's tip under the lower incisors' edge with the jaw open, the eyes seen through their lids' openings (at least half of the
margin's loop seen along the gaze; open lids leave 0.69 to 0.87, lids the skin stage laid across the eye leave almost none), the file's skinning (the hair's too) against
the rig's own, the clips' own checks, no hair vertex more than 5 mm inside the posed skin at rest or at the keys looked at (up to 40 a clip), and no
scalp-layer vertex under the posed skin at rest, at those keys or with any face shape that moves it at full weight. The
measurements in `rig.metrics.json` are numbers; what is a word (the eye colours and where they came from) is said in the log and
the file's extras.

### Hair

The sculpt's hair is a lump: cut off the head, painted and turned rigidly with it, it reads as a helmet. It has the design's
hairstyle exactly, though (the skin stage's `hair.glb`: what hides the scalp from the paint, the hair's footprint and the form the
hair takes). The hair model draws locks: HairDeck draws hair cards and spring-bone chains from one picture (the design's portrait)
on its own canonical head (an ellipsoid standing for the skull, `head.glb`'s `head_proxy`), sparser and narrower than the design
(Yuki's bob left her ears bare). So the character's hair is both: a body made from the sculpt's hair, with the design's outline
and nothing bare under it, and the hair model's cards lying on it as the locks that break its surface and move. `grow_hair`
(`anatomy/grow/hair.py`, the pictures in `anatomy/grow/hair_look.py`) puts them on the solved head:

1. **Registration**: one scale and a translation (no rotation: both heads stand upright facing +z, and the ellipsoid, as high as
   it is deep, cannot show a pitch) take HairDeck's head onto the solved cranium (the head above the eyes, without the ears, the
   eyes and the mouth). Started from the widths (the cranium's against the ellipsoid's) with the tops and the backs together,
   then trimmed closest points both ways. The log says what was measured: the widths, the scale, the residual, where HairDeck's
   face top lands.
2. **The cards**: each card narrowed at both ends about its rings' centres (to a fifth of its drawn width and thickness at the
   root, full 15 mm along it; to 0.1 at the tip, full 30 mm before it: square ends read as dark teeth under a bob). HairDeck
   closes every ring of its tubes with a cap; the caps inside a tube are dropped (each card keeps its root and tip cap and stays
   closed), and a card wound inside out is turned.
3. **Shaping** (with the sculpt's hair): one smooth map of the space about the head moves every card and chain joint toward the
   sculpt's hair solid: on a grid of directions about the head's centre (2°), where the sculpt's hair is (its outermost surface;
   crumbs, pieces with under 2% of its triangles, dropped; holes under 150 cells closed) and where the cards are; a displacement
   of directions (demons, smoothed every step, at most 30°, fading out above 60° elevation so a crown or a bun stays as drawn)
   takes the cards' directions onto the sculpt's; then each point is moved out or in (at most 30 mm, never in closer than 8 mm to
   the skin) so the cards' outermost surface lands on the sculpt's, keeping their thickness; a ring or chain joint the map brought
   nearer the skin than it was (and than 8 mm) is put back out.
4. **Where hair grows** (the footprint): on the scalp only, inside an anatomical hairline (`ScalpBounds`, smooth bounds on any
   point: never on an ear (the carrier's ear region and 2 mm), so the line goes round it; in front of an ear no lower than 0.35 of its height below its
   top, so no strip runs down the cheek under a bob; behind the ears no lower than 10 mm below their lowest point, the nape's
   line, so no tail runs down the neck), within the skin where a scalp can be (`carrier.scalp_room`). In front of the ears (15 mm and more), where
   the design's pictures show the hairline (the forehead, the temples), the sculpt's hair says where it runs: the skin inside its
   solid (it closes 2 mm under the scalp it covers: the solved scalp under its hair lies 0.6 to 3 mm inside it), or outside it
   where the hair hides it (60% or more of 48 cosine-weighted rays about the skin's normal meet the sculpt's hair within 40 mm);
   behind them the hair hides the hairline and the bounds alone say (so no notch above an ear where the sculpt's hair stands off
   the skull, as above Mara's). Specks of fewer than 12 vertices dropped, holes the hair surrounds closed. Without the sculpt's
   hair, the scalp within 20 mm of a card's root, inside the bounds. Earlier rules took "within 4 mm of the sculpt's hair's
   surface" (skin under thick hair left out; 4 mm of forehead and 8 more of fade beside Yuki's parted fringe painted as stubble;
   the skin hidden under the bob in front of the ears and down the neck taken for scalp) and decided on the skin's triangles (a
   hairline jagged like torn paper). **The hairline** is found on samples of the skin 1 mm apart, every one decided by those smooth
   bounds and the sculpt's solid at the sample itself (or, on a triangle mostly footprint with a corner the footprint closed, as
   hair), and every point's distance to it along the skin is its distance to the nearest sample of the other kind: the hair's
   coverage rises from 0 at 0.5 mm outside it to 1 at 3 mm inside it, wavering inward by up to 1.5 mm over 12 mm, never onto
   skin the design shows bare.
5. **The body** (with the sculpt's hair): on a 1.25 mm grid, as signed distances combined as solids, the sculpt's hair (without
   its crumbs) drawn in 2 mm from its outer surface, joined to a floor 3 mm thick over the skin where hair grows (its thickness the
   hairline's coverage there, so it thins out at the hairline; the holes the hair surrounds are in the footprint, so the floor
   closes them), kept 0.5 mm off the scalp where hair grows and 4 mm off the rest of the skin (hair hanging past the face, the
   neck and the shoulders swings); contoured (marching cubes), Taubin smoothed six rounds (its grooves, 10 to 20 mm wide, stay),
   thinned to 40,000 triangles, pieces under 2% dropped, wound outward, any vertex nearer the skin than 0.5 mm pushed out to it.
   One closed surface, the design's outline, nothing bare under it.
   **Its strands** run along its own grooves and ridges: its relief (each vertex's height over its form, the surface averaged 50
   rounds, about 15 mm) slopes across the grooves, so the greatest direction of the slopes' structure tensor (area weighted,
   averaged 12 rounds) lies across them and the strands run at right angles to it; how sure that is, (l1 - l2) / (l1 + l2), is 0
   where the relief slopes every way and 1 along clean grooves (the form's own bulges, the back of a head, are not grooves: the
   curvature of the surface itself said "across" there). Where it is under 0.5, the meridians from the hair's crown decide with
   them (the crown: the direction about the head, 5° apart over its upper half, whose meridians best follow the grooves and the
   cards: Yuki's crown 75 to 80° up, Mara's bun 70° up behind); line tensors averaged 12 rounds, turned to run down from the
   crown. **Its UVs** (for the cards' own strand tile): v along the strands (60 mm a tile), u across them (12 mm), the
   least-squares fit of their gradients to the strands' frame on every triangle, held to the meridians' own UVs (u round the
   crown, v down from it) beyond about 30 mm so the streaks never close into rings where the strands' frame is not one function's
   gradient; cut along the meridian behind the head, where u cannot come back to itself (the streaks jump there, along them).
   **Its colours** are the cards' near each place (their delit colours spread by the scalp's field). **Its skinning** is the
   cards': each body vertex takes the weights (head and chain segments, as HairDeck shares them along a chain) of the 12 card
   vertices nearest within 20 mm, inverse-distance weighted, spread smoothly over the body (a graph Laplacian, fading to the head
   over about 10 mm past them); within 4 mm of the skin its chains' share is at most its height over the skin over 4 mm, so the
   side of it on the scalp rides the head and never swings into it. Body and cards swing together.
6. **The cards on the body**: made locks (no thicker than 4 mm, no wider than 15 mm about each ring's centre, so each keeps its
   curve: HairDeck's 8 to 14 mm tubes and Yuki's 35 mm panels cast each other's shadows as flakes on the body); a card wholly
   more than 1 mm inside the body is pointless (the body is that hair) and left out, counted in the log; each ring moved where it
   floats (its side toward the body more than 3 mm off it: brought in along the body's normal to 0.5 mm over it) or is sunk (its
   outer side under 1 mm over the body: out to it, along the body's normal, or from deep inside along the skin's outward normal to
   where that leaves the body), the moves smoothed six times along the card each round (eight rounds, at most 30 mm), rings
   lying on it left; a card that would move farther stays as drawn (a loose lock: Mara's strands by her face), counted. Then an
   end of a card floating off the body for no more than 25 mm (past its edge: under a bob, before a hairline) is cut off, its new
   end narrowed (it read as dark teeth past the design's outline); a longer one is a loose lock, kept. The chains move with their
   cards (each joint as the three nearest rings of its cards moved).
7. **Seating**: no card vertex inside the skin (the head as a solid, the mouth closed; the fine skin when `skin.fine.npz` is
   given, the surface the rig draws, the base subdivided once and laid on the sculpt's forms up to millimetres off it, so hair
   seated on the base does not end up inside it; the body and the chains are seated against the same surface; the log and
   `fineSkin` say which; the scalp layer stays on the base, and the rig lays it on the fine skin). Each card moves ring by ring, the moves
   smoothed along it, so it keeps its curve; a root that was inside lands on the scalp, 1.5 mm above it (4 mm for a vertex that
   mostly follows a chain: it swings); what hangs is moved off the head, the neck and the shoulders. The chains' joints are moved
   out the same way.
8. **Carried over unchanged**: the cards' topology (but for the cards and ends left out), the chains and HairDeck's skinning (a
   vertex follows its chain segment and the neighbouring one by its blend, the head by the rest). Chain c's segment k is the joint
   `hair_<c>_<k>`; joint 0 hangs from the head.
9. **Spheres**: collision spheres inside the skin where the hair comes near it (the cards and the body; the head without the ears,
   the jaw, the neck, the shoulders' top: at most 24), each as large as fits, chosen greedily by the skin they come near, each
   riding the carrier joint nearest it; and up to 8 more for the body a chain may swing into (the torso's skin, no lower than
   150 mm under the clavicles, within 70 mm of a swinging card vertex or a chain joint: the upper back, the shoulders, the
   chest's top), on the spine's, the clavicles' and the shoulders' joints. The rig's simulation takes spheres only, and only the
   chains' joints collide; a card vertex 7 mm beside its chain does not, so **hair near the skin follows its chains only in
   part**: a body or card vertex's chains' share is at most its height over the skin over 60 mm (the head takes the rest), the
   body and the cards alike, so they still swing together; hair standing farther off swings as drawn. The rebuilt test clips
   (a walk with the pelvis rising and swaying, a 45° head turn, a 35° nod) swing a chain 35 to 70 mm, and the side of a bob by the
   neck, the jaw and the shoulder went into them otherwise.
10. **The scalp layer** (the hair's roots, where the body thins out and under hair standing off the skull): the skin's own
   triangles with a corner where hair grows and those within 12 mm outside the hairline, lifted 1 mm along the skin's normals
   (its outer edge 0.2 mm, so it meets the skin), a mesh `scalp` of its own beside `hair`, blended (`alphaMode` BLEND). Its
   pictures (0.4 mm a texel in the carrier's UVs of those triangles): strands combed by line-integral convolution of noise along a
   direction field (the cards' direction where they lie within 15 mm of the scalp and at every root, spread smoothly over the
   rest), the roots' colour (the cards' colours there, spread the same way), a normal map of the strands, and an alpha the
   hairline's coverage, strand by strand: a soft, irregular hairline inside the design's, never stubble on bare skin. The layer is
   not anisotropic: a viewer builds the tangent frame from each triangle's UVs, and on the head's coarse triangles an anisotropic
   highlight broke into facets.
11. **The look**: HairDeck's colours along each card (its atlas read at the rings) with the portrait's light taken out (their
   luminance pulled toward the hair's median, its ratio's 0.3 power), as vertex colours divided by the strand tile's mean, times
   one tileable strand tile (streaks along the card, grey) with its normal map, on the cards and the body alike; UVs give the
   streaks one width in millimetres on every card (u across the card by its width, a phase per card, v by arc length). The cards'
   normals are the body's smooth normal at their nearest point (the skin's without a body): they shade as one head of hair with
   the body, not as tubes whose edges catch the light. One material for both, one sided (both are closed solids wound outward):
   drawn double sided, a card's underside seen past its edge took the turned-over normal and drew a thin bright line along every
   card, and grey glints at the ends from behind. Anisotropic (KHR_materials_anisotropy 0.8: the highlight a band across the
   strands) with KHR_materials_specular, both only used, never required. **The gloss is measured from the portrait** (HairDeck's
   colours along the cards are its pixels, highlights included): the highlight's brightness over the hair's own colour (the 98th
   percentile of the luminance over its median, linear) and its width (the share of the hair halfway or more from the median to
   that highlight); the reflection runs 0.08 to 0.15 with the first between 1.6 and 3.4, the roughness 0.4 to 0.6 with the second
   between 0.08 and 0.19, held at the ends (Yuki's black measured 3.16 and 3.19, 8 and 9%: reflection 0.14, roughness 0.41;
   Mara's auburn 1.90 and 1.57, 16 and 19%: 0.09 and 0.08, 0.55 and 0.60), set in the studio's viewer beside the portraits (at
   0.35 the reflection drew hot white streaks; they drop at about 0.15). Without HairDeck's colours, roughness 0.4 and reflection
   0.15. The body's normals on its inner side (facing the head: the inside of a bob beside the face, its underside) are turned
   out by how much they face in, so that side lies in the hair's own shade instead of catching the rim light as a silver band.

The spring bones are HairDeck's update (the VRM 0.x spring bone of UniVRM: verlet with drag, stiffness toward the parent-turned
rest direction, gravity, the length kept) at 60 steps a second, with UniVRM's sphere collision against those spheres, repeated
while a joint put back at its length is still inside one. HairDeck exports its chains with drag 0.4, gravity 0 and a hit radius of
0.02; lengths in its frame are scaled by the registration's scale. A joint nearer a sphere at rest than its hit radius keeps the
room it has, so the rest pose is the simulation's rest.

`hair.cards.glb` is a wearable on its own (the joints `head` and `hair_<c>_<k>`; the skinned mesh `hair`: the body's vertices and
triangles first, then the cards', with their normals, colours, UVs and one material; the mesh `scalp` riding `head`; metres in the
character frame); the rig takes the mesh `hair` as it is, so the body is skinned, posed and swung with the cards and checked by
the rig's hair gates with no change there. `hair.rig.json` holds the chains (joint names, parents, rest positions, the tip,
stiffness, drag, gravity, hit radius and the unit), the head joint's bind matrix, the spheres, the similarity, the body (its
vertices and triangles at the start of `hair`, or null), the gloss and the scalp (`source`: the skin vertex under each of its
vertices, and its lift).

Numbers: cards (drawn, kept, wholly inside the body), chains, cards on chains, triangles and the caps dropped, the scale (and the
widths' own), the residual, the shaping (the sculpt's directions the cards cover as drawn and shaped, how far they moved), the
body (triangles, volume, open edges, its nearest vertex over the skin, where its grooves decide the strands, the crown), the cards
on it (moved, left, floating and sunk rings, ends cut off), the share of card vertices inside the skin before and after seating,
the most a vertex moved, the roots' height over the skin against HairDeck's own, the spheres and how much of the skin near the hair
they reach, the footprint (inside, hidden, closed), the scalp layer's triangles, texel and nearest vertex over the skin, the bare
scalp the body and cards alone leave seen from the front, the side, the back, the top and three quarters and what still shows with
the layer, the hair's size against the sculpt's hair, what shows of each from the front, the side and the back (the skin hiding
what is behind it), with the body and as the hair model drew it, and the gloss (the portrait's highlight, its width, the roughness
and reflection). Gates: no card vertex inside the skin after seating; the residual (at most 6 mm: the fixtures measured 3.4 and
3.7); what shows of the hair overlapping what shows of the sculpt's hair, the least of the three views (at least 0.35, intersection
over union: the fixtures measured 0.50 to 0.87 as drawn, 0.85 to 0.95 with the body: the cards stand past it by their own
thickness where they lie on it, and loose locks hang past it); the body outside the skin (every vertex) and closed (every edge
between two of its triangles); the scalp layer outside the skin (every vertex); no bare scalp where hair grows seen past the body,
the cards and the layer from those five views, past the hairline's fade (where skin shows through it by design; skin turned more
than 75° from a view is edge on, not seen); the head joint where
`skeleton.json` put it. The contact sheet shows the hair (the body and the cards, and the layer, in their colours) on the solved
head from the front, three quarters, the side and the back, above the sculpt's hair solid on the same head.

## What the app gives the ops

The Characters plugin's first three stages make the evidence (`apps/desktop/src/plugins/characters`):

- **The body picture**: the character's bare body in a T pose, front view, long lens, plain background, with the hair off the body
  and the whole face showing, so the sculpt has a face and separate fingers to measure.
- **The portrait**: a head-and-shoulders close-up of the same character, drawn as an edit of the body picture. A face is about a
  thousand pixels wide in it and sixty in a view, so it is the source for the shapes that need resolution (eye opening, nose and
  mouth widths) and for the face's colour. It has no camera: paint fits one from its face points to the same features on the skin.
- **The head ring** (on by default, when the design has a portrait): the bust `grow_bust` cuts from the guess, rendered from the
  same ten cameras, the portrait laid on its front guide by the outlines above the neck, nine views of the head drawn from it, cut
  out and held to their guides above the neck (no face on the three back views). The sculpt stage sculpts them with the same
  Pixal3D call and `grow_graft` grafts that head onto the body's sculpt before `grow_mold`. The head's views stay in the views run
  under `bust/`, with roles of their own; no op below reads them.
- **Ten views** from known cameras and the **sculpt** Pixal3D makes of them. The engine's remeshed sculpt is used; a real sculpt is
  not a closed solid, which is why `grow_mold` rebuilds it. Each camera has two pictures of one framing: the view in the
  character's own colours at 2048 px, which every op here reads, and a 1024 px copy with its dark hair and eyes lifted to grey so
  the sculptor can read their shape, which only the sculptor reads (a hair colour or an eye read from that copy is wrong). A
  camera row serves both: the ops take a picture's size from the picture.
- **`keypoints.json`**: the vision service's whole-body points of each view with its camera, plus `design` and `portrait` entries
  (the two pictures' points, no camera). The skeleton stage sends the view pictures with it, each under its camera row's `file`.

A drawn view is not pixel-exact against its camera (the sculpt is a reconstruction). One 2D alignment per view (a shift and a
scale against the mold's silhouette) is measured once, in `grow_skeleton`, written to `landmarks.json` (`views`) and used by every
reader of the views, so the skin's features and the paint land in the same place.

## Body plans

`human` is the built plan: any biped with a head, two arms and two legs (realistic, anime, goblin, alien), because lengths and
girths are measured, never clamped to a human range. A plan is its landmarks' rules, its carrier and its anatomy
(`anatomy/plans/<species>`). Characters are adults; the brief says so and the app enforces it.

## Tests

`tests/test_grow_*.py`: deterministic, on synthetic bodies (the default carrier posed and deformed with a known offset, so the
answer is known) in temporary folders.
