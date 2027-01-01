# 3D Humans: the Argon engine (v4: DNA and the mold)

Read the repository `AGENTS.md` and the anatomy worker `AGENTS.md` first. This document is the design: the whole of "Blender
Engine Architecture: Mathematical Procedural Anatomy, Inverse Conformal Fitting & 2026 Biomechanical Dynamics" (the Argon
research, §1–§11) mapped onto code, with the state-of-the-art methods it leaves open. The spec sheets in `spec/` carry anatomical
numbers. Numbers marked UNVERIFIED are recalled, not checked against their paper, and `plan_validate` lists them.

## 1. Why v4: the mold, and DNA

A human is **DNA**: the plan, its dials (stature, mass, body fat, proportions, every bone length and breadth, every muscle group's
bulk, every fat depot's amplitude, the breasts, the face's measures, the genitalia, the skin) and a seed. The engine grows the
human from its DNA deterministically: the same DNA gives the same bytes, every time, on any machine, with nothing else read. No
mesh, picture or scan is ever a source.

Argon §1.1 (item 2) and §7 fit the procedural anatomy to a **target**: "a 3D generative shell extracted from multi-view diffusion,
or a set of calibrated camera silhouettes". In v4 that target is a **mold**, never kept: the mold stage draws the person the brief
asks for (the local image engines, a turnaround of consistent views of one body in the A-pose), reads their silhouettes,
keypoints and depth, and may lift a rough 3D shell (Pixal3D, Hunyuan3D-2mv, SAM 3D Body's MHR); **molding** then solves the DNA
whose procedural body fills that mold (spec/molding.md: stature and pelvis → bone lengths and breadths → pose → muscle bulk per
group → fat per region → the head's measures; Argon §7.3: Procrustes → CPD → ARAP → hierarchical LM/L-BFGS, no neural judge
anywhere). The fitted values are written into the human's dials; the views and the shell are then thrown away. From there every
stage (skeleton, muscles, skin…) regenerates the body from the DNA alone, and a rerun of any stage gives the same body.

Before v4: v1 grew the skin inside-out from anatomy with no target (a lumpy body with balled muscles and organs pressing through);
v2 lofted an outside-in shell from girth targets with the anatomy packed under it (a smooth blob); v3 went back inside-out with a
measurement-only fit (the muscles' tube shapes showed as lumps: "tumours"). All three lacked Argon's target. The inside-out
anatomy stays (bone ⊂ muscle ∪ organs ⊂ fascia ⊂ fat ⊂ skin), the muscle shapes are rebuilt (§5), and the mold supplies the
form the anatomy grows into.

### The v3 notes, still true

v2 built the skin outside-in: a lofted shell of ellipse sections from girth targets, with the anatomy packed under it. That
surface can never show anatomy (muscle bellies, clefts, bony landmarks): the result was a smooth blob. Argon §1.1–§1.2 and every
production system that looks right (Ziva-style layered FEM; Saito et al., Computational Bodybuilding, SIGGRAPH 2015) do the
opposite: **the skin is the outer boundary of the anatomy**. Bones carry muscles, fascia wraps the muscles, fat depots fill the
voids and round what they cover, the skin membrane lies on the fat, and a static solve settles the soft tissue under gravity and
skin tension. Measurements and canons are reached by **fitting the anatomy's own parameters** (bone scales S, muscle and fat
volumes W, pose θ), never by replacing the surface. v2's trunk and limb shell is deleted; only its designed hands and feet remain (`anatomy/plan/shell/`), joined to the inside-out skin across the wrists and ankles.

## 2. Principles

1. **Inside-out, three tiers coupled** (Argon §1.2): osteology (206 bones, exact DOFs, contact) → myology and syndesmology
   (origin→insertion bundles, volume preserving; ligaments as barriers) → fascia, adipose and epidermis (sliding plane, depot
   fat, airtight quad skin). bone ⊂ muscle ∪ organs ⊂ fascia ⊂ fat ⊂ skin, everywhere, measured.
2. **Deterministic inverse fitting, no judges** (§1.1, §7): every shape decision is the minimiser of E_total; no model scores
   anything inside a loop. Bit and the user look at Cycles renders and read the numbers.
3. **Beauty is mathematics** (§3): canons are explicit objective terms with bands and sources; curvature fairness (Willmore,
   clothoid cross-sections) is measured.
4. **Physics everywhere it changes the look**: fat and skin settle under gravity (statics), muscles preserve volume when they
   shorten, poses respect ligaments and contact, motion is balanced and its kinetics are computed.
5. **Blender is the runtime** (§2): rigging, soft-body skin, shading, hair, renders and exports run in headless Blender workers.
6. **Numbers with provenance**; deterministic (same plan, dials, seed: identical bytes); everything measurable is checked.
7. **Look at every stage**: a stage that looks wrong stops the build; the engine is fixed before Bit runs on.

## 3. Pipeline

| App stage | Anatomy worker / Blender | Output |
|---|---|---|
| design | the brief, the dials, the canons; design solve (`plan/fit.py` over `plan/prior.py` and `plan/aesthetics.py`): measurement targets T and proportions S₀ | targets, canons |
| mold | the image engines draw the brief's person: a hero, then a turnaround of consistent A-pose views (front, ¾, sides, back; head views); per view its silhouette (BiRefNet / SAM 3), 133 keypoints (DWPose; Sapiens when added), relative depth and normals, its exact camera; optionally a rough shell (Pixal3D / Hunyuan3D-2mv / SAM 3D Body MHR). **Molding** (`plan_mold`) solves the DNA that fills the mold and writes it into the dials; the camera-exact loop renders the molded body in Blender and redraws the views under its depth and lines until the thresholds hold. The mold is discarded | mold.json (the DNA and every term), the views as a record |
| skeleton | 206 bones scaled by S, joints, ligaments; **preview body**: §6 at preview quality with muscle proxies | layers.glb, skeleton.json, preview body |
| muscles | full myology (§5), pelvic floor and erectile bodies | layers.glb, muscles.json |
| skin | fascia → depot fat (the DNA's depot multipliers) → skin membrane → statics → **inverse fit** (§7.3, from the DNA's amplitudes) → surface fairing (`plan/fair.py`) → canonical quad conform | body.glb, skin.glb, fit.json |
| texture | procedural maps + Blender bake (multi-layer SSS inputs) | UDIM maps |
| flesh | XPBD bakes (jiggle, states) | baked.glb |
| rig | Blender: armature, iTaSC, spline IK, ligaments, B-bone muscles, fascia, skin membrane, correctives, hair, clips | human.blend |
| export | GLB, FBX, USD, Alembic (+ velocities), tissue SDF grids, turntable; passes on demand | export/ |
| motion | gait, blending, balance, kinetics, activations, fatigue (§10) | clip.*.json, kinetics.*.json |

## 4. Osteology and syndesmology (Argon §4)

- 206 bones (33 vertebrae: 7 C, 12 T, 5 L, sacrum of 5 fused, coccyx of 4 fused; 12 rib pairs with costal cartilage; sternum
  as manubrium, body, xiphoid). Already grown from the plan; v3 adds the dials the research names:
  - spinal curvature as an analytic cubic spline through the vertebral bodies (a cubic Hermite profile of the cumulative
    tangent angle per region): dials `lordosis_cervical`, `kyphosis_thoracic`, `lordosis_lumbar`, unset = the measured Cobb
    means with the individual's variation (young women: lumbar 59.0 ± 6.9°, cervical 19.6 ± 13.5°, thoracic 30 ± 9.7°; the
    research's 30–50° lumbar band is narrower than the measured young-adult spread, so it is not the default);
  - long bones: diaphysis length scales (S), cortical thickness, femoral neck inclination and anteversion (dials; unset = the
    measured 132.1° and 8.8° at 18 y, not the research's adult 125°/15°);
  - landmarks (epicondyles, trochanters, tubercles) are the anchors of every muscle attachment and every canon.
- Joints (§4.2): ball-and-socket (glenohumeral, hip) as swing-twist cones on quaternions; hinges (knee, humeroulnar) one
  axis, the others locked; pivot (proximal radioulnar) one turning axis. Ranges of motion stay derived (`plan/rom.py`: ligament
  slack, bony contact, muscle maximal length; average 0–145° knee, 160° pronation–supination) and the type limits are the
  rig's backstop outside every trained range (knee and elbow −15–165°, forearm ±100°, hip cone 175°, shoulder 180°), so the
  anatomical limiter always ends a range first.
- Ligaments (cruciates, collaterals, iliofemoral and the rest) are distance constraints and collision barriers between bone
  heads, in the anatomy worker (ROM, poses) and in the Blender rig (Limit Distance `LIMITDIST_INSIDE`, Floor).

## 5. Myology (Argon §5)

- Every muscle is a bundle from its origin to its insertion (anchors on bone landmarks), routed through via points and wrap
  cylinders over the bones (`plan/muscles.py`, existing), its guide curve kept on the bone surface by ray casts.
- **Shape** (v4: no tubes, no lumps): belly radius along s ∈ [0, 1]: r(s) = r_max·(1 − |2s − 1|^k)^½, k ≈ 2–3, tapering into
  the tendon over the last 10–20 % to ≈ 0.2·r_max (UNVERIFIED shape law), r_max from PCSA = V·cos θ / L_f, V = mass / 1.056
  g/cm³, mass from the build dials times the muscle's volume weight W_m; pennate muscles get a fibre field between aponeurosis
  sheets (Blemker & Delp 2005). The section is an ellipse flattened against what lies under it (`section.aspect`, the flat face
  on the wrap surface's normal), never a tube of revolution. **Fan and sheet muscles are sheets** (`sheet`): pectoralis major,
  latissimus dorsi, trapezius, gluteus maximus and medius, deltoid, external oblique, serratus anterior, rhomboids, platysma:
  the record's `sheet` block (`fibres`, `across_k`, `blend`): the routed strands are guides and the fibre lines are interpolated
  between them, each fibre two half-spacings wide so it reaches its neighbours' centrelines, the thickness by the belly law along
  the fibres and a flatter law across them (edges at 0.35 of the middle), the fibres joined by a small smooth union (k = 0.12 of
  the mean half-thickness: the exponential union inflates by up to k·ln n whatever the thickness, so a larger k doubled a thin
  slab), each fibre's thickness corrected at five stations along its belly and the slab then voxelised and scaled to its volume.
  A sheet is one slab with no fibre ridges (ripple ≤ 0.2 of its thickest), and it **lies on what is under it**: the fibres
  between the routed guides are drawn onto the bones and deeper muscles at their own half-thickness (a broad muscle on its deep
  fascia; the hug fades over the last 15 % toward the insertion, where a trunk-to-limb sheet bridges to its bone), else they run
  through the air (the latissimus 9 cm off the waist in the A-pose). A muscle is its own field: a fillet joining it to what lies
  under laid a film up to k/4 thick over every surface within k of the muscle, which meshed into thousands of shards. Measured
  per muscle: profile curvature |r''|·L²/r_max, section aspect,
  the radius at the belly's quarter point (a spindle's, not a sausage's) and the surface's peak mean curvature against bounds
  (no bulb, no pinch, no sausage); a sheet's volume within 2 % of its target.
- **Volume preservation** (§5.1): A(t) = V/L(t), R(t) = R₀·√(L₀/L(t)) for every posed muscle (anatomy worker) and the rig's
  B-bones (Stretch To `VOLUME_XZX` scales X/Z by 1/√ of the stretch; a driver of a bone's own scale would be a dependency cycle).
- **Layering** (§5.2): the deep postural bed first (transversus abdominis, multifidus, rotatores, intercostals), then the
  superficial layer over it: deltoid's three heads with their septa, pectoralis major's clavicular and sternal heads, rectus
  abdominis with three or four tendinous inscriptions (each a 2–4 mm dip, UNVERIFIED), gluteus maximus. Intermuscular clefts and
  aponeuroses (linea alba 10–20 mm wide, thoracolumbar fascia) are tension lines: grooves 3–8 mm deep carved into the fascia
  before fat (UNVERIFIED), so definition survives under thin fat and softens under thick fat.
- **Pelvic floor and genitalia** (§5.3): levator ani (pubococcygeus, puborectalis, iliococcygeus from the arcus tendineus),
  coccygeus, bulbospongiosus, ischiocavernosus, superficial transverse perineal, the perineal body (≈31 mm, Lloyd 2005); female:
  mons pubis cushion scaled by BMI and depot fat, labia majora as boundary folds from the mons to the posterior commissure,
  labia minora (≈60 mm long, ≈22 mm wide, Lloyd 2005, UNVERIFIED), clitoral glans, body and crura (≈9 cm, on the ischiopubic
  rami), vestibular bulbs (≈3 cm) under the skin; male: corpora cavernosa from crura on the ischiopubic rami, corpus spongiosum
  from the bulb to the glans along a spline, suspensory ligament to the symphysis, flaccid length 9.16 ± 1.57 cm and girth
  9.31 ± 0.90 cm (Veale 2015), scrotum as dartos plus skin over testes of 15–25 mL. Genital and perineal skin shares continuous
  quad edge flow with the abdominal wall and the medial thighs (§9).

## 6. Fascia, adipose, skin and statics (Argon §6)

1. **Fascia**: per body segment, the union of bones and muscles (the visceral organs stay under the abdominal and thoracic
   walls and out of it) closed by the segment's deep-fascia sleeve r_c = `closing_mm` (40 mm trunk, 36 thigh, 30 upper arm, 25
   shank, 22 forearm, 4–12 hands, feet and digits), or 0.5·t_local where the fat is thicker still (dilate then erode, the
   hollows narrower than that fill), split on the midline where the segment says (spine furrow, natal cleft, cleavage), offset
   +1 mm, the myology's grooves cut back in: the sliding plane, a signed distance field (`plan/envelope.py`, now always on).
   The sleeve is what makes a limb one smooth body of muscle rather than a bundle of tubes: Argon's r_c ≈ 0.5·t alone (a few
   millimetres under thin fat) lets every muscle, tendon and finger pad show through, as the 2026-11-01 inside-out build did.
2. **Adipose depots**: t(x) = Σ_d t_d(sex, body fat %, BMI)·w_d(x), w_d a Gaussian RBF about the depot's anchor gated by its
   segment, raised to per-site floors: buccal and malar pads, submental, pectoral and breast, abdominal (sub- and
   supra-umbilical), flank, gluteal, trochanteric, inner thigh, infrapatellar, mons pubis and labia majora (5–10 mm at BMI < 20 to
   ≥ 25 mm at BMI > 30, UNVERIFIED), dorsal hand and foot floors. Female/male columns give the gynoid and android patterns
   (abdominal 15–30 / 8–15 mm, gluteal 25–40 mm, trochanteric 15–30 mm in young women, UNVERIFIED).
3. **Skin membrane**: the fat surface is the fascia distance less t(x), smoothed by a Gaussian of σ ≈ 0.8·t held between half
   the segment's `smooth_mm` and all of it (trunk 24, thigh 22, upper arm 18, neck and shank 16, forearm 12 mm: fat, deep fascia
   and skin tension round what they cover, so a 40 mm muscle wave keeps under a fifth of its relief) while a residual
   (1 − α(t))·detail of the fascia's own relief is kept (α = t / 5 mm), so only a very lean body shows definition; skin thickness 1.5–2.5 mm by region; creases carved.
4. **Statics**: the fat and skin between the fascia and the skin are tet-meshed (`plan/sim/tets.py`) and settled once, in the
   body's reference pose, under gravity, with near-incompressible fat (ν ≈ 0.49), a skin membrane in tension (E 0.5–2 MPa,
   ν 0.48) and the fascia as a sliding contact (`plan/sim/statics.py`): breasts, buttocks, belly and inner thighs take their
   real weight and shape. Growth is a rest-shape change F = F_e·F_g (Saito 2015): fitted muscle and fat volumes enter as F_g.
   The solve is the minimum of the potential energy by projected Newton (stable Neo-Hookean with λ = λ_lin + μ, average
   nodal pressure tets so near-incompressible fat does not lock, per-element PSD projection, an energy line search), checked
   against the self-weight column ρgH²/2E; the skin is a tension-field membrane over its principal stretches (it holds along
   a stretched direction and wrinkles along a compressed one) with an optional in-vivo prestretch.

## 7. The mold, the DNA solve and inverse conformal fitting (Argon §1.1, §7; spec/molding.md)

### 7.1 The mold rig and its rounds

- **Cameras**: orthographic and level, so the projection is exact and has no depth ambiguity: 8 body cameras every 45° (front
  0°, front_left 45°, left 90°, back_left 135°, back 180°, back_right 225°, right 270°, front_right 315°) framing the A-pose
  body with a 6 % margin at 1344 × 2048 px, and 3 head cameras (face, face_left, face_right) at 1024 × 1024. Blender
  `look_body` renders them from the body being molded: the clay beauty, `depth` (and `control_depth`: normalised inverse depth,
  near white, the ControlNet's encoding), `mask`, `lines` (the clay's occluding contour and creases, the lineart control), and
  returns each camera's facts (image-plane basis in the anatomy frame, mm per pixel, origin) in `look.json`.
- **Round 0**: the provisional body is the design's (its dials as they stand; `plan_mold` phase `body` grows it at preview
  quality, live, and returns its clay skin). Its front view's depth and lines control the **hero**: Qwen-Image 2.1 draws the
  brief's person under them (control strength 0.55, ending at 0.65 of the steps) naked, bald (the head's silhouette is the
  skull's; the hair dials dress it later), arms and legs exactly in the rig's A-pose, on a flat mid-grey; every other view is a
  Qwen-Image 2.1 edit of the hero under that view's depth and lines (the hero as image 1: one person in every view).
- **Reading**: each drawing's silhouette (BiRefNet) and 133 keypoints (DWPose, the vision service); the clay renders are read by
  the same detector, so its bias on a body is measured on ours and cancels.
- **Rounds**: `plan_mold` phase `solve` writes new DNA; round r + 1 grows the molded body, renders it, redraws every view under
  its depth and lines with the same seeds and molds again, until every view meets the thresholds (spec/molding.md §5: silhouette
  IoU ≥ 0.97 body / ≥ 0.98 head, contour distance ≤ 4 px at 2048, keypoint distance ≤ 1.5 % of the image height) or after 4
  rounds; a view that fails twice is redrawn with a new seed. Everything streams: the bodies as they grow, each render and
  drawing as it lands, each overlay (our contour over the drawing) and each dial as it moves.
- **Discarded**: the drawings, masks, keypoints and any shell are the stage's record only; no later stage reads them. The DNA is
  what the mold leaves, and every stage regrows the body from it.

### 7.2 The DNA solve (`plan_mold` `solve`, deterministic, no judge)

1. **Proportions (S)**: every keypoint seen in two or more views is triangulated by linear least squares through the exact
   cameras, for the drawing and for our render. Segment ratios drawn / ours set the length dials (legs, thigh, shank, arms,
   upper_arm, forearm, torso, neck, head_size, hands, feet) and the breadth dials (shoulders, hips) multiplicatively, bounded to
   the ANSUR II prior's ±2 sd (E_bio).
2. **Silhouette supports**: at every level z (10 mm steps) of every view, the mask row's intervals against our render's; each
   interval edge is the support h(z, part, u) of one part's horizontal slice (trunk, an arm, a leg) in the view's ±horizontal
   direction u, so 8 views give each slice's support every 45° (the opposite views twice: a consistency check).
3. **Coarse dials**: at each form dial's level, our slice's polar curve moved by the drawn − ours support offsets interpolated
   over θ gives the drawn girth (convex-hull perimeter: the tape), breadth and depth → the form dials; the side views' bust
   protrusion area less ours → `breast_volume_L/R`; where the fat is thin (forearm, calf, upper arm, shoulder) the support
   offsets less the fat set the muscle groups' bulk (`hyp_<group>`, Δr = r_muscle·Δhyp / 2); the face's keypoint ratios and the
   profiles' silhouettes → the head dials.
4. **Fine fit (W)**: the inverse fit (§7.3) with every support as a target (support residual h_ours(z, u) − h_drawn(z, u), its
   derivative by the implicit function theorem as for the girths) over the depot amplitudes → the DNA's `depot_<id>`
   multipliers.
5. **Shell term**: Pixal3D / Hunyuan3D-2mv on the four orthogonal drawings, aligned by Procrustes on the triangulated keypoints →
   CPD → ARAP; its slices' whole polar curves become targets where silhouettes cannot see (between the thighs, under the breasts,
   the navel); then discarded like the drawings.
6. **Head likeness**: a displacement field over the parametric head bounded to 6 mm (spec/molding.md step 7), stored as the
   field's coefficients in the DNA, never as a mesh.

Every dial the solve sets is written with its old value, its evidence (the terms and residuals that moved it) and the round, in
`mold.json`. A dial the user or Bit pinned is kept and the disagreement reported.

**DNA** = the human's dials (identity and proportions, form, soft (muscle bulk, fat, breasts), the depot multipliers, head,
genitalia, skin, flesh, aesthetics, hair) and the seed. `plan_build`, `plan_texture`, `plan_bake` and the Blender stages read only
the DNA (and the plan): the same DNA gives the same bytes on every run.

### 7.3 Inverse conformal fitting

E_total(θ, S, W) = w_fit·E_fit + w_vol·E_vol + w_bio·E_bio + w_smooth·E_smooth + w_beauty·E_beauty

- θ: joint rotations (the reference A-pose by default; any pose a target is in); S: bone length and breadth scales (segment
  groups); W: muscle volume weights per muscle group and fat depot amplitudes. Built now (`plan/inverse/fit.py` `fit_soft`, the
  skin stage's `fit` step): W's depot amplitudes, as log multipliers bounded to e^±1.2, against the design targets' girths,
  breadths and depths (1 % / 2 % scales), the prior (σ 0.35 in log space) and the subcutaneous fat mass (3 %), Gauss–Newton with
  Nielsen damping, Jacobians by autograd through the envelope grid's carrier (`Envelope.refat` + `body.reskin` per step, a few
  seconds each instead of a regrown body); S comes from the design solve's skeleton, the muscle groups and θ are next.
- **E_fit** against the target, whichever it is:
  - measurement targets (the design solve's girths, breadths, depths and heights): measured on the skin field by
    differentiable polar slices (rays from the level's axis, the skin crossing found by bisection, its derivative by the
    implicit function theorem dr/dp = −(∂f/∂p)/(∂f/∂r); girth = perimeter of the polar curve's convex hull, the tape);
  - a target mesh or point cloud (an uploaded GLB, a multi-view reconstruction): bidirectional point-to-plane Chamfer plus
    the signed distance of the skin to the target (`igl.signed_distance`, BVH);
  - calibrated silhouettes: the skin's occluding contour (edges between front- and back-facing faces) projected by K[R|t],
    compared to the mask by the symmetric difference area and, differentiably, by the mask's distance transform sampled at
    the projected contour points.
- **E_vol**: the tissue volumes against the mass dial (densities: fat 0.9, muscle 1.06, bone 1.9 g/cm³) and the IPC barrier
  b(d, d̂) = −(d − d̂)²·ln(d/d̂) for 0 < d < d̂ on bone-to-skin distances (no bone through the skin; ≥ 4 mm cover on the trunk and
  limbs).
- **E_bio**: (S − μ)ᵀΣ⁻¹(S − μ) on ANSUR II young adults (CAESAR is licensed; ANSUR II is the public equivalent) plus
  Σ max(0, θ − θ_max)² + max(0, θ_min − θ)² on joint limits.
- **E_smooth**: Laplacian surface editing ‖L·V − Δ‖² with L the cotangent Laplace–Beltrami and Δ the anatomical skin's own
  differential coordinates: the fit moves the surface without erasing its relief.
- **E_beauty**: the canons of §8 that read the fitted quantities.
- **Pipeline** (§7.3): Procrustes (Umeyama similarity on landmarks) → Coherent Point Drift (non-rigid, low-rank kernel,
  subsampled to ~5–10k points, β ≈ 0.1–0.3 of the body size, λ 1–10, w 0.1–0.3) for external targets → ARAP surface deformation
  (spokes and rims, cotan weights, 10–30 local-global iterations) → hierarchical Levenberg–Marquardt (Nielsen damping, Jacobians
  by `torch.func.jacrev`) over S, then muscle groups, then depots, 10–50 iterations, every term logged per iteration.
- **Surface**: the skin is extracted (marching cubes), faired only where curvature-jump outliers sit (junctions) by the
  biharmonic (linearised Willmore) solve, measured by ∫(H² − K)dA, and its limb, waist and jaw cross-sections measured for
  clothoid regularity (curvature linear in arc length; κ'' small); then the species canonical quad mesh is conformed onto it
  by Procrustes → CPD → ARAP → projection → Laplacian relax: one airtight quad topology, UVs and weights shared by every body.

## 8. Beauty as mathematics (Argon §3)

Canons are aesthetic ideals with bands, not population norms (Farkas 1985: equal thirds hold in a minority of real faces), so
each canon carries its kind (measured norm or aesthetic ideal), its source and its band; a style chooses the bands.

- Face (Farkas 1994/2005 norms for the measured distances; ideals as bands): vertical thirds tr-g ≈ g-sn ≈ sn-gn; fifths
  zy-zy ≈ 5·en-en; mouth ≈ 1.5 × nasal width; the Marquardt phi mask (zy-zy / n-gn ≈ 1/φ and its other ratios) as a soft prior
  only (Holland 2008 found no universal support) beside Pallett 2010's preferred ratios (eye-to-mouth / face length ≈ 0.36,
  interocular / face width ≈ 0.46); gonial angle 115–128°; chin to the subnasale perpendicular −4 to 0 mm (Legan–Burstone);
  Ricketts E-line (upper lip ≈ −4, lower ≈ −2 mm); nasolabial angle 95–105° (F) / 90–95° (M); Goode tip projection 0.55–0.60;
  cervicomental angle 105–120°.
- Body: WHR 0.68–0.72 (F) / 0.85–0.90 (M) (Singh 1993/1995; measured young adults sit higher: ~0.75–0.80 F); V-taper as
  shoulder-to-hip and waist-to-chest ratios (Maisey 1999, Hughes & Gallup 2003; the "Adonis 1.618" is lore, a soft band);
  7.5–8 head heights (Vitruvius, Lysippos; measured adults ~7–7.5); the pubic symphysis at half height (a canon: measured crotch
  height is 0.46–0.48 of stature); leg-to-body ratio slightly above average, ~0.50–0.55 (Sorokowski 2008); navel ratio; breast
  poles 45:55 with the nipple ~20° above horizontal and a straight or concave upper pole (Mallucci & Branford 2012); buttock
  shape criteria (Cuenca-Guerra 2006) and lumbar curvature ~45° (Pazhoohi 2019).
- Surface (class-A criteria applied to bodies): Willmore energy ∫(H² − K)dA; on limb, waist and jaw cross-sections G2 (and G3)
  continuity, curvature combs, inflection counts per section, monotone curvature between extrema, clothoid / log-aesthetic
  regularity (curvature linear in arc length).
- Styles (none, natural, athletic, hourglass, v_taper, classical) choose the bands; every canon is scored on the **built**
  body, and the solve's own target scores are kept beside them.

## 9. Blender runtime (Argon §2, §5.1, §6, §9)

- **Workers**: N headless Blender processes (`blender -b --factory-startup`), each recycled after a job count or a memory
  threshold (`read_factory_settings` + `orphans_purge` between jobs); IPC over Unix sockets (stdlib `multiprocessing.connection`:
  Blender's Python has no zmq) with large arrays in `multiprocessing.shared_memory` (/dev/shm, zero copy); Conductor's
  `blender` lane runs N jobs.
- **Rig**: `pose.ik_solver = 'ITASC'` (SIMULATION, SDLS) with per-bone IK limits and COPY_POSE targets for hands and feet;
  Spline IK on order-4 NURBS curves for spine and neck (`xz_scale_mode = 'VOLUME_PRESERVE'`); ligaments as Limit Distance and
  Floor; muscles as B-bones (8–16 segments, relative handles) with Stretch To `VOLUME_XZX`, bulging 1 + 0.35·a with the
  activation a (the armature's `activation.<bone>`); deep fascia as a Shrinkwrap `TARGET_PROJECT` layer with a positive offset; the high skin bound
  to a simulation cage by Surface Deform; the skin membrane as Cloth with pressure volume preservation (shear ≈ 0.34·tension,
  calibrated to E 0.5–2 MPa); Armature with dual quaternions; correctives as pose-space shape keys driven by ROTATION_DIFF
  (RBF weights computed in numpy, baked into drivers).
- **Shading**: skin as epidermis (melanin, 0.1–0.2 mm), dermis (haemoglobin, 1–2 mm) and hypodermis (carotene) scattering
  (Random Walk Skin with per-channel radius, or three layered Principled BSDFs), micro-displacement from Voronoi cells and
  high-frequency noise (true displacement); hair as Hair Curves with growth vectors (whorl at the vertex, facial vellus, pubic
  curl), the bundled Clump/Curl/Frizz/Noise node assets, Principled Hair BSDF (Chiang): melanin, redness, roughness, radial
  roughness, coat, Offset = cuticle tilt 2–3°.
- **Exports**: GLB, FBX, USD, Alembic with per-point velocities (frame differences in a simulation zone, stored as the
  vector attribute `velocity`, which Blender's exporter writes as the schema's `.velocities`), tissue SDF grids (Geometry Nodes Mesh to SDF Grid on load; Blender writes no VDB from Python), turntable, multipass
  EXR (beauty, normal, depth, AO, Cryptomatte per bone, muscle and skin, motion vectors, albedo).

## 10. Neuromuscular kinetics and motion (Argon §8)

- **Gait**: coupled harmonic oscillators θ(t) = A·sin(ωt + φ) + θ₀ per joint (walk, run, idle, turn on the spot), clamped to
  the ranges; the pelvis placed so the zero-moment point stays inside the support polygon (sparse least squares); planted feet
  held (IK pins).
- **Blending**: phase-space blending (contact events registered, one phase advancing at Σwᵢfᵢ, joint angles slerped at equal
  phase, foot locks from the dominant cycle, smoothstep weights): walk ↔ run, idle ↔ turn, no pops.
- **Perturbation**: the capture point ξ = x + ẋ/ω₀ (ω₀ = √(g/z₀)); when it leaves the base of support the swing foot targets it
  (clamped to reach), the phase slows and the step lengthens.
- **Kinetics** (BioModule's attribute groups, computed physically: its trained weights are not public): inverse dynamics by
  Newton–Euler over de Leva 1996 segment parameters by sex → joint torques, joint powers, ground reaction forces (smooth
  double-support split), centre of pressure, contact flags; passive torques near the limits (double exponential, Riener &
  Edrich 1999 form); muscle activations by static optimisation (min Σa², moment arms from the routed muscles, F_max = PCSA ×
  35 N/cm², Thelen 2003 force-length-velocity), activation dynamics (τ 10–15 / 40–60 ms); the activations drive the rig's muscle
  bulge.
- **Fatigue** (FatigueFusion's effects, computed physically: no public weights): per joint the three-compartment model (Xia &
  Frey-Law 2008: M_A, M_F, M_R) driven by the torque demand, plus the work integral ∫max(0, τ·ω)dt; fatigue modulates the
  oscillators clinically: more lumbar flexion, less hip adduction and swing knee flexion, longer stride time, lower toe
  clearance (leg drag); a fatigue profile (the vector of these gains) transfers to any clip.

## 11. Code map

| Piece | Where |
|---|---|
| registration and surface math (Procrustes, CPD, ARAP, Laplacian editing, Willmore, clothoids, Chamfer/SDF, silhouettes, IPC barrier, LM) | `anatomy/math/` |
| differentiable measurement, objective, hierarchical fit (girths, breadths, depths, supports) | `anatomy/plan/inverse/` |
| the mold: cameras, triangulation, silhouette supports, dial maps, overlays; op `plan_mold` (`body`, `solve`) | `anatomy/plan/mold/`, `anatomy/ops/plan_mold.py` |
| fascia, depots, skin, statics | `anatomy/plan/envelope.py`, `fat.py`, `skin.py`, `fascia.py`, `sim/statics.py`, plan data `plans/human/fat/` |
| myology, pelvic floor, genitalia | `anatomy/plan/muscles.py`, `volumes/pelvic.py`, plan data |
| osteology dials and joint types | `anatomy/plan/skeleton.py`, `bones/`, `rom.py`, plan data |
| canons, design targets, fairing | `anatomy/plan/aesthetics.py`, `plans/human/canons/canons.json`, `targets.py`, `fit.py`, `fair.py` |
| designed hands and feet (kept from v2), skeleton levels | `anatomy/plan/shell/`, plan data `plans/human/skin/hand.json`, `foot.json`, `shell.json` (levels only) |
| canonical conform | `anatomy/plan/canonical.py` |
| kinetics, fatigue, blending, perturbation | `anatomy/plan/gait.py`, `anatomy/plan/kinetics.py`, op `plan_kinetics` |
| Blender workers, rig, shading, hair, exports; the mold rig's orthographic renders and control passes | `infrastructure/blender/server/`, `pipeline/body_*.py` |
| app (stages, settings, Bit's tools and docs, panels) | `apps/desktop/src/plugins/modeling/`, `defaultSettings/agents/*/modeling.md` |

## 12. Acceptance (measured, then looked at)

- The mold: every view within its thresholds (IoU ≥ 0.97 body / 0.98 head, contour ≤ 4 px at 2048, keypoints ≤ 1.5 % of the
  height), or `mold.json` names the view and the term; synthetic recovery (a body grown from known dials, rendered by the rig,
  molded from fresh dials): bone lengths within 1 sd, bulk within 0.1, fat within 2 mm.
- DNA: the same DNA regrows identical bytes; a body regrown from the DNA alone meets the last round's thresholds.

- Every calibrated girth within 1 % of its target, or the fit names the term that stops it; canons inside their bands or named.
- No bone through the skin (barrier 0); trunk and limb cover ≥ 4 mm; watertight skin; conform residual < 1 mm mean.
- Willmore energy and clothoid irregularity below their thresholds; no curvature-jump outlier above the junction limit.
- Tissue masses against the mass dial within 3 %.
- Clips balanced (ZMP margin ≥ 0), foot slide < 5 mm, GLB animations present; kinetics: GRF integrates to body weight over a
  cycle within 2 %.
- Preview body ≤ 2 min, full skin stage ≤ 15 min on this machine's CPU.
- Then the eye: an attractive, defined, anatomically complete human in every look. If it looks wrong, the build stops.
