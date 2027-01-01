# Joints, ligaments, range of motion, flexibility

Numbers are population norms used two ways: as priors for molding and as checks on the ranges the generator derives from its own ligaments, muscles and bony contact. Evidence tags: **F** fetched, **R** recalled from the standard literature and awaiting the verification pass (`skeleton.md` lists the ledger), **UNVERIFIED**.

## 1. Verified anchors

| Fact | Source |
|---|---|
| SKEL: 24 joints and bones, 46 pose degrees of freedom (SMPL 72); three constant-curvature spine joints, scapula sliding on an ellipsoid (3 DOF), hinge knee (Walker 1988), hinge elbow, 1-DOF forearm, rigid hands; trained on BioAMASS (113 subjects, > 9 h); ACM TOG 42(6), SIGGRAPH Asia 2023 (arXiv posting Sept 2025); non-commercial licence | F arxiv 2509.06607, github MarilynKeller/SKEL |
| MHR: 127 joints, each 3 translations + 3 Euler rotations + 1 uniform scale with the x-axis along the bone; 204 pose parameters (136 per-frame + 68 skeleton); Apache 2.0 | F arxiv 2511.15586, github facebookresearch/MHR |
| Rajagopal 2016: 37 DOF, 22 bodies, 80 Hill MTUs (40 per leg), 17 torque actuators; SimTK "MIT Use Agreement" | F PMC5507211, simtk.org/projects/full_body |
| Rajagopal coordinate ranges (degrees, from the `.osim`): hip flexion −30..120, adduction −50..30, rotation −40..40; knee 0..120; ankle −40..30; subtalar ±20 and MTP ±30 (locked); lumbar extension, bending, rotation ±90; arm flexion ±90, adduction −120..90, rotation ±90; elbow 0..150; pronation 0..90; wrist flexion ±70 and deviation −25..35 (locked) | F opensim-models Rajagopal2016.osim |
| Soucie / CDC: goniometer, 674 subjects, 11 motions by sex and age band (§3.1) | F archive.cdc.gov jointrom |
| Scapulohumeral rhythm in healthy shoulders: literature 2.2–2.7 (Braman 2009, Giphart 2013, Matsuki 2011); one control set median 2.38 over rest–120°, phase values 1.99 / 3.34 / 3.23 / 2.24 for 0–30 / 30–60 / 60–90 / 90–120° | F PMC12828192 |
| Lumbopelvic rhythm, 33 pain-free adults: lumbar flexion 10.9 (4.3)° at 30° trunk flexion, 26.6 (8.7)° at 60° (hip ≈ 21.8 and 42.0 by subtraction, D) | F PMC12111153 |
| Hip joint center regressions (157 individuals, CT/MRI; mm from the mid-ASIS origin, X anterior, Y lateral, Z superior): X = 5 − 0.353 PD, Y = 19 + 0.459 PD, Z = −24 − 0.380 PD (PD pelvic depth); or by inter-ASIS IA: X = −4 − 0.178 IA, Y = 10 + 0.329 IA, Z = −15 − 0.280 IA | F Sci Rep 2016 via PMC5121588 |
| OpenSim Scale: joint frames, attachment points and wrap objects scale with the segment; fiber and tendon lengths by path ratio | F opensimconfluence |

Bell 1990 and Harrington 2007 coefficients remain UNVERIFIED (cited, not printed, in every fetched page); the generator places hip centers by sphere fit of its own femoral head and uses the regression above only as a check.

## 2. Joint inventory (type, degrees of freedom, center rule)

| Joint | Type | DOF | Center rule in the generator |
|---|---|---|---|
| glenohumeral | ball | 3 | sphere fit of the generated humeral head |
| sternoclavicular / acromioclavicular | saddle / plane | 3 / 3 small | clavicle end landmarks |
| scapulothoracic | functional | 4 (2 slide, upward rotation, tilt) | constrained to the rib-cage ellipsoid |
| humeroulnar / radiohumeral | hinge | 1 (carrying angle 10–15° R) | midpoint of epicondyles; trochlea axis |
| radioulnar | pivot | 1 | radial head center → distal ulna head |
| radiocarpal | condyloid | 2 | midpoint of styloids |
| thumb CMC | saddle | 2 | trapezium–metacarpal base |
| MCP / PIP / DIP (hands) | condyloid / hinge | 2 / 1 / 1 | head sphere fits |
| hip | ball | 3 | acetabulum = femoral head sphere center (Bell/Harrington only as a check) |
| tibiofemoral | modified hinge | 1 + coupled rotation and translation | transepicondylar axis (cylinder fit to posterior condyles) |
| patellofemoral | gliding | kinematic in knee angle | — |
| talocrural | hinge | 1 (axis 80–84° to sagittal R) | midpoint of malleoli |
| subtalar | oblique hinge (≈ 42° from horizontal, 16° medial R) | 1 | — |
| midfoot, TMT | plane | ≈ 1 | — |
| MTP / IP (feet) | condyloid / hinge | 2 / 1 | — |
| atlanto-occipital / atlanto-axial | condyloid / pivot | 2 / 1 | occipital condyles / dens |
| intervertebral C2–L5–S1 | disc + facets | 6 small each | posterior disc (flexion axis) |
| costovertebral, sternocostal | plane / cartilage | 1 / small | — |
| sacroiliac, pubic symphysis | plane + syndesmosis / cartilaginous | 1–4° / ≈ 1° | fixed in the generator; pregnancy not modeled |
| temporomandibular | condyloid + gliding | 3 | condyle head |

Frames follow ISB (Wu 2002 lower body, Wu 2005 upper body; R): joint coordinate systems with a floating axis; hip and knee Z-X-Y (flexion, abduction, rotation); glenohumeral Y-X-Y.

## 3. Range-of-motion norms (degrees)

### 3.1 Measured, by sex and age (Soucie / CDC; F; mean; age bands 2–8 / 9–19 / 20–44 / 45–69)

| Motion | F | M |
|---|---|---|
| hip extension | 26.2 / 20.5 / 18.1 / 16.7 | 28.3 / 18.2 / 17.4 / 13.5 |
| hip flexion (passive) | 140.8 / 134.9 / 133.8 / 130.8 | 131.1 / 135.2 / 130.4 / 127.2 |
| knee flexion | 152.6 / 142.3 / 141.9 / 137.8 | 147.8 / 142.2 / 137.7 / 132.9 |
| knee hyperextension | 5.4 / 2.4 / 1.6 / 1.2 | 1.6 / 1.8 / 1.0 / 0.5 |
| ankle dorsiflexion | 24.8 / 17.3 / 13.8 / 11.6 | 22.8 / 16.3 / 12.7 / 11.9 |
| ankle plantar flexion | 67.1 / 57.3 / 62.1 / 56.5 | 55.8 / 52.8 / 54.6 / 49.4 |
| shoulder flexion | 178.6 / 171.8 / 172.0 / 168.1 | 177.8 / 170.9 / 168.8 / 164.0 |
| elbow flexion | 152.9 / 149.7 / 150.0 / 148.3 | 151.4 / 148.3 / 144.6 / 143.5 |
| elbow extension | 6.8 / 6.4 / 4.7 / 3.6 | 2.2 / 5.3 / 0.8 / −0.7 |
| pronation | 84.6 / 81.2 / 82.0 / 80.8 | 79.6 / 79.8 / 76.9 / 77.7 |
| supination | 93.7 / 90.0 / 90.6 / 87.2 | 86.4 / 87.8 / 85.0 / 82.4 |

Adults are well below the textbook values for hip extension (18 vs 30) and dorsiflexion (13 vs 20) and above them for hip and knee flexion. The plan's `norm` ranges use the 20–44 band by sex; the age dial interpolates the bands.

### 3.2 Other measured values (F)

| Measure | Value | Population |
|---|---|---|
| hip external / internal rotation (passive) | 60.0 (7.5) / 43.5 (11.3); sum 103.4 (10.4) | 606 ballet students, mean age 13.9, PMC12054260 |
| tibial torsion; turnout per leg | 22.4 (6.3); 83.3 (9.9) | same |
| ankle DF / PF; big-toe MTP DF / PF | 23.6 (4.7) / 70.1 (7.5); 88.9 (6.3) / 62.3 (5.2) | same |
| lumbar active flexion / extension | F 55.8 (13.6) / 27.5 (13.3); M 56.1 (16.5) / 22.6 (12.9) | 201 circus artists, PMC11065775 |
| straddle (middle split) score | F 130.1 (17.8); M 116.3 (14.1); professionals 134.8 (17.9) | same (test definition not in the excerpt) |
| hip passive flexion | F 125.4 (8.5) / M 119.2 (10.4) | same |
| straight-leg-raise end angle | F 28.7 (8.4) / M 25.5 (6.7) as reported | 100 aged 18–25, PMC10538639 |

### 3.3 Textbook norms (AAOS; Boone & Azen 1979; R, not fetched)

Hip abduction / adduction 45 / 30 (46 / 27); hip internal / external rotation 45 / 45 (47 / 47); subtalar inversion / eversion 35 / 15 (37 / 22); first MTP extension / flexion 70 / 45; shoulder extension 60 (62), abduction 180 (184), internal / external rotation 70 / 90 (69 / 104); wrist flexion / extension 80 / 70 (76 / 75), radial / ulnar deviation 20 / 30 (22 / 36); MCP flexion / extension 90 / 45; PIP / DIP flexion 100 / 90; cervical flexion / extension 45–50 / 45–85, lateral flexion 45, rotation 60–80; thoracolumbar flexion 80, lumbar extension 25, lateral flexion 35, thoracic rotation 30–35; jaw opening 40–50 mm. Per segment (White & Panjabi, R): C0–C1 flexion-extension 25, C1–C2 rotation 40–47, C2–C7 flexion-extension 10–17 per level; T1–T10 rotation 6–9, flexion-extension 4–6; lumbar flexion-extension 12–20, lateral flexion 6–8, rotation 1–3 per level. Females average more flexible than males and range falls with age (F Soucie).

## 4. Flexibility classes

| Capability | Average | Trained | Limiter (named by the generator) |
|---|---|---|---|
| straight-leg raise | 70–90° | 120–150°+ | hamstring length, posterior capsule |
| front split | front hip flexion ≈ 90°, rear extension 10–15° | 180° between legs: flexion 120–130, extension 50–60 with pelvic tilt | front: hamstrings; rear: iliopsoas, rectus femoris, iliofemoral ligament |
| middle split | 80–100° total abduction | 180° total | adductors, pubofemoral and ischiofemoral ligaments, neck–rim contact (anteversion, neck-shaft angle set the hard ceiling) |
| hip external rotation (turnout) | 45–50° | 70–90° at the hip | iliofemoral ligament, anteversion |
| backbend | lumbar extension 25–35° | 60–90°+ lumbar, cervical > 90° for a chest stand | facet contact, anterior longitudinal ligament, rectus abdominis |
| overhead shoulder flexion | 170–180° | 200°+ with scapular upward rotation | pectorals, latissimus, inferior capsule |
| shoulder external rotation | 90–100° | 130–140°+ (throwers; humeral retrotorsion adds) | anterior capsule, subscapularis |

(All R.) Training changes ligament and capsule little; most gain is muscle extensibility and pelvic or spinal compensation; bony shape sets the hard ceiling in abduction and external rotation. The `flexibility` dial has three classes: average (ligament slack ×1.0, muscle maximal length ×1.0), trained (slack ×1.05, muscle maximal length ×1.25, adductor and hamstring groups ×1.35), hypermobile (slack ×1.12, stiffness ×0.7; Beighton ≥ 5/9: fifth-MCP hyperextension > 90°, thumb to forearm, elbow and knee hyperextension > 10°, palms flat). Multipliers are design values tuned until the derived ranges hit the trained column.

## 5. Ligaments as constraints

Line elements between two attachment landmarks with slack length `L0` and a toe-then-linear force (Blankevoort 1991; R): zero force below `L0`, then `k (L − L0)²` into linear. Multi-bundle where anatomy has them (ACL 2, PCL 2, MCL 3, IGHL 2). Wrapping around bone fields for MCL and the glenohumeral capsule. `L0 = path length at neutral × (1 + ε_r)`; the range ends where `L = L0 (1 + ε_limit)`, `ε_limit` ≈ 4–6 % (UNVERIFIED).

| Joint | Ligaments (attachments → limits) |
|---|---|
| hip | iliofemoral (AIIS and rim → intertrochanteric line: extension, external rotation), pubofemoral (superior ramus → inferior neck: abduction, extension), ischiofemoral (ischium → neck: internal rotation, extension, adduction), labrum (rim contact) |
| knee | ACL (anterior translation, near-extension, internal rotation), PCL, MCL (valgus, external rotation), LCL + popliteofibular (varus), posterior capsule (hyperextension) |
| ankle | deltoid (eversion), ATFL / CFL / PTFL (inversion, drawer), syndesmosis |
| shoulder | SGHL, MGHL, IGHL anterior and posterior bands (external rotation at 45° and 90° abduction, internal rotation); coracoacromial, coracoclavicular, acromioclavicular |
| elbow | ulnar collateral anterior bundle (valgus), radial collateral and annular (varus, posterolateral rotation) |
| wrist | radiocarpal volar and dorsal, ulnocarpal, scapholunate, collaterals |
| spine | ALL (extension), PLL, flavum, interspinous, supraspinous, capsular (flexion), alar and transverse at C1–C2 (rotation) |
| pelvis | sacrotuberous, sacrospinous, SI, iliolumbar (fixed) |

## 6. Coupled motions (rig rules)

| Coupling | Rule (R) |
|---|---|
| scapulohumeral rhythm | glenohumeral : scapulothoracic 2.2–2.7 in healthy shoulders, phase-dependent (≈ 2.0 to 30°, ≈ 3.3 at 30–90°, ≈ 2.2 at 90–120°; F PMC12828192); clavicle elevates 11–15°, retracts 15–20°, rotates 15–30° (R) |
| lumbo-pelvic rhythm | lumbar 10.9° of 30° and 26.6° of 60° trunk flexion in pain-free adults (F PMC12111153), the rest hip; past ≈ 75° hip flexion the pelvis tilts posteriorly (R) |
| forearm | pronation axis radial head → ulnar head; ulna abducts ≈ 5° |
| subtalar–tibia | 0.5–1° tibial internal rotation per degree of calcaneal eversion |
| knee screw-home | tibial external rotation ≈ 10° over the last 20° of extension; passive axial rotation 30–45° at 90° flexion |
| cervical | lateral flexion couples to ipsilateral rotation 0.6–0.7 at C2 falling to 0.3–0.4 at C7 |
| thoracic | lateral flexion couples to contralateral rotation |
| hip | abduction increases with flexion to ≈ 90°; external rotation in abduction clears the trochanter |
| ankle | dorsiflexion 15–20° knee flexed vs 10–15° knee extended (gastrocnemius) |

## 7. Joint surface sizes (R, verification pending)

Femoral head Ø M 46–52 / F 41–46 mm (≈ 0.1 × femur length); acetabulum Ø head + 2–3 mm, depth ≈ 0.5 radius, center-edge 25–40°, anteversion 15–20°; neck-shaft 125–130°, anteversion 10–15°; posterior condyle radius M 20–23 / F 18–21 mm, biepicondylar M 85–90 / F 76–80 mm; tibial plateau M 76–80 / F 67–70 mm; patella height 40–45, width 45–50, thickness 20–24 mm; glenoid height 35–39, width 25–29 mm, retroversion 1–7°; humeral head Ø M 43–50 / F 37–45 mm, neck-shaft 135°, retrotorsion 20–30°; bimalleolar width 60–70 mm. Rule in the generator: articular dimensions scale with bone length with a sex multiplier ≈ 1.1.

## 8. Deriving range and answering questions

Per joint and degree of freedom: `θ_max = min(θ_bone, θ_ligament, θ_muscle, θ_soft)`.

1. **Bony contact**: sample poses; signed-distance test between the two bone fields (femoral neck vs acetabular rim and labrum, olecranon vs fossa, spinous processes); ball joints get a swing-twist envelope (Baerlocher & Boulic 2001; R).
2. **Ligaments**: first pose where any bundle reaches `L0 (1 + ε_limit)` along its wrapped path.
3. **Muscles**: muscle-tendon length from the routed centerline; limit where the passive force-length curve (Millard 2013 form; R) reaches the tolerance force; biarticular muscles couple joints (hamstrings limit hip flexion with the knee straight).
4. **Soft tissue**: thigh–abdomen and calf–thigh contact of the skin field ends deep flexion (≈ 160° passive → ≈ 140°; R).
5. **Whole body**: minimize `‖q − q_target‖²` under the per-joint envelopes, coupling rules, foot contact and balance (center of mass in the support polygon when standing); report the reachable pose, the angle reached and the limiting structure by name. "Middle split": maximize total abduction with both feet on the floor; "touch toes": fingertip-to-toe distance under hamstring and lumbar limits with explicit torso-to-leg ratio.

The flexibility card lists each joint's derived range beside the norm, the class, and the standard tests with pass/fail and limiter.

## 9. Record

```json
{ "id": "hip_r", "type": "ball_socket", "side": "r", "parent": "pelvis", "child": "femur_r",
  "center": { "rule": "sphere_fit", "child_feature": "femoral_head", "parent_feature": "acetabulum",
              "check": "harrington2007" },
  "frame": { "parent": "ISB_pelvis", "child": "femur_HJC_to_knee_Z_epicondylar" },
  "coords": [
    { "name": "flexion", "axis": "Z", "norm": [-30, 120], "trained": [-55, 140], "source": "AAOS; Boone1979" },
    { "name": "adduction", "axis": "X", "norm": [-45, 30], "trained": [-90, 35] },
    { "name": "rotation", "axis": "Y", "norm": [-45, 45], "trained": [-80, 60] } ],
  "ligaments": ["iliofemoral", "pubofemoral", "ischiofemoral", "labrum"],
  "muscles_limiting": ["hamstrings", "adductors", "iliopsoas", "gluteus_maximus"],
  "coupling": [ { "if": "flexion > 75", "then": "pelvis_tilt += 0.4 * (flexion - 75)" },
                { "then": "max_abduction += 0.25 * clamp(flexion, 0, 90)" } ],
  "envelope": "swing_twist" }
```

Knee: flexion 0–143 (hyperextension to −5 normal, −10 hypermobile), `tibia_rotation = −10 · smoothstep(20, 0, flexion)` plus internal rotation to ≈ 20° at 120°, posterior femoral rollback 10–15 mm over 0–120° as a spline on the knee joint, ligaments ACL/PCL/MCL/LCL/posterior capsule, limiters rectus femoris (heel to buttock ≈ 130° with the hip extended), hamstrings, calf–thigh contact at 150–160°.

## 10. Verification ledger

Closed in pass 2: CDC tables (11 motions), Rajagopal ranges, SKEL joint table and date, MHR conventions, scapulohumeral and lumbopelvic rhythm values, a hip-center regression. Still open: AAOS and Boone & Azen tables; hip abduction and rotation, shoulder rotation, wrist and spine norms for the general population; Wu 2002/2005 appendices; Bell and Harrington coefficients; White & Panjabi per-segment values; joint-surface regressions (Mahfouz 2012 knee, Pinskerova, Bass); elite split and backbend angles (only the circus straddle score and ballet turnout are measured).

## 11. Joint types and the skeleton's dials (docs/design.md §4.2)

- A joint record may carry `limits`, enforced on top of the derived ranges (`plan/skeleton.py` `dof_transform`, `limited`; the range of motion ends there with the limiter `type:<type>`). Hinge and pivot: `{"dofs": {name: [lo, hi]}}`, every DOF not listed is locked at 0 (the knee and humeroulnar: flexion 0-145, so hyperextension and the free axes are locked; the proximal radioulnar pivot: pronation -80 to 80, 160 degrees in all). Ball (glenohumeral, hip): `{"swing_cone": degrees, "twist": {"dof", "range"}}`, the rotation split into swing and twist about the twist DOF's axis (quaternions), the swing held in the cone and the twist in the range. The cone and twist values are design values, unverified.
- `skeleton.json` carries each joint's `type` and `limits` (`plan/rom.py` `rig_limits`: bounds and locked DOFs, or cone and twist axis, sign and range) and a `ligaments` list: per bundle the joint, the attachment points (posed world mm), `rest_mm` and `slack_mm` (rest length x (1 + strain_rest) x (1 + strain_limit x flex.slack)) for the rig's Limit Distance constraints. The ligaments remain the range limiters.
