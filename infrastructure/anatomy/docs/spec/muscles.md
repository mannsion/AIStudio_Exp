# Muscles, tendons and fascia

Muscles are recipes: attachment regions on bone landmarks, a routed centerline, a belly profile, tendons, fiber architecture, a volume law and an activation model. Evidence tags: **F** fetched, **R** recalled pending verification, **UNVERIFIED**.

## 1. Sources

| Source | Content | License | Role |
|---|---|---|---|
| Handsfield 2014 (J Biomech 47:631) | 35 lower-limb muscle volumes, 24 subjects, MRI; total volume ∝ height × mass R² 0.92; per-muscle fraction of total median R² 0.66 | paper | volume law | F |
| Ward 2009 (CORR 467:1074) | architecture of 27 lower-limb muscles, 21 limbs: mass, fiber length (sarcomere-normalized), pennation, PCSA | paper PDF | fiber architecture table | F muscle.ucsd.edu |
| Rajagopal 2016 (IEEE TBME 63:2068) | 80 Hill muscle-tendon units lower limb (40 per leg), 17 upper-body torque actuators, 37 DOF, 22 bodies; `.osim` path points in bone frames | SimTK "MIT Use Agreement"; the opensim-models GitHub repo carries no licence file | attachment and via-point geometry as landmark-relative data | F simtk full_body, PMC5507211 |
| Holzbaur 2005 / MoBL-ARMS (Saul 2015); Hamner 2010 | upper-limb and full-body OpenSim models (≈ 50 upper-limb compartments; ≈ 92 MTUs) | UNVERIFIED | upper-limb attachments | R |
| TLEM 2.0 (Carbone 2015) | one male cadaver, 55 actuators / 169 elements, 12 ligaments, attachment **areas** as contours | non-commercial (TLEMsafe) | design-time reference for attachment patch shapes | F PMC6141086 |
| Holzbaur 2007; Lieber & Friden; Klein Breteler | upper-limb volumes; architecture; shoulder | papers | verification pass | R |

Attachment data everywhere are points or polylines in bone frames; only TLEM has areas and only for one man. The plan stores attachments as **patches** on landmark-anchored bone surface regions (center landmark, extent along two bone-frame axes), registered to our procedural bones by landmarks, so a bone-length change moves them proportionally (the OpenSim scaling rule, F opensimconfluence).

## 2. Inventory

About 600 skeletal muscles by the usual count (640–650 named; heads and slips counted differently; palmaris longus absent in ≈ 15 %; R). The plan models the ≈ 100 surface-forming muscles explicitly and the deep ones as grouped volumes where they shape the surface:

| Region | Explicit muscles |
|---|---|
| neck | sternocleidomastoid, platysma (sheet), splenius, upper trapezius |
| back | trapezius (upper, middle, lower), rhomboids, latissimus dorsi, teres major and minor, infraspinatus, erector spinae (iliocostalis, longissimus, spinalis as three columns), thoracolumbar fascia (sheet) |
| shoulder | deltoid (anterior, lateral, posterior), supraspinatus (deep) |
| chest | pectoralis major (clavicular, sternal, abdominal), pectoralis minor (deep), serratus anterior |
| abdomen | rectus abdominis (segments by tendinous intersections), external and internal oblique, transversus (deep), linea alba (cord) |
| deep postural bed | transversus abdominis, multifidus, rotatores (thoracic slips), external and internal intercostals (two spaces stand for the wall); layer 1, under every superficial muscle |
| arm | biceps (long, short), brachialis, coracobrachialis, triceps (long, lateral, medial) |
| forearm | brachioradialis, pronator teres, flexor carpi radialis and ulnaris, palmaris longus (optional), flexor digitorum superficialis, extensor carpi radialis longus and brevis, extensor digitorum, extensor carpi ulnaris, anconeus, abductor and extensor pollicis |
| hip | gluteus maximus, medius, minimus (deep), tensor fasciae latae, iliotibial band (sheet), piriformis (deep) |
| thigh | rectus femoris, vastus lateralis, medialis, intermedius (deep), sartorius, iliopsoas (deep), adductor longus, magnus, brevis, pectineus, gracilis, biceps femoris (long, short), semitendinosus, semimembranosus |
| leg | gastrocnemius (medial, lateral), soleus, plantaris, tibialis anterior, extensor digitorum longus, peroneus longus and brevis, tibialis posterior and deep flexors (grouped) |
| hands and feet | thenar, hypothenar, interossei and plantar pads as grouped volumes |
| face and masticatory | `head.md` §4 |
| pelvic floor and perineum | `pelvis-genitalia.md` §2 |

## 3. Architecture (Ward 2009, 21 fixed lower limbs, 9 M / 12 F, mean age 83, height 168 cm; F PMC2650051; mean (SD); Lf sarcomere-normalized)

| Muscle | mass g | muscle length cm | Lf cm | pennation ° | PCSA cm² |
|---|---|---|---|---|---|
| psoas | 97.7 (33.6) | 24.3 | 11.69 (1.66) | 10.6 | 7.7 |
| iliacus | 113.7 (37.0) | 20.6 | 10.66 (1.86) | 14.3 | 9.9 |
| gluteus maximus | 547.2 (162.2) | 27.0 | 15.69 (2.57) | 21.9 | 33.4 |
| gluteus medius | 273.5 (76.9) | 20.0 | 7.33 (1.57) | 20.5 | 33.8 |
| sartorius | 78.5 (31.1) | 44.8 | 40.30 (4.63) | 1.3 | 1.9 |
| rectus femoris | 110.6 (43.3) | 36.3 | 7.59 (1.28) | 13.9 | 13.5 |
| vastus lateralis | 375.9 (137.2) | 27.3 | 9.94 (1.76) | 18.4 | 35.1 |
| vastus intermedius | 171.9 (72.9) | 41.2 | 9.93 (2.03) | 4.5 | 16.7 |
| vastus medialis | 239.4 (94.8) | 43.9 | 9.68 (2.30) | 29.6 | 20.6 |
| gracilis | 52.5 (16.7) | 28.7 | 22.78 (4.38) | 8.2 | 2.2 |
| adductor longus | 74.7 (28.4) | 21.8 | 10.82 (2.02) | 7.1 | 6.5 |
| adductor brevis | 54.6 (24.8) | 15.4 | 10.31 (1.42) | 6.1 | 5.0 |
| adductor magnus | 324.7 (127.8) | 37.9 | 14.44 (2.74) | 15.5 | 20.5 |
| biceps femoris long / short | 113.4 / 59.8 | 34.7 / 22.4 | 9.76 / 11.03 | 11.6 / 12.3 | 11.3 / 5.1 |
| semitendinosus | 99.7 (37.8) | 29.7 | 19.30 (4.12) | 12.9 | 4.8 |
| semimembranosus | 134.3 (57.6) | 29.3 | 6.90 (1.83) | 15.1 | 18.4 |
| tibialis anterior | 80.1 (26.6) | 26.0 | 6.83 (0.79) | 9.6 | 10.9 |
| extensor hallucis / digitorum longus | 20.9 / 41.0 | 24.3 / 29.0 | 7.48 / 6.93 | 9.4 / 10.8 | 2.7 / 5.6 |
| peroneus longus / brevis | 57.7 / 24.2 | 27.1 / 23.8 | 5.08 / 4.54 | 14.1 / 11.5 | 10.4 / 4.9 |
| gastrocnemius medial / lateral | 113.5 / 62.2 | 26.9 / 22.4 | 5.10 / 5.88 | 9.9 / 12.0 | 21.1 / 9.7 |
| soleus | 275.8 (98.5) | 40.5 | 4.40 (0.99) | 28.3 | 51.8 |
| flexor hallucis / digitorum longus | 38.9 / 20.3 | 26.9 / 27.3 | 5.27 / 4.46 | 16.9 / 13.6 | 6.9 / 4.4 |
| tibialis posterior | 58.4 (19.2) | 31.0 | 3.78 (0.49) | 13.7 | 14.4 |

Muscle density 1.056 g/cm³. Strongest by PCSA: soleus, gluteus medius, vastus lateralis; longest excursion: sartorius, gracilis, semitendinosus. The pass-1 recalled masses were wrong and are replaced.

Rajagopal 2016 model parameters (75 kg, 170 cm reference; specific tension 60 N/cm²; F PMC5507211 Table II) give force and fiber length per unit; volumes derived as F · Lf / 60 (D): soleus 6,195 N → 454 cm³; vastus lateralis 5,149 → 850; gastrocnemius medial 3,116 → 265; vastus medialis 2,748 → 444; semimembranosus 2,201 → 253; rectus femoris 2,192 → 278; psoas 1,427 → 278; gluteus maximus three parts 984 / 1,406 / 948 → 873 total; gluteus medius three parts → 332; biceps femoris long / short 1,313 / 557 → 214 / 102; adductor magnus four parts → 573. All 40 units per leg ≈ 7,088 cm³ (D). Handsfield's measured per-muscle volumes and Holzbaur 2007 upper-limb volumes stay UNVERIFIED (paywalled); the derived volumes are the placeholders until phase 0 obtains them.

## 4. Volume, size, tone, definition

- Volume law: `V_total = a · (stature × mass) ` (Handsfield, F); `V_muscle = f_muscle · V_total · hypertrophy_group`, fractions from Handsfield (lower limb) and Holzbaur (upper limb, R). Species: `V ∝ M^1.0`, `PCSA ∝ M^0.8` (F research 10).
- Hypertrophy dial 0.8–1.6 per group (untrained → bodybuilder CSA ≈ ×1.3–1.6; R).
- Activation at constant volume: shortening by `s` scales belly radius by `1/√(1−s)`; resting tone ≈ 3 % activation; a 15 % shortening gives ≈ 8 % more radius (R, geometry).
- Definition is a fat-layer property: separations show where subcutaneous fat is under ≈ 6–10 mm (R); the muscle layer only needs correct relief.
- Sex: women ≈ 60–70 % of male upper-body and 70–80 % of lower-body muscle mass; skeletal muscle ≈ 38 % body mass M / 31 % F (R).

## 5. Geometry

Representation: a skeleton-driven tube with a prescribed radius profile along the centerline (SCALe-invariant integral surfaces; `geometry.md` §1), fiber direction field along the tube, tendons as thin stiff tubes, sheets (platysma, thoracolumbar fascia, ITB, linea alba) as thickness-over-surface fields. Routing: origin patch center → via points (wrap around deeper bone and muscle fields) → insertion patch center, with the belly's maximum cross-section position and taper exponents from the recipe. Layer order resolves overlap: a superficial muscle sits on the union of the deeper ones.

Representations surveyed (R): tet FEM with fiber fields (Lee/Sifakis/Terzopoulos 2009, Teran 2005), VIPER volume-preserving rods (Angles 2019; 26k DOF at 140 Hz, F), EMU (Modi 2021), capsule chains (Maya Muscle, Houdini). The tube field is the generation representation; the simulation layer tetrahedralizes it (`simulation.md`).

### Belly law, volume groups, preservation, grooves (`plan/muscles.py`)

- **Belly law**: a head with `belly.k` follows r(s) = r_max·(1 − |2s − 1|^k)^½ over its belly (k ≈ 2–3, symmetric, `belly_shape`), held at 0.2·r_max over the last 15 % where it meets the tendon (UNVERIFIED shape law, design §5). The volume solve fixes r_max so the belly integrates to the muscle's volume (mass / 1.056 g/cm³ × dials); the deltoid heads use it (k 2.5), the rest keep the `max_pos`/`taper` bump. The physiological radius `r_max_pcsa` (PCSA = V·cos θ / L_fibre, a circle of that area) is derived from the architecture and stored as `Muscle.architecture["pcsa_cm2"]` when a record gives a fibre length but no PCSA. Aponeurosis sheets and a fibre field between them (Blemker & Delp 2005) are not built: `Muscle.fibers` carries the tangent tilted by the pennation, the whole fibre architecture the shape needs.
- **Volume groups**: `muscle_groups(plan)` maps a finer group (deltoid, pectoral, scapular, arm_flexors, arm_extensors, forearm, back, neck, abdominal_wall, thoracic_wall, gluteal, hip_flexors, quadriceps, hamstrings, adductors, calf, shin; `VOLUME_GROUPS`, a record's `volume_group` overrides, else its coarse `group`) to its muscle ids. `build_muscles(..., group_scale={group: scalar})` multiplies the target volume of the group's muscles, a torch scalar keeping the gradient, so the inverse fit grows and shrinks whole groups.
- **Posed volume**: `preserved_radius(R₀, L₀, L) = R₀·√(L₀/L)`: a 20 % shortening raises the radius by √1.25.
- **Grooves** (`grooves(plan, res, skel, muscles)`; `{id, points (n, 3) world mm, width_mm, depth_mm}`, depths scale with the stature ratio): clefts between neighbouring same-side superficial muscles (surfaces within 4 mm; 3 mm wide, 3 mm deep), the deltoid septa (3 × 4 mm, UNVERIFIED), the linea alba (the gap between the recti clamped to 10–20 mm, 3 mm deep), the rectus inscriptions (a transverse line, 4 mm wide, 3 mm deep: the spec's 2–4 mm, UNVERIFIED), the thoracolumbar fascia edge (the lateral border of iliocostalis, 6 × 5 mm; spec 3–8 mm, UNVERIFIED). The fascia stage carves them.
- New records are design estimates: rotatores 30 g (M), intercostales externi 70 g and interni 55 g (M), F at 0.64 (§4); UNVERIFIED, ledger below.

## 6. Recipe examples (adult male means, R)

| Field | biceps brachii | gluteus maximus | rectus abdominis | gastrocnemius medialis |
|---|---|---|---|---|
| origin | supraglenoid tubercle (long), coracoid (short) | sacrum, coccyx, posterior ilium | pubic crest and symphysis | medial femoral condyle |
| insertion | radial tuberosity + bicipital aponeurosis | gluteal tuberosity 25 %, ITB 75 % | ribs 5–7, xiphoid | calcaneus via Achilles |
| belly length | 22 cm | 20 cm span | 30 cm in 3–4 segments | 20 cm |
| max radius | 3.0 cm relaxed | 6 cm thickness | 3 cm half-width | 3.5 cm |
| max at | 0.5 | 0.5 | per segment | 0.35 |
| tendon | 8 cm distal | short | intersections | Achilles 15 cm |
| fibers | parallel | oblique down-out | longitudinal | pennate ≈ 10° |
| layer | superficial | superficial | superficial | superficial |

## 7. Fascia and tendons that pin skin

Iliotibial band (flat lateral thigh), Achilles (≈ 15 cm, narrows the ankle), linea alba and the tendinous intersections (abdominal grid), thoracolumbar fascia (low-back dimples), patellar tendon (5–6 cm). They are zero-thickness sheets or cords in `fascia.json` that clamp the fat field so bulges cannot push through (R anatomy).

## 8. Record

```json
{ "id": "biceps_brachii", "homology": "elbow_flexor_biarticular", "type": "multi_head", "layer": 3,
  "heads": [ { "id": "long", "origin": { "bone": "scapula", "landmark": "supraglenoid_tubercle", "extent_mm": [8, 6] },
               "insertion": { "bone": "radius", "landmark": "radial_tuberosity", "extent_mm": [10, 8] },
               "via": ["humerus.bicipital_groove"], "wraps": ["humeral_head", "brachialis"],
               "belly": { "length_frac": 0.7, "max_pos": 0.5, "r_max_mm": 30, "taper": [1.5, 1.2] },
               "tendon_mm": { "prox": 0, "dist": 80 } },
             { "id": "short", "origin": { "bone": "scapula", "landmark": "coracoid" }, "...": "..." } ],
  "fibers": { "arrangement": "parallel", "pennation_deg": 0 },
  "architecture": { "pcsa_cm2": null, "fiber_length_cm": null, "src": "Holzbaur2007 (verification pass)" },
  "volume": { "fraction_of_total": null, "group": "arms" },
  "activation": { "rest": 0.03, "bulge": "constant_volume" },
  "limits": { "max_length_factor": 1.25 } }
```

## 9. Ledger

Closed in pass 2: Ward full table; Rajagopal licence, parameters and ranges. Still open: Handsfield per-muscle volumes; Holzbaur 2007 volumes; upper-limb and trunk attachment geometry (MoBL-ARMS, Hamner); hypertrophy ranges from a sourced study; definition threshold; sex mass fractions; recipe belly dimensions in §6 (R). Rotatores and intercostal masses; groove widths and depths. Phase 0 extracts attachment landmark offsets from the OpenSim models into the plan's bone frames, with a per-source note.
