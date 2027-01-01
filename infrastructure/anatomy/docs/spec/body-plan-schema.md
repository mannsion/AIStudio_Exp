# Body-plan schema

One schema for every species. A plan is instances of a small grammar plus measurement tables; the generator knows no species. Evidence tags: **F** fetched (research 10), **UNVERIFIED**.

## 1. What the biology dictates

| Observation | Schema consequence | Source |
|---|---|---|
| mammals almost always have 7 cervical vertebrae; birds 8–25; total presacral count is conserved within a clade while the thoracic/lumbar boundary shifts; tails run from 3 (bat) to 49 (pangolin) | the spine is ordered regions with counts and boundaries; the tail count is a free integer | F Wikipedia Vertebral column; eLife 49972 (crocodylians 9 + 15 + 2) |
| vertebral formulae: human 7/12/5/5/4; dog 7/13/7/3/20; cat 7/13/7/3/22; horse 7/18/6/5/15–21; cattle 7/13/6–7/5/18–20; chicken 13–14 cervical, notarium and synsacrum fusions, pygostyle; crocodylian 9/15 dorsal/2 | region records carry `n`, `fuse`, rib pairs, sternal count | F funaab comparative anatomy; Wikipedia Bird anatomy |
| the forelimb chain is homologous across tetrapods (stylopod, zeugopod, autopod); digits reduce (horse 1), fuse (bird carpometacarpus, tarsometatarsus), elongate (bat digits 2–5, pterosaur digit IV) | limb = template with digit list, phalanx counts per digit, fusion groups, elongation ratios | F Wikipedia Homology, Carpometacarpus, Horse anatomy, Bat wing, Pterosaur |
| membranes attach at named points (neck, wrist, fingertip, ankle, tail) | integument `membrane` = patch bounded by an ordered landmark loop | F Wikipedia Patagium |
| bone diameter ∝ M^0.37–0.38, length ∝ M^0.29–0.30 across mammals (between isometry and McMahon); skeletal mass ∝ M^1.1; muscle mass ∝ M^1.0; muscle cross-section ∝ M^0.8; bird wingspan ∝ M^0.34, arm bones ∝ M^0.40–0.45; bird wing loading 0.2–4.1 kg/m² | allometry exponents are plan data with defaults; a flight check flags loading outside the bird envelope | F ar5iv physics/0209031, arxiv physics/0303074, PMC6357743, Wikipedia Wing loading |
| muscle names map by role across species (gluteals, hamstrings, quadriceps, gastrocnemius; knee = stifle, ankle = hock) | muscle recipes bind to homology keys and landmark names, never species bone names | F Wikipedia Dog anatomy |
| Sims 1994 genotype graphs with repeat and mirror; Spore's capability tags on parts; Rigify metarigs | repetition and mirror operators; role tags on parts for behaviour binding | F karlsims.com siggraph94, Hecker 2008 |
| no existing rig format carries homology or growth rules (.osim, MJCF, BVH, USD Skel, Rigify) | AIStudio-owned species file; exporters to .osim, MJCF, USD Skel, glTF skin, Blender armature | F simtk, mujoco docs, openusd |

## 2. Grammar

```
bone_type:   long | short | flat | irregular | vertebra | rib | plate | sesamoid | digit_chain
joint_type:  weld | hinge | pivot | ball | saddle | condyloid | gliding | fused | custom(spline)
muscle_type: fusiform | pennate | sheet | sphincter | multi_head
volume_type: ellipsoid | tube_stations | capsule | fold | sheet
layer_type:  fat | skin | hair | fur | scale | feather | membrane
operator:    mirror(side) | repeat(n, step) | fuse([ids])
```

## 3. Species file

```json
{
  "schema": "aistudio.bodyplan/1",
  "id": "human", "clade": ["mammalia", "primates"],
  "sexes": ["F", "M"],
  "size": { "stature_mm": {"F": [1628, 64], "M": [1756, 68]}, "mass_kg": {"F": [70, 14], "M": [85, 15]} },
  "allometry": { "long_bone_diameter": 0.375, "long_bone_length": 0.30, "muscle_volume": 1.0, "muscle_pcsa": 0.80, "skeletal_mass": 1.1, "skin_thickness": null },
  "axis": { "regions": [ {"id": "cervical", "n": 7}, {"id": "thoracic", "n": 12, "rib_pairs": 12, "sternal": 7},
                         {"id": "lumbar", "n": 5}, {"id": "sacral", "n": 5, "fuse": true}, {"id": "caudal", "n": 4, "fuse": true} ],
            "head": "skull.json", "sternum": "flat_segmented" },
  "limbs": [
    { "id": "fore", "sides": ["L", "R"], "girdle": {"scapula": true, "clavicle": "full"},
      "chain": [ {"role": "stylopod", "bones": ["humerus"]},
                 {"role": "zeugopod", "bones": ["radius", "ulna"]},
                 {"role": "carpus", "bones": ["scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate"]},
                 {"role": "autopod", "digits": [ {"id": "I", "phalanges": 2}, {"id": "II", "phalanges": 3}, {"id": "III", "phalanges": 3}, {"id": "IV", "phalanges": 3}, {"id": "V", "phalanges": 3} ]} ],
      "stance": "plantigrade" },
    { "id": "hind", "sides": ["L", "R"], "girdle": {"pelvis": "fused_sacral"}, "chain": "..." } ],
  "bones": "bones.json", "joints": "joints.json", "ligaments": "ligaments.json",
  "muscles": "muscles.json", "fascia": "fascia.json", "volumes": "volumes.json",
  "fat": "fat.json", "skin": "skin.json", "integument": [ {"layer": "fat"}, {"layer": "skin"} ],
  "cameras": "cameras.json", "dials": "dials.json", "seams": "seams.json"
}
```

Every bone record (`skeleton.md`), joint (`joints.md`), muscle (`muscles.md`), region (`soft-tissue.md`), head part (`head.md`) and pelvic structure (`pelvis-genitalia.md`) is one JSON object keyed by a **homology id** (`humerus`, `shoulder_abductor`, `hip_extensor`, `digit_IV_wing_finger`) and bound to landmark names, never to a mesh.

## 4. Operators

- `mirror`: every record with `sides` is instantiated per side with the frame reflected; symmetry is a build invariant and a test.
- `repeat`: vertebrae, ribs, digits, feather and scale rows from one template record plus a per-index table (proportions per level).
- `fuse`: a list of homology ids merged into one bone field with one frame (sacrum, carpometacarpus, synsacrum, syncarpal).

## 5. Dragon sketch (wyvern plan; what changes against the human file)

```json
{ "id": "dragon_wyvern", "clade": ["reptilia", "novel"],
  "size": { "mass_kg": [400, 80], "wing_span_mm": 10000 },
  "allometry": { "wing_span": 0.34, "wing_arm": 0.40, "wing_loading_check": { "envelope_kg_m2": [0.2, 4.1], "action": "flag" } },
  "axis": { "regions": [ {"id": "cervical", "n": 9}, {"id": "dorsal", "n": 15, "rib_pairs": 15}, {"id": "sacral", "n": 2, "fuse": true}, {"id": "caudal", "n": 40} ] },
  "limbs": [
    { "id": "fore_wing", "girdle": {"scapula": true, "clavicle": "furcula"},
      "chain": [ {"role": "stylopod", "bones": ["humerus"], "crest": "deltopectoral_large", "hollow": true},
                 {"role": "zeugopod", "bones": ["radius", "ulna"], "len_ratio_to_humerus": 1.4},
                 {"role": "carpus", "extra": ["pteroid"], "fuse": ["syncarpal"]},
                 {"role": "autopod", "digits": [ {"id": "I", "phalanges": 2, "claw": true}, {"id": "II", "phalanges": 3, "claw": true}, {"id": "III", "phalanges": 3, "claw": true},
                                                 {"id": "IV", "mc_len_ratio": 1.2, "phalanges": 4, "role": "wing_finger"} ]} ],
      "ground_pose": "knuckle_fold" },
    { "id": "hind", "girdle": {"pelvis": "fused_sacral"}, "stance": "digitigrade", "chain": "..." } ],
  "integument": [ {"layer": "membrane", "kind": "brachiopatagium", "boundary": ["digit_IV.tip", "digit_IV.base", "body.flank", "hind.ankle"]},
                  {"layer": "membrane", "kind": "propatagium", "boundary": ["pteroid.tip", "wrist", "shoulder"]},
                  {"layer": "scale", "pattern": "overlap_rows", "osteoderm": true} ],
  "muscles": [ {"id": "flight_depressor", "homology": "shoulder_adductor_pectoral", "origin": ["sternum.keel", "furcula"], "insertion": ["humerus.deltopectoral_crest"]} ] }
```

A six-limbed dragon adds a third limb pair with `"homology": "novel"` and its own girdle on a dorsal region; muscle recipes on novel limbs fall back to generic flexor/extensor pairs because no homologous data exist. The flight check reproduces the pterosaur mass debate: a 10 m span at 400 kg flags as soaring-only (Quetzalcoatlus estimates 150–250 kg, F Wikipedia).

## 6. Exports

Species file → OpenSim `.osim` (bodies, joints, muscles with path points from landmarks), MuJoCo MJCF (sites, spatial tendons, muscle actuators), USD Skel and glTF skin, Blender armature. Exporters are compile steps; nothing is authored in those formats.

## 7. Validation

`plan_validate` asserts: every record has a homology id, frame and sources; counts match the regions and limbs; mirrored records are symmetric; every numeric field has `mean, sd, source` or an `unverified: true` flag; the unverified ledger is emitted as a report; allometry exponents are inside the sourced ranges unless overridden with a note.

## 8. Ledger

Skin thickness exponent; muscle mass fraction as a number; lizard and crocodile caudal counts; bat wing loading and bone ratios (only qualitative); Spore's skin method; horse and mouse musculoskeletal models.
