# Skeleton as data

Every bone is a grammar instance sized by measurements with provenance. Evidence tags: **F** fetched source (research passes 01 and 12), **D** derived arithmetic on fetched numbers, **R** recalled standard literature still awaiting a fetched table, **UNVERIFIED**. Pelvic diameters by sex are in `pelvis-genitalia.md` §1; skull measures in `head.md` §1.

## 1. Sources and what may ship

| Source | Content | License / access | Role |
|---|---|---|---|
| ANSUR II (2010–12) | 93 measures, 1,986 women, 4,082 men; CSVs; report NATICK/TR-15/007 | public (US Army) | shipped distributions (§4) | F openlab.psu.edu/ansur2 |
| Winter (Drillis & Contini 1966; Dempster) | segment fractions of stature; segment mass, center and radius of gyration | published tables | shipped scaling laws (§4) | F Winter ch. 4 PDF |
| Plagenhoef 1983 | segment weights and lengths for a standard man (81 kg, 180 cm) and woman (61.3 kg, 170 cm), 135 subjects | paper | sex-split segment masses | F bionumbers PDF |
| de Leva 1996 | adjusted Zatsiorsky–Seluyanov inertial parameters | paper (lower-limb excerpt fetched) | mass fractions by sex | F PMC9602786 |
| Trotter & Gleser 1952/58 | stature from long-bone length (white male table fetched) | paper | scaling law | F PMC10265954 |
| TotalSegmentator v2 | 1,228 CTs, 117 structures | CC BY 4.0 | design-time per-bone shape statistics | F zenodo 10047292 |
| VerSe (374 CTs, CC BY-SA 4.0), CTSpine1K (1,005 CTs, CC BY-NC-SA) | labeled spine CT | share-alike / non-commercial | design-time vertebra statistics | F github anjany/verse, MIRACLE-Center |
| Japanese cadaver CT (PMC9902306), Croatian skeletal samples (PMC5470124), Milan collection (PMC12808299), Busscher 2010 (PMC2900026), lumbar meta-analysis (PMC11624215) | bone means by sex, vertebral dimensions | papers | §5–§6 | F |
| Goldman Osteometric Data Set, Howells craniometrics, Forensic Anthropology Data Bank | thousands of individuals | public / by request (UTK pages unreachable in this pass) | ledger | UNVERIFIED |
| BodyParts3D (CC BY-SA 2.1 JP), Z-Anatomy (CC BY-SA 4.0, NC parts), OpenSim geometry (repo has no licence file; models under SimTK's "MIT Use Agreement"), SKEL / OSSO / SMPL (MPI non-commercial), MHR (Apache 2.0, 127 joints) | reference meshes and learned skeletons | mixed | design-time reference only, never shipped as geometry | F |

## 2. Inventory (206 adult bones)

| Group | Count | Class | Shapes the skin |
|---|---|---|---|
| cranium 8 + face 14 | 22 | plate / irregular | frontal, zygomatic, mandible, nasal, occiput, mastoid |
| hyoid | 1 | irregular | no (landmark) |
| ossicles | 6 | irregular | no (fixed table) |
| vertebrae (C7 T12 L5, sacrum, coccyx) | 26 | vertebra | C7 and thoracolumbar spinous processes |
| ribs | 24 | rib | lower and lateral ribs |
| sternum | 1 | plate | manubrium, jugular notch, xiphoid |
| clavicle, scapula | 2 + 2 | long / plate | both |
| humerus, radius, ulna | 6 | long | epicondyles, olecranon, styloids |
| carpals | 16 | short | wrist outline |
| metacarpals, hand phalanges | 10 + 28 | digit chain | dorsal hand |
| hip bones | 2 | irregular | iliac crest, ASIS, PSIS, ischial tuberosity |
| femur | 2 | long | greater trochanter |
| patella | 2 | sesamoid | yes |
| tibia, fibula | 4 | long | tibial crest and tuberosity, fibular head, malleoli |
| tarsals | 14 | short | calcaneus, navicular |
| metatarsals, foot phalanges | 10 + 28 | digit chain | dorsal foot, toes |

Axial 80, appendicular 126 (upper 64 incl. girdle, lower 62 incl. hip bones). Hand and foot sesamoids are extra records.

## 3. Measurements per class

| Class | Fields (osteometric definitions: Martin & Saller; Buikstra & Ubelaker 1994; Howells 1973) |
|---|---|
| long | max length, physiological length, AP and ML shaft diameters at 20/50/80 %, cortical thickness, sagittal and coronal bow, torsion (femoral anteversion, humeral retroversion, tibial torsion), epiphysis breadth and depth, articular sizes, landmarks |
| plate | principal-axis bounds, thickness control points, border splines, landmarks |
| vertebra | anterior/central/posterior body height, end-plate width and depth, canal width and depth, pedicle width and height, process lengths and angles, facet orientation, disc height to the next level |
| rib | chord, arc, twist profile, costal cartilage length, cross-section |
| irregular | per-bone primitive cluster with measurements |
| sesamoid | height, breadth, thickness, facet widths |
| digit chain | metacarpal/metatarsal and phalanx lengths as fractions of hand/foot length, widths, nail-bed landmark |

## 4. Stature, segments, masses

### 4.1 ANSUR II means (SD), cm; F n 1,986, M n 4,082 (F TR-15/007)

| Measure | F | M | fraction of stature F / M (D) |
|---|---|---|---|
| stature | 162.85 (6.42) | 175.62 (6.86) | 1 |
| weight kg | 67.76 (10.98) | 85.52 (14.22) | |
| acromial height | 133.51 (5.81) | 144.07 (6.33) | 0.820 / 0.820 |
| chest height | 117.16 (5.55) | 129.11 (5.70) | 0.719 / 0.735 |
| waist height (omphalion) | 98.01 (5.00) | 105.65 (5.22) | 0.602 / 0.602 |
| trochanterion height | 84.54 (4.47) | 90.09 (4.92) | 0.519 / 0.513 |
| crotch height | 78.23 (4.46) | 84.59 (4.65) | 0.480 / 0.482 |
| lateral femoral epicondyle height | 46.59 (2.71) | 49.17 (2.66) | 0.286 / 0.280 |
| tibial height | 43.78 (2.50) | 46.82 (2.66) | 0.269 / 0.267 |
| lateral malleolus height | 6.27 (0.51) | 7.29 (0.57) | 0.039 / 0.042 |
| sitting height | 85.66 (3.31) | 91.83 (3.57) | 0.526 / 0.523 |
| span | 166.03 (8.30) | 181.42 (8.46) | 1.020 / 1.033 |
| biacromial breadth | 36.53 (1.83) | 41.57 (1.92) | 0.224 / 0.237 |
| chest circumference | 94.69 (8.27) | 105.87 (8.74) | |
| waist circumference | 86.09 (9.99) | 94.06 (11.17) | |
| bicristal breadth | 27.33 (2.23) | 27.54 (1.75) | 0.168 / 0.157 |
| hip breadth standing | 35.38 (2.67) | 34.57 (2.42) | 0.217 / 0.197 |
| buttock circumference | 102.12 (7.59) | 101.95 (7.67) | |
| biceps circumference flexed | 30.56 (3.08) | 35.81 (3.46) | |
| acromion–radiale (upper arm) | 31.12 (1.72) | 33.52 (1.75) | 0.191 / 0.191 |
| radiale–stylion (forearm) | 24.13 (1.52) | 26.79 (1.54) | 0.148 / 0.153 |
| hand length | 18.11 (1.01) | 19.33 (0.99) | 0.111 / 0.110 |
| foot length | 24.63 (1.24) | 27.12 (1.31) | 0.151 / 0.154 |
| head length | 18.98 (0.74) | 19.95 (0.70) | 0.117 / 0.114 |
| bizygomatic breadth | 13.38 (0.56) | 14.26 (0.62) | 0.082 / 0.081 |
| chest breadth / depth | 26.93 / 24.74 | 28.94 / 25.38 | |
| tenth rib height | 105.63 (5.00) | 112.07 (5.36) | |

Derived ratios (D): palm / hand length 0.600 F, 0.603 M; hand breadth / hand length 0.432 / 0.457; ball-of-foot / foot length 0.74; foot breadth / foot length 0.376; finger length 7.24 cm F, 7.68 M.

### 4.2 Segment fractions of stature (Drillis & Contini in Winter Fig. 4.1; F, image read)

Head 0.130, upper arm 0.186, forearm 0.146, hand 0.108, shoulder width 0.259, chest width 0.174, hip width 0.191, foot length 0.152 / breadth 0.055, arm length 0.520; heights above floor: shoulder 0.818, hip joint 0.530, knee 0.285, ankle 0.039; thigh 0.245 and shank 0.246 (D). ANSUR agrees to within 0.01 on every shared quantity (acromial 0.820, knee 0.280–0.286, malleolus 0.039–0.042, hand 0.110, foot 0.151–0.154).

### 4.3 Segment masses (Dempster in Winter Table 4.1; F; fraction of body mass, center of mass from proximal end, density)

| Segment | mass | COM prox | density |
|---|---|---|---|
| hand | 0.006 | 0.506 | 1.16 |
| forearm | 0.016 | 0.430 | 1.13 |
| upper arm | 0.028 | 0.436 | 1.07 |
| foot | 0.0145 | 0.50 | 1.10 |
| shank | 0.0465 | 0.433 | 1.09 |
| thigh | 0.100 | 0.433 | 1.05 |
| head and neck | 0.081 | 1.000 | 1.11 |
| thorax | 0.216 | 0.82 | 0.92 |
| head, arms, trunk | 0.678 | 0.626 | — |

By sex (Plagenhoef 1983; F): standard man 81 kg / 180 cm, woman 61.3 kg / 170 cm; thigh 8,505 / 7,202 g, 41.8 / 42.3 cm; shank 3,848 / 3,279 g, 44.5 / 42.5 cm; foot 1,154 / 812 g; upper arm 2,633 / 1,777 g, 31.0 / 29.4 cm; forearm 1,519 / 965 g, 28.3 / 27.2 cm; hand 526 / 306 g; pelvis 11,065 / 9,782 g; abdomen 10,578 / 7,502 g; thorax 16,281 / 10,432 g; head and neck 6,695 / 5,063 g. de Leva (F excerpt): thigh 0.1478 F / 0.1416 M, shank 0.0481 / 0.0433, foot 0.0129 / 0.0137 of body mass.

### 4.4 Stature from bone length (Trotter & Gleser, white male; F PMC10265954; stature cm = a · L cm + b)

| Bone | 1952 | 1958 |
|---|---|---|
| humerus | 3.08 L + 70.45 | 2.89 L + 78.10 |
| radius | 3.78 L + 79.01 | 3.79 L + 79.42 |
| ulna | 3.70 L + 74.05 | 3.76 L + 75.55 |
| femur | 2.38 L + 61.41 | 2.32 L + 65.53 |
| tibia | 2.52 L + 78.62 | 2.42 L + 81.93 |
| fibula | 2.68 L + 71.78 | 2.60 L + 75.50 |
| femur + tibia | 1.30 L + 63.29 | 1.26 L + 67.09 |

Female and non-white equations UNVERIFIED (the female femur "2.47 L + 54.10" of pass 1 is not confirmed). Verified alternatives: Japanese CT femur, females 2.434 L + 57.80 (SEE 3.46), males 2.686 L + 51.30 (F PMC9902306).

## 5. Bone means by sex (F unless marked)

| Measure | F | M | Source |
|---|---|---|---|
| femur max length | 406.9 (21.0) mm | 447.9 (21.1) | Japanese cadavers n 150 + 150, PMC9902306 |
| femoral head Ø | 42.9 (3.1) | 48.9 (3.4) | Croatian samples, PMC5470124 |
| ulna max length | 250.2 (14.5) | 272.2 (15.6) | same |
| clavicle max length | 139.0 | 154.0 | Milan collection n 200 + 200, PMC12808299 |
| scapula height | 138.0 | 159.8 | same |
| femoral anteversion / neck-shaft at 18 y | 8.8 (8.6)° / 132.1 (5.2)° | — | same (growth series) |
| ASIS width / PSIS width / pelvic depth at 18 y | 21.8 (2.2) / 9.2 (0.9) / 14.2 (0.9) cm | — | same |
| bicondylar breadth, tibia, humerus and radius lengths, humeral head Ø, scapula breadth | UNVERIFIED (R: bicondylar F 75 / M 83 mm; humeral head F 37–45 / M 43–50) | | ledger |

Phase 0 fills the UNVERIFIED cells from TotalSegmentator statistics (per-bone length, diameters, curvature, torsion by sex) with the method recorded beside each number.

## 6. Spine

### 6.1 Vertebral body and disc heights by level (Busscher 2010, 6 male cadavers, mean 72 y, 182 cm; F PMC2900026; mm, anterior / posterior body height, disc)

C3 14.2 / 15.1 / 6.1; C4 14.5 / 14.6 / 5.8; C5 13.4 / 14.2 / 4.5; C6 14.0 / 13.9 / 4.4; C7 15.7 / 15.9 / 4.7; T1 17.3 / 18.8 / 5.0; T2 17.9 / 19.1 / 4.5; T3 19.3 / 19.6 / 4.7; T4 19.9 / 20.6 / 4.7; T5 19.1 / 21.0 / 4.8; T6 19.1 / 21.7 / 5.3; T7 19.8 / 22.4 / 5.2; T8 20.1 / 22.7 / 4.9; T9 21.4 / 23.7 / 4.8; T10 23.3 / 25.3 / 5.9; T11 24.2 / 27.1 / 6.1; T12 25.6 / 28.5 / 9.3; L1 25.5 / 28.5 / 10.3; L2 27.3 / 29.8 / 11.5; L3 28.7 / 29.8 / 11.8; L4 27.8 / 28.0 / 12.7; L5 29.5 / 24.9 / 8.8.

### 6.2 Lumbar dimensions, pooled 18 studies, 1,481 individuals (F PMC11624215; mm)

| | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| body height anterior / posterior | 24.5 / 26.6 | 25.8 / 27.0 | 26.8 / 26.7 | 26.9 / 25.8 | 27.4 / 24.1 |
| end-plate depth upper / lower | 31.0 / 32.3 | 32.1 / 32.9 | 33.2 / 33.8 | 33.8 / 34.1 | 34.1 / 33.2 |
| end-plate width upper / lower | 41.1 / 44.0 | 43.0 / 46.1 | 44.8 / 49.1 | 47.5 / 50.6 | 48.8 / 49.8 |
| canal width / depth | 22.0 / 16.0 | 22.2 / 15.1 | 22.6 / 14.7 | 23.2 / 15.1 | 26.5 / 15.7 |
| pedicle width / height | 7.5 / 15.4 | 8.2 / 14.9 | 9.7 / 14.5 | 11.5 / 14.2 | 14.6 / 14.7 |

Thoracic (100 Indian cadaver columns; F PMC3047895): anterior body height T1 14.9 → T12 22.2 mm, posterior 15.9 → 29.7; superior end-plate width 24.8 (T4) → 36.5 (T12); canal AP 13.8 → 15.9; pedicle width 4.2 (T5) → 7.9 (T12). Sex: L5 anterior height M 28.5 (2.6) / F 26.5 (1.6) mm (F PMC6381755).

### 6.3 Curvature (degrees; F)

| Parameter | value | population |
|---|---|---|
| pelvic incidence / tilt / sacral slope | 51.0 (11.7) / 13.0 (7.1) / 38.1 (9.7) | 250 asymptomatic adults > 50, PMC12499943 |
| lumbar lordosis / thoracic kyphosis | 54.9 (13.7) / 30.0 (9.7) | same |
| TK / LL / PI / PT / SS / CL | 34.4 / 50.3 / 49.5 / 15.1 / 34.4 / 10.4 | 623 Beijing volunteers, PMC12400100 |
| C2–C7 lordosis all / M / F | 17.5 (14.8) / 15.8 (15.1) / 19.6 (13.5) | 632 asymptomatic adults, PMC13486182 |
| lumbar lordosis young adults F / M | 59.0 (6.9) / 52.5 (8.3) | 100 aged 18–25, PMC10538639 |

The pass-1 "cervical lordosis 20–40°" is replaced by the measured 10–20° means with wide spread. Rib cage linear dimensions: UNVERIFIED (only morphometric centroid sizes found); ANSUR chest breadth/depth and tenth-rib height (§4.1) and Plagenhoef thorax length bound the cage.

## 7. Hands and feet

Verified anchors: ANSUR hand and foot lengths and the derived ratios (§4.1); living walkers foot 271 (14.7) M / 248 (13.6) F mm, shank 433 / 396, thigh 427 / 391 (F PMC5305206). Per-phalanx, metacarpal and metatarsal ratios and arch heights: UNVERIFIED (Buryanov & Kotiuk unreachable); phase 0 measures them from TotalSegmentator hands and feet.

## 8. Allometry (plan defaults, F research 10)

Long-bone diameter ∝ M^0.375, length ∝ M^0.30, skeletal mass ∝ M^1.1. For a human they act only through the mass dial around the measured means; for other species they size the bones.

## 9. Bone record

```json
{ "id": "femur", "side": ["L", "R"], "class": "long", "region": "hind.stylopod",
  "joints": ["hip", "knee"], "frame": "HJC_to_knee_center_Z_epicondylar",
  "scale_ref": { "dim": "max_length",
                 "stature": { "M": { "eq": "2.38*L+614", "src": "TrotterGleser1952 white male (F)" },
                              "F": { "eq": "2.434*L+578", "src": "Japanese CT PMC9902306 (F)" } } },
  "dims": { "max_length": { "F": [406.9, 21.0], "M": [447.9, 21.1], "src": "PMC9902306", "def": "Martin1" },
            "head_diameter": { "F": [42.9, 3.1], "M": [48.9, 3.4], "src": "PMC5470124" },
            "bicondylar_breadth": { "F": [75, 4], "M": [83, 4], "unverified": true },
            "midshaft_ap": { "F": [26, 2], "M": [29, 2], "unverified": true }, "midshaft_ml": { "F": [25, 2], "M": [28, 2], "unverified": true },
            "neck_shaft_deg": { "both": [132.1, 5.2], "src": "PMC12808299 at 18 y" }, "anteversion_deg": { "both": [8.8, 8.6], "src": "PMC12808299 at 18 y" } },
  "sections": [ { "t": 0.2, "ap": 1.05, "ml": 1.0, "cortical": 0.25 }, { "t": 0.5, "ap": 1.0, "ml": 1.0, "cortical": 0.3 }, { "t": 0.8, "ap": 1.1, "ml": 1.2, "cortical": 0.2 } ],
  "curvature": { "sagittal_bow_mm": [12, 4], "unverified": true }, "torsion": "anteversion_deg",
  "landmarks": { "head_center": "...", "greater_trochanter": { "skin_visible": true }, "lesser_trochanter": "...", "lateral_epicondyle": "...", "medial_epicondyle": "...", "linea_aspera": "curve", "gluteal_tuberosity": "...", "adductor_tubercle": "..." },
  "dimorphism": { "robusticity": 1.1 }, "fusion_age": { "distal": [16, 18] },
  "surface": "swept_superellipse" }
```

## 10. Verification ledger

Trotter & Gleser female and non-white equations with standard errors; Goldman and Howells means (bicondylar breadth, tibia, humerus, radius lengths, humeral head Ø, scapula breadth; adult anteversion and neck-shaft by sex); per-level vertebral width and depth for C3–T12 by sex; Roussouly types; rib length, angle and section per level; phalanx, metacarpal and metatarsal ratios; arch heights; de Leva head, trunk and arm rows. Phase 0 closes every ledger item either from a fetched table or from TotalSegmentator statistics with the method noted.

## 11. Spinal curve, femoral angles and cortex (docs/design.md §4)

- The sagittal curve is a cubic per region: the regional angle (dials `lordosis_lumbar` 30-50, `kyphosis_thoracic` 20-45, `lordosis_cervical` 20-40; sex defaults are design values, unverified) is shared over the region's joints by the increments of a cubic Hermite profile of the cumulative tangent angle (`curve_shares`; the end slopes are in the spine record's `sagittal`). Vertebrae are placed and oriented by the joint chain along it, so a dial change bends the region by that angle.
- Dials `neck_shaft_angle` (default 125) and `femoral_anteversion` (default 15) set the femur's measures; `cortical_thickness` (mm, 0 keeps the shaft solid) carves a medullary canal in the femur, tibia, fibula, humerus, radius and ulna (`bones/__init__.py` `hollow_diaphysis`).
