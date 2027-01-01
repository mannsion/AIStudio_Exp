# Fat, skin and soft-tissue dynamics

The fat layer is a thickness field over the muscle and volume union, by region, scaled by body fat and sex; skin is a thickness field by region; both carry the dynamics parameters the simulation layer and the viewer's jiggle use. Evidence tags: **F** fetched, **R** recalled, **UNVERIFIED** (modelling value until measured).

## 1. Verified anchors

| Fact | Source |
|---|---|
| HIT (Keller 2024): implicit per-point tissue classes (lean, subcutaneous fat, bone, empty) on posed SMPL, trained on segmented full-body MRI (127 M / 191 F per README; 157 / 241 per the poster), non-commercial; no visceral class; muscles not separated | F github MarilynKeller/HIT, hit.is.tue.mpg.de |
| Dyna: > 40,000 scans of 10 subjects, PCA soft-tissue subspace, second-order autoregressive dynamics; PS:License | F ps.is.tuebingen.mpg.de/code/dyna |
| SoftSMPL: nonlinear soft-tissue subspace conditioned on shape and motion | F arxiv 2004.00326 |
| breast displacement (23 women): vertical extension beyond standing 21 mm bare, 9 everyday bra, 4 sports bra; amplitude and direction plateau above 10 km/h; vertical ≈ 50–56 % of total; rises with cup size | F Portsmouth research portal, uni-konstanz cpa 4910 |
| stiffness: forearm dermis 49–286 kPa, hypodermis 6–58 kPa; lower-limb composite indentation modulus 10–89 kPa by site, posture and sex | F arxiv 2201.12258; Kalra & Lowe review |
| facial skin by region (`head.md` §5) | F |

## 2. Fat regions

Thickness is `t(region) = t_ref(region) · g(BF%) · s(sex, region) · a(age)`, clamped to zero on fascia footprints. `g` is linear in body fat above a floor; `s` > 1 for glute, thigh and breast on women and for abdomen, flank and chest on men. The reference table below is a **modelling table** (UNVERIFIED as measurement); phase 0 replaces it with a field sampled from HIT (design-time only) and from published ultrasound/MRI subcutaneous thickness by site.

| Region | M 10 % | M 20 % | F 20 % | F 30 % | 40 % |
|---|---|---|---|---|---|
| abdomen (navel) | 4 | 12 | 14 | 22 | 30 |
| flank | 3 | 10 | 11 | 18 | 26 |
| back (subscapular) | 3 | 7 | 7 | 11 | 16 |
| chest (M) | 2 | 5 | — | — | — |
| upper arm back | 2 | 5 | 8 | 12 | 16 |
| buttock | 6 | 12 | 20 | 28 | 36 |
| thigh front | 3 | 7 | 12 | 18 | 24 |
| calf | 2 | 4 | 6 | 9 | 12 |

Skinfold calipers measure a double fold: thickness ≈ skinfold / 2 − 1–2 mm of skin (Durnin & Womersley 4 sites; Jackson & Pollock 3/7 sites; R). Distribution: android (trunk, visceral) in men, gynoid (hips, buttocks, thighs) in women; waist-hip ≈ 0.7 F / 0.9 M; trunk shift with age and after menopause (R). Visceral volume is a separate dial that pushes the abdominal wall from inside (firm round belly) instead of adding a soft pannus.

Muscle definition appears where `t` < 6–8 mm (R). Cellulite: septa tether the dermis while fat lobules bulge between them, more common in women (R); modelled as a region-gated micro-displacement.

## 3. Breast

| Field | Value |
|---|---|
| volume per breast | A 200–300, B 300–450, C 450–600, D 600–800 mL (R; cup sizes unstandardized) |
| composition | fat-dominant; gland share a dial |
| sternal notch → nipple | 18–24 cm (R); inter-nipple 18–23 cm; areola Ø 3–5 cm |
| anchors | Cooper's ligaments (dermis → pectoral fascia) as a spring field; inframammary fold as the lower anchor |
| ptosis | Regnault grade 1 (nipple at the fold), 2 (below the fold, above the lowest point), 3 (at the lowest point), pseudoptosis |
| posture | supine lateralizes and flattens; arm raise lifts the lateral breast (R) |
| dynamics | vertical travel ≈ 21 mm unsupported in running (F); resonance ≈ 2–4 Hz near step frequency 2.5–3 Hz (R); ζ ≈ 0.15 |

## 4. Skin

| Field | Value |
|---|---|
| epidermis | 0.05–0.15 mm; 1.5 mm palms and soles (R) |
| dermis | 1–4 mm; thickest on the back, thinnest on the eyelid (R); face by region `head.md` §5 (F) |
| tension lines | Langer (lowest tension) and Kraissl (crease) directions as a field on the canonical mesh |
| creases | flexion joints (fingers, wrist, elbow, knee, groin, ankle), the inframammary fold, gluteal fold, umbilicus |
| micro detail | pores and fine wrinkles per `geometry.md` §6 |
| mechanics | dermis 49–286 kPa (F); sliding over fascia modelled as a stiff-normal, weak-tangential attachment (`simulation.md`) |

## 5. Materials for simulation

| Tissue | ρ g/cm³ | ν | stiffness |
|---|---|---|---|
| fat | 0.92 | 0.49 | 6–58 kPa (F hypodermis) |
| muscle passive | 1.06 | 0.49 | 10–50 kPa (R); active per fiber stress |
| skin | 1.1 | 0.45–0.49 | 49–286 kPa (F) |
| tendon, ligament | 1.1 | — | 0.1–1 GPa (R) |
| pelvic tissues | `pelvis-genitalia.md` | | |

## 6. Dynamics per region (UNVERIFIED defaults, calibrated against the breast data and Dyna-class scans)

| Region | f Hz | ζ | note |
|---|---|---|---|
| breast | 2–3 | 0.15 | Cooper spring to the fold; ptosis dial |
| glute | 4–6 | 0.2 | flattens and spreads seated |
| belly | 3–5 | 0.25 | plus visceral push-out term |
| thigh | 5–8 | 0.2 | spreads seated |
| upper arm back | 5–8 | 0.2 | |
| pectoral (male) | 5–8 | 0.2 | |

The present `human_flesh` modal path measured 5–8 Hz for back, belly, breast, glute, thigh and calf regions on the first-generation body and 8.1 Hz with 6–7 mm sag for breasts; those measurements are the first calibration points.

## 7. Record

```json
{ "regions": [
    { "id": "breast", "sex": "F", "anchor": "pectoral_fascia", "fold": "inframammary", "volume_mL": [500, 150], "gland_share": 0.4, "ptosis_grade": 1,
      "nipple": { "sn_distance_mm": 210, "inter_mm": 205, "areola_mm": 40 }, "dynamics": { "f_hz": 2.5, "zeta": 0.15 } },
    { "id": "glute", "t_ref_mm": { "M": 12, "F": 20 }, "bf_slope": 1.0, "dynamics": { "f_hz": 5, "zeta": 0.2 } },
    { "id": "belly", "t_ref_mm": { "M": 12, "F": 14 }, "visceral_mL": { "M": [1500, 800], "F": [800, 500] }, "dynamics": { "f_hz": 4, "zeta": 0.25 } },
    { "id": "thigh_front", "t_ref_mm": { "M": 7, "F": 12 }, "dynamics": { "f_hz": 6, "zeta": 0.2 } } ],
  "law": { "bf_floor": 0.05, "definition_threshold_mm": 7, "age_trunk_shift": 0.1 },
  "skin": { "epidermis_mm": 0.1, "dermis_mm": { "back": 3.5, "limbs": 1.5, "eyelid": 0.6, "palm_sole_epidermis": 1.5 }, "E_kPa": [49, 286] },
  "materials": { "fat": { "rho": 0.92, "nu": 0.49, "E_kPa": [6, 58] }, "muscle": { "rho": 1.06, "nu": 0.49, "E_kPa": [10, 50] }, "skin": { "rho": 1.1, "nu": 0.47 }, "tendon": { "E_MPa": [100, 1000] } } }
```

## 8. Ledger

Sourced ultrasound/MRI subcutaneous thickness by site and sex; per-region frequency and damping; muscle moduli; skin pore density; breast volume by cup from a measured series; HIT subject count and licence text; HIT quantitative results (PDF blocked).
