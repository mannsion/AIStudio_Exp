# Molding: fitting a body plan to pictures

Molding solves the plan's dials and records from drawn views. It never edits vertices except for the bounded head likeness field. Evidence tags: **F** fetched, **ESTIMATE** engineering judgement.

## 1. What the literature does and what we take from it

| Work | Takeaway for the generator | Source |
|---|---|---|
| Kadlecek 2016 | the only surface-only fit with free per-subject bone scale, muscle growth and fat jointly with pose: `BoneFit(π) = π_scale·S·X + π_elong·W_BBW·T·S·X`, bounds from anatomical limits; 4 scans ≈ 15 Newton iterations at 120 s each. We keep the parameterization (bone lengths from tables with bounds) and drop the physics from the loop | F infoscience.epfl.ch/record/225096 |
| Anatomy Transfer 2013 | bones affine-only and symmetric; fat as a thickness field between the muscle envelope and skin; harmonic interior warp ≈ 3 min | F users.cs.utah.edu/~ladislav/alihamadi13anatomy |
| Computational Bodybuilding 2015 | muscle growth perpendicular to fiber at constant surrounding volume; fat as semi-fluid; "near-interactive" | F users.cs.utah.edu/~ladislav/saito15computational |
| OSSO 2022, SKEL 2023, HIT 2024 | learned skin→skeleton/tissue regressors on SMPL/STAR; non-commercial; used only to sanity-check our derived bone positions and fat thickness at design time | F arxiv 2204.10129, 2509.06607, github MarilynKeller/HIT |
| OpenSim Scale tool | scale joint frames, attachment points and wrap objects with the segment; optimal fiber and tendon slack lengths scale by path-length ratio; strengths not scaled | F opensimconfluence Scale pages |
| SMPLify-X | solve camera first, then shape and pose; annealed weights body→hands→face; L-BFGS strong Wolfe, 30 iterations per stage; depth ambiguity from one view is the main failure | F arxiv 1904.05866 |
| AddBiomechanics | bilevel scaling + IK with an ANSUR II prior on segment scales; 3–5 min | F PMC10688959 |

Rule carried into the schema: every anatomical point (joint center, attachment patch, via point, wrap surface) is stored in bone-local coordinates normalized by the bone's scale, so a length change moves it proportionally.

## 2. Inputs

| Input | Tool | License | Notes |
|---|---|---|---|
| silhouette per view | BiRefNet (MIT; HR variant at 2048) or SAM 3 | F github ZhengPeng7/BiRefNet, facebookresearch/sam3 | already in the stack (`birefnet` model stage) |
| 2D keypoints body, hands, face | DWPose 133 (Apache-2.0; F arxiv 2307.15880) today; Sapiens2 308-keypoint pose (Sapiens2 License; 1B 4K variant; F github facebookresearch/sapiens2) when added | — | accuracy on drawn, non-photographic bodies is UNVERIFIED; the camera-exact loop reduces the dependence |
| relative depth, normals | Sapiens (depth relative, normalized per image; CC BY-NC 4.0; F arxiv 2408.12569) / Sapiens2 normals and pointmaps | — | solve scale and shift per view; never treat as metric |
| camera | known for redrawn views (section 5); estimated for first-pass views from keypoints and the body's own height | — | |
| pose and shape seed | SAM 3D Body (SAM License; MHR output, Apache-2.0; F github facebookresearch/sam-3d-body, MHR) | — | per-view initialization only |

## 3. Differentiable body

Route: the plan's field is composed in PyTorch (every primitive differentiable in its parameters); FlexiCubes extracts a mesh from the field on a 128³–192³ grid; nvdiffrast rasterizes silhouettes, depth and normals; losses back-propagate to dials (research 05, route A + C). PyTorch3D's soft silhouette (BSD) is the fallback rasterizer. Analytic depth by root finding along rays (DVR-style, F arxiv 1912.07372) is the cross-check for the depth term.

## 4. Solve order and losses

| Step | Solve | Loss | Prior / bound | Optimizer |
|---|---|---|---|---|
| 0 | per-view depth scale and shift; camera check | keypoint reprojection | known cameras | closed form + L-BFGS |
| 1 | stature, mass, pelvis placement | soft silhouette, 17 body keypoints | population distributions from `plan.json` | L-BFGS |
| 2 | bone lengths and breadths (symmetric) | 133 keypoints, triangulated 3D keypoints across views, silhouette width terms, bones-inside-skin hinge | spec table spreads (±2 sd) | L-BFGS |
| 3 | pose per view | keypoints, silhouette, derived joint limits, collision term | limits from `joints.json` | L-BFGS, annealed weights |
| 4 | muscle bulk per group | soft silhouette, normal cosine, depth log-residual | hypertrophy range 0.8–1.6 | Adam |
| 5 | fat thickness per region | same + Laplacian smoothness + volume prior | region tables, sex multipliers | Adam |
| 6 | head: skull measures, soft-tissue depth class | head views keypoints, silhouette, normals | craniometric spreads | L-BFGS |
| 7 | likeness displacement on the head only | normals, depth, strong Laplacian and normal-consistency regularizers | magnitude ≤ 6 mm, smooth, stored as a field over the parametric head | Adam |
| 8 | two alternating passes of 3–7 at lower learning rate | all | | |

Muscle bulk and fat are not separable from a silhouette alone (HIT's own Dice for fat is 57.7 on females; F hit poster). The spec-table priors carry that split; the user's build dials override it.

## 5. Camera-exact loop

1. Blender renders the molded body as clay from the plan's camera rig: 8 body cameras at 45° azimuth steps, eye-level, fixed FOV; 3 head cameras (front, left and right profile; 3/4 views when budget allows). Passes: depth (true z), camera-space normals, silhouette, canny from the clay.
2. ComfyUI redraws each view under depth and canny control from those passes with the hero and the approved front as identity references. Note: this project already drives Qwen-Image 2.1 with depth and canny control for the turn guides and verified correct backs and profiles; research 11 could not find a published 2.1 ControlNet, so the stack keeps the control path that is in use and treats any model swap as a calibration test.
3. Mold again on the redrawn views. The cameras are now exact; depth ambiguity is gone.
4. Stop on thresholds written to `mold.json` (proposed, not sourced): silhouette IoU ≥ 0.97 body and ≥ 0.98 head; contour distance ≤ 4 px at 2048; keypoint distance ≤ 1.5 % of image height; depth residual ≤ 5 % after scale and shift; normal mean angular error ≤ 15°. A failed view is redrawn with a new seed. An unavailable check tool fails the stage.

Prompt-driven camera rotation is not trusted: editing models rotate the head and hold the background, and the camera-angle LoRA fails to move the background in 12.25 % of outputs (F arxiv 2609.04603).

## 6. Synthetic tests

Mold is tested only on synthetic data: build a body from known dials, render it with the plan's camera rig, mold a fresh plan to those renders, assert dial recovery within tolerance (bone lengths ±1 sd, bulk ±0.1, fat ±2 mm) and the thresholds above. Pictures from the app are demos.

## 7. Cost (ESTIMATE)

11 views at 512² for steps 0–6 and 1024² for step 7; FlexiCubes grid 128³–192³. About 12–25 minutes per character on one 24 GB GPU, memory well under the card. Sapiens targets cost seconds per image per task (1B/2B encoders 4.6–8.7 TFLOPs at 1024; F arxiv 2408.12569).

## 8. Open items

Sapiens/DWPose accuracy on drawn bodies; libigl Python names for BBW/ARAP (API page 404); exact Qwen control path for redraws is the app's existing one and gets a calibration test per model version.
