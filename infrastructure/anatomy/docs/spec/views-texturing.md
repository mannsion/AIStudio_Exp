# Views and texturing

How the grown body gets pictures drawn at exact cameras and how those pictures become its skin maps. Evidence tags: **F** fetched, **S** search snippet only, **UNVERIFIED**.

## 1. Facts that shape the design

| Fact | Source |
|---|---|
| Editing models rotate the subject's head and hold the background instead of moving the camera; the Qwen camera-angle LoRA failed to move the background in 12.25 % of outputs | F arxiv 2609.04603 |
| Qwen-Image-2.1: 7B, native 2048, up to 10 reference images, one checkpoint for generate and edit; the model card documents no ControlNet | F huggingface Qwen/Qwen-Image-2.1 |
| Published Qwen-Image ControlNets (InstantX Union depth/canny/softedge/pose, DiffSynth blockwise depth/canny/inpaint, DiffSynth union LoRA incl. normal) target the 20B Qwen-Image | F huggingface InstantX, DiffSynth-Studio; docs.comfy.org qwen-image |
| FLUX 3 Image Klein: 5.6B, 2026-10-15, up to 10 references, 4K, bounding-box control only | F huggingface black-forest-labs/flux-3-image-klein |
| MV-Adapter: camera (ray map) and geometry conditioned multiview on SDXL at 768, ≈ 14 GB, Apache-2.0, ComfyUI nodes | F github huanngzh/MV-Adapter |
| Human multiview generators are impractical locally: PSHuman > 40 GB, Pippo no weights, HumanOrbit no code | F github pengHTYX/PSHuman, facebookresearch/pippo; arxiv 2602.24148 |
| Open mesh texturers work at 512–768 per view (Hunyuan3D-Paint 2.1, 21 GB; TRELLIS.2 texturing script, 24 GB, MIT); 4K PBR only on closed tiers | F github Tencent-Hunyuan/Hunyuan3D-2.1, microsoft/TRELLIS.2 |
| Sapiens2 (2026-04): 308 keypoints, 29-part segmentation, normals, pointmaps, a 4K variant; no depth task | F github facebookresearch/sapiens2 |
| ReActor face swap has a built-in nudity detector and swaps at 128 px | F github Gourieff/ComfyUI-ReActor |

This project's own verified fact: Qwen-Image 2.1 is driven today with depth and canny control through the app's image-control path (the turn guides), and the controlled backs and profiles came out right. Research could not find that ControlNet published; the stack therefore keeps the path that is in use and re-calibrates it per model version (section 5).

## 2. Camera rig (plan data, `cameras.json`)

| Set | Cameras | Framing |
|---|---|---|
| body | 8 at 45° azimuth steps, eye-level, fixed vertical FOV, orthographic option | body fills ≈ 70 % of frame height; 2048 px tall (≈ 1400 px of body) |
| head | front, left profile, right profile; 3/4 left and right when budget allows | head fills the frame; 2048² |
| detail | optional top (scalp) and bottom (soles); hands front and back; genitalia front and perineal | 2048² crops |

Blender renders clay from this rig with true depth, camera-space normals, silhouette and canny. The camera convention exported is OpenCV (x right, y down, z forward) so Depth Anything 3 comparisons are direct (F github ByteDance-Seed/Depth-Anything-3 reports OpenCV w2c).

## 3. Drawing the views

| Choice | Decision |
|---|---|
| generator | Qwen-Image 2.1 with the app's depth and canny control, hero and approved front as references; identity references up to the model's 10-image limit |
| fallback | MV-Adapter SDXL with geometry conditioning: all body views in one batch share attention, 768 px, then detail pass |
| head views | same generator at 2048 on the head crop with the hero face as reference; face-swap tools only on a head crop and only as a deterministic consistency step, never trusted at profile angles (UNVERIFIED behavior) |
| nude, bald | the project's NSFW LoRA path; FLUX.2 [dev] excluded (input and output filters; F huggingface FLUX.2-dev) |
| detail pass | per view, before projection: SeedVR2 (Apache-2.0; F github numz/ComfyUI-SeedVR2_VideoUpscaler) or 4x-UltraSharp (CC BY-NC-SA; F huggingface Kim2091/UltraSharp); diffusion upscalers alter faces (S), so head views are upscaled with the lighter tool |

Control maps are fed in the preprocessor's form: depth near-bright, normalized inside the subject's depth range, background black; normals as camera-space (n+1)/2. Polarity and histogram are verified once per model version by running the stack's depth estimator on a clay render and comparing (calibration test, not a convention).

## 4. Texturing: deterministic projection

1. **Texel world positions**: rasterize the canonical mesh in UV space (nvdiffrast with UV as position) to get position and normal per texel of every UDIM tile.
2. **Per-view weights**: for each camera, project the texel; reject if behind that camera's clay depth plus epsilon; weight `w = max(0, cos(n, view))^p × feather(mask distance) × region prior` (head tiles take head cameras; genital tile takes the perineal cameras).
3. **Blend**: `Σ w c / Σ w` with per-view low-frequency color match and seam-aware multi-band blending across chart borders.
4. **Unseen texels**: `Σ w` below threshold → inpaint in UV space (LaMa as in MV-Adapter's texture scripts; MVPaint's spatial-aware inpainting and Hunyuan's vertex inpaint are the precedents; F github 3DTopia/MVPaint, kijai/ComfyUI-Hunyuan3DWrapper), then low-frequency blend.
5. **Second detail pass** in UV space with seams masked.
6. **Maps**: albedo (sRGB, 8K per tile); normal (tangent space, +Y up as glTF requires; re-verify against the spec at build time); roughness and subsurface from per-region tables in `skin.json` modulated by Marigold intrinsic estimates (albedo, roughness; F github prs-eth/Marigold); displacement from the micro-detail synthesis (`geometry.md` §6) plus a high-pass of the projected albedo's luminance in pore regions.

Open texturers (Hunyuan3D-Paint 2.1, TRELLIS.2) are comparison baselines only; they re-generate views at 512–768 and cannot carry the approved pictures.

## 5. Deterministic checks (replace any judging)

| Check | Tool | Threshold (proposed) |
|---|---|---|
| silhouette IoU against clay alpha | BiRefNet / SAM 3 | ≥ 0.97 body, ≥ 0.98 head |
| contour distance | OpenCV symmetric Chamfer | ≤ 4 px at 2048 |
| keypoint distance against projected joints | DWPose / Sapiens2 | ≤ 1.5 % of image height |
| depth residual after scale and shift | Depth Anything 3 (camera-conditioned) | ≤ 5 % |
| normal angular error | Sapiens2 normals vs clay normals | ≤ 15° mean |
| head yaw | 6DRepNet-style head pose vs camera | < 20° (the HSRD filter in F arxiv 2609.04603) |
| after projection | coverage ratio; re-render from each source camera and compare PSNR/SSIM to the approved view; seam color delta across chart borders | reported, thresholds set in phase 6 |

A failed view is redrawn with a new seed. An unavailable tool fails the stage. Nothing is auto-accepted.

## 6. Open items

Whether the 20B Qwen ControlNets load on 2.1 (irrelevant while the app's control path works, but the calibration test guards it); profile-angle identity adapters; pore survival through 2048 projection; glTF channel conventions re-verified from the spec at build time.
