# 3D Humans: the template-free engine

The plan of the earlier engine, kept because the older anatomy ops cite its sections and stages. The Characters plugin now runs the grow engine (`infrastructure/anatomy/docs/grow.md`) under the one-shot rule in the root `AGENTS.md`, which replaces this plan's GPU-first rule, its no-template rule and its blocking gates.

Build plan to check off. A finished task gets `[x]` in its Done column. Research behind it: the session reports "Template free 3D human engine" and "Production 3D human pipeline".

## 0. Rules (MUST)

1. **Bit drives at runtime.** Every stage is a Bit tool. Bit runs, looks, judges, fixes and reruns; the user can do every step by hand too.
2. **The user sees everything live.** Section 2 is a contract every task must meet. A step that runs without showing itself is a defect.
3. **No pre-made meshes anywhere.** No base meshes, MetaHuman, Daz, MakeHuman, SMPL, MHR or any template surface, as output or as a guide. Learned models trained on data are fine.
4. **GPU first.** Drawing, reconstruction, rendering, fitting, baking and simulation run on the GPUs (section 3). The CPU keeps meshing, tet building and measuring.
5. **Every model call and GPU job goes through Conductor.** Tests run through the app in a `zz-` workspace.
6. **Measurable things are gated by code.** Bit judges taste and anatomy from the pictures. The user approves last. A gate fails closed.
7. **Reuse what works** (section 4); retire, don't delete, until the user says.

## 1. The pipeline

| # | Stage | Makes | Runs on | Gate |
|---|---|---|---|---|
| 1 | design | Brief, sex, style preset, dials as priors | none | brief and preset set |
| 2 | views | Hero; a 360° orbit of the hero (MiniMax H3 + the 360 orbit LoRA) whose frames the back views are drawn from; 18 camera-exact views (8 level, 4 at +60°, 4 at -30°, 2 at -60°), close-ups of face, hands, feet, crotch, breasts | ComfyUI: Qwen-Image 2.1, AnyAngle, MiniMax H3; anatomy CPU: orbit cameras | per view: outline IoU against its guide, keypoint reprojection, finger count, skin tone, orientation (face, breasts, genitals, buttocks, hand sides against what the camera sees of the shell); orbit: frame outlines against the shell |
| 3 | shape | Pixal3D multi-view shell; guides re-rendered from it; failing views redrawn; rebuilt until the gates hold | ComfyUI: Pixal3D (Hi3D if measurement M2 says so); anatomy GPU: guide renders | reprojection per view, watertight, genus 0, stature |
| 4 | detail | Sapiens2 normals per view and close-up; inverse-rendering fit of displacement, delit albedo, per-view light | ComfyUI: Sapiens2; anatomy GPU: fit | per-view photometric and normal residual |
| 5 | anatomy | 206 bones, ligaments, about 250 muscles and fat fitted inside the shell; landmarks | anatomy CPU and GPU | bones inside with cover, joint symmetry, fat within priors |
| 6 | topology | Quad mesh with designed loops (eyes, mouth, nostrils, ears, nipples, navel, genital openings, anus, joint bands, digits), UVs by anatomical seams, UDIM, LODs | anatomy CPU (QuadWild Bi-MDF) | quads ≥ 98 %, every designed loop closed, wrap residual |
| 7 | texture | 8K UDIM albedo (delit, from the views), normal, displacement, micro detail from close-ups, roughness, subsurface | anatomy GPU | coverage, seam gradient, albedo inside skin range |
| 8 | face | ARKit 52 and FACS shapes made by actuating the face muscles under the skin; teeth, gums, tongue, eyes | anatomy GPU | eyelid and lip closure, no penetration |
| 9 | flesh | Simulated range-of-motion poses → corrective shapes, jiggle, genital states; Unreal Neural Morph training data | anatomy GPU | corrective error against the simulation, file size |
| 10 | rig | Weights from our skeleton, correctives, face shapes, IK, genital and jiggle joints, clips | anatomy CPU (weights), Blender GPU | influence caps, joint limits, check pose |
| 11 | export | GLB, FBX, USD, turntable, ML Deformer data | Blender GPU | files load back, clips present |

The first guides come from a shell built from the hero alone (the existing TRELLIS.2 single-image workflow), so no template is ever a guide.

The back views are never drawn from the hero (2026-11-03): AnyAngle turned the hero toward a grey back guide and carried her breasts and open palms onto her back, and every gate passed, since none can tell a front from a back. Its training pairs had a coloured render of the target side; the hero has no back to give it. So the views stage films the hero all the way round (MiniMax H3 first/last-frame with pablodawson's 360 orbit LoRA, exactly as trained: its words, 768×768, 73 frames, 28 steps), fits each frame's camera to the first shell (anatomy `orbit_cameras`), and draws every camera more than 100° from the front from the nearest frame that shows the back cleanly, sharpened and brought to the hero's skin colours (`domain/orbit.ts`). Orientation gates (`domain/orientation.ts`) compare SCRFD faces, NudeNet body parts and WiLoR hand sides in each drawing with what its camera sees of the shell's named points (`render_views` `points`): a face only where it faces the camera, no breasts or genitals from behind, no buttocks from the front, each hand the hand it is.

The plugin is three sections (2026-11-03): **Poses → Meshes → Final**. A pose is stages 1–2 for one person (design and views), made once and frozen as ready versions, so good views are reused instead of redrawn; Meshes (phase 2) build stages 3–4 from a pose's ready version (`PoseRef`), and Final grows the anatomy and everything after (stages 5–11) inside a mesh, linked to its pose. A pose's hero is drawn on its own Qwen-Image 2.1 setup or imported from anywhere, and so can any single view (framed to its guide, measured, never drawn over). Poses are built (3D › Poses); the Humans sessions keep running the whole chain until Meshes and Final replace them.

A pose measures the body first (2026-11-03, report "Best pose phase for 3D humans"): a smooth parametric body (Anny, `body_proxy`) made to the brief's build and stature, fitted into measured bands, is the source of every picture's geometry. The hero is drawn over its depth and pose and measured against its outline; the views are drawn toward its renders instead of a shell made from the hero (which inherited the hero's build). The bake-off on Ava: four, then nine heroes over a slim-athletic body all landed within 0.014 of the body's width at the shoulders, waist and hips (outline IoU 0.93 to 0.94), where the skeleton-only hero had come out stocky.

## 2. Visibility contract (MUST, every task)

- **Steps:** every stage and worker op publishes its step (name, label, done of total) and log lines as it goes.
- **Pictures as they land:** every drawing, guide render, normal map, overlay, close-up, UV tile and Blender render appears the moment it is saved. ComfyUI jobs also stream their preview frames (`runWorkflow` `onPreview` → `run.preview`).
- **Meshes as they land:** shell, each fit iteration (every N steps), anatomy layers, loops, quad mesh per remesh rung, each face shape, each simulated pose go to the live viewer as parts (`anatomy/live.py` `Feed`). New layers: `shell`, `detail`, `loops`, `topology`, `face`, `flesh`.
- **Numbers as they are measured:** every gate value shows beside its picture or part, red when failing.
- **Rerun cleans up:** a restarted stage removes its old pictures, parts and numbers from the UI at once.
- **Bit in the chat:** every tool call, what Bit looked at and why it redrew something.
- **Narrow subscriptions:** live views subscribe to their own slice; no page re-renders on every frame.

## 3. GPU placement

| Work | Where | Device |
|---|---|---|
| Hero, views, close-ups | ComfyUI (Qwen-Image 2.1, AnyAngle) | either card, through the pool |
| The hero's orbit | ComfyUI video engine (MiniMax H3 FL2VA + 360 orbit LoRA) | the video card |
| Shell, refine, normals, gap fill | ComfyUI (Pixal3D, Hi3D, Sapiens2, Hunyuan3D-2.1 Paint) | either card |
| Guide renders, inverse fit, texture bake, face and flesh simulation, SDF fields | Anatomy worker, CUDA (`gpu: true` jobs) | its shared card (now the video card) |
| Looks, final renders, rig check | Blender, Cycles OptiX or Eevee | its shared card (now the image card) |
| Quad meshing, tet meshing, weight solve, measurements, skeleton growth | Anatomy worker, CPU (`gpu: false` jobs) | CPU, never waits for a card |

## 4. Reuse map

| Part | Verdict |
|---|---|
| Skeleton, joints, ROM, ligaments, muscle routing (`plan/skeleton.py`, `bones/`, `rom.py`, `muscles.py`) | Keep; fitted inside the shell |
| Fat depots (`plan/fat.py`) | Keep as the prior that splits fat from muscle |
| Remesh op (QuadWild Bi-MDF with `.sharp` feature lines, density, atlases, LODs) | Keep; topology builds on it |
| Registration math (`math/`: Procrustes, CPD, ARAP, Laplacian, Chamfer, signed distance, barrier, LM) | Wire in |
| Triangulation and ratio solve (`plan/mold/triangulate.py`, `plan/mold/dials.py`) | Keep; used by `anatomy` |
| Live feed (`anatomy/live.py`, `server/build/live-body.ts`, `client/viewer/live-*.tsx`) | Keep; extend layers and pictures |
| Runner, staleness, panels kit, viewer, Bit tool plumbing | Keep; new stage list |
| Blender rig, hair, export, OptiX device setup | Keep; extend |
| `human_fit` render code in git (`render/raster.py`, `losses.py`, `light.py`, `subdivide.py`, `bake.py`) | Restore into the anatomy worker (decision 1) |
| `human_fit` MHR parts (`mhr/*`, `body_fit.py`) | Do not restore |
| Skin generator (`body.py` composition, `envelope.py`, `skin.py`, `fair.py`) | Retire from the pipeline |
| Mold stage and loop | Retire from the pipeline |
| Procedural skin maps (`skin_texture.py`) | Detail layer only |

## 5. Swarm setup

Workers: Sonnet 5.5 at medium effort (Agent `model: sonnet`, `effort: medium`). I do Wave 0 myself first. Waves 1 to 4 then share no files and depend only on Wave 0's contracts, so they launch together (36 builders), or in two batches if usage is tight. Wave 5 is mine. Each brief is the header below plus the task's row.

```text
You are one builder in a swarm. Write your files straight into the repo in one pass: no drafts, no harnesses, no scratch copies.
Read first: the repository root's AGENTS.md, the AGENTS.md of every folder you touch, and infrastructure/anatomy/docs/3d-plan.md sections 0-4.
Own only the files your task lists. Never edit another file; if you need a change elsewhere, say so in your report.
Do not run bun run check, bun test, tsc, pytest, builds, docker, services or the app. The main session runs every check, one at a time.
Write each file's whole change in one write (the user watches the app live on the dev server).
Follow how the codebase already does the same thing. Every model call goes through Conductor.
Every step you add streams to the live view: steps, pictures, meshes and numbers as they happen (3d-plan.md section 2).
No pre-made or template meshes. No git commits. Do not delete files. Do not edit AGENTS.md or README files.
Tests: write them beside the existing ones for your area; the main session runs them.
Report in under 10 lines: files written, anything you could not do, anything another task must change.
```

### 5b. Shared interfaces (every builder codes against these)

**Worker ops.** One op per file `infrastructure/anatomy/anatomy/ops/<op>.py` with `OP = "<op>"` and `run(job)` (discovered; `anatomy/job.py` is the job API). Params and results exactly as the engine section of `infrastructure/anatomy/contracts/api.ts`. Live: `feed = Feed(job)` from `anatomy/live.py`: `feed.step(name, label, done, total)`, `feed.log(text)`, `feed.part(layer, name, V, F, max_faces=…, replaces=…)` with the engine layers `shell`, `detail`, `loops`, `topology`, `face`, `flesh`; a picture is written with `job.output(name)` then announced with `feed.picture(name, kind, camera)`; numbers with `feed.measured([{id, on, value}])`. GPU: `anatomy/gpu/device.py` `device()` (B1.1; CUDA when present, else CPU); cameras through `anatomy/gpu/camera.py` (`project`, `raster_points`, `raster_directions`, `focal_px`, `look_at`); drawing through `anatomy/gpu/raster.py`; fit losses, light, subdivision and baking through `anatomy/gpu/{losses,light,subdivide,bake}.py`. CPU tests run without nvdiffrast; GPU-only tests skip without CUDA.

**Landmarks.** `landmarks.json` = `{ "schema": "aistudio.landmarks/1", "points": { "<id>": [x, y, z] } }`, metres, character frame. `shell_prepare` writes COCO-WholeBody names (`nose`, `left_eye`, `right_wrist`, `left_hand_0`…`_20`, `face_0`…`_67`…). `anatomy_fit` writes a superset: those plus `joint:<joint id>` (every skeleton joint), `eye_inner_L/R`, `eye_outer_L/R`, `mouth_corner_L/R`, `lip_upper`, `lip_lower`, `nostril_L/R`, `ear_L/R`, `nipple_L/R`, `navel`, `pubic_symphysis`, `anus`, and by sex `clitoris`, `urethra`, `introitus` or `glans_tip`, `penis_base`, `scrotum`. `topology` designs its loops from the anatomy stage's file; a missing id skips that loop and says so.

**App to worker and Blender.** `runAnatomy({ op, params, inputs, workspaceId, signal, onProgress, onWatch, resume, onSubmitted, gpu })` and `runBlenderTool(tool, payload, inputs, { workspaceId, signal, onProgress, gpu })`; B1.2 adds `gpu`. GPU ops (`render_views`, `surface_fit`, `texture_bake`, `face_rig`, `flesh_correctives`) pass `gpu: true`; Blender looks and bakes pass `gpu: true`; everything else `gpu: false`.

**Workflows.** Hero: `qwen-image-control` through `planGeneration` with a pose control (as `stages/mold.ts` does with depth). Views and close-ups: `qwen-image-edit` through B1.4's `planHelperEdit` with the catalog's `any-angle` helper (image 1 the hero, image 2 the guide render). First shell: `trellis2-coarse`. Multi-view shell: `pixal3d-coarse` plus B1.5's params `transforms` (JSON text in Pixal3D's own convention: `{ "camera_angle_x", "frames": [{ "image": "<parameter>", "transform_matrix": 4×4 }] }`) and image slots `extra_1`…`extra_8`. Refine: `hi3d-refine`. Normals: `sapiens2-normals` (B1.3): params `image`, `model` (`normal-1b` | `normal-5b`), `size` (long edge, default 2048); outputs `normal` (PNG, OpenGL camera space: +x right, +y up, +z toward the camera, encoded (n + 1) / 2) and `parts` (body-part labels, one gray value per class). Gap fill: `hunyuan21-paint`.

**Stages.** Executors `server/build/stages/<stage>.ts` export `run<Stage>Stage(ctx: StageContext)`: `runViewsStage`, `runShapeStage`, `runDetailStage`, `runAnatomyStage`, `runTopologyStage`, `runTextureStage`, `runFaceStage`, `runFleshStage`, `runRigStage`, `runExportStage`. Every picture is saved with `ctx.store.writeStageFile(...)` then shown with `ctx.live.picture(...)`; a worker job's parts with `ctx.live.parts(jobId)` (from `onSubmitted`); a worker's pictures from `onWatch` (`watch.pictures`: fetch with `job.file(name)`, save, show); gates with `ctx.live.numbers(...)`; a rerun starts with `ctx.live.clear()`. Follow `stages/mold.ts` for drawing, saving and Stop.

**Live server.** `server/build/live-body.ts` (B3.8) exports `createStageLive(workspaceId, sessionId, modelId, stage, runId): StageLive` and `engineLiveOf(workspaceId, sessionId, modelId): EngineLive | null`; the runner (B3.1) builds `ctx.live` with the first and puts the second in `ModelLiveState.engine`. Engine parts are served by the existing live part route with `run=<EngineLive.runId>`.

**Page actions.** `server/service.ts` (B3.10): `listViews(store, sessionId, modelId)`, `redrawView(store, sessionId, modelId, { camera, seed, note, by })` (sets `ViewEntry.redraw` and queues `views`), `approveView(store, sessionId, modelId, { camera, by })`; `client/api.ts` the same names. Bit's tools (B3.9) and the views panel (B4.2) call them.

**Models.** Opus 5.5 medium builds B1.1, B1.3, B1.5, B1.7, B2.1, B2.2, B2.5–B2.15, B3.1, B3.2, B3.3, B3.8, B3.9, B4.1, B4.2, B4.3. Sonnet 5.5 medium builds B1.2, B1.4, B1.6, B2.3, B2.4, B3.4–B3.7, B3.10, B4.4.

## 6. Build waves

### Wave 0: me, before the swarm

| Done | Id | Task | Files | Done when |
|---|---|---|---|---|
| [x] | W0.1 | Freeze contracts: stage list, upstream graph, styles, outputs, gates and bounds, live pictures and `EngineLive`, settings; the stage context's live API (`ctx.live.picture`, `parts`, `numbers`, `preview`, `round`, `note`, `clear`) that B3.8 implements and every stage calls | `plugins/modeling/contracts/engine.ts` (new), `contracts/storage.ts`, `server/build/types.ts` | types compile |
| [x] | W0.2 | Freeze worker contracts: `render_views`, `shell_prepare`, `surface_fit`, `anatomy_fit`, `topology`, `texture_bake`, `face_rig`, `flesh_correctives`, `genital_fit`, `weights` params and results, the engine's live watch and mesh layers; `gpu` flag on anatomy and Blender jobs; Blender Eevee looks, face shapes, extra joints and ML Deformer export | `infrastructure/anatomy/contracts/api.ts`, `infrastructure/blender/contracts/api.ts`, `infrastructure/conductor/contracts/jobs.ts` | types compile |
| [x] | W0.3 | Camera contract: character frame (metres, +Y up, +Z front), camera-to-world 4×4 row-major, OpenGL looking down −Z, horizontal FOV in radians; `domain/cameras.ts` converts to Pixal3D's Z-up `transforms.json` | `EngineCamera` in `contracts/engine.ts`, `CameraSpec` in the anatomy contract | both sides compile |
| [x] | W0.4 | Restore `human_fit/render/*` from git into `infrastructure/anatomy/anatomy/gpu/` with its render tests (plus two bake tests); MHR parts left out | `anatomy/gpu/*`, `tests/test_gpu_render.py` | imports resolve |
| [x] | W0.5 | Keep the live stage list as it is so the app keeps working; B3.1 switches the runner to the engine's stages, which takes the mold and the grown skin off the pipeline (files stay) | none now | app compiles |
| [x] | W0.6 | Model manifest: `sapiens2` (normal, seg and pointmap 1B) and `sapiens2-5b` (normal 5B) stages; the Pixal3D multi-view weights were already in `mesh` | `infrastructure/configuration/models/comfyui.json` | manifest validates |
| [x] | W0.7 | Worker live feed: engine mesh layers, `feed.picture` and `feed.measured` published in the job's watch | `anatomy/live.py` | live feed tests pass |
| [x] | W0.8 | Camera helpers every GPU op shares: projection, raster space, focal, look-at | `anatomy/gpu/camera.py`, `tests/test_gpu_camera.py` | tests pass |

### Wave 1: infrastructure (parallel)

| Done | Id | Task | Files | Done when |
|---|---|---|---|---|
| [x] | B1.1 | Anatomy image GPU stack: nvdiffrast built in a CUDA builder stage (as ComfyUI's), warp-lang, pyuipc, largesteps with cholespy, continuous remeshing; `gpu/device.py` picks CUDA or CPU | `infrastructure/anatomy/Dockerfile`, `requirements.txt`, `anatomy/gpu/device.py` | image builds; imports work in a test-tag container |
| [x] | B1.2 | Conductor: anatomy and Blender jobs with `gpu: true` wait in the pool for their card; `gpu: false` jobs run at once on the CPU lane | `conductor/server/jobs/store.ts`, `pool.ts`, conductor tests; `apps/desktop/src/server/anatomy/client.ts`, `server/blender/client.ts` | conductor tests pass |
| [x] | B1.3 | ComfyUI Sapiens2 pack: normal, depth and body-part masks, 1B-4K default, outputs at 2K; model stage | `infrastructure/comfyui/nodes/sapiens2/`, `workflows/comfyui/sapiens2-normals.json` | node tests pass; workflow compiles |
| [x] | B1.4 | Helper edits: `planHelperEdit` applies a catalog helper (AnyAngle, PoseStudio, the angle LoRAs) to an edit plan: its LoRA after the run's own, its words (plus extra words), its picture order (`source` image 1, `mannequin` image 2) and its sampling. The view workflows already exist, so no new workflow | `src/lib/image-inference/helpers.ts`, `tests/image-inference/helpers.test.ts` | tests pass |
| [x] | B1.5 | Pixal3D multi-view: exact camera-to-world input per view (any camera, close-ups included) beside the azimuth nodes; upstream multi-view weights as a stage; 1024 low-VRAM option | `infrastructure/comfyui/nodes/pixal3d/*`, `workflows/comfyui/pixal3d-coarse.json` | node tests pass |
| [x] | B1.6 | Blender looks and bakes: Eevee fast turntable option; `bake_body_maps` takes the detail mesh as its high surface | `blender/pipeline/body_look.py`, `body_bake.py`, their verify tests | verify scripts pass |
| [x] | B1.7 | Blender rig and export: FACS shape keys by name, corrective drivers, genital and jiggle joints, weights from given groups; ML Deformer export (ROM animation FBX plus simulated Alembic) | `blender/pipeline/body_rig.py`, `body_export.py`, their verify tests | verify scripts pass |

### Wave 2: worker ops and domain (parallel, each with tests)

| Done | Id | Task | Files | Done when |
|---|---|---|---|---|
| [x] | B2.1 | `render_views` (GPU): a mesh at given cameras → clay, depth (plus control encoding), normals, mask, contour lines; each render streamed as it lands | `anatomy/ops/render_views.py`, `anatomy/gpu/render.py`, tests | renders of a fixture match analytic silhouettes |
| [x] | B2.2 | Camera rig: 18 body cameras, close-up cameras framed from landmarks, `transforms.json` writer | `plugins/modeling/domain/cameras.ts`, `tests/modeling/cameras.test.ts` | round-trip and framing tests pass |
| [x] | B2.3 | Gates: outline IoU, contour distance, DLT triangulation and reprojection, finger count from hand keypoints, skin tone ΔE; thresholds from settings | `plugins/modeling/domain/gates.ts`, `tests/modeling/gates.test.ts` | tests pass on synthetic views |
| [x] | B2.4 | `shell_prepare`: align a Pixal3D or Hi3D mesh to the anatomy frame (Procrustes on triangulated keypoints, stature), repair, genus report, proxy, landmarks on the surface; streamed as `shell` | `anatomy/ops/shell_prepare.py`, tests | fixture aligns within 2 mm |
| [x] | B2.5 | `surface_fit` (GPU): per-vertex displacement with Large Steps, delit albedo, per-view SH light, per-view camera nudge, robust losses with confidence; mesh every N steps and per-view comparisons streamed | `anatomy/ops/surface_fit.py`, `anatomy/gpu/fit.py`, tests | recovers a known bump field on a sphere |
| [x] | B2.6 | `anatomy_fit` part 1: length and breadth dials from triangulated and surface landmarks; skeleton grown; bones kept inside with cover by the barrier; bones and landmarks streamed | `anatomy/ops/anatomy_fit.py`, `anatomy/plan/fit_shell.py`, tests | synthetic body: joints within 5 mm |
| [x] | B2.7 | `anatomy_fit` part 2: muscle bulk per group fitted so fascia sits at skin less the fat prior; fat is the gap; each fitted layer streamed | `anatomy/plan/fit_tissue.py`, tests | synthetic body: fat within 2 mm of truth |
| [x] | B2.8 | `topology`: designed loop sets from landmarks, density field, existing remesh, anatomical seams, UDIM, loop metrics; loops and each rung streamed | `anatomy/ops/topology.py`, `anatomy/plan/loops.py`, tests | every designed loop present and closed on a fixture body |
| [x] | B2.9 | `texture_bake` (GPU): delit albedo to topology UVs at 8K per tile, normal and displacement from the detail mesh, micro detail from close-up normals (one view per texel by confidence), procedural pores as fallback; tiles streamed | `anatomy/ops/texture_bake.py`, `anatomy/gpu/bake.py`, tests | known pattern bakes back within tolerance |
| [x] | B2.10 | `face_rig` part 1: facial tet mesh between skull and skin, per-muscle actuation, quasi-static solve on GPU, jaw, lip and eyelid contact, AU table → ARKit 52 and FACS shapes; each shape streamed | `anatomy/ops/face_rig.py`, `anatomy/plan/face_actuation.py`, `plans/human/face/au.json`, `plans/human/muscles/face.json` (add levator palpebrae, levator anguli oris, depressor septi, pterygoids), tests | blink closes the lids; no penetration |
| [x] | B2.11 | `face_rig` part 2: teeth, gums, tongue and eyes (cornea, iris, sclera, tear line) from the skull and plan volumes | `anatomy/plan/mouth_eyes.py`, tests | parts sit inside the closed mouth and sockets |
| [x] | B2.12 | `flesh_correctives` part 1: range-of-motion pose sampler, corrective fitting (sparse per-joint shapes from simulated deltas), Neural Morph data writer | `anatomy/ops/flesh_correctives.py`, `anatomy/plan/correctives.py`, tests | correctives reproduce fixture deltas within 1 mm |
| [x] | B2.13 | `flesh_correctives` part 2: GPU skin simulation over muscle and bone with sliding contact and volume preservation; each pose streamed | `anatomy/plan/sim/gpu_skin.py`, tests | fixture limb bends without penetration |
| [x] | B2.14 | `genital_fit`: openings from the shell and close-ups, erectile bodies and pelvic floor fitted beneath, state shapes by simulation, measured priors as gates; each part and state streamed | `anatomy/ops/genital_fit.py`, `anatomy/plan/genital_states.py`, `plans/human/volumes/pelvic.json`, tests | states change size within the priors |
| [x] | B2.15 | `weights`: bounded biharmonic weights on the topology's tet mesh for the deform skeleton plus twist and volume helpers; caps 8 body, 12 face; finger leak test | `anatomy/ops/weights.py`, tests | no finger leaks on a fixture hand |

### Wave 3: app stages and Bit (parallel, one builder per row)

| Done | Id | Task | Files | Done when |
|---|---|---|---|---|
| [x] | B3.1 | Stage system: switch the stage list, outputs and settings to `contracts/engine.ts` (the mold and the grown skin leave the pipeline; files stay), make `ctx.live` required, staleness from `ENGINE_UPSTREAM`, runner registry, the style on each human, document migration to schema 8 | `contracts/types.ts`, `domain/build.ts`, `domain/document.ts`, `server/build/runner.ts`, `server/build/stages/shared.ts`, tests | build and document tests pass |
| [x] | B3.2 | `views` stage: hero, a first shell from the hero alone (`trellis2-coarse`), guides rendered from it, AnyAngle per camera, close-ups, gates, redraws with new seeds, previews and pictures live | `server/build/stages/views.ts`, `domain/views.ts`, tests | planning tests pass |
| [x] | B3.3 | `shape` stage: Pixal3D multi-view, `shell_prepare`, guide re-render, redraw-and-rebuild rounds, Hi3D trial chosen by reprojection | `server/build/stages/shape.ts`, tests | round logic tests pass |
| [x] | B3.4 | `detail` stage: Sapiens2 per view and close-up, `surface_fit` | `server/build/stages/detail.ts`, tests | plan tests pass |
| [x] | B3.5 | `anatomy` and `topology` stages | `server/build/stages/anatomy.ts`, `topology.ts`, tests | plan tests pass |
| [x] | B3.6 | `texture` and `face` stages | `server/build/stages/texture.ts` (rewrite), `face.ts`, tests | plan tests pass |
| [x] | B3.7 | `flesh`, `rig` and `export` stages | `server/build/stages/flesh.ts` (rewrite), `rig.ts`, `export.ts`, tests | plan tests pass |
| [x] | B3.8 | Live server: pictures live for every stage, ComfyUI previews per human, new mesh layers, cleanup on rerun | `server/build/live-body.ts`, `server/context.ts`, tests | live tests pass |
| [x] | B3.9 | Bit: tools (`run`, `run_all`, `stop`, `status`, `look`, `measure`, `views`, `redraw`, `approve`, `compare`, `landmarks`, `face_test`, `pose`, `settings`), State with every gate and failure reason, `/config`; docs teach the loop (look at every picture, fix, never pass a failing gate); version bumps; clear the 13 existing null-value type errors in `profile.ts` and the existing failing "what runs now" test in `agent-numbers.test.ts` | `server/agent/tools.ts`, `server/agent/profile.ts`, `contracts/agent-docs.ts`, `defaultSettings/agents/profiles/modeling.md`, `defaultSettings/agents/toolsets/modeling.md`, tests | tool schema and numbers tests pass |
| [x] | B3.10 | Server functions and client API for the page's own actions (list views and gates, redraw, approve, picture and part files) | `server/service.ts`, `client/api.ts`, `src/routes/api/modeling/**` (new routes only), tests | service tests pass |

### Wave 4: client (parallel)

| Done | Id | Task | Files | Done when |
|---|---|---|---|---|
| [x] | B4.1 | Pipeline rail and the new stage panels; old panels off the rail | `client/item/item-page.tsx`, `client/item/pipeline-rail.tsx`, `client/item/stages/{shape,detail,anatomy,topology,texture,face,flesh}-panel.tsx` | page renders every stage |
| [ ] | B4.2 | Views panel: every camera live (preview while drawing), gate badges and numbers, guide overlay, picture viewer, redraw and approve by hand | `client/item/stages/views-panel.tsx` | renders with live fixtures |
| [x] | B4.3 | Viewer: new layers, loops and wireframe, textured topology, face shape and pose preview, live always, stale cleanup | `client/viewer/human-scene.ts`, `live-part.ts`, `live-body.tsx`, `human-viewer.tsx` | viewer tests pass |
| [x] | B4.4 | Design panel: style preset (realistic now; registry ready for more), brief | `client/item/stages/design-panel.tsx`, `domain/styles.ts` | renders; preset saved |

### Wave 5: me, integration

| Done | Id | Task | Done when |
|---|---|---|---|
| [ ] | W5.1 | Serial checks: `bun run check`, modeling tests, anatomy pytest in the test-tag image, Blender verifies, Conductor tests | all green |
| [x] | W5.2 | Dev server log and every 3D page load; re-save importers if Vite answers 500 | pages load clean |
| [x] | W5.3 | Rebuild anatomy, ComfyUI and Blender images through Setup, restarts gated on idle GPUs | services healthy |
| [ ] | W5.4 | Look at every screen at real size and narrow; fix what I find | screens pass my audit |

## 7. First measurements (through the app, `zz-` workspace, Bit driving)

| Done | Id | Question | Decides |
|---|---|---|---|
| [ ] | M1 | Pixal3D at 2, 4, 8 and 18 views: outline IoU, reprojection, time, VRAM | view count |
| [ ] | M2 | Hi3D at 512 and 1024 on 24 GB against Pixal3D 1536, scored by reprojection | Hi3D in or out |
| [ ] | M3 | Sapiens2 1B-4K on bare skin: detail kept, agreement across overlapping views | detail supervision |
| [ ] | M4 | Qwen 2.1 anatomy bake-off: hero and close-ups, LoRAs on and off, against Krea 2 | drawing setup |
| [ ] | M5 | Designed loops against plain QuadWild: valence, loop closure, deformation error over the poses | topology defaults |
| [ ] | M6 | Face: blink, jaw open, smile closure and penetration | face solver settings |
| [ ] | M7 | Correctives: error against the simulation, file size; libuipc against the xpbd solver | simulation engine |

## 8. Done for the whole engine

- [ ] Bit takes one brief to an exported, rigged human with no hand edits, in a `zz-` workspace.
- [ ] Every step, picture, mesh and number of that run showed live; a rerun cleaned up after itself.
- [ ] Every gate passed; the user approved the looks.
- [ ] The export loads in Blender and Unreal with its clips, face shapes and correctives.

## 9. Your decisions

1. Restore the deleted `human_fit` render and bake code from git into the anatomy worker. Default: yes.
2. The retired v4 code (skin generator, mold): keep in the tree unwired, or delete after the new stages pass. Until then the retired stages' panels (fit, mold, skeleton, muscles, skin) and the mold stage executor stay unwired and outside the type check (`apps/desktop/tsconfig.json` `exclude`); most were never committed, so deleting them cannot be undone from git.
3. Simulation engine: chosen by M7.
4. Hi3D: chosen by M2.
