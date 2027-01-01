# Character pipeline (ComfyUI)

An approved character image in, a plain Blender-ready 3D mesh of that character out. Every step is a separate, parameterized ComfyUI workflow, runs locally on one 24 GB GPU. The app's image engines and agents drive these workflows; Blender rigging is the next stage (not wired yet).

## Workflows

Each file in `infrastructure/configuration/workflows/comfyui/` is one interchangeable workflow: typed parameters, named outputs, and a ComfyUI API graph with `{{parameter}}` placeholders. Image parameters are local files, uploaded automatically. The desktop app runs them through `apps/desktop/src/server/comfy/`.

| Workflow | Use |
|---|---|
| `qwen-image-generate` | Text-to-image (hero). |
| `qwen-image-edit` | Edits that move things: pose, camera angle, zoom, removing clothes. Optional `reference` image. |
| `qwen-image-edit-consistency` | Frame-locked cleanup, local repairs and matching a character or object to up to three reference pictures (`reference`..`reference_3`), with the consistency LoRA. Never for angle or pose changes. |
| `qwen-image-enhance` | Image Edit's increase of resolution: a 4x model upscaler (`upscaler`: 4xRealWebPhoto v4 DAT2 for photos by default, 4xHFA2k RealPLKSR for art, anime and renders) to `refine_width` × `refine_height`, then (`refine`) a light Qwen-Image-2.1 redraw of fine detail at `denoise` (tiled VAE), then (`second_pass`) the same upscaler again and a scale to `width` × `height` for targets above the redraw cap. No LoRAs. |
| `image-resize` | Plain scaling to `width` × `height` (`crop` "center" for another shape), no model. |

Defaults: Comfy-Org's official Qwen-Image-2.1 INT8 ConvRot DiT and INT8 ConvRot Qwen3-VL-8B text encoder, texture-fix VAE (no grain/checkerboard), 40 steps (8 on the official Turbo DiT or with the Turbo LoRA), CFG 1, euler/simple. Every image workflow the app runs also takes `weight_dtype` (UNETLoader's cast while loading) and `attention` (`pytorch attention` or `comfy kitchen attention`), set from the app engine's `performance`. Another image model is added as another workflow file; the character pipeline only passes files between steps.

## Mesh and sharp (Pixal3D / UltraShape nodes)

`nodes/pixal3d` (Pixal3D / TRELLIS.2 fork) and `nodes/ultrashape` (UltraShape 1.0 fork) provide mesh generation and surface-detail refinement nodes for the app's mesh/3D workflows. Both are Git submodules tracking `main` (`git submodule update --init --remote`); `nodes/pixal3d` calls private ComfyUI functions, so a ComfyUI upgrade can break it. UltraShape loads only safetensors from `/models/ultrashape` per run and frees it, outside ComfyUI model management; upstream ships a pickle (`.pt`) that weightroom's model setup converts to safetensors in a network-less container.

## Setup

AIStudio starts this managed worker through runtime setup after its library and GPU assignment are valid. Linux CUDA hosts first need the [NVIDIA runtime registration](../configuration/README.md#gpu-compute-backends).

```powershell
Copy-Item infrastructure/configuration/services/comfyui/local.env.example infrastructure/configuration/services/comfyui/local.env
Copy-Item infrastructure/configuration/services/comfyui/extra-model-paths.local.example.yaml infrastructure/configuration/services/comfyui/extra-model-paths.local.yaml
git submodule update --init --remote
docker compose build comfyui
```

Set a stable NVIDIA UUID in `COMFY_GPU` for standalone startup; models come from weightroom (`infrastructure/weightroom`, its ComfyUI view is mounted at `/models`), ensured against `infrastructure/configuration/models/comfyui.json`. `bun run up` starts the foundation (Traefik, vault, Conductor); Conductor starts this service behind the Traefik gateway (`infrastructure/traefik`) at `http://127.0.0.1:3000/comfyui` (no published port of its own) once setup is valid. Local nodes in `nodes/` are bind-mounted, so node edits need only a service restart.

## Compute variants

`container/cuda/Dockerfile` contains the CUDA image build, with the unchanged service-root build context and `aistudio-comfyui:local` tag. Common storage, routing and lifecycle configuration remains in `infrastructure/configuration/services/comfyui/compose.yaml`; `cuda/compose.yaml` owns the build, NVIDIA runtime, CUDA command and health check. Merged relative paths stay anchored at the common service directory. `AISTUDIO_COMFYUI_BACKEND` selects the override; Conductor derives it from the saved connection’s `computeBackend`.

CUDA is the only available variant. ROCm (AMD) and XPU/oneAPI (Intel) are documented unavailable plans, with no empty folders or launchable definitions. These accelerator backends are independent of container CPU architecture (`amd64` or `arm64`). NVIDIA runtime injection uses the selected UUID; do not add `--default-device`, `--cuda-device` or Docker `gpus`/DeviceRequests that bypass this allocation path.

## Licenses

Qwen-Image-2.1, the consistency LoRA and the texture-fix VAE are under the Qwen Research License (non-commercial). UltraShape's weights are Apache-2.0; its code derives from Hunyuan3D 2.1 under the Tencent Hunyuan non-commercial license. Accepted for proving the pipeline; these will be revisited before commercial use.
