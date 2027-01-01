# ComfyUI service

ComfyUI runs every picture, edit, video, music and mesh workflow the app uses. One CUDA image runs as two containers:

- `comfyui` is the image engine, at `<gateway>/comfyui`.
- `comfyui-video` is the video engine, at `<gateway>/comfyui-video`, pinned to its own card.

Conductor's pool shares the work between them. Video runs only on the video card. Everything else goes to whichever card is free. With the video engine turned off (one-GPU machines), the image engine runs everything.

Neither container publishes a port. Both sit behind the Traefik gateway (`http://127.0.0.1:3000` by default) and are started by Conductor once runtime setup has a valid model library and GPU assignment.

## Workflows

The workflows are in `infrastructure/configuration/workflows/comfyui/`, one JSON file each. Every file declares its typed parameters and named outputs, and holds a ComfyUI API graph with `{{parameter}}` placeholders. The app compiles and submits them through `apps/desktop/src/server/comfy/`. Nodes marked `_when` drop out when their parameter is unset, so one file covers its optional parts.

They are grouped by engine:

| Group | Workflows |
|---|---|
| Qwen-Image 2.1 | `qwen-image-generate`, `-edit`, `-edit-consistency`, `-control`, `-edit-control`, `-enhance`, `-forge` |
| SDXL | `sdxl-generate` (second pass, face pass, detail pass), `-edit`, `-control`, `-detail` |
| Other image engines | FLUX.1 [dev], Krea 2, FLUX 3 Image Klein, MOSS-Image, Anima, Z-Image, Pony V7, Chroma, HiDream O1, MiniMax H3 Image, Ideogram 4 and 4.6, Ming-Image, SenseNova U1.6, Fibo 2 |
| Video | `minimax-h3-fl2va` (first/last frame), `minimax-h3-ref2va` (references), plus refine, face, audio, interpolation and upscale passes |
| Music | `minimax-music3` |
| 3D | `pixal3d-coarse`, `trellis2-coarse`, `hunyuan-coarse`, `hi3d-refine`, `hunyuan21-paint`, `skintokens-rig`, turnaround and body helpers |
| Model Studio | `forge-features`, `forge-compose`, `model-merge`, `model-merge-save`, `model-merge-analyze` |
| Plain image | `image-resize`, `birefnet-mask`, `kandinsky-imagesr-enhance` |

To add a model, add a workflow file and its engine declaration in the app's catalog. Don't hard-code a model in a graph.

## Node packs

AIStudio's own packs are in `nodes/`. Most are bind-mounted read-only, so editing one needs only a service restart. `aistudio_control` is baked into the image, so it needs a rebuild.

| Pack | What it does |
|---|---|
| `aistudio_control` | Pose from JSON, pose tracks, layout tracks, body-region masks |
| `lora_forge` | LoRA Forge: LoRAs as SVD side branches, activation traces, composing a new LoRA |
| `model_merge` | Merge Exp: recipe merges in RAM, analysis, traces, saving |
| `character_mesh`, `character_multiview` | Mesh normalization and loading, turnaround view helpers |
| `sapiens2`, `skintokens`, `aistudio_qwen3tts`, `krea2_pose` | Normals and segmentation, SkinTokens rigging, Qwen3-TTS, Krea 2 pose control |
| `hunyuan_character`, `unirig_character` | The earlier Hunyuan/UniRig path, no longer used |

`nodes/pixal3d` and `nodes/ultrashape` ship empty. They are mount points for a Pixal3D (TRELLIS.2) fork and an UltraShape 1.0 fork, which aren't part of this repository. ComfyUI starts without them, and the workflows that use them fail until a fork is cloned into the folder.

Third-party packs (ComfyUI Manager, Impact Pack, KJNodes, controlnet_aux, GGUF, Hi3D, frame interpolation, FlashVSR and others) are installed in the image at pinned commits by `container/cuda/Dockerfile`.

## Models

All weights come from Weightroom. Its ComfyUI view is mounted read-only at `/models`. `infrastructure/configuration/models/comfyui.json` lists every file by pipeline stage, with its pinned source revision, SHA-256 and the exact name the workflows load. The app has Weightroom fetch a stage before the first run that needs it. ComfyUI never downloads anything at run time.

To add a model, add it to that manifest. Don't copy files into the view or into this folder.

## Building and running on its own

Conductor normally builds and starts this service. To build the image by hand:

```bash
cp infrastructure/configuration/services/comfyui/local.env.example infrastructure/configuration/services/comfyui/local.env
```
```bash
docker compose --profile managed build comfyui
```

For a standalone start, set `COMFY_GPU` in that `local.env` to the UUID of the card to use (`nvidia-smi -L` lists them). Extra model folders go in `extra-model-paths.local.yaml`, beside its example. Linux hosts need the [NVIDIA runtime registered](../configuration/README.md#gpu-compute-backends) first.

CUDA is the only backend. `container/cuda/Dockerfile` builds the image, and `infrastructure/configuration/services/comfyui/cuda/compose.yaml` adds the NVIDIA runtime and the GPU selection to the common service definition. Conductor passes each engine's card by UUID through `NVIDIA_VISIBLE_DEVICES`. Don't add Docker `gpus` requests, `--cuda-device` or `--default-device`, which bypass that.

## Local data

`data/` holds ComfyUI's input, user and custom-node folders. It is git-ignored and kept out of the image build. ComfyUI's temp folder is a RAM disk that empties on restart. The app uploads its inputs there and copies results into the workspace.

## Licences

Several models have restrictive licences:

- Qwen-Image 2.1, its consistency LoRA and the texture-fix VAE are under the Qwen Research License, which is non-commercial.
- MiniMax H3 is under the MiniMax H3 Community License. Its permitted territory excludes the US, the EU, the UK and South Korea.
- UltraShape's weights are Apache-2.0, but its code derives from Hunyuan3D 2.1, which is under Tencent's non-commercial licence.

Check each model's card before using its output.
