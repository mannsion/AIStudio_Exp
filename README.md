# AIStudio

AIStudio is a studio for making pictures, video, 3D characters and voices with open models, on your own machine and your own NVIDIA cards. You use it in the browser, and it runs as a set of Docker containers behind one local address. The picture, video and 3D models run locally. The chat agents that drive each page use an LLM provider you choose: a cloud account, or a server of your own.

This is an experimental personal project. It is built and used on Linux with NVIDIA GPUs, it changes often, and parts of it break between commits. Read it, take ideas from it, run it if you have the hardware. Don't expect stability.

## What it does

The app is made of plugins. Each one is a page in the workspace tree with its own agent.

- **Image**
  - **Import** brings outside pictures in. Each one is read by the vision service and described by the picture judge.
  - **Make** draws pictures in sessions. Each session is tied to one model line: Qwen-Image 2.1, SDXL (Illustrious, NoobAI, Pony), FLUX.1 [dev], Krea 2, FLUX 3 Image Klein and others. It covers LoRAs, a second pass, face fixes, ControlNet and a keep/discard review of the results.
  - **Edit** has two parts. **Bulk** works on boards of pictures: instruction edits, resizing and 4x upscaling in batches. **Detail** works on one picture with named references, and can turn the camera, change a pose, relight or extend it.
- **Video** makes clips with MiniMax H3, which writes the sound with the picture.
  - **Scratch** is a string of clips, where each clip continues from the end of the one before.
  - **Scripts** is a whole story told scene by scene, over a world of characters, objects and places. A rules engine tracks who is where and who holds what from shot to shot, and every shot's references, frames and prompt are worked out from that.
- **Characters** makes a rigged 3D character from a written description, in one pass. The stages are design, turnaround views and a sculpt (Pixal3D), then skeleton, flesh, skin, paint, hair and rig on a CPU geometry worker. Animation comes after.
- **Sound** does speech with Qwen3-TTS: built-in voices, designed voices, cloned voices, multi-speaker dialogue and a voice bank per workspace.
- **Model Studio**
  - **LoRA Forge** takes LoRAs apart, traces what each part changes in a picture, and puts the useful parts together as a new LoRA.
  - **Merge Exp** merges models inside ComfyUI from a recipe graph, with test renders beside each source.
- **Model Library** is Weightroom, the model manager in `infrastructure/weightroom`. It searches Civitai, Hugging Face and ModelScope, downloads models, and keeps one library that every engine reads.

Everything an agent or a job does is shown on screen while it happens: each step, each tool call, each picture, and progress as it goes. Nothing runs out of sight.

## How it fits together

Traefik is the only thing listening on your machine, at `http://127.0.0.1:3000`. Everything else sits on private Docker networks and is reached through a path on that address.

| Path | Service | What it does |
|---|---|---|
| `/` | App (`apps/desktop`) | The interface and its server: React, TanStack Start, Bun |
| `/conductor` | Conductor | Starts and stops the workers, assigns GPUs, queues jobs, and routes every model API call |
| `/weightroom` | Weightroom | Model search, downloads and the library |
| `/comfyui` | ComfyUI, image engine | Picture, edit and mesh workflows |
| `/comfyui-video` | ComfyUI, video engine | A second container of the same image, pinned to the video card |
| `/media` | Media | FFmpeg: probing, frames, contact sheets, assembly, loudness |
| `/vision` | Vision | Objects, people, body, face and hand points (ONNX Runtime, CPU) |
| `/blender` | Blender | Depth, clay and outline renders of a shot's set (Cycles, CPU) |
| `/browser` | Browser | Headless Chromium the agents use to search and read the web |

A few more workers have no route. The anatomy worker runs the Characters geometry on the CPU. One-shot engine containers in `infrastructure/engines/` run single jobs such as reconstruction, hair, motion and speech.

Conductor owns the GPUs. It finds the NVIDIA cards by UUID, gives each engine its own card, and lets the two ComfyUI containers share the work: video always runs on the video card, and other jobs take whichever card frees up first. On a one-GPU machine the image engine runs everything, with video going first.

## Requirements

- **Linux** with Docker Engine and Docker Compose v2. That's what AIStudio is built and run on. The code has some handling for Docker Desktop on macOS and Windows, but those aren't the target.
- **An NVIDIA GPU with 24 GB of memory.** The pipelines are sized for that. A second card lets video run alongside picture work. CUDA is the only GPU backend.
- **The NVIDIA driver and NVIDIA Container Toolkit**, with the Docker runtime registered (see below).
- **A CPU with AVX2 and FMA** for the vision service. Without them, vision turns itself off.
- **[Bun](https://bun.sh) 1.4 or newer** on the host. It runs the start scripts, the dev server and the tests.
- **Hugging Face and Civitai API tokens.** The model library won't start without both.
- **A lot of disk space for models.** A single image model with its text encoder is tens of gigabytes, and the video and 3D stacks are larger.
- **An LLM provider for the agents.** The catalog ships OpenAI, xAI, Google Gemini, DeepSeek, Cerebras, Meta, Venice, OpenRouter and LLM Gate. You can also add your own server if it speaks the OpenAI or Anthropic API.

## Getting started

Register the NVIDIA runtime with Docker once. Don't make it Docker's default runtime: AIStudio selects it per container.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
```
```bash
sudo systemctl restart docker
```

Clone the repository and start it:

```bash
git clone https://github.com/mannsion/AIStudio_Exp.git && cd AIStudio_Exp
```
```bash
bun run release
```

`release` writes the local configuration files if they don't exist yet. It then builds and starts Traefik, Conductor and the app container, and opens `http://127.0.0.1:3000` in your browser. The first build takes a while.

The app opens on runtime setup:

1. Choose where the model library lives, and enter your Hugging Face and Civitai tokens.
2. Pick a GPU for the image engine and, if you have one, a second for the video engine.
3. Setup starts the services and checks that each one is healthy.

Then go to **Settings › AI Providers** and add the provider the agents should use. **Settings › Plugins** shows each plugin and what it still needs, usually a model download. Models download on first use, with progress shown.

To change the port or other machine settings before the first start, run `bun run init` and edit the `local.env` files it creates (see Configuration below).

### Working on the code

The dev server runs Vite on the host with hot reload, behind the same gateway:

```bash
bun install --cwd apps/desktop
```
```bash
bun run dev
```

Other tasks, all run from the repository root:

| Command | What it does |
|---|---|
| `bun run up` | Starts the foundation (Traefik and Conductor) |
| `bun run down` | Stops every AIStudio container |
| `bun run ps` | Lists them |
| `bun run logs` | Follows their logs |
| `bun run rebuild` | Rebuilds the Weightroom and ComfyUI images and restarts the stack |
| `bun run check` | Type-checks the app |
| `bun run test` | Runs the app, Conductor, Weightroom, media and browser tests |

The tests use temporary folders and fake services. They never touch your workspaces or real providers.

## Configuration

Machine settings are in `infrastructure/configuration/`. Each service has a `local.env.example`. `bun run init` (and every start) copies it to `local.env` if that doesn't exist yet. The `local.env` files are git-ignored, so your values stay on your machine. The ones you are most likely to change:

| File | Setting | Default |
|---|---|---|
| `services/traefik/local.env` | `AISTUDIO_PORT`, the port AIStudio listens on | `3000` |
| `services/traefik/local.env` | `AISTUDIO_LAN_ADDRESS`, an address of this machine to also listen on, so other computers on your network can open AIStudio | empty (localhost only) |
| `bootstrap/local.env` | `AISTUDIO_UID`, `AISTUDIO_GID`, the account the containers run as | the user who first starts AIStudio |
| `services/comfyui/local.env` | `COMFY_RESERVE_VRAM`, GPU memory ComfyUI leaves free, in GB | `2` |
| `services/vision/local.env` | `VISION_THREADS`, CPU threads for vision | all physical cores |

Everything else is app settings, which you edit in the app. The defaults are in `apps/desktop/defaultSettings/`.

## Where your data goes

AIStudio keeps its data in ordinary folders, and nothing is encrypted. The one database is the model library's index: a SQLite file inside the library folder.

| What | Linux | macOS | Windows |
|---|---|---|---|
| Settings, workspaces, credentials | `~/.local/share/aistudio` | `~/Library/Application Support/AIStudio` | `%LOCALAPPDATA%\AIStudio` |
| Model library | `~/.cache/aistudio/models` | `~/Library/Caches/AIStudio/models` | `%LOCALAPPDATA%\AIStudio\cache\models` |

You can move the storage folder in **Settings › Storage**, or with `AISTUDIO_STORAGE_ROOT`. Each workspace is a folder of its own, and its images and videos folders can be on another drive. **Settings › Disk use** lists everything AIStudio has put on disk: workspaces, old storage folders, the model library, and Docker images and build cache. It removes only what you select.

Provider keys and model-source tokens are stored in plain JSON at `<storage>/global/private/secrets.json`, readable only by your user (mode 0600). A workspace password stops the app from opening that workspace without it, but it doesn't encrypt anything.

## What leaves your machine

- Agent requests go to the LLM provider you configured, through Conductor.
- Model searches and downloads go to Civitai, Hugging Face and ModelScope.
- The research browser, when an agent uses it, searches the web and reads pages. It runs on its own network and can't reach your local network.

Picture, video, 3D and speech generation all run locally.

Adult content is off in every new workspace. You turn it on per workspace with its NSFW switch. While it's off, NSFW models, LoRAs and VAEs are hidden everywhere in that workspace, and model pages show only PG-13 examples. While it's on, the agents still refuse sexual content involving anyone under 18.

## Repository layout

```text
apps/desktop/               The app: interface, server, plugins, default settings, tests
infrastructure/
  configuration/            Compose files, service policies, env examples, model manifests, workflows
  conductor/                Control plane, GPU pool, job lanes, agent turns, model API routing
  traefik/                  The gateway
  weightroom/               Model library service, CLI and UI
  comfyui/                  ComfyUI image, its custom node packs and patches
  media/  vision/  blender/  browser/  anatomy/
  engines/                  One-shot engine containers (reconstruction, hair, motion, speech...)
compose.yaml                Entry point for the Docker stack
package.json                Task entry points only
AGENTS.md                   How the repository is put together, and the rules for working in it
```

The `AGENTS.md` files (one at the root, one in each service) are the detailed reference. They are written for coding agents, but they describe what each part does, so read them before changing anything.

## Licence

No licence has been chosen yet, so all rights are reserved for now. One file, `infrastructure/engines/blender/flowtool.py`, comes from CurioMesh and is GPL-3.0-or-later, as its header says.

The models AIStudio downloads each have their own licence, and several are restrictive:

- Qwen-Image 2.1 and its LoRAs are under the Qwen Research License, which is non-commercial.
- MiniMax H3, the video model, is under a community licence. Its permitted territory excludes the US, the EU, the UK and South Korea.

Check a model's page in the library before using what it makes. `infrastructure/comfyui/README.md` lists the main ones.
