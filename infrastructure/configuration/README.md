# Infrastructure configuration

This is the canonical tree for AIStudio-owned operator configuration, model manifests and workflow definitions. Start here when changing how local services run or what the local generation pipeline loads.

| Directory | Responsibility |
|---|---|
| `bootstrap/` | Desktop and Conductor startup, service readiness and configuration needed before the app opens. |
| `services/<service>/` | Service Compose definitions, operator policies, environment examples, ignored machine-local overrides, and launch configuration. |
| `services/comfyui/cuda/compose.yaml` | Implemented CUDA build/runtime override, merged over the common service definition. |
| `services/weightroom/traefik.yaml` | AIStudio's routing override for the unchanged Weightroom submodule. |
| `models/comfyui.json` | Pinned model acquisition and ComfyUI placements, grouped by pipeline stage. |
| `workflows/comfyui/*.json` | Parameterized workflow graphs shared by the desktop and PowerShell runners. |
| `workflows/comfyui/pipelines/` | Character and SkinTokens pipeline inputs. |
| `workflows/comfyui/templates/` | Exportable ComfyUI graph/UI templates. |

Root `compose.yaml` is a thin entry point for `stack.yaml`, loading `bootstrap/local.env` before nested service definitions are interpolated. Machine profile initialization is separate from container lifecycle. Plain `docker compose up` starts the foundation in health order: Traefik, then Conductor. The app container uses the `release` profile and starts independently; browser, Weightroom and inference containers use the `managed` profile so Conductor can start the required workers after setup. Only Traefik publishes a host port (`127.0.0.1:3000` by default). Container routes use labels. With the Compose gateway/network available, `bun run dev` runs only local Vite with HMR through a temporary file-provider route in ignored `services/traefik/dynamic/`; its private listener binds a discovered Docker bridge address or Docker Desktop loopback. The generated route is removed on normal exit, and release startup clears stale owners after interrupted development while preserving a live Vite owner. Development verifies local and gateway-to-host health before publishing its route; blocked host ingress fails with an actionable diagnostic instead of leaving a hanging browser route. Conductor's internal app repository uses the gateway in both modes. The release app also receives `AISTUDIO_STORAGE_ROOT`, `AISTUDIO_CONFIG_DIR` and `AISTUDIO_HOST_PREFIX=/host` and bind-mounts the host root at `/host` with `rslave` propagation so drives mounted later appear (Linux; Docker Desktop needs shared folders). Service data directories retain their existing locations and ownership.

Generic defaults and examples are tracked. Machine-specific `local.env`, Blender `local.json` and `extra-model-paths.local.yaml` stay ignored beside their examples. Their existing values are preserved when relocating the configuration. Never place service tokens or workspace data in this tree.

Implementation remains under `infrastructure/<service>/`: service source, Dockerfiles, PowerShell launchers, tests, build dependency manifests and source patches. Runtime state remains in the existing service `data/` directories.

Weightroom is a separate repository. Its own Compose definition, configuration, model library and settings remain under its ownership. AIStudio's routing, managed profile and transient credential entrypoint override live here; Weightroom keeps its configured UID/GID. Bootstrap selects the existing vendor environment file or its tracked example read-only, uses Weightroom's own location resolver and records the public effective home and selector in `bootstrap/local.env`; no vendor configuration is created or edited.

Desktop preferences, providers, engines, tools and post-unlock policies belong to the settings engine, seeded by `apps/desktop/defaultSettings/`. This infrastructure tree supplies the bootstrap and service/pipeline definitions that must also work before the app opens or when standalone pipeline commands are used.

`bootstrap/startup.json` defines service identities, dependency groups, routes, readiness and supported local/remote modes. No shipped service currently uses a remote connection (the catalog's `allowedModes` still supports it generically); Weightroom, ComfyUI (image and video) and the media engine remain local. LLMs are AI providers outside the stack. The app stores selected connections and GPU UUIDs in the global settings' `app/services`; Conductor validates exclusive GPU allocation before applying it. NVIDIA discovery uses the pinned utility images in `services/conductor/gpu.json`, with no host GPU-index assumptions.

## Event hub

Events between the app and Conductor pass through one hub inside Conductor; there is no separate event service, container or data folder. Fire and forget: an event reaches the subscribers connected at that moment and is gone; nothing is stored, retained or replayed. A subscriber that connects or reconnects gets events from then on and reads current state from its owner (Conductor republishes its state for every new connection; the app's tabs refetch).

- The contract and both sides are `infrastructure/conductor/backplane/` (one package: scopes, topics with their single publisher and payload checks, subjects, config keys, the hub, the socket transport and the test hub).
- The app connects to Conductor's `/events/socket` through the gateway with one WebSocket; its first frame carries Conductor's API token. It reconnects by itself: a handshake the gateway holds while Conductor restarts is retried, and a heartbeat replaces a connection that went silent. An event's `seq` only orders events in flight (seeded from the clock, so a restarted hub never reuses one).
- The hub holds one value per config key and nothing else: `global.conductor` and `workspace.<id>.conductor`, the credential-free effective AI configuration Conductor keeps live contexts from, replaced on write and gone with the process (the app republishes them on reconnect). Credentials never pass through the hub.

## GPU compute backends

The service catalog declares available compute variants separately from hardware devices. CUDA is implemented for ComfyUI, the only CUDA worker. ROCm (AMD) and XPU/oneAPI (Intel) are planned and unavailable: no placeholder directories, builds or runtime fallback are provided. These backends are independent of CPU image architectures such as `amd64` and `arm64`.

`stack.yaml` merges the common service definition with its selected backend override, keeping `project_directory` anchored at the common service folder. `AISTUDIO_COMFYUI_BACKEND` defaults to `cuda` for Compose; Conductor supplies each saved connection's `computeBackend` when rendering worker deployment and rejects unavailable choices. The CUDA ComfyUI Dockerfile is `infrastructure/comfyui/container/cuda/Dockerfile` with service-root context.

On Linux, install NVIDIA Container Toolkit and register its Docker runtime once:

```text
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Do not add `--set-as-default`; ordinary services continue using Docker's normal runtime. Restarting Docker is a host maintenance operation that must be coordinated with running workloads. CUDA workers and the GPU discovery/verification utility select `runtime: nvidia` explicitly and pass their intended UUID through `NVIDIA_VISIBLE_DEVICES`. The host toolkit must support auto/JIT discovery and must not be forced to static `cdi` mode; the installed Toolkit 1.20.0 `auto` path has been verified with UUID selection. Conductor uses that NVIDIA runtime JIT path instead of Docker `gpus`/DeviceRequests resolved through a persistent CDI snapshot. Before admitting a worker it checks the exact physical UUID exposed by that runtime. A generated `/etc/cdi/nvidia.yaml` is not the authority for this launch path, and the application does not modify host NVIDIA configuration or VM passthrough ownership.

`services/browser/policy.json` holds browser pool, network, content and request rules. `services/conductor/policy.json` holds pre-configuration HTTP limits. After unlock, Conductor queue, model relay, agent and tool policies come from the settings-engine `app/conductor` document, with no second mutable service copy.

Traefik and Conductor are the foundation. Compose owns foundation lifecycle through explicit `service_healthy` dependencies. Conductor observes those services and rejects attempts to start, stop or recreate them through its worker API; dependency expansion never adds them to a worker operation. The app uses the shared bounded HTTP readiness protocol directly so foundation startup remains visible before Conductor answers.

AIStudio Conductor and release app declare `pull_policy: build`. Plain `docker compose up` therefore builds current source even when a `:local` image already exists; normal Docker layer caching remains enabled. This prevents an older image from silently omitting new APIs such as the global settings.


`services/weightroom/policy.json` defines the bounded private stdin/tmpfs handoff, API-token archive broker and library-directory checks. Directory probes use the already deployed Conductor image by default, eliminating a separate setup download; an explicit utility image remains configurable. `bootstrap/startup.json` also declares consumer `libraryMounts`, allowing readiness and recreation to follow a changed library location. Source tokens stay in the global settings store and never enter machine environment files or Docker container configuration.
