# Traefik gateway

Traefik is AIStudio's only published entry point: `http://127.0.0.1:3000`, configurable with `AISTUDIO_PORT` in `infrastructure/configuration/services/traefik/local.env`; with `AISTUDIO_LAN_ADDRESS` set there (one LAN address of this machine) it listens on that address too, so other computers on that network reach AIStudio in dev and release alike. The app and all services run in Docker on private networks. Docker Desktop host networking is not required.

| Path | Private backend |
|---|---|
| `/` | App container, port 3100; lowest route priority |
| `/conductor` | Conductor, port 8791; model routing and setup/control |
| `/weightroom` | Weightroom, port 8793; exact path redirects to its trailing slash |
| `/comfyui` | ComfyUI image engine, port 8188; WebSocket progress supported |
| `/comfyui-video` | ComfyUI video engine, port 8188 |
| `/media` | Media (FFmpeg), port 8791 (`MEDIA_PORT`) |
| `/vision` | Vision, port 8792 (`VISION_PORT`) |
| `/blender` | Blender, port 8766 (`BLENDER_PORT`) |
| `/browser` | Browser, port 8792 (`BROWSER_PORT`); isolated egress network |

Each AIStudio service declares its Docker labels in `infrastructure/configuration/services/<service>/compose.yaml`. Weightroom remains untouched: its labels are added through `infrastructure/configuration/services/weightroom/traefik.yaml` by root Compose. Only the dev server uses the file provider (below). Services are opt-in with `traefik.enable=true`; prefixes are stripped before forwarding.

Docker routes remain registered while their containers await health checks. With no healthy backend, the gateway returns service unavailability instead of falling through to the app's HTML page. Readiness also tolerates the bounded Docker-provider propagation window; an HTML response never proves service health.

`bun run release` starts the bootstrap group (Traefik, Conductor, app) and opens the app in the browser, where runtime setup comes first; `bun run desktop` does the same with the dev server in place of the app container. Conductor brings up configured dependencies while the UI reports progress. `bun run up` starts the foundation (Traefik, Conductor); `bun run down` stops it. Services remain running until explicitly stopped.

Traefik joins both the default stack network and the browser's egress network. Other application services do not join browser egress. Only the gateway publishes a port. Docker socket discovery is mounted read-only; the dashboard, TLS, telemetry and access logging are disabled in the canonical Compose definition. Gateway health uses `/ping` on the same entry point.

Local HMR uses the file provider’s `infrastructure/configuration/services/traefik/dynamic/` directory. Vite writes its development route only while running and removes it on exit; the route has priority over the release app route while service paths retain their higher priority. `bun run dev` discovers a Docker bridge address for the private Linux listener or uses loopback on Docker Desktop, and sends HMR through the existing gateway port. The `release` profile retains the packaged app container.
