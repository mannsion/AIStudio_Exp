# Traefik gateway infrastructure

Read root `AGENTS.md` and this service's `README.md`. The canonical deployment is `infrastructure/configuration/services/traefik/compose.yaml`; scripts in this service reuse root Compose.

- Only Traefik publishes a host port, bound to loopback (`AISTUDIO_PORT`, default 3000) and, when the machine-local `local.env` sets `AISTUDIO_LAN_ADDRESS`, to that one LAN address as well (never a wildcard). App, Conductor and all other services are Docker containers on private networks. Do not reintroduce host networking, direct app/proxy ports or file-provider host routes.
- Each service owns its route labels in the central `services/<service>/compose.yaml`. Weightroom keeps its own Compose definition, with the AIStudio-owned `services/weightroom/traefik.yaml` override merged onto it. Give specific prefixes higher priority than the app catchall and strip their prefix before forwarding. Anchor every path rule (`Path(`/x`) || PathPrefix(`/x/`)`): a bare `PathPrefix(`/comfyui`)` also matches `/comfyui-video`.
- Register new services in the central startup catalog with dependencies, route, readiness and capabilities as well as their Compose definition. Conductor uses that catalog for setup and lifecycle; no service-specific orchestration code should be required.
- Keep the browser on its isolated egress network. Traefik joins both networks only to forward incoming authenticated requests; other app services do not join browser egress.
- `/ping` shares the one entrypoint. Keep the dashboard, extra listener, telemetry and TLS off unless specifically requested.
- Validate changes with `docker compose config --quiet` without starting services or printing rendered environment/credentials. New scripts use PowerShell 7+. Never run formatters.
