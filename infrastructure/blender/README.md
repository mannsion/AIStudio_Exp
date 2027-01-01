# Blender worker

Blender 5.2 LTS (the official build) as an AIStudio stack worker behind Conductor's `blender` lane: Cycles on the CPU, no GPU. A small HTTP server (`server/`) queues typed tools and dispatches them to a pool of N headless Blender workers (`BLENDER_WORKERS`, default `max(1, cpu_count // 8)`; Unix sockets plus shared memory), each running one job at a time on its main thread and recycled after `BLENDER_WORKER_MAX_JOBS` jobs or `BLENDER_WORKER_MAX_RSS_MB` MB. `BLENDER_EXECUTABLE` names the Blender binary (default: `blender` on PATH). `/health` reports `workers` and `workers_up`. Bound to loopback.

## Tools (`pipeline/tools.py`)

- `render_set`, `render_shot`: a shot's metric set and previz from its own camera.
- `look_body`, `bake_body_maps`, `rig_body`, `hair_body`, `export_body`, `render_body_passes`: the 3D Humans body tools (design §11 in `infrastructure/anatomy/docs/design.md`). Shared helpers are in `pipeline/body_common.py`.
- Stage tools: `render_character`, `bake_surface`, `remesh_quadriflow`, `bone_heat`, `export_rigged`, `face_rig`, `export_character`, `render_turntable`, `export_tissue`, `export_clips`, `build_ragdoll`.

Every tool takes `{"spec": object, "uploads": NAME}` (`render_set` and `render_shot` only a spec). Request and result shapes are in `contracts/api.ts`.

## Tests

Run from this folder with PowerShell 7: `pipeline/tests/Verify-*.ps1`, each running its `verify_*.py` on `blender --background --factory-startup` (the body tools: `Verify-Body*.ps1`). Fixtures live in OS temporary storage.

## Data

Local dependencies, caches and process state stay in Git-ignored `data/`.
