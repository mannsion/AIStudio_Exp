# Simulation: muscle, fat, skin, canals, fluids

Tissue is simulated on the grown layers. Evidence tags: **F** fetched, **S** snippet, **ESTIMATE**, **UNVERIFIED**.

## 1. Engine survey (what exists, Oct 2026)

| Engine | Representation | Muscle activation | Contact | Device | License | Source |
|---|---|---|---|---|---|---|
| Genesis 1.4.5 | unified rigid, FEM tets, MPM, SPH, PBD; IPC extra via pyuipc | yes: `FEM.Muscle` per tet with fiber direction and per-group actuation; `linear` or `stable_neohookean` | impulse coupler (deprecating), SAP (rigid–FEM), IPC coupler | GPU; CPU install exists | Apache-2.0 | F github Genesis-Embodied-AI/Genesis, docs soft_robots |
| Newton (on Warp) | XPBD, VBD (vertex-triangle and edge-edge self-contact), Style3D, ImplicitMPM, MuJoCo-Warp | tendons only; no volumetric muscle | VBD experimental | GPU, CPU device possible | Apache-2.0 | F github newton-physics/newton |
| NVIDIA Warp 1.18 | kernel language; `warp.fem` examples | you write it | you write it | CPU and CUDA (R580+, sm_75+) | Apache-2.0 | F github NVIDIA/warp |
| libuipc / pyuipc 0.0.29 | GPU IPC: FEM tets (stable neo-Hookean), shells with bending, affine bodies, cloth, rods, joints | none | guaranteed intersection-free | CUDA 12.8 wheels, driver 525.60+ | Apache-2.0 | F pypi pyuipc |
| IPC Toolkit (`ipctk`) | barrier, CCD, distance and friction potentials | none | IPC pieces | CPU | MIT | F github ipc-sim/ipc-toolkit |
| Codim-IPC | shells, rods, strain limiting as a C² barrier honoring limits down to 0.1 % | none | IPC | CPU | Apache-2.0 | F github ipc-sim/Codim-IPC, arxiv 2012.04457 (S) |
| MuJoCo 3.x | flex (tets) | tendon muscles (Hill-type FLV), not volumetric | flex contacts | CPU, Warp backend via Newton | Apache-2.0 | F mujoco docs |
| SPlisHSPlasH | SPH: DFSPH, IISPH, PBF…; implicit viscosity (Weiler 2018…), surface tension, elastic solids, two-way coupling with deformables | — | — | CPU, GPU neighbor search | MIT | F github InteractiveComputerGraphics/SPlisHSPlasH |
| Taichi 1.7.4 | MLS-MPM examples | you write it | you write it | CPU, CUDA, Vulkan | Apache-2.0 | F github taichi-dev/taichi |
| SOFA, PolyFEM, PhysX 5, Chrono, Blender soft body | medical FEM / C++ FEM / Omniverse deformables / FEA / spring soft body | none ready | varies | varies | LGPL / MIT / BSD / BSD / GPL | F research 09 |

Ziva was discontinued in 2024 (S). Unreal's ML Deformer needs 5,000–25,000 posed frames of offline simulation per character (F dev.epicgames.com): learned deformers are trained from a physical solve, so the physical solve comes first.

## 2. Layers and solvers

| Layer | Representation | Material (from `soft-tissue.md`, `pelvis-genitalia.md`) | Solver, GPU lane | Solver, CPU worker |
|---|---|---|---|---|
| bones | rigid, kinematic from pose | — | boundary conditions | same |
| muscles | tets with per-tet fiber direction; activation scalar per muscle; transversely isotropic stable neo-Hookean plus active fiber stress; tendon tets stiff and pinned to bone | passive 10–50 kPa, incompressible | Genesis `FEM.Muscle` baseline; Newton VBD with a custom fiber term if more control is needed | Warp CPU kernels of the same model (slow path) |
| fat | compliant tets, volume preservation, strain limiting, painted stiffness, weak tunable attachment to muscle (the MPC "Sumo" pattern; F mpcvfx.com Detective Pikachu) | 6–58 kPa, ρ 0.92 | same solver, softer | Newton XPBD on CPU |
| skin | triangle shell: membrane + bending, strain limit, stiff normal and weak tangential attachment to the fat surface (sliding skin; F USPTO 9251618) | dermis 49–286 kPa | libuipc shell | Codim-IPC |
| canals and orifices | thin tet or shell tubes with rest radius per station from the pelvic spec; strain limit per tissue as a Codim-IPC barrier parameter | from `pelvis-genitalia.md` | pyuipc (intersection-free with inserted rigid or soft objects) | IPC Toolkit + own Newton solver |
| inserted objects | affine bodies or soft | — | libuipc ABD | — |
| fluids | SPH particles for volumes that matter (DFSPH + implicit viscosity + surface tension), two-way coupling with deformables; thin films as wetness maps on the skin (design choice, no source) | yield stress 0.05–3 Pa and shear-thinning for mucus-like fluids (S arxiv 2510.15562); semen volume and density from the pelvic spec | Genesis SPH / Taichi MLS-MPM | SPlisHSPlasH (needs a build for Python ≥ 3.11; wheels stop at 3.10) |

Jiggle: full solve for bakes; the existing modal path (`human_flesh`: cage, passive sag, eigenpairs) stays the cheap preview and produces the per-region frequency and damping summary the viewer uses.

## 3. States and bakes

A state list drives bakes: activation curves per muscle group (flex, relax, breathing cycle), poses from `plan_pose`, arousal (engorgement volumes and lubrication emission from the pelvic spec), erection, canal stretch with a collider path, fluid emission events. Each bake is a fixed-topology vertex cache.

| Output | Format |
|---|---|
| authoring cache | Alembic or per-frame position arrays (fixed topology; Blender imports Alembic as Mesh Sequence Cache) |
| web playback | glTF morph targets of a PCA basis of the per-frame deltas, driven by a weights track; three.js stores morph data in float textures so the practical limit is memory (S discourse.threejs.org); verified in phase 7 on the real vertex count |
| skeleton + corrections | bones drive pose; a PCA correction set handles flesh, as Unreal's Neural Morph Model does |
| live preview | baked playback for the body; the existing verlet jiggle for interaction; no in-browser full-body solve (WebGPU tet FEM exists, Tetrament, no numbers; F github zalo/Tetrament) |

## 4. Cost (ESTIMATE, benchmark in phase 7)

Only sourced anchor: StiffGIPC on an RTX 4090 ran 171k- and 558k-tet scenes in 134 s and 307 s total and a 265k-triangle contact scene at 1.56 s per 5 ms step (F arxiv 2411.06224).

| Case | Estimate |
|---|---|
| IPC step with canal contact, 150k tets, GPU | 0.3–2 s per 5–10 ms step |
| XPBD/VBD pass without IPC, GPU | 5–30 ms per step |
| IPC on CPU | seconds to tens of seconds per step |

A 10 s bake at 60 fps with contact is therefore minutes on the GPU lane and hours on CPU; contact-free bakes (breathing, jiggle, flexing) run on the worker.

## 5. Docker

All GPU-lane packages install by pip on Linux x86-64 (warp-lang, newton, pyuipc, genesis-world). Pin: Warp 1.18 needs driver R580+, pyuipc 525.60+; the ComfyUI image already carries CUDA, so the GPU lane is a Conductor lane on the ComfyUI image or a sibling worker image built from the anatomy service. SOFA is skipped (binary distribution tied to a Python build).

## 6. Open items

Tissue maximum stretch ratios beyond the pelvic spec's childbirth bounds; Warp CPU tet speed on 16 cores; glTF/three.js morph limits at the real vertex count; thin-film method; SPlisHSPlasH Python ≥ 3.11 build; Genesis muscle together with IPC canal contact in one scene.
