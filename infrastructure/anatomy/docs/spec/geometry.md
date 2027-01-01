# Geometry stack: fields, extraction, topology, UVs, detail

Decisions for how a body plan becomes a mesh. Evidence tags: **F** fetched source, **C** arithmetic, **UNVERIFIED** design judgement awaiting a benchmark or source.

## 1. Representation per layer

| Layer | Field | Blend | Notes |
|---|---|---|---|
| Bones | analytic signed distance primitives per bone class (swept superellipse for long bones, thickness-over-surface for flat, primitive clusters for irregular) | hard `min` | rigid; joints are socket shapes from the bone records |
| Muscles | skeleton-driven tubes with a prescribed radius profile along the routed centerline (SCALe-invariant integral surfaces, Zanni 2013: radius is a parameter, not emergent; F hal-00863523) | n-ary exponential smooth-min among muscles, k 1–3 mm, so seams stay; `max(muscle, -bone)` keeps muscle out of bone | each primitive evaluated only inside its padded box (COAP pattern, F ar5iv 2204.06184) |
| Fascia | zero-thickness sheets/cords as clamps on the fat thickness field | — | ITB, linea alba, thoracolumbar fascia, Achilles, patellar tendon |
| Volumes | ellipsoid and tube primitives (viscera, breast gland, pelvic organs, genital structures, eyes, teeth, cartilage) | smooth-min k 2–5 mm | from `volumes.json` |
| Fat | `f_fat = f_inner − t(x)`; `t` interpolates the regions of `fat.json`; then a large-k smooth-min against a coarse body envelope so fat fills inter-muscle valleys | smooth offset | the "skin slides over tissue" look is this low-pass |
| Skin | `f_skin = f_fat − t_skin(region)`; re-distance; 1–2 voxel mean-curvature smoothing; creases as narrow negative fields on the crease lines | gradient-aware union only when posing (implicit skinning, Vaillant 2013, F bath.ac.uk) | fingers, nails, eyelids, ears unioned with k ≤ 1 mm |

Smooth-min facts (F ianstranathan.github.io, glslify): polynomial smin is C1 only and order-dependent; exponential and power variants are order-independent and n-ary (S iquilezles). Rule: fold muscle fields in a fixed anatomical id order or use the exponential form; always re-distance before offsetting, since any smooth union is a bound, not an exact distance (UNVERIFIED as a general claim, standard practice).

## 2. Grid

| Voxel | Dense cells (1.8 × 0.6 × 0.4 m) | float32 | Narrow band ±3 (skin area ≈ 2 m²) |
|---|---|---|---|
| 2 mm | 54 M | 216 MB | ≈ 3.5 M cells, 14 MB |
| 1.5 mm | 128 M | 512 MB | — |
| 1 mm | 432 M | 1.73 GB | ≈ 14 M cells, 56 MB |

(C from research 08.) Body at 2 mm, sub-grids at 0.75 mm for hands, feet, face and genitalia; micro detail never in geometry. Marching cubes yields ≈ 1 M triangles at 2 mm, ≈ 4 M at 1 mm (C).

Libraries: OpenVDB 12.x (Apache-2.0 since 12.0, nanobind Python bindings; F openvdb.org) for level sets, mesh↔level set and `convertToPolygons(adaptivity)`; whether the nanobind module exposes CSG is UNVERIFIED, so CSG runs on the torch grid. NVIDIA Warp 1.18 (Apache-2.0, CPU and CUDA, sparse marching cubes and NanoVDB examples; F github.com/NVIDIA/warp) is the GPU evaluation path. Torch CPU is the worker's evaluation path; the field code is one module.

## 3. Extraction

- Forward generation: marching cubes (scikit-image 0.26 `marching_cubes`, Lewiner; F scikit-image docs) or OpenVDB polygons. Skin is smooth; sharp passes only for nails, teeth and eyelid margins as separate small level sets (UNVERIFIED design).
- Fitting: FlexiCubes (Apache-2.0 in Kaolin ≥ 0.15; differentiable Dual Marching Cubes; F github nv-tlabs/FlexiCubes, arXiv 2308.05371) so gradients flow from image losses to field values to plan parameters. DMTet is superseded by it.

## 4. Topology: the species canonical mesh

Every body of a species shares one quad topology, so UVs, loops, weights and bakes transfer by construction. The canonical mesh is **generated**, not sculpted:

1. Build the plan at mean dials; extract at 2 mm.
2. Quad remesh once with guide fields from the plan: ring curves at elbow, knee, wrist, ankle, neck, waist; concentric loops at eyes, mouth, nostrils, ears, nipples, umbilicus, anus and vulva or glans; cross field tangent to bone axes along limbs. Remeshers: QuadWild (feature-line driven, GPL-3.0, needs Gurobi; F github nicopietroni/quadwild) or QuadriFlow (MIT with `BUILD_FREE_LICENSE`; F github hjwdzh/QuadriFlow) or Instant Meshes (BSD-style; sub-second for hundreds of thousands of faces; F igl.ethz.ch). The remesher sits behind one interface and the result is checked, not trusted.
3. Store the canonical mesh **relative to the plan**: every vertex as (nearest skeleton segment, parameter along it, direction in the segment frame, offset along the field gradient). This is a species asset computed by our code from our plan, versioned with the plan.
4. Every new body: evaluate those relative coordinates on the new skeleton, project along the gradient onto the new level set, relax tangentially, check quad quality. No per-body remesh.

Budgets (UNVERIFIED, validated by posing tests): base 40–60k quads with dense hands, feet, face and genitalia; subdivision ×1 (160–240k) carries displacement; ×2 for hero renders; a decimated 8–15k triangle preview for the viewer's cheap path.

Deformation rules to encode as guide curves (UNVERIFIED rules of thumb, checked deterministically by posing at joint extremes and measuring edge-length ratios and angles): three loops across elbow and knee, poles off the bending region at shoulder and hip, ≥ 3 loops per finger segment, radial loops around orifices with even spacing for stretch, 3–5 concentric loops around eyes and mouth continuing into the nasolabial fold.

## 5. UVs

Seams are plan data: named landmark paths (midline back, inner limbs, under the jaw, around the scalp). The canonical mesh is unwrapped once (xatlas, MIT; Python `xatlas.parametrize`; F github jpcy/xatlas, mworchel/xatlas-python) with those seams, packed into a fixed UDIM layout, and the UV array is copied to every body.

| Tile | Region | Size |
|---|---|---|
| 1001–1004 | torso front/back, legs, arms | 8K each |
| 1005–1006 | head front, head back and ears | 8K |
| 1007 | hands and feet | 8K |
| 1008 | genitalia and perineum | 8K |

Texel density (C): one 4K for the whole body is ≈ 0.34 mm/px at 100 % usage; 8K halves that; pore scale (0.25–0.5 mm) needs the tile layout above.

## 6. Micro detail

- Pores: Poisson-disc dimples with radius 0.1–0.25 mm and per-region density (face 400–800 /cm² vs ≈ 50 on limbs per patent snippets; cheek visible pores 250–500 µm; figures conflict across sources, S PMC4337418) into a 16-bit displacement per tile plus a derived normal map. Mesostructure at 4K and microstructure at 16K is the published studio scale (Graham 2013, F vgl.ict.usc.edu/Research/Microgeometry).
- Fine wrinkles: anisotropic ridge noise along a tension-line direction field defined on the canonical mesh (two perpendicular families; parameters UNVERIFIED, no sourced table).
- Deformation: Nagano 2015 anisotropic blur along stretch and sharpen across (F vgl.ict.usc.edu/Research/SkinStretch); reimplemented from the paper, the released shaders are non-commercial.

## 7. Rig, weights, tets

- Joints from the skeleton; weights by bounded biharmonic weights on a tet mesh of the body with bones as handles (libigl, MPL-2.0 core; F igl.ethz.ch/projects/bbw, github libigl).
- Tets by fTetWild (MPL-2.0; defaults edge length diag/20, envelope diag/1000; F github wildmeshing/fTetWild); speed at 50–200k tets UNVERIFIED, benchmark in phase 2.
- Geodesic direction fields (pores, wrinkles, weights smoothing) with potpourri3d (MIT; F github nmwsharp/potpourri3d).

## 8. Export

- glTF 2.0: skin (4 joints per vertex per set, extra sets allowed), morph targets unlimited but clients only need 8 morphed attributes (F registry.khronos.org glTF 2.0), so facial and corrective targets are bone-driven or split into sets; textures as KTX2 (UASTC for normal, roughness and displacement, ETC1S for color; sizes multiples of 4; F KHR_texture_basisu README). No ratified glTF subsurface: `KHR_materials_subsurface` is an initial draft (F extensions index); the viewer reads a subsurface map from extras.
- USD (UsdSkel: joints, bind transforms, SkelAnimation, BlendShape binding; F openusd.org) for long bakes; Alembic for vertex caches (Blender imports as Mesh Sequence Cache; F docs.blender.org).

## 9. Expected cost per body (UNVERIFIED estimates, measured in phase 2)

| Step | CPU 16 cores | GPU |
|---|---|---|
| field evaluation at 2 mm, 300 primitives | seconds to tens of seconds | < 1 s |
| extraction | 1–5 s | — |
| canonical conform and relax | 1–5 s | — |
| detail synthesis for 8 tiles | 10–60 s | seconds |
| KTX2 encode and export | 10–60 s | — |
| total | 1–3 min | 20–60 s plus export |

## 10. Open items

Exact smooth-min references (Quilez page unreachable), Vaillant operator formula, pyopenvdb CSG availability, remesher runtimes, edge-loop rules as sourced practice, tension-line parameters, fTetWild timings.
