"""Tissue simulation on the grown layers, the CPU path of docs/design.md §9 (spec/simulation.md): torch float64, deterministic.

- `tets`: the layers' tet mesh (labels, materials, fibres, bone pins, inter-layer attachments, the render embedding), `tets.npz`.
- `xpbd`: XPBD with substeps (Macklin & Müller): stable Neo-Hookean, fibre activation, strain limits, bone attachments, SDF
  colliders with friction, sliding skin, gravity and damping; parallel Gauss–Seidel over a tet colouring.
- `sph`: position-based fluids (Macklin & Müller 2013) with XSPH viscosity, cohesion, SDF boundaries and an emitter.
- `flesh`: the flesh dials → per-region tissue arrays for the solver, `softness.bin` and the soft-region report.
- `bake`: state lists → per-frame render positions → a PCA basis (`bake.npz`) and glTF morph targets with a weights track.

Units: the solvers work in SI (metres, kilograms, seconds, pascals) like the GLBs they read; authored values (pose
translations, colliders, emitter positions) and `field.Node` colliders are in millimetres, the body plan's unit.
"""
