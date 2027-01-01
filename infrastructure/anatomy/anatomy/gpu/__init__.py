"""Differentiable rendering and texture baking on the worker's GPU, for the template-free engine's GPU ops (3d-plan.md):
nvdiffrast rasterization (raster), second-order spherical-harmonics light (light), the fit's losses (losses), one midpoint
subdivision that carries UVs and skin weights (subdivide) and the view-weighted robust bake with its derived maps (bake).
Restored from the 31 Oct human_fit pack without its body-rig parts. Only raster imports nvdiffrast, and only when a
context is made, so the rest runs on any torch build and the CPU tests need no GPU."""
