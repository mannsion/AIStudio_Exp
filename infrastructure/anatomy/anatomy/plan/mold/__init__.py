"""The mold: the deterministic DNA solve that fits the procedural human to drawn views (docs/design.md §7.1–7.2, spec/molding.md).

`rig` is the camera rig (8 body and 3 head orthographic cameras framed from the body, pixel mapping of contracts/api.ts
`MoldCamera`); `raster` fills a mesh's silhouette on a camera's pixel grid exactly and measures masks (IoU, contour distance);
`triangulate` lifts keypoints seen in several views to 3D by linear least squares and turns drawn/ours ratios into segment and
face ratios; `supports` slices our skin at every 10 mm of height, matches each view's mask intervals against ours and turns the
silhouette edges into the supports `anatomy.plan.inverse` fits; `dials` holds the pure estimates (girth from support offsets,
breast and bulk changes, bounds, rounding); `overlay` draws our contour and the drawing's over the drawing. The op that runs
them is `anatomy/ops/plan_mold.py`. No model judges anything: every number is measured.
"""
