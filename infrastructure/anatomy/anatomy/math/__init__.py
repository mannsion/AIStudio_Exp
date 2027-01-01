"""Registration and surface-math library of the Argon fit (design §7): plain numpy/scipy, no model, no I/O.

Modules:
- procrustes: Umeyama similarity (scale, rotation, translation) between corresponding points.
- cpd: Coherent Point Drift, rigid and non-rigid (low-rank kernel), for clouds without correspondence.
- arap: as-rigid-as-possible surface deformation from handle vertices.
- laplacian: cotangent Laplacian, Voronoi mass, differential coordinates and Laplacian surface editing.
- willmore: biharmonic (linearised Willmore) fairing of a surface.
- clothoid: curvature-linear-in-arc-length regularity of cross-sections.
- chamfer: point-to-plane Chamfer distance between a surface and a target.
- silhouette: occluding contour projection and mask comparison.
- barrier: the IPC barrier b(d, d_hat) for bone-to-skin cover.
- lm: Levenberg-Marquardt (Nielsen damping) with torch Jacobians.
"""
