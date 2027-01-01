"""Validity checks for a triangle UV layout."""
import numpy as np


def validity(corner, area3d):
    nonfinite = int((~np.isfinite(corner).all(axis=(1, 2))).sum())
    outside = int(((corner < -1e-6) | (corner > 1 + 1e-6)).any(axis=(1, 2)).sum())
    safe = np.nan_to_num(corner, nan=0.0, posinf=1.0, neginf=0.0)
    signed = (safe[:, 1, 0] - safe[:, 0, 0]) * (safe[:, 2, 1] - safe[:, 0, 1]) - (safe[:, 2, 0] - safe[:, 0, 0]) * (safe[:, 1, 1] - safe[:, 0, 1])
    degenerate = int(((signed == 0) & (area3d > 0)).sum())
    findings = []
    if nonfinite:
        findings.append(f'{nonfinite} triangles have non-finite UV coordinates')
    if outside:
        findings.append(f'{outside} triangles have UV coordinates outside the atlas')
    if degenerate:
        findings.append(f'{degenerate} surface triangles have zero UV area')
    return {'uvNonfinite': nonfinite, 'uvOutside': outside, 'uvDegenerate': degenerate, 'quality': {'accepted': not findings, 'findings': findings}}


def raster_coverage(corner, size=2048):
    """Count covered and multiply-covered pixel interiors, excluding shared edges."""
    corner = np.nan_to_num(corner, nan=0.0, posinf=1.0, neginf=0.0)
    grid = np.zeros((size, size), dtype=np.uint16)
    low = np.floor(corner.min(axis=1) * size).astype(int).clip(0, size - 1)
    high = np.ceil(corner.max(axis=1) * size).astype(int).clip(0, size - 1)
    for index in range(len(corner)):
        x0, y0 = low[index]
        x1, y1 = high[index]
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        a, b, c = corner[index] * size
        d0 = (b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])
        d1 = (c[0] - b[0]) * (gy - b[1]) - (c[1] - b[1]) * (gx - b[0])
        d2 = (a[0] - c[0]) * (gy - c[1]) - (a[1] - c[1]) * (gx - c[0])
        # Subdivision interpolates UVs as float32. Pixel centres within a tiny
        # fraction of a triangle edge are not reliable evidence of overlap.
        edge_epsilon = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 1e-5
        inside = ((d0 > edge_epsilon) & (d1 > edge_epsilon) & (d2 > edge_epsilon)) | ((d0 < -edge_epsilon) & (d1 < -edge_epsilon) & (d2 < -edge_epsilon))
        grid[y0:y1, x0:x1] += inside.astype(np.uint16)
    return int((grid > 0).sum()), int((grid > 1).sum())
