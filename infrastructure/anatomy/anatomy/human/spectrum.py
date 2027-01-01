"""How a surface's curvature is spread over scales: the band-pass RMS of mean curvature in octaves, on any region of a mesh. Real bodies
have a characteristic spectrum; this is the number compared against real scans, so "natural" can be measured instead of judged."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp
import torch

from anatomy.human.surface import _device, _factor, cot_operators, vertex_normals

OCTAVES_MM = (3.0, 6.0, 12.0, 24.0, 48.0, 96.0)


def mean_curvature(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, sp.csc_matrix, np.ndarray]:
    L, A = cot_operators(vertices, faces)
    device = _device()
    normal = vertex_normals(torch.as_tensor(vertices, dtype=torch.float32, device=device), torch.as_tensor(faces.astype(np.int64), device=device)).cpu().numpy()
    return 0.5 * np.einsum("ij,ij->i", normal, np.asarray(L @ vertices) / A[:, None]), L, A


def bands(vertices: np.ndarray, faces: np.ndarray, region: np.ndarray | None = None, octaves: Sequence[float] = OCTAVES_MM) -> dict[str, float]:
    """RMS curvature (1/mm) between each pair of octaves over `region` (a bool per vertex; default everywhere)."""
    H, L, A = mean_curvature(vertices, faces)
    weight = A if region is None else A * region
    filtered = []
    for length in octaves:
        filtered.append(_factor((sp.diags(A) + length ** 2 * L).tocsc())((A * H)[:, None])[:, 0])
    total = max(float(weight.sum()), 1e-9)
    return {f"{octaves[k]:.0f}-{octaves[k + 1]:.0f}mm": float(np.sqrt((weight * (filtered[k] - filtered[k + 1]) ** 2).sum() / total)) for k in range(len(octaves) - 1)}
