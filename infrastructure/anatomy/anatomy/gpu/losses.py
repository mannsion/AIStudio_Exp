"""The surface fit's losses (torch, differentiable) and its measured score (PSNR).

- `photometric_l1`: mean absolute colour error over the pixels both the frame's mask and the render cover.
- `silhouette`: 1 - soft IoU of the render's antialiased coverage against the frame's mask.
- `laplacian` (uniform graph Laplacian, built once per topology): smoothness of positions or of the displacement.
- `displacement_l2`: keeps the displacement small where the pictures do not ask for it.
- `texture_tv`: total variation of the albedo, so texels no frame reaches stay smooth.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def photometric_l1(render: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) render and target, (B, H, W) mask in [0, 1]."""
    weight = mask.unsqueeze(-1)
    return ((render - target).abs() * weight).sum() / (weight.sum() * render.shape[-1]).clamp(min=1.0)


def silhouette(coverage: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - soft IoU of (B, H, W) coverage against (B, H, W) mask, averaged over the batch."""
    inter = (coverage * mask).flatten(1).sum(1)
    union = (coverage + mask - coverage * mask).flatten(1).sum(1)
    return (1.0 - inter / union.clamp(min=1e-6)).mean()


class Laplacian:
    """Uniform Laplacian L x = x - mean(neighbours) of a fixed triangle topology."""

    def __init__(self, faces, vertices: int, device=None):
        faces = np.asarray(faces, dtype=np.int64)
        a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
        b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
        key = np.unique(a * vertices + b)
        rows, cols = key // vertices, key % vertices
        degree = np.bincount(rows, minlength=vertices).astype(np.float32)
        values = 1.0 / np.maximum(degree[rows], 1.0)
        with torch.sparse.check_sparse_tensor_invariants():
            self.matrix = torch.sparse_coo_tensor(
                torch.as_tensor(np.stack([rows, cols])), torch.as_tensor(values, dtype=torch.float32),
                (vertices, vertices), device=device,
            ).coalesce()

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """(V, C) → (V, C) Laplacian."""
        return values - torch.sparse.mm(self.matrix, values)

    def loss(self, values: torch.Tensor) -> torch.Tensor:
        return self(values).pow(2).sum(-1).mean()


def displacement_l2(displacement: torch.Tensor) -> torch.Tensor:
    return displacement.pow(2).mean()


def texture_tv(texture: torch.Tensor) -> torch.Tensor:
    """(H, W, C) texture → mean absolute difference between neighbouring texels."""
    dx = (texture[:, 1:] - texture[:, :-1]).abs().mean()
    dy = (texture[1:] - texture[:-1]).abs().mean()
    return dx + dy


def psnr(render: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> list[float]:
    """Per-frame PSNR (dB, colours in [0, 1]) over the mask; a frame without masked pixels reads 0."""
    out = []
    for r, t, m in zip(render, target, mask):
        weight = m.unsqueeze(-1)
        count = float(weight.sum()) * r.shape[-1]
        if count <= 0:
            out.append(0.0)
            continue
        mse = float(((r - t).pow(2) * weight).sum()) / count
        out.append(99.0 if mse <= 1e-10 else 10.0 * math.log10(1.0 / mse))
    return out
