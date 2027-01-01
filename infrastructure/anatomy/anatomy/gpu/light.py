"""Per-frame light as second-order real spherical harmonics: 9 coefficients per colour channel.

The shading of a surface point with unit normal n is `shade(n) = Y(n) · L`, Y the 9 real SH basis functions
(Ramamoorthi and Hanrahan's irradiance environment maps, the same constants and order), L (9, 3) the frame's
coefficients. The cosine-lobe convolution that turns radiance into irradiance only scales each band, so it is folded
into the fitted L. `ambient` gives the L of an even light whose shade is 1 everywhere, the fit's start.
Directions are camera space (+x right, +y down, +z away); the basis does not care which frame, only that the normals
and the light share one.
"""

from __future__ import annotations

C0 = 0.282094791773878    # 1 / (2 sqrt(pi))
C1 = 0.488602511902920    # sqrt(3 / (4 pi))
C2 = 1.092548430592079    # sqrt(15 / (4 pi))
C3 = 0.315391565252520    # sqrt(5 / (16 pi))
C4 = 0.546274215296039    # sqrt(15 / (16 pi))


def basis(normals):
    """(..., 3) unit normals → (..., 9) basis values, order (0,0) (1,-1) (1,0) (1,1) (2,-2) (2,-1) (2,0) (2,1) (2,2).
    Works on numpy arrays and torch tensors (differentiable)."""
    x, y, z = normals[..., 0], normals[..., 1], normals[..., 2]
    values = [
        x * 0 + C0,
        C1 * y,
        C1 * z,
        C1 * x,
        C2 * x * y,
        C2 * y * z,
        C3 * (3 * z * z - 1),
        C2 * x * z,
        C4 * (x * x - y * y),
    ]
    if hasattr(normals, "detach"):
        import torch
        return torch.stack(values, dim=-1)
    import numpy as np
    return np.stack(values, axis=-1)


def shade(normals, coeffs):
    """(..., 3) normals and (9, 3) coefficients → (..., 3) shading; with per-frame coefficients (B, 9, 3) the
    normals are (B, ..., 3), one frame per leading index."""
    values = basis(normals)
    if coeffs.ndim == 2:
        return values @ coeffs
    flat = values.reshape(values.shape[0], -1, 9) @ coeffs
    return flat.reshape(*values.shape[:-1], coeffs.shape[-1])


def ambient(frames: int, device=None):
    """(frames, 9, 3) coefficients of an even light of shade 1."""
    import torch
    out = torch.zeros(frames, 9, 3, device=device)
    out[:, 0, :] = 1.0 / C0
    return out
