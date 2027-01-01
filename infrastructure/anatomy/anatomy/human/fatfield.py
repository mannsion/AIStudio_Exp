"""The fat thickness field: a first-class input, never read off the skin. Each depot's amplitude holds at its anchors and the
depots share out between them by their Gaussian weights (Shepard), so no valley falls below its neighbours by accident. The whole
field is then scaled so its volume over the fascia is the budget's subcutaneous volume: the fat adds up to the body's mass."""
from __future__ import annotations

import numpy as np
import torch

from anatomy.plan.fat import DepotField


@torch.no_grad()
def thickness(field: DepotField, points_mm: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.stack([torch.as_tensor(field.amplitudes[n], dtype=torch.float32) for n in field.names]).to(device)[field.inst_of.to(device)]
    out = []
    p_all = torch.as_tensor(points_mm, dtype=torch.float32, device=device)
    for c in range(0, len(p_all), chunk):
        p = p_all[c:c + chunk]
        w = field.weights(p)
        t = (w * amp[None]).sum(1) / w.sum(1).clamp_min(1e-4)
        out.append(torch.maximum(t * w.sum(1).clamp_max(0.15) / 0.15, field.floor(p)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def closed_volume_scale(fat: np.ndarray, areas_mm2: np.ndarray, target_l: float) -> float:
    return float(target_l * 1e6 / max(1e-6, float((fat * areas_mm2).sum())))


def smoothed(fat: np.ndarray, stiffness, areas_mm2: np.ndarray, length_mm: float) -> np.ndarray:
    """The field with variation shorter than `length_mm` screened out over the surface: (A + l^2 L) t' = A t. Depot weights share
    out abruptly where Gaussians of different widths meet; fat thickness does not step."""
    import scipy.sparse as sp
    from anatomy.human.surface import _factor

    system = (sp.diags(areas_mm2) + length_mm ** 2 * stiffness).tocsc()
    return _factor(system)((areas_mm2 * fat)[:, None])[:, 0]


def over_bone(fat: np.ndarray, bone_mm: np.ndarray, *, reach_mm: float = 16.0, keep: float = 0.4) -> np.ndarray:
    """Fat thins where bone lies right under the fascia (clavicle, crest, shin): to `keep` of what the depots give, so a lean body
    shows the bone and a soft one only softens over it. Measured from the fascia to the nearest bone, so it holds for any build."""
    x = np.clip(bone_mm / reach_mm, 0.0, 1.0)
    return fat * (keep + (1.0 - keep) * x * x * (3.0 - 2.0 * x))


def over_surface(field: DepotField, vertices_mm: np.ndarray, stiffness, areas_mm2: np.ndarray, *, disc_share: float = 0.5, disc_max_mm: float = 30.0) -> np.ndarray:
    """The depots' thickness interpolated over the whole surface: each anchor holds its amplitude on a disc of the fascia around
    it and the rest is harmonic (L t = 0), which reaches everywhere and stays between its neighbours (no bumps, no holes where
    no Gaussian reaches)."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    from anatomy.human.surface import _factor

    anchors = field.anchors.detach().cpu().numpy().astype(np.float64)
    amp = np.array([float(field.amplitudes[n]) for n in field.names])[field.inst_of.cpu().numpy()]
    sigma = field.sigma.detach().cpu().numpy().astype(np.float64)
    tree = cKDTree(vertices_mm)
    weight = np.zeros(len(vertices_mm))
    value = np.zeros(len(vertices_mm))
    _, index = tree.query(anchors)
    for k in range(len(anchors)):
        hits = tree.query_ball_point(vertices_mm[index[k]], min(disc_max_mm, sigma[k] * disc_share))
        weight[hits] += 1.0
        value[hits] += amp[k]
    held = weight > 0
    value[held] /= weight[held]
    w = np.where(held, areas_mm2, 1e-6 * areas_mm2)
    system = (stiffness + sp.diags(w)).tocsc()
    return _factor(system)((w * np.where(held, value, float(amp.mean())))[:, None])[:, 0].clip(0.0)
