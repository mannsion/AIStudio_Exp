"""The breast as a fat and gland mound on the chest, placed from measured distances (sternal notch to nipple about 200 mm, nipple to
nipple about 200 mm, spec tables in docs/peak-human.md) and sized from its volume. Standing shape: a long straight upper slope and a
fuller lower pole. This is the surface stage's stand-in; the finite-element breast with zero-gravity unloading replaces it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


UPPER_POLE_POWER = 1.7
LOWER_POLE_POWER = 1.05


@dataclass(frozen=True)
class BreastSpec:
    volume_ml: float = 330.0       # each; Regensburg's mean is about 480 mL at a larger mean body
    notch_to_nipple_mm: float = 195.0
    inter_nipple_mm: float = 195.0
    radius_mm: float = 66.0        # base radius across: about 130 mm of base
    upper_stretch: float = 1.25    # the upper slope is longer than the lower pole
    lower_stretch: float = 0.92


def mound(vertices_mm: np.ndarray, normals: np.ndarray, areas_mm2: np.ndarray, notch: np.ndarray, spec: BreastSpec = BreastSpec()) -> np.ndarray:
    """Extra thickness per vertex (mm) for both breasts on the front of the chest."""
    out = np.zeros(len(vertices_mm))
    front = normals[:, 2] > 0.2
    tree = cKDTree(vertices_mm[front])
    index = np.nonzero(front)[0]
    for side in (-1.0, 1.0):
        lateral = side * 0.5 * spec.inter_nipple_mm
        drop = np.sqrt(max(spec.notch_to_nipple_mm ** 2 - lateral ** 2, 1.0))
        # the point of the chest under the nipple: nearest on the front of the fascia to the column at this x and height
        guess = np.array([lateral, notch[1] - drop, notch[2] + 60.0])
        _, k = tree.query(guess)
        centre = vertices_mm[index[k]]
        d = vertices_mm - centre
        below = d[:, 1] < 0
        stretch = np.where(below, spec.lower_stretch, spec.upper_stretch)
        r2 = (d[:, 0] ** 2 + (d[:, 1] / stretch) ** 2 + (0.6 * d[:, 2]) ** 2) / spec.radius_mm ** 2
        # smooth to the second derivative at the edge: the base of a breast has no line
        # a long straight slope above the nipple, and below it a full round pole that falls away quickly to the fold
        power = np.where(below, LOWER_POLE_POWER, UPPER_POLE_POWER)
        profile = np.where((r2 < 1.0) & front & (d[:, 2] > -80.0), np.clip(1.0 - r2, 0.0, 1.0) ** power, 0.0)
        height = spec.volume_ml * 1000.0 / max(1.0, float((profile * areas_mm2).sum()))
        out += height * profile
    return out
