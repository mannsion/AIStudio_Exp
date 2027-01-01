"""overlay.<view>.png: the drawing dimmed, our contour in cyan and the drawing's in magenta, each two pixels wide (docs/design.md §7.1)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from . import raster

CYAN = (0, 255, 255)
MAGENTA = (255, 0, 255)
DIM = 0.45
THICK = np.ones((2, 2), bool)


def render(picture: Any, drawn: np.ndarray, ours: np.ndarray) -> Any:
    """The overlay as a PIL RGB image the size of the masks; `picture` is a PIL image (resized to the masks if it differs)."""
    from PIL import Image

    h, w = drawn.shape
    base = picture.convert("RGB")
    if base.size != (w, h):
        base = base.resize((w, h))
    image = np.asarray(base, np.float64) * DIM
    for mask, colour in ((ours, CYAN), (drawn, MAGENTA)):
        line = ndimage.binary_dilation(raster.contour(mask), structure=THICK)
        image[line] = colour
    return Image.fromarray(np.clip(np.round(image), 0, 255).astype(np.uint8), "RGB")
