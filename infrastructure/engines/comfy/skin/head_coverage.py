"""Keep head paint and padding away from occupied non-head UV charts."""
import numpy as np
from PIL import Image, ImageDraw


def protected_head_mask(uv, faces, head_faces, size, padding=9):
    from PIL import ImageFilter
    triangles = np.asarray(faces, dtype=np.int64)
    head_ids = np.asarray(head_faces, dtype=np.int64)
    selected = np.zeros(len(triangles), dtype=bool)
    selected[head_ids] = True

    def raster(ids):
        result = Image.new('L', (size, size), 0)
        draw = ImageDraw.Draw(result)
        for triangle in np.asarray(uv)[triangles[ids]]:
            draw.polygon([(float(u) * size, (1 - float(v)) * size) for u, v in triangle], fill=255)
        return result

    head = raster(selected)
    other = np.asarray(raster(~selected)) > 0
    padded = np.asarray(head.filter(ImageFilter.MaxFilter(padding)), dtype=np.float32) / 255
    return head, padded * ~other, other
