"""Bake a glTF skin material's roughness into its replacement ORM map."""
import math

import numpy as np
from PIL import Image


def skin_orm(material, size):
    """Preserve roughness and source red channel; enforce nonmetallic skin."""
    def factor(name):
        value = getattr(material, name, None)
        value = 1.0 if value is None else float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Skin {name} must be finite and between 0 and 1.')
        return value

    roughness = factor('roughnessFactor')
    metallic = factor('metallicFactor')
    texture = getattr(material, 'metallicRoughnessTexture', None)
    if texture is None:
        pixels = np.empty((size, size, 3), dtype=np.uint8)
        pixels[..., 0] = 255
        pixels[..., 1] = round(255 * roughness)
    else:
        pixels = np.asarray(texture.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)).copy()
        pixels[..., 1] = np.rint(pixels[..., 1].astype(np.float32) * roughness).astype(np.uint8)
    pixels[..., 2] = 0
    return Image.fromarray(pixels, 'RGB'), {'roughnessFactor': roughness, 'metallicFactor': metallic,
                                            'metallicPolicy': 'nonmetallic skin'}
