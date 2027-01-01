"""Restrained high-frequency PBR detail with material-aware strength."""
import numpy as np
from PIL import Image


def _lowpass(array, factor=32):
    height, width = array.shape
    image = Image.fromarray(np.asarray(array, dtype=np.float32), mode='F')
    return np.asarray(image.resize((max(width // factor, 1), max(height // factor, 1)), Image.Resampling.BILINEAR)
                      .resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def compose(base_normal, orm, detail_normal, detail_roughness, detail_height, skin=None, cloth=None, unknown=None,
            skin_normal=.25, cloth_normal=.12, skin_rough=.15, cloth_rough=.10,
            skin_floor=.55, cloth_floor=.75):
    arrays = [np.asarray(item, dtype=np.float32) for item in (base_normal, orm, detail_normal, detail_roughness, detail_height)]
    shape = arrays[0].shape
    if len(shape) != 3 or shape[2] != 3 or any(item.shape != shape for item in arrays):
        raise ValueError('PBR input maps must have identical RGB dimensions')
    if any(not np.isfinite(item).all() or item.min() < 0 or item.max() > 1 for item in arrays):
        raise ValueError('PBR input maps must contain finite values in [0, 1]')
    def mask(value, label):
        if value is None:
            return np.zeros(shape[:2], dtype=np.float32)
        region = np.asarray(value, dtype=np.float32)
        if region.shape != shape[:2] or not np.isfinite(region).all() or region.min() < 0 or region.max() > 1:
            raise ValueError(f'{label} mask must match map dimensions and be in [0, 1]')
        return region
    skin_region = mask(skin, 'Skin')
    cloth_region = mask(cloth, 'Cloth')
    unknown_region = mask(unknown, 'Unknown')
    if np.any(skin_region + cloth_region + unknown_region > 1.00001):
        raise ValueError('Skin, cloth and unknown masks must not overlap')
    known = np.clip(skin_region + cloth_region, 0, 1)
    base, occlusion_roughness_metal, predicted, roughness, height = arrays
    normal = base * 2 - 1
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length < 1e-6):
        raise ValueError('Base normal map contains zero-length vectors')
    normal /= length
    if np.any(normal[..., 2] <= 0):
        raise ValueError('Base normal map contains backward tangent normals')
    # PBRify uses DirectX green; subtract low frequency before converting to
    # glTF tangent directions so illumination gradients do not become bumps.
    x = (predicted[..., 0] - _lowpass(predicted[..., 0])) * 2
    y = -(predicted[..., 1] - _lowpass(predicted[..., 1])) * 2
    gain = skin_normal * skin_region + cloth_normal * cloth_region
    normal[..., 0] += np.clip(x, -.25, .25) * gain
    normal[..., 1] += np.clip(y, -.25, .25) * gain
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    encoded = np.where(known[..., None] > 0, np.clip(normal * .5 + .5, 0, 1), base)
    measured = encoded * 2 - 1
    output_orm = occlusion_roughness_metal.copy()
    grain = roughness[..., 0] - _lowpass(roughness[..., 0])
    rough_gain = skin_rough * skin_region + cloth_rough * cloth_region
    floor = skin_floor * skin_region + cloth_floor * cloth_region
    output_orm[..., 1] = np.clip(np.maximum(output_orm[..., 1] + grain * rough_gain, floor), 0, 1)
    output_orm[..., 2] = 0
    height_detail = np.clip(.5 + (height[..., 0] - _lowpass(height[..., 0])) * .2 * known, 0, 1)
    diagnostics = {'scope': 'entire atlas including unused texels', 'normalXYRms': float(np.sqrt(np.mean(measured[..., :2] ** 2))),
                   'normalXYMax': float(np.abs(measured[..., :2]).max()),
                   'knownNormalXYRms': float(np.sqrt(np.mean(measured[known > 0, :2] ** 2))) if np.any(known > 0) else None,
                   'knownNormalDeltaRms': float(np.sqrt(np.mean((measured[known > 0, :2] - (base[known > 0, :2] * 2 - 1)) ** 2))) if np.any(known > 0) else None,
                   'normalBackwardShare': float((measured[..., 2] <= 0).mean()),
                   'normalLengthMaxError': float(np.abs(np.linalg.norm(measured, axis=-1) - 1).max()),
                   'roughnessMin': float(output_orm[..., 1].min()),
                   'roughnessMax': float(output_orm[..., 1].max()),
                   'heightDetailRms': float(np.sqrt(np.mean((height_detail - .5) ** 2))),
                   'skinMask': 'provided' if skin is not None else 'unavailable',
                   'clothMask': 'provided' if cloth is not None else 'unavailable',
                   'knownSkinShare': float(skin_region.mean()), 'knownClothShare': float(cloth_region.mean()),
                   'unclassifiedShare': float((1 - known).mean())}
    return encoded, output_orm, np.repeat(height_detail[..., None], 3, axis=-1), diagnostics
