"""Read the authoritative facial-fit calibration embedded in a template."""
import json
import math
import numpy as np


def native_calibration(body):
    metadata = body.get('native_fit_metadata')
    scale = body.get('native_alignment_scale')
    attribute = body.data.attributes.get('native_pre_face')
    if metadata is None and scale is None and attribute is None:
        return None
    if metadata is None or scale is None or attribute is None:
        raise ValueError('Native facial calibration is incomplete')
    data = json.loads(metadata)
    if data.get('version') != 1 or not isinstance(data.get('macro'), dict):
        raise ValueError('Native facial calibration has an unsupported recipe')
    height, neck = float(data.get('fitHeight', 0)), float(data.get('neckBase', float('nan')))
    scale = float(scale)
    if not all(math.isfinite(x) for x in (height, neck, scale)) or min(height, scale) <= 0:
        raise ValueError('Native facial calibration has an invalid scale or bounds')
    if attribute.domain != 'POINT' or attribute.data_type != 'FLOAT_VECTOR' or len(attribute.data) != len(body.data.vertices):
        raise ValueError('Native pre-face coordinates do not match the body')
    values = np.empty(len(body.data.vertices) * 3, dtype=np.float32)
    attribute.data.foreach_get('vector', values)
    aligned = values.reshape(-1, 3).astype(np.float64)
    if not np.isfinite(aligned).all():
        raise ValueError('Native pre-face coordinates contain non-finite values')
    return {'aligned': aligned, 'scale': scale, 'height': height, 'neck': neck,
            'landmarks': data.get('faceLandmarks') or {}, 'macro': data['macro']}
