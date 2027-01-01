"""Calibrate named A2F tongue displacements to the native tongue surface."""
import numpy as np


TONGUE_NAMES = ('tongueTipUp', 'tongueTipDown', 'tongueTipLeft', 'tongueTipRight',
                'tongueRollUp', 'tongueRollDown', 'tongueRollLeft', 'tongueRollRight',
                'tongueUp', 'tongueDown', 'tongueLeft', 'tongueRight', 'tongueIn',
                'tongueStretch', 'tongueWide', 'tongueNarrow')


def fit_claire_tongue(model, geometry, upper, lower):
    """Fit the original indexed Claire tongue using matching dental arches."""
    missing = [name for name in ('neutral',) + TONGUE_NAMES if name not in model]
    if missing:
        raise ValueError('A2F tongue geometry is missing: ' + ', '.join(missing))
    source = np.asarray(model['neutral'], dtype=np.float64)
    reference = np.asarray(geometry['tongue'], dtype=np.float64)
    triangles = np.asarray(geometry['tongueTriangles'], dtype=np.int64)
    if source.shape != (5602, 3) or reference.shape != source.shape or not np.isfinite(source).all():
        raise ValueError('Claire tongue geometry and solver basis do not match')
    span = float(np.linalg.norm(np.ptp(source, axis=0)))
    mismatch = np.linalg.norm(source - reference, axis=1)
    if span <= 1e-9 or float(mismatch.max()) > span * .05:
        raise ValueError('Claire tongue topology is incompatible with the solver basis')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.min() < 0 or triangles.max() >= len(source):
        raise ValueError('Claire tongue topology has invalid triangle indices')

    def anchors(points):
        points = np.asarray(points, dtype=np.float64)
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError('Dental arch calibration needs finite crown geometry')
        low, high = np.quantile(points, [.05, .95], axis=0)
        middle = np.median(points, axis=0)
        return np.array([[low[0], middle[1], middle[2]], [high[0], middle[1], middle[2]],
                         [middle[0], middle[1], high[2]]])

    target_upper = np.asarray(upper)[:, [0, 2, 1]] * [1, 1, -1]
    target_lower = np.asarray(lower)[:, [0, 2, 1]] * [1, 1, -1]
    a = np.vstack((anchors(geometry['upperDenture']), anchors(geometry['lowerDenture'])))
    b = np.vstack((anchors(target_upper), anchors(target_lower)))
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    scale = float(np.sum((a - ac) * (b - bc)) / np.sum((a - ac) ** 2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Claire tongue dental alignment is not a positive scale')
    shift = bc - scale * ac
    transformed = source * scale + shift
    neutral = np.column_stack((transformed[:, 0], -transformed[:, 2], transformed[:, 1]))
    output = {}
    for name in TONGUE_NAMES:
        delta = np.asarray(model[name], dtype=np.float64)
        if delta.shape != source.shape or not np.isfinite(delta).all():
            raise ValueError(f'A2F tongue target {name} is invalid')
        output[name] = np.column_stack((delta[:, 0], -delta[:, 2], delta[:, 1])) * scale
    error = np.linalg.norm(a * scale + shift - b, axis=1)
    return neutral, triangles, output, {'scale': scale, 'anchorRms': float(np.sqrt(np.mean(error ** 2))),
                                       'anchorMax': float(error.max()), 'basisMaxMismatch': float(mismatch.max()),
                                       'sourceVertices': len(source), 'sourceTriangles': len(triangles)}
