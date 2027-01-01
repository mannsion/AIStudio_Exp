"""Invert a recorded toe-web field and reapply it at a shallower depth."""
import numpy as np

from field import deform


def shallow_positions(points, report, depth_fraction):
    if not 0 < depth_fraction <= 1 or not np.isfinite(depth_fraction):
        raise ValueError('depthFraction must be greater than zero and at most one.')
    plans, height, floor = report['feet'], float(report['height']), float(report['floor'])
    old_strength = float(report['deformationStrength'])
    if not 0 < old_strength <= 1 or height <= 0:
        raise ValueError('The recorded toe deformation is invalid.')
    coords = np.asarray(points, dtype=np.float64)
    candidate = np.zeros(len(coords), dtype=bool)
    for plan in plans:
        for cut in plan['cuts']:
            if not cut.get('alreadyOpen', False):
                candidate |= ((np.abs(coords[:, 0] - cut['x']) < height * .0025) &
                              (coords[:, 2] >= floor - height * .002) & (coords[:, 2] < floor + height * .055))
    indices = np.flatnonzero(candidate)
    result = coords.copy()
    if not len(indices):
        raise ValueError('No toe vertices match the recorded repair region.')
    observed = coords[indices]
    lower = observed[:, 1] - height * .1
    upper = observed[:, 1].copy()
    # Positive longitudinal derivative gives one inverse within this bracket.
    for _ in range(42):
        middle = (lower + upper) * .5
        test = observed.copy()
        test[:, 1] = middle
        forwarded, _, determinant, _ = deform(test, plans, height, floor, old_strength)
        if np.any(determinant <= 0):
            raise ValueError('The recorded deformation is not locally monotonic.')
        below = forwarded[:, 1] < observed[:, 1]
        lower = np.where(below, middle, lower)
        upper = np.where(below, upper, middle)
    base = observed.copy()
    base[:, 1] = (lower + upper) * .5
    recovered, old_a, old_b, old_c = deform(base, plans, height, floor, old_strength)
    residual = np.abs(recovered[:, 1] - observed[:, 1])
    if residual.max() > height * 1e-6:
        raise ValueError('The retained mesh does not invert the recorded toe field.')
    shallow, new_a, new_b, new_c = deform(base, plans, height, floor, old_strength * depth_fraction)
    delta = shallow[:, 1] - observed[:, 1]
    changed_local = np.abs(delta) > height * 1e-9
    changed = indices[changed_local]
    result[changed, 1] = shallow[changed_local, 1]
    jacobians = (old_a[changed_local], old_b[changed_local], old_c[changed_local],
                 new_a[changed_local], new_b[changed_local], new_c[changed_local])
    return result, changed, jacobians, float(residual.max())


def transform_normals(normals, indices, jacobians):
    """Move existing local-space normals through inverse-old and new Jacobians."""
    source = np.asarray(normals, dtype=np.float64)
    result = source.copy()
    old_a, old_b, old_c, new_a, new_b, new_c = jacobians
    normal = source[indices]
    base = np.column_stack((normal[:, 0] + old_a * normal[:, 1], old_b * normal[:, 1], normal[:, 2] + old_c * normal[:, 1]))
    if np.any(new_b <= 0):
        raise ValueError('The polished normal transform is singular.')
    transformed = np.column_stack((base[:, 0] - new_a * base[:, 1] / new_b, base[:, 1] / new_b, base[:, 2] - new_c * base[:, 1] / new_b))
    lengths = np.linalg.norm(transformed, axis=1)
    if np.any(lengths < 1e-12) or not np.isfinite(transformed).all():
        raise ValueError('The polished normals are invalid.')
    result[indices] = transformed / lengths[:, None]
    return result


def shallow_plans(report, depth_fraction):
    """Move probe locations to the distal portion of the shortened clefts."""
    import copy
    plans = copy.deepcopy(report['feet'])
    height = float(report['height'])
    for plan in plans:
        for cut in plan['cuts']:
            tip = cut['frontEnd'] - height * .006
            cut['frontStart'] = tip - depth_fraction * (tip - cut['frontStart'])
    return plans
