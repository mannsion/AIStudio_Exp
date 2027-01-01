"""Fit authored body proportions to measured sculpt cross-sections."""
import bpy
import numpy as np
import body as body_measure
from anatomy.rig_pose import pose_arms_to_target


def sections(points, faces, bounds):
    low, high = bounds
    height = float(high[2] - low[2])
    if height <= 1e-9:
        raise ValueError('Body bounds have no height')
    center = (low[0] + high[0]) / 2
    result = []
    triangles = points[np.asarray(faces, dtype=np.int64)]
    for level in (.49, .54, .60, .68, .72):
        z = low[2] + height * level
        crossing = triangles[(triangles[:, :, 2].min(axis=1) < z) & (triangles[:, :, 2].max(axis=1) >= z)]
        hits = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = crossing[:, a], crossing[:, b]
            selected = ((p[:, 2] < z) & (q[:, 2] >= z)) | ((q[:, 2] < z) & (p[:, 2] >= z))
            ids = np.flatnonzero(selected)
            t = (z - p[ids, 2]) / (q[ids, 2] - p[ids, 2])
            hits.extend((int(i), value) for i, value in zip(ids, p[ids] + (q[ids] - p[ids]) * t[:, None]))
        hits.sort(key=lambda value: value[0])
        segments = [(hits[i][1], hits[i + 1][1]) for i in range(0, len(hits) - 1, 2) if hits[i][0] == hits[i + 1][0]]
        if not segments:
            raise ValueError(f'Insufficient body surface at height {level}')
        pairs = np.asarray(segments)
        midpoint = pairs.mean(axis=1)
        pairs = pairs[np.abs(midpoint[:, 0] - center) < height * .15]
        if len(pairs) < 10:
            raise ValueError(f'Insufficient torso surface at height {level}')
        weights = np.repeat(np.linalg.norm(pairs[:, 1] - pairs[:, 0], axis=1), 2)
        subset = pairs.reshape(-1, 3)
        for axis in (0, 1):
            order = np.argsort(subset[:, axis])
            cumulative = np.cumsum(weights[order])
            if cumulative[-1] <= 0:
                raise ValueError('A body cross-section has zero length')
            values = subset[order, axis]
            result.append(float(np.interp(.95 * cumulative[-1], cumulative, values) -
                                np.interp(.05 * cumulative[-1], cumulative, values)) / height)
    return np.asarray(result)


def protected_sections(points, faces, bounds, arm_cuts=None):
    """Measure neck and both upper-arm contours in a T-pose."""
    low, high = bounds
    height = float(high[2] - low[2])
    center = (low[0] + high[0]) / 2
    if arm_cuts is None:
        marks = body_measure.measure(points)
        reach = (marks['shoulder_reach'] + marks['elbow_reach']) / 2
        arm_cuts = {'Left': center + reach, 'Right': center - reach}
    triangles = points[np.asarray(faces, dtype=np.int64)]
    measures = {}
    for name, axis, cut, other_axes in (
        ('neck', 2, low[2] + .835 * height, (0, 1)),
        ('leftUpperArm', 0, arm_cuts['Left'], (1, 2)),
        ('rightUpperArm', 0, arm_cuts['Right'], (1, 2)),
    ):
        crossing = triangles[(triangles[:, :, axis].min(axis=1) < cut) & (triangles[:, :, axis].max(axis=1) >= cut)]
        hits = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = crossing[:, a], crossing[:, b]
            selected = ((p[:, axis] < cut) & (q[:, axis] >= cut)) | ((q[:, axis] < cut) & (p[:, axis] >= cut))
            ids = np.flatnonzero(selected)
            t = (cut - p[ids, axis]) / (q[ids, axis] - p[ids, axis])
            hits.extend((int(i), value) for i, value in zip(ids, p[ids] + (q[ids] - p[ids]) * t[:, None]))
        hits.sort(key=lambda value: value[0])
        pairs = np.asarray([(hits[i][1], hits[i + 1][1]) for i in range(0, len(hits) - 1, 2) if hits[i][0] == hits[i + 1][0]])
        if not len(pairs):
            raise ValueError(f'No {name} surface contour')
        middle = pairs.mean(axis=1)
        if name == 'neck':
            pairs = pairs[np.abs(middle[:, 0] - center) < height * .09]
        else:
            pairs = pairs[np.abs(middle[:, 2] - (low[2] + .78 * height)) < height * .12]
        if len(pairs) < 10:
            raise ValueError(f'Insufficient {name} surface contour')
        weights = np.repeat(np.linalg.norm(pairs[:, 1] - pairs[:, 0], axis=1), 2)
        values = pairs.reshape(-1, 3)
        sizes = []
        for coordinate in other_axes:
            order = np.argsort(values[:, coordinate])
            cumulative = np.cumsum(weights[order])
            if cumulative[-1] <= 0:
                raise ValueError(f'{name} surface contour has zero length')
            ordered = values[order, coordinate]
            sizes.append(float(np.interp(.95 * cumulative[-1], cumulative, ordered) -
                               np.interp(.05 * cumulative[-1], cumulative, ordered)) / height)
        measures[name] = sizes
    return measures


def local_arm_fit(points, weights, bones, target, measured):
    """Bounded elliptical upper-arm fit; bone centers and distal anatomy stay fixed."""
    output = points.copy()
    changes = {}
    for side in ('Left', 'Right'):
        name = side.lower() + 'UpperArm'
        expected, actual = np.asarray(target[name]), np.asarray(measured[name])
        if not np.isfinite(expected).all() or not np.isfinite(actual).all() or (actual <= 1e-6).any():
            raise ValueError(f'Invalid {side} upper-arm contour')
        raw_ratio = expected / actual
        ratio = np.clip(raw_ratio, .88, 1.12)
        head, tail = (np.asarray(value, dtype=np.float64) for value in bones[side])
        axis = tail - head
        length = np.linalg.norm(axis)
        if length <= 1e-9:
            raise ValueError(f'{side} upper-arm bone has zero length')
        axis /= length
        y = np.array([0., 1., 0.])
        y -= axis * np.dot(y, axis)
        y /= np.linalg.norm(y)
        z = np.cross(axis, y)
        relative = points - head
        along = relative @ axis
        t = along / length
        smooth = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
        envelope = smooth((t - .08) / .22) * smooth((.92 - t) / .22) * np.clip(weights[side], 0, 1)
        radial_y, radial_z = relative @ y, relative @ z
        output += (envelope * radial_y * (ratio[0] - 1))[:, None] * y + (envelope * radial_z * (ratio[1] - 1))[:, None] * z
        changes[side] = {'ratio': ratio.tolist(), 'unclippedRatio': raw_ratio.tolist(), 'affected': int((envelope > 1e-5).sum())}
    return output, changes


def reference_arm_thickness(alpha, offset):
    """Measure front-view arm height from a registered transparent silhouette."""
    if alpha.ndim != 2 or min(alpha.shape) < 128 or not np.isfinite(alpha).all():
        raise ValueError('Front reference has no usable alpha silhouette')
    height_px, width_px = alpha.shape
    samples = {'Left': [], 'Right': []}
    boxes = []
    for threshold in (.125, .5, .875):
        mask = alpha >= threshold
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError('Front reference silhouette is empty')
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        figure_height = y1 - y0
        if figure_height < height_px * .35 or x0 <= 0 or x1 >= width_px - 1 or y0 <= 0 or y1 >= height_px - 1:
            raise ValueError('Front reference silhouette is cropped or too small')
        center = (x0 + x1) / 2
        reach = offset * figure_height
        if reach < (x1 - x0) * .15 or reach > (x1 - x0) * .45:
            raise ValueError('Front arm section is not isolated from torso or hands')
        boxes.append([int(x0), int(y0), int(x1), int(y1)])
        for side, sign in (('Left', 1), ('Right', -1)):
            x = round(center + sign * reach)
            widths = []
            for column in range(x - 2, x + 3):
                if column < 0 or column >= width_px:
                    raise ValueError('Front arm section lies outside the image')
                foreground = np.flatnonzero(mask[y0:y0 + round(figure_height * .45), column])
                if not len(foreground) or np.any(np.diff(foreground) > 1):
                    raise ValueError('Front arm silhouette is disconnected or occluded')
                widths.append((foreground[-1] - foreground[0] + 1) / figure_height)
            samples[side].append(float(np.median(widths)))
    for side, values in samples.items():
        if min(values) <= 0 or max(values) - min(values) > .08 * np.mean(values):
            raise ValueError(f'{side} front arm thickness is not stable across alpha thresholds')
    return {'Left': float(np.median(samples['Left'])), 'Right': float(np.median(samples['Right'])), 'samples': samples, 'boxes': boxes}


def calibrated_macros(services, sculpt, faces, bounds, initial):
    """Estimate bounded weight and cup changes before generating the rig."""
    triangles = [triangle for face in faces for triangle in ((face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1))]
    target = sections(sculpt, triangles, bounds)
    target_protected = protected_sections(sculpt, triangles, bounds)
    marks = body_measure.measure(sculpt)
    arm_offset = (marks['shoulder_reach'] + marks['elbow_reach']) / (2 * (bounds[1][2] - bounds[0][2]))
    names = ('weight', 'cupsize')
    step = .2
    def sample(recipe):
        existing = set(bpy.data.objects)
        human = services.HumanService.create_human(macro_detail_dict=recipe)
        try:
            services.TargetService.bake_targets(human)
            rig = services.HumanService.add_builtin_rig(human, 'mixamo')
            pose_arms_to_target(human, rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
            group = human.vertex_groups['body'].index
            points = np.asarray([v.co[:] for v in human.data.vertices], dtype=np.float64)
            body = np.asarray([any(g.group == group and g.weight > 0 for g in v.groups) for v in human.data.vertices])
            human.data.calc_loop_triangles()
            triangles = np.asarray([triangle.vertices[:] for triangle in human.data.loop_triangles], dtype=np.int64)
            triangles = triangles[body[triangles].all(axis=1)]
            visible = points[body]
            bounds = (visible.min(axis=0), visible.max(axis=0))
            center = (bounds[0][0] + bounds[1][0]) / 2
            height = bounds[1][2] - bounds[0][2]
            cuts = {'Left': center + arm_offset * height, 'Right': center - arm_offset * height}
            return sections(points, triangles, bounds), protected_sections(points, triangles, bounds, cuts)
        finally:
            for obj in list(bpy.data.objects):
                if obj not in existing:
                    bpy.data.objects.remove(obj, do_unlink=True)
    baseline, protected_baseline = sample(initial)
    derivatives = []
    for name in names:
        candidate = dict(initial)
        candidate[name] = min(1., float(candidate[name]) + step)
        delta = candidate[name] - float(initial[name])
        measured, _ = sample(candidate)
        derivatives.append((measured - baseline) / delta)
    matrix = np.stack(derivatives, axis=1)
    # A ridge term prevents nearly collinear body targets producing extreme changes.
    adjustment = np.linalg.solve(matrix.T @ matrix + np.eye(len(names)) * .0025, matrix.T @ (target - baseline))
    adjustment = np.clip(adjustment, -.15, .15)
    recipe = dict(initial)
    for name, delta in zip(names, adjustment):
        recipe[name] = float(np.clip(float(initial[name]) + delta, 0., 1.))
    candidate, protected_candidate = sample(recipe)
    before = float(np.linalg.norm(target - baseline))
    after = float(np.linalg.norm(target - candidate))
    # Small improvements in this proxy can reflect pose and segmentation error;
    # do not change the authored anatomy on that evidence alone.
    # A torso-only fit must not silently reshape neck or upper arms. If its
    # global weight change does so, retain the original weight and evaluate
    # the independent cup adjustment instead.
    def protected_ok(measured):
        return all(abs(a - b) <= max(.001, abs(b) * .02)
                   for name, baseline_values in protected_baseline.items()
                   for a, b in zip(measured[name], baseline_values))
    if not protected_ok(protected_candidate):
        recipe['weight'] = float(initial['weight'])
        candidate, protected_candidate = sample(recipe)
        after = float(np.linalg.norm(target - candidate))
    used = after < before * .9 and protected_ok(protected_candidate)
    selected = recipe if used else dict(initial)
    return selected, {'pose': 'T', 'sections': 5, 'targetSections': target.tolist(), 'baselineSections': baseline.tolist(), 'fittedSections': candidate.tolist(),
            'derivativeMatrix': matrix.tolist(), 'singularValues': np.linalg.svd(matrix, compute_uv=False).tolist(), 'baselineError': before,
            'fittedError': after, 'used': used, 'parameters': {name: float(selected[name]) for name in names},
            'candidateParameters': {name: float(recipe[name]) for name in names}, 'protectedBaseline': protected_baseline,
            'protectedCandidate': protected_candidate, 'protectedWithinTolerance': protected_ok(protected_candidate), 'targetProtected': target_protected, 'armSectionOffsetHeight': float(arm_offset)}
