"""Keep native dental crowns rigid while leaving the oral shell deformable."""
import numpy as np
from mathutils import Matrix, Quaternion
from mathutils.kdtree import KDTree


DENTAL_JAW_KEYS = ('jawOpen', 'jawForward', 'jawLeft', 'jawRight')
DENTAL_CORRECTIVES = ('__dentalJaw_25', '__dentalJaw_50', '__dentalJaw_75')


def upper_arch_seating(basis, upper, shell, membership, upper_components):
    """Move the upper arch and adjacent oral wall as one smooth region."""
    basis = np.asarray(basis, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.int64)
    shell = np.asarray(shell, dtype=np.int64)
    width = float(np.ptp(basis[upper, 0]))
    scale = float(np.median([np.linalg.norm(np.ptp(basis[group], axis=0)) for group in upper_components]))
    if not np.isfinite(width) or not np.isfinite(scale) or min(width, scale) <= 1e-9:
        raise ValueError('Upper dental arch is degenerate')
    tree = KDTree(len(upper))
    for index, vertex in enumerate(upper):
        tree.insert(basis[vertex], index)
    tree.balance()
    indices = shell[np.asarray(membership)[shell] == 'upper']
    distance = np.asarray([tree.find(basis[index])[2] for index in indices])
    t = np.clip((distance - .5 * scale) / scale, 0, 1)
    falloff = 1 - t * t * (3 - 2 * t)
    # The ratio is calibrated to the authored arch width, so proportional
    # characters receive the same seating in their own units.
    offset = np.array((0., width * .01922, -width * .03843))
    delta = np.zeros_like(basis)
    delta[upper] = offset
    delta[indices] = falloff[:, None] * offset
    return delta


def crown_partition(edges, helper_membership):
    """Classify disconnected crowns by authored helper, retaining the shell."""
    count = len(helper_membership)
    parent = np.arange(count)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in np.asarray(edges, dtype=np.int64):
        a, b = root(int(a)), root(int(b))
        if a != b:
            parent[b] = a
    groups = {}
    for index in range(count):
        groups.setdefault(root(index), []).append(index)
    components = sorted(groups.values(), key=len, reverse=True)
    if len(components) < 3 or len(components[0]) <= len(components[1]):
        raise ValueError('Native teeth do not contain a distinct connected oral shell and crowns')
    shell = np.asarray(components[0], dtype=np.int64)
    upper, lower, upper_components, lower_components = [], [], [], []
    for component in components[1:]:
        kinds = set(helper_membership[index] for index in component)
        if len(kinds) != 1 or not kinds.issubset({'upper', 'lower'}):
            raise ValueError('A dental crown does not map to one authored jaw helper')
        (upper if 'upper' in kinds else lower).extend(component)
        (upper_components if 'upper' in kinds else lower_components).append(np.asarray(component, dtype=np.int64))
    if not upper or not lower:
        raise ValueError('Native teeth require crowns on both arches')
    return shell, np.asarray(upper, dtype=np.int64), np.asarray(lower, dtype=np.int64), upper_components, lower_components


def rigid_fit(source, target):
    """Least-squares proper rigid transform for row-vector positions."""
    center = source.mean(axis=0)
    translated = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - center).T @ (target - translated))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return center, translated - center, rotation


def rigid_crown_targets(basis, shapes, upper, lower, shell, membership, components):
    """Return rigid crown endpoints and jawOpen interpolation correctives."""
    basis = np.asarray(basis, dtype=np.float64)
    membership = np.asarray(membership)
    shell_groups = {}
    for name, crowns, groups in (('upper', upper, components[0]), ('lower', lower, components[1])):
        indices = shell[membership[shell] == name]
        tree = KDTree(len(crowns))
        for index, vertex in enumerate(crowns):
            tree.insert(basis[vertex], index)
        tree.balance()
        distance = np.asarray([tree.find(basis[index])[2] for index in indices])
        scale = float(np.median([np.linalg.norm(np.ptp(basis[group], axis=0)) for group in groups]))
        if not np.isfinite(scale) or scale <= 1e-9:
            raise ValueError('Dental crown scale is degenerate')
        t = np.clip((distance - .5 * scale) / scale, 0, 1)
        shell_groups[name] = (indices, 1 - t * t * (3 - 2 * t))
    output = {name: np.asarray(points, dtype=np.float64).copy() for name, points in shapes.items()}
    jaw_fit = None
    for name, points in output.items():
        points[upper] = basis[upper]
        upper_shell, upper_weight = shell_groups['upper']
        points[upper_shell] = points[upper_shell] * (1 - upper_weight[:, None]) + basis[upper_shell] * upper_weight[:, None]
        if name not in DENTAL_JAW_KEYS:
            points[lower] = basis[lower]
            lower_shell, lower_weight = shell_groups['lower']
            points[lower_shell] = points[lower_shell] * (1 - lower_weight[:, None]) + basis[lower_shell] * lower_weight[:, None]
            continue
        center, translation, rotation = rigid_fit(basis[lower], points[lower])
        points[lower] = (basis[lower] - center) @ rotation + center + translation
        lower_shell, lower_weight = shell_groups['lower']
        rigid_shell = (basis[lower_shell] - center) @ rotation + center + translation
        points[lower_shell] = points[lower_shell] * (1 - lower_weight[:, None]) + rigid_shell * lower_weight[:, None]
        if name == 'jawOpen':
            jaw_fit = center, translation, rotation
    if jaw_fit is None:
        raise ValueError('Dental crown correction requires jawOpen')
    center, translation, rotation = jaw_fit
    rotation_quat = Matrix(rotation.T.tolist()).to_quaternion()
    identity = Quaternion((1, 0, 0, 0))
    full = output['jawOpen'][lower]
    correctives = {}
    for name, amount in zip(DENTAL_CORRECTIVES, (.25, .5, .75)):
        partial = np.asarray(identity.slerp(rotation_quat, amount).to_matrix()).T
        exact = (basis[lower] - center) @ partial + center + amount * translation
        linear = basis[lower] + amount * (full - basis[lower])
        delta = np.zeros_like(basis)
        delta[lower] = exact - linear
        shell_exact = (basis[lower_shell] - center) @ partial + center + amount * translation
        shell_full = (basis[lower_shell] - center) @ rotation + center + translation
        shell_linear = basis[lower_shell] + amount * (shell_full - basis[lower_shell])
        delta[lower_shell] = (shell_exact - shell_linear) * lower_weight[:, None]
        correctives[name] = delta
    return output, correctives
