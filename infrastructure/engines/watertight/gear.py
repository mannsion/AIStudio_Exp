"""What a person wears, taken off the dressed figure: the dressed mesh comes from the same four views as a person does, SAM 3.1 has found the clothes in each view, and here each view votes on each point it can see.
What the votes say is worn is cut out as one open surface, set onto the person's own body (the two figures are two generations, so they never quite agree) and kept a few millimetres off the skin everywhere."""
import numpy as np

from engine_job import IN, OUT, log, result, say

# each view: its picture, what runs left to right in it, and where its camera stands (a person faces +z, x runs to the viewer's right)
VIEWS = (
    ('view00_azim000', np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),
    ('view01_azim090', np.array([0, 0, -1.0]), np.array([1.0, 0, 0])),
    ('view02_azim180', np.array([-1.0, 0, 0]), np.array([0, 0, -1.0])),
    ('view03_azim270', np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])),
)


def _load(path):
    import trimesh
    return trimesh.load(path, force='mesh', process=False, skip_materials=True)


def votes(points, normals, height):
    """Per point: how sure the views are that it is worn (-1 to 1), and how much any view saw it."""
    from PIL import Image
    total, seen = np.zeros(len(points)), np.zeros(len(points))
    for name, across, camera in VIEWS:
        picture = np.asarray(Image.open(f'{IN}/views/{name}.png').convert('RGBA'))
        mask = np.asarray(Image.open(f'{IN}/masks/{name}.png').convert('L').resize((picture.shape[1], picture.shape[0])), dtype=np.float32) / 255
        solid = picture[..., 3] > 128
        rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
        u, v = points @ across, points[:, 1]
        column = np.clip((columns[0] + (u - u.min()) / np.ptp(u) * (columns[-1] - columns[0])).astype(np.int64), 0, picture.shape[1] - 1)
        row = np.clip((rows[0] + (v.max() - v) / np.ptp(v) * (rows[-1] - rows[0])).astype(np.int64), 0, picture.shape[0] - 1)
        depth = points @ camera
        nearest = np.full((picture.shape[0] // 3 + 1, picture.shape[1] // 3 + 1), -np.inf)
        np.maximum.at(nearest, (row // 3, column // 3), depth)
        visible = depth > nearest[row // 3, column // 3] - height * 0.012
        weight = np.clip(normals @ camera, 0, 1) ** 2 * visible
        total += weight * (2 * mask[row, column] - 1)
        seen += weight
        log(f'{name}: {float(mask[solid].mean()) * 100:.0f}% of the figure is worn, {int(visible.sum())} of {len(points)} points in sight')
    return total / np.maximum(seen, 1e-6), seen > 1e-3


def _middles(values, along, knots, reach):
    """The middle of `values` in a slice around each of `knots` along `along`; nan where a slice is empty."""
    out = np.full(len(knots), np.nan)
    for index, knot in enumerate(knots):
        here = values[np.abs(along - knot) < reach]
        if len(here) > 8:
            out[index] = (np.percentile(here, 2) + np.percentile(here, 98)) / 2
    return out


def _shift(knots, ours, theirs, degree=2):
    """A smooth curve through what the person's middle line wants of ours, along a limb."""
    good = np.isfinite(ours) & np.isfinite(theirs)
    if good.sum() <= degree:
        return lambda t: np.full_like(t, float(np.nanmedian(theirs - ours)) if good.any() else 0.0, dtype=np.float64)
    fit = np.polyfit(knots[good], (theirs - ours)[good], degree)
    low, high = knots[good].min(), knots[good].max()
    return lambda t: np.polyval(fit, np.clip(t, low, high))


def on_the_person(place, dressed_points, dressed_faces, person_points, person_faces, height):
    """The piece carried from the dressed figure onto the person: the heights of knee, crotch, neck and crown map onto theirs, each arm's joints along its length, then the middle lines of each leg, the torso and each arm move onto theirs."""
    import body as measuring
    def marks_of(p, f):
        return measuring.measure(np.c_[p[:, 0], -p[:, 2], p[:, 1]], f)
    ours, theirs = marks_of(dressed_points, dressed_faces), marks_of(person_points, person_faces)
    log('Measured: ' + ', '.join(f'{name} {ours[name]:.3f} > {theirs[name]:.3f}' for name in ('knee', 'crotch', 'neck_base', 'top', 'shoulder_reach', 'elbow_reach', 'wrist_reach')))

    def lengthwise(p):
        """Heights for what stands, reach for what is held out; `arm` says how much a point is arm."""
        reach = np.abs(p[:, 0] - ours['center_x'])
        side = np.sign(p[:, 0] - ours['center_x'])
        arm = np.clip((reach - ours['shoulder_reach'] + height * 0.02) / (height * 0.04), 0, 1) * (p[:, 1] > ours['crotch'])
        arm = arm * arm * (3 - 2 * arm)
        heights_ours = [ours['floor'] - height, ours['floor'], ours['knee'], ours['crotch'], ours['neck_base'], ours['top'], ours['top'] + height]
        heights_theirs = [theirs['floor'] - height, theirs['floor'], theirs['knee'], theirs['crotch'], theirs['neck_base'], theirs['top'], theirs['top'] + height]
        standing = np.c_[p[:, 0] - ours['center_x'] + theirs['center_x'], np.interp(p[:, 1], heights_ours, heights_theirs), p[:, 2]]
        reaches_ours = [0, ours['shoulder_reach'], ours['elbow_reach'], ours['wrist_reach'], ours['wrist_reach'] + height]
        reaches_theirs = [0, theirs['shoulder_reach'], theirs['elbow_reach'], theirs['wrist_reach'], theirs['wrist_reach'] + height]
        held = np.c_[side * np.interp(reach, reaches_ours, reaches_theirs) + theirs['center_x'], p[:, 1], p[:, 2]]
        return standing, held, arm

    standing, held, arm = lengthwise(place)
    figure, figure_held, _ = lengthwise(dressed_points)
    person = person_points
    across = np.abs(person[:, 0] - theirs['center_x'])
    slice_reach = height * 0.012
    moved_standing, moved_held = standing.copy(), held.copy()
    # each leg, and the torso with the head
    crotch, shoulder = theirs['crotch'], theirs['shoulder_reach']
    for sign in (1.0, -1.0):
        knots = np.linspace(theirs['floor'] + height * 0.01, crotch - height * 0.015, 14)
        mine = ((figure[:, 0] - theirs['center_x']) * sign > 0) & (figure[:, 1] < crotch) & (np.abs(figure[:, 0] - theirs['center_x']) < shoulder)
        yours = ((person[:, 0] - theirs['center_x']) * sign > 0) & (person[:, 1] < crotch) & (across < shoulder)
        on_side = (standing[:, 0] - theirs['center_x']) * sign > 0
        fall = np.clip((crotch + height * 0.02 - standing[:, 1]) / (height * 0.04), 0, 1)
        for axis in (0, 2):
            move = _shift(knots, _middles(figure[mine, axis], figure[mine, 1], knots, slice_reach), _middles(person[yours, axis], person[yours, 1], knots, slice_reach))
            moved_standing[:, axis] += on_side * fall * move(standing[:, 1])
    knots = np.linspace(crotch + height * 0.015, theirs['top'] - height * 0.01, 14)
    mine = (figure[:, 1] > crotch) & (np.abs(figure[:, 0] - theirs['center_x']) < shoulder * 0.8)
    yours = (person[:, 1] > crotch) & (across < shoulder * 0.8)
    rise = np.clip((standing[:, 1] - crotch + height * 0.02) / (height * 0.04), 0, 1)
    for axis in (0, 2):
        move = _shift(knots, _middles(figure[mine, axis], figure[mine, 1], knots, slice_reach), _middles(person[yours, axis], person[yours, 1], knots, slice_reach))
        moved_standing[:, axis] += rise * move(standing[:, 1])
    # each arm
    for sign in (1.0, -1.0):
        knots = np.linspace(shoulder + height * 0.01, theirs['wrist_reach'], 12)
        mine = ((figure_held[:, 0] - theirs['center_x']) * sign > shoulder) & (dressed_points[:, 1] > crotch)
        yours = ((person[:, 0] - theirs['center_x']) * sign > shoulder) & (person[:, 1] > crotch)
        along_mine, along_yours = np.abs(figure_held[mine, 0] - theirs['center_x']), across[yours]
        on_side = (held[:, 0] - theirs['center_x']) * sign > 0
        along = np.abs(held[:, 0] - theirs['center_x'])
        for axis in (1, 2):
            move = _shift(knots, _middles(figure_held[mine, axis], along_mine, knots, slice_reach), _middles(person[yours, axis], along_yours, knots, slice_reach))
            moved_held[:, axis] += on_side * move(along)
    return moved_standing * (1 - arm[:, None]) + moved_held * arm[:, None]


def cut(a):
    import trimesh
    from PIL import Image
    from scipy.spatial import cKDTree
    say('Reading the meshes', 0, 6)
    dressed = _load(f'{IN}/dressed.glb')
    body = _load(f'{IN}/person.glb')
    points = np.asarray(dressed.vertices, dtype=np.float64)
    faces = np.asarray(dressed.faces)
    height = float(np.ptp(points[:, 1]))
    normals = np.asarray(dressed.vertex_normals, dtype=np.float64)
    edges = np.asarray(dressed.edges_unique)
    count = np.bincount(edges.ravel(), minlength=len(points)).astype(np.float64)

    def around(values):
        return (np.bincount(edges[:, 0], values[edges[:, 1]], minlength=len(points)) + np.bincount(edges[:, 1], values[edges[:, 0]], minlength=len(points))) / np.maximum(count, 1.0)

    say('Asking the views what is worn', 1, 6)
    score, known = votes(points, normals, height)
    # what no view saw takes its neighbours' word; then a little agreement among neighbours, so a stray pixel of a mask leaves no hole
    for _ in range(40):
        score = np.where(known, score, around(score))
    for _ in range(int(a.get('agree', 150))):
        score = 0.5 * score + 0.5 * around(score)
    worn = score > float(a.get('threshold', 0))
    say('Cutting it out', 2, 6)
    # small islands of either kind go: a patch of skin inside a sleeve, a spot of cloth on a cheek
    adjacency = dressed.face_adjacency
    worn_face = worn[faces].all(axis=1)
    areas = dressed.area_faces
    def islands(chosen):
        nodes = np.nonzero(chosen)[0]
        pairs = adjacency[chosen[adjacency[:, 0]] & chosen[adjacency[:, 1]]]
        return trimesh.graph.connected_components(pairs, nodes=nodes, min_len=1)
    groups = islands(worn_face)
    if not len(groups):
        result({'ok': False, 'error': 'SAM 3.1 found nothing worn on the figure. Say what to find in other words: settings {"find": "jacket, boots"}.'})
        return
    biggest = max(areas[group].sum() for group in groups)
    for group in groups:
        if areas[group].sum() < biggest * float(a.get('smallestPiece', 0.01)):
            worn_face[group] = False
    for group in islands(~worn_face):
        if areas[group].sum() < biggest * float(a.get('smallestGap', 0.03)):
            worn_face[group] = True
    piece = trimesh.Trimesh(points, faces[worn_face], process=False)
    piece.remove_unreferenced_vertices()
    log(f'Worn: {int(worn_face.sum())} of {len(faces)} faces, {float(areas[worn_face].sum() / areas.sum()) * 100:.0f}% of the surface')
    # a cut that follows the mesh's faces is a saw: its edges are drawn straight along themselves, and the points behind them follow a little, so a hem or a cuff is a line
    sides = np.sort(np.vstack([piece.faces[:, [0, 1]], piece.faces[:, [1, 2]], piece.faces[:, [2, 0]]]), axis=1)
    unique, seen = np.unique(sides, axis=0, return_counts=True)
    rim = unique[seen == 1]
    where = np.asarray(piece.vertices, dtype=np.float64)
    links_all = np.asarray(piece.edges_unique)
    if len(rim):
        on_rim = np.unique(rim)
        rim_count = np.bincount(rim.ravel(), minlength=len(where)).astype(np.float64)[:, None]
        behind = np.zeros(len(where), bool)
        behind[links_all[np.isin(links_all, on_rim).any(axis=1)].ravel()] = True
        behind[on_rim] = False
        all_count = np.bincount(links_all.ravel(), minlength=len(where)).astype(np.float64)[:, None]
        for _ in range(int(a.get('hemRounds', 120))):
            along = np.zeros_like(where)
            np.add.at(along, rim[:, 0], where[rim[:, 1]])
            np.add.at(along, rim[:, 1], where[rim[:, 0]])
            where[on_rim] = 0.5 * where[on_rim] + 0.5 * (along / np.maximum(rim_count, 1.0))[on_rim]
            total = np.zeros_like(where)
            np.add.at(total, links_all[:, 0], where[links_all[:, 1]])
            np.add.at(total, links_all[:, 1], where[links_all[:, 0]])
            where[behind] = (total / np.maximum(all_count, 1.0))[behind]
        piece.vertices = where

    say('Writing', 4, 6)
    piece.export(f'{OUT}/piece.glb')

    # (it stays where the dressed figure has it, so that the paint and its picture line up; `fit` carries the painted piece onto the person)
    # the picture the paint reads: the dressed hero with only what is worn in it
    hero = Image.open(f'{IN}/dressed.png').convert('RGB')
    mask = Image.open(f'{IN}/masks/dressed.png').convert('L').resize(hero.size)
    hero.putalpha(mask)
    hero.save(f'{OUT}/reference.png')
    result({'files': {'piece': 'piece.glb', 'reference': 'reference.png'}, 'metrics': {
        'wornFaces': int(worn_face.sum()), 'wornShare': round(float(areas[worn_face].sum() / areas.sum()), 3), 'pieces': int(len(piece.split(only_watertight=False)))}})


def fit(a):
    """The finished piece carried onto the person: where each of its points goes, in its own order, for the wear tool. It is mapped limb by limb, then moved clear of the body as cloth hangs: one broad move, never point by point,
    or the shirt would take the shape of the muscles under it. A little that stays under does no harm: the skin under a piece goes when it is worn."""
    from scipy.spatial import cKDTree
    import trimesh
    say('Measuring the two figures', 0, 3)
    dressed, body, piece = _load(f'{IN}/dressed.glb'), _load(f'{IN}/person.glb'), _load(f'{IN}/piece.glb')
    height = float(np.ptp(np.asarray(body.vertices)[:, 1]))
    place = on_the_person(np.asarray(piece.vertices, dtype=np.float64), np.asarray(dressed.vertices, dtype=np.float64), np.asarray(dressed.faces), np.asarray(body.vertices, dtype=np.float64), np.asarray(body.faces), height)
    say('Clearing the body', 1, 3)
    samples, chosen = trimesh.sample.sample_surface(body, 800000, seed=0)
    facing = np.asarray(body.face_normals)[chosen]
    tree = cKDTree(samples)
    gap = height * float(a.get('gap', 0.002))
    cell = height * float(a.get('fitCell', 0.03))
    for _ in range(int(a.get('fitRounds', 8))):
        distance, nearest = tree.query(place, workers=-1)
        across = ((place - samples[nearest]) * facing[nearest]).sum(axis=1)
        need = np.where((across < gap) & (distance < height * 0.08), gap - across, 0.0)
        if (need > 0).mean() < 0.002:
            break
        # each cell of a coarse grid wants what its neediest point wants; every point takes a smooth mix of the cells around it
        cells, owner = np.unique(np.floor(place / cell).astype(np.int64), axis=0, return_inverse=True)
        owner = owner.ravel()
        strongest = np.zeros(len(cells))
        np.maximum.at(strongest, owner, need)
        pushes = np.zeros((len(cells), 3))
        taken = need >= strongest[owner] - 1e-12
        pushes[owner[taken]] = (need[:, None] * facing[nearest])[taken]
        near_cells, which = cKDTree((cells + 0.5) * cell).query(place, k=min(27, len(cells)), workers=-1)
        weights = np.exp(-(near_cells / (cell * 1.2)) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        place = place + (pushes[which] * weights[..., None]).sum(axis=1) * 1.5
    distance, nearest = tree.query(place, workers=-1)
    across = ((place - samples[nearest]) * facing[nearest]).sum(axis=1)
    log(f'Off the skin: median {float(np.median(across)) / height * 100:.2f}% of the height, {float((across < 0).mean()) * 100:.2f}% of it still under')
    np.save(f'{OUT}/place.npy', place)
    result({'files': {'place': 'place.npy'}, 'metrics': {'medianGap': round(float(np.median(across)) / height, 5), 'underShare': round(float((across < 0).mean()), 4)}})
