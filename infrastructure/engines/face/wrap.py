"""The face as a studio's wrap makes it: ICT's own animation topology (its loops around the eyes and the mouth) laid on the person's surface and sewn into the rest of the body. Every vertex of it reads its UV,
normal and skin from the person's mesh where it lands, so the baked maps stay true. Its rims are real lids and lips that close, which a cut through the retopology's coarse quads never gives."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import fit


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the lids, as painted

def rim_arcs(points):
    """A closed eye rim split at its corners: the upper and the lower arc, each running from the corner at low x to the corner at high x."""
    n = len(points)
    start, end = int(points[:, 0].argmin()), int(points[:, 0].argmax())
    one = [(start + i) % n for i in range((end - start) % n + 1)]
    two = [(start - i) % n for i in range((start - end) % n + 1)]
    return (one, two) if points[one, 1].mean() > points[two, 1].mean() else (two, one)


def projected_crossings(points):
    """Count strict non-adjacent XY segment crossings in a closed rim."""
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]
    count = 0
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        for j in range(i + 2, len(points)):
            if i == 0 and j == len(points) - 1:
                continue
            c, d = points[j], points[(j + 1) % len(points)]
            if cross(b - a, c - a) * cross(b - a, d - a) < 0 and cross(d - c, a - c) * cross(d - c, b - c) < 0:
                count += 1
    return count


def closing(points, faces, loop, held, rides=None, share=0.12):
    """A blink for this eye as it stands, however far its lids are apart: the upper lid comes down onto the lower along one line (the lower rises a little to meet it), and the skin around them follows
    as smoothly as skin can. Each point of the upper rim goes to the point as far along the lower one, corner to corner, so the lids close into their corners instead of past them; every other
    vertex goes as far as its neighbours do on average (the near ones counting for more), from the rims that close out to the skin that stays: the skin between stretches evenly and nothing folds.
    points: the face. faces: its triangles. loop: the eye's rim, in order. held: the vertices that stay (a mask). rides: vertices that come down with the upper rim as one piece (what is drawn on the
    lid: its lash line, a crease), if any. Returns the move of every vertex."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    upper, lower = rim_arcs(points[loop])
    up, lo = loop[np.asarray(upper)], loop[np.asarray(lower)]
    over, under = points[up], points[lo]
    over_at, under_at = fractions(over), fractions(under)
    width = max(float(np.ptp(points[loop, 0])), 1e-12)

    def on(curve, known, share_along):
        return np.stack([np.interp(share_along, known, curve[:, k]) for k in range(3)], axis=1)

    def meet(share_along):
        """Where the lids meet, that far along from corner to corner."""
        low = on(under, under_at, share_along)
        return low + share * (on(over, over_at, share_along) - low)

    def lap(share_along):
        """The upper lid's edge ends just over the lower's, a hair in front of it: no light between them. Nothing of that at the corners, where the two are one."""
        return np.sqrt(np.sin(np.pi * np.clip(share_along, 0, 1)))[:, None] * (np.array([0.0, -0.004, 0.006]) * width)
    move = np.zeros((len(points), 3))
    known = np.asarray(held, bool).copy()
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    pull = 1.0 / np.maximum(np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1), width * 1e-4)
    count = np.bincount(edges.ravel(), weights=np.repeat(pull, 2), minlength=len(points))
    known |= count == 0
    if rides is not None and len(rides):
        rides = np.asarray(rides)
        rides = rides[~known[rides]]
        # each goes with the upper rim under it, as a lid's plate comes down: one column of the drawing stays one column. A point high over the rim goes with a stretch of rim as wide as it is
        # high, not with the one point straight below: by a corner the rim under a column changes fast, and what is drawn high over it would be torn between that corner and the next column
        across = np.maximum.accumulate(over[:, 0])
        high = np.maximum(points[rides, 1] - np.interp(points[rides, 0], across, over[:, 1]), 0.0)
        total = np.zeros((len(rides), 3))
        spread = np.linspace(-0.6, 0.6, 9)
        for step in spread:
            along = np.interp(points[rides, 0] + step * high, across, over_at)
            total += meet(along) + lap(along) - on(over, over_at, along)
        move[rides] = total / len(spread)
        known[rides] = True
    move[lo] = meet(under_at) - under
    move[up] = meet(over_at) + lap(over_at) - over
    known[lo] = known[up] = True
    free = np.flatnonzero(~known)
    if len(free):
        place = np.full(len(points), -1, np.int64)
        place[free] = np.arange(len(free))
        a, b = edges[:, 0], edges[:, 1]
        both = (place[a] >= 0) & (place[b] >= 0)
        rows = np.r_[place[a[both]], place[b[both]], np.arange(len(free))]
        columns = np.r_[place[b[both]], place[a[both]], np.arange(len(free))]
        values = np.r_[-pull[both], -pull[both], count[free]]
        given = np.zeros((len(free), 3))
        for one, two in ((a, b), (b, a)):
            pulls = (place[one] >= 0) & (place[two] < 0)
            np.add.at(given, place[one[pulls]], move[two[pulls]] * pull[pulls][:, None])
        solved = spsolve(coo_matrix((values, (rows, columns)), shape=(len(free), len(free))).tocsc(), given)
        move[free] = np.asarray(solved).reshape(len(free), 3)
    return move


def fractions(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = np.r_[0.0, np.cumsum(lengths)]
    return total / max(total[-1], 1e-12)


def onto_curve(rim, curve):
    """Each rim vertex's place on the painted curve: upper arc to upper arc, lower to lower, at the same share of its length."""
    out = rim.copy()
    for mine, theirs in zip(rim_arcs(rim), rim_arcs(curve)):
        along = fractions(rim[mine])
        known = fractions(curve[theirs])
        out[mine] = np.stack([np.interp(along, known, curve[theirs][:, k]) for k in range(3)], axis=1)
    return out


def settle_lids(r, rims):
    """Moves ICT's lid rims onto the lids as painted; what is around them follows, fading over an eye's width, so its loops stay evenly spaced. rims: (loop, painted curve) pairs."""
    r = r.copy()
    for loop, curve in rims:
        target = onto_curve(r[loop], curve)
        moved = target - r[loop]
        width = np.ptp(r[loop][:, 0])
        distance, nearest = cKDTree(r[loop]).query(r, k=6)
        weights = 1 / np.maximum(distance, 1e-9) ** 2
        weights /= weights.sum(axis=1, keepdims=True)
        field = (moved[nearest] * weights[..., None]).sum(axis=1)
        r += field * (1 - smooth(0.0, width * 0.9, distance[:, 0]))[:, None]
        r[loop] = target
        # ICT's lid has a thick margin that hangs in front of its rim. Seen from the front, where the lids were painted, nothing of the lid may hang into the opening: the rim is the edge of the lid
        upper, lower = rim_arcs(target)
        def along_arc(arc, x):
            order = np.argsort(target[arc, 0])
            return np.interp(x, target[arc, 0][order], target[arc, 1][order])
        x, y = r[:, 0], r[:, 1]
        over, under = along_arc(upper, x), along_arc(lower, x)
        low, high = target[:, 0].min(), target[:, 0].max()
        hanging = (x > low) & (x < high) & (y < over) & (y > under) & (distance[:, 0] < width * 0.5)
        hanging[loop] = False
        is_upper = np.zeros(len(loop), bool)
        is_upper[upper] = True
        from_upper = is_upper[cKDTree(r[loop]).query(r[hanging])[1]]
        gap = width * 0.002
        r[np.nonzero(hanging)[0][from_upper], 1] = over[hanging][from_upper] + gap
        r[np.nonzero(hanging)[0][~from_upper], 1] = under[hanging][~from_upper] - gap
    return r


def outer_lid_depth(curve, points, faces):
    """Keep observed lid XY and lift recessed samples to surrounding outer skin."""
    normals = fit.vertex_normals(points, faces)
    eligible = np.unique(faces)
    eligible = eligible[normals[eligible, 2] > .2]
    if len(eligible) < 6:
        raise ValueError('Outer skin has too few front-facing vertices for the eyelids')
    _, nearest = cKDTree(points[eligible, :2]).query(curve[:, :2], k=min(32, len(eligible)))
    result = curve.copy()
    for index, (point, neighbors) in enumerate(zip(curve, nearest)):
        local = points[eligible[np.atleast_1d(neighbors)]]
        design = np.column_stack((local[:, :2] - point[:2], np.ones(len(local))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, local[:, 2], rcond=None)
        if rank < 3:
            raise ValueError('Outer skin is degenerate near an eyelid')
        depth = np.clip(coefficients[2], local[:, 2].min(), local[:, 2].max())
        result[index, 2] = max(point[2], depth)
    return result


def seal_lips(r, faces, mouth, rounds=40):
    """A mouth at rest is closed. ICT's lips stand a little apart, and on a person whose lips were painted shut the teeth then show through as a white line: the two rims meet in the middle, and the flesh around them follows."""
    upper, lower = rim_arcs(r[mouth])
    top, bottom = r[mouth[upper]], r[mouth[lower]]
    width = float(np.ptp(r[mouth][:, 0]))
    move = np.zeros_like(r)
    top_t, bottom_t = fractions(top), fractions(bottom)
    parameters = np.unique(np.r_[top_t, bottom_t])
    seam = np.column_stack([.5 * (np.interp(parameters, top_t, top[:, axis]) +
                                   np.interp(parameters, bottom_t, bottom[:, axis])) for axis in range(3)])
    seam[:, 0] = np.maximum.accumulate(seam[:, 0])
    for arc, here, parameter, sign in ((upper, top, top_t, 1), (lower, bottom, bottom_t, -1)):
        target = np.column_stack([np.interp(parameter, parameters, seam[:, axis]) for axis in range(3)])
        target[:, 1] += sign * width * 1e-5 * np.sin(np.pi * parameter)
        move[mouth[arc]] = target - here
    # Unequal sampling can still make chords of the shared curved seam cross.
    # Project only the offending rim heights apart, keeping both corners fixed.
    proposed = r + move
    top_ids = mouth[np.asarray(upper)[np.argsort(proposed[mouth[upper], 0])]]
    bottom_ids = mouth[np.asarray(lower)[np.argsort(proposed[mouth[lower], 0])]]
    shared = set(top_ids) & set(bottom_ids)
    probes = np.unique(np.r_[proposed[top_ids, 0], proposed[bottom_ids, 0]])
    for _ in range(500):
        largest = 0.0
        for x in probes[1:-1]:
            terms = []
            for ids, sign in ((top_ids, 1.0), (bottom_ids, -1.0)):
                xs = proposed[ids, 0]
                i = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(ids) - 2)
                t = np.clip((x - xs[i]) / max(xs[i + 1] - xs[i], 1e-12), 0, 1)
                terms.extend(((int(ids[i]), sign * (1 - t)), (int(ids[i + 1]), sign * t)))
            value = sum(coefficient * proposed[index, 1] for index, coefficient in terms)
            if value >= 0:
                continue
            adjustable = [(index, coefficient) for index, coefficient in terms if index not in shared]
            norm = sum(coefficient * coefficient for _, coefficient in adjustable)
            if norm <= 1e-12:
                continue
            largest = max(largest, -value)
            for index, coefficient in adjustable:
                proposed[index, 1] -= value * coefficient / norm
        if largest < max(width * 1e-9, 1e-12):
            break
    move[mouth, 1] = proposed[mouth, 1] - r[mouth, 1]
    middle = r[mouth].mean(axis=0)
    near = np.linalg.norm(r - middle, axis=1) < width
    fixed = ~near
    fixed[mouth] = True
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    count = np.bincount(edges.ravel(), minlength=len(r)).astype(np.float64)[:, None]
    for _ in range(rounds):
        total = np.zeros_like(r)
        np.add.at(total, edges[:, 0], move[edges[:, 1]])
        np.add.at(total, edges[:, 1], move[edges[:, 0]])
        move = np.where(fixed[:, None], move, total / np.maximum(count, 1))
    return r + move


def unfold(r, faces, still, rounds=60):
    """ICT's nostrils run up into its nose. Laid on a person's surface they have no room and fold over themselves, and those folds shade as black slits: what faces away from the surface around it is smoothed flat, and the painted nostril does the rest."""
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    count = np.bincount(edges.ravel(), minlength=len(r)).astype(np.float64)[:, None]

    def around(values):
        total = np.zeros_like(values)
        np.add.at(total, edges[:, 0], values[edges[:, 1]])
        np.add.at(total, edges[:, 1], values[edges[:, 0]])
        return total / np.maximum(count, 1)

    def normals(points):
        corner = points[faces]
        way = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        return way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-20)

    fixed = np.zeros(len(r), bool)
    fixed[still] = True
    # the form around them: the surface with its folds averaged away
    form = r.copy()
    for _ in range(25):
        form = around(form)
    outward = normals(form)
    moved = r.copy()
    total = 0
    for round_index in range(rounds):
        turned = (normals(moved) * outward).sum(axis=1) < 0.15
        if not turned.any():
            break
        if round_index == 0:
            total = int(turned.sum())
        touched = np.zeros(len(r), bool)
        touched[faces[turned].ravel()] = True
        grown = touched.copy()
        grown[edges[touched[edges[:, 0]], 1]] = True
        grown[edges[touched[edges[:, 1]], 0]] = True
        grown &= ~fixed
        moved[grown] = around(moved)[grown]
    return moved, total


def relax(r, faces, centres, reach, still, rounds=30):
    """The fine mesh follows the coarse surface into its crumples, and pulling the lids folds it further at the corners of the eyes. Around each eye it is evened out, the rims holding still."""
    used = np.unique(faces)
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    weight = np.zeros(len(r))
    for centre, radius in zip(centres, reach):
        weight = np.maximum(weight, 1 - smooth(radius, radius * 1.6, np.linalg.norm(r - centre, axis=1)))
    weight[still] = 0
    r = r.copy()
    for _ in range(rounds):
        total, count = np.zeros_like(r), np.zeros(len(r))
        for side, other in ((0, 1), (1, 0)):
            np.add.at(total, edges[:, side], r[edges[:, other]])
            np.add.at(count, edges[:, side], 1)
        moved = total[used] / np.maximum(count[used], 1)[:, None] - r[used]
        r[used] += 0.5 * moved * weight[used][:, None]
    return r


def smooth_map(uv, faces, ids, rims, weight, rounds=24):
    """The map as ICT's fine mesh reads it through the coarse surface kinks at every coarse edge, which shows on a lash line and on the lips. Taubin's filter takes out those short waves and leaves the map where it was:
    a free vertex hears all its neighbours, a rim vertex only the rim."""
    place = np.full(int(faces.max()) + 1, -1, np.int64)
    place[ids] = np.arange(len(ids))
    local = place[faces]
    edges = np.unique(np.sort(np.vstack([local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]]), axis=1), axis=0)
    on_rim = np.zeros(len(ids), bool)
    rim_edges = []
    for loop in rims:
        at = place[loop]
        on_rim[at] = True
        rim_edges.append(np.c_[at, np.roll(at, -1)])
    rim_edges = np.vstack(rim_edges)

    def pull(points):
        total, count = np.zeros_like(points), np.zeros(len(points))
        for side, other in ((0, 1), (1, 0)):
            listening = ~on_rim[edges[:, side]]
            np.add.at(total, edges[listening, side], points[edges[listening, other]])
            np.add.at(count, edges[listening, side], 1)
            np.add.at(total, rim_edges[:, side], points[rim_edges[:, other]])
            np.add.at(count, rim_edges[:, side], 1)
        return (total / np.maximum(count, 1)[:, None] - points) * weight[:, None]

    points = uv.copy()
    for _ in range(rounds):
        points = points + 0.6 * pull(points)
        points = points - 0.63 * pull(points)
    return points


def interpolate_feature_uv(uv, ids, features, positions, skin_points, skin_uv, skin_faces, height, canonical=None):
    """Extend the visible outer-skin chart smoothly over eye and mouth openings."""
    out = uv.copy()
    normals = fit.vertex_normals(skin_points, skin_faces)
    eligible = np.unique(skin_faces)
    eligible = eligible[normals[eligible, 2] > .2]
    if len(eligible) < 12:
        raise ValueError('Outer face UV chart has too few front-facing vertices')
    tree = cKDTree(skin_points[eligible, :2])
    for feature_index, loop in enumerate(features):
        rim = positions[np.asarray(loop)]
        center = rim[:, :2].mean(axis=0)
        span = max(float(np.ptp(rim[:, :2], axis=0).max()), height * .01)
        _, near = tree.query(center, k=min(256, len(eligible)))
        near = eligible[np.atleast_1d(near)]
        delta = skin_points[near, :2] - center
        radius = np.linalg.norm(delta, axis=1)
        front = skin_points[near, 2] > rim[:, 2].mean() - height * .05
        near, delta, radius = near[front], delta[front], radius[front]
        if len(near) < 12:
            raise ValueError('Outer face UV chart does not surround a facial feature')
        design = np.column_stack((delta / span, np.ones(len(near))))
        weight = 1 / np.maximum(1 + (radius / span) ** 2, 1)
        coefficients, _, rank, _ = np.linalg.lstsq(design * weight[:, None], skin_uv[near] * weight[:, None], rcond=None)
        if rank < 3:
            raise ValueError('Outer face UV chart is degenerate around a facial feature')
        local = (positions[ids, :2] - center) / span
        mapped = np.column_stack((local, np.ones(len(ids)))) @ coefficients
        if feature_index == 0 and canonical is not None:
            # Neutral lip geometry is sealed; retain the open canonical UV rim.
            on_rim = np.flatnonzero(np.isin(ids, loop))
            canonical_rim = canonical[ids[on_rim], :2]
            original_rim = canonical[np.asarray(loop), :2]
            scale = span / max(float(np.ptp(original_rim[:, 0])), 1e-12)
            unsealed = (canonical_rim - original_rim.mean(axis=0)) * scale / span
            mapped[on_rim] = np.column_stack((unsealed, np.ones(len(on_rim)))) @ coefficients
        distance = np.linalg.norm(local, axis=1)
        blend = 1 - smooth(.8, 1.6, distance)
        blend[np.isin(ids, loop)] = 1
        out = out * (1 - blend[:, None]) + mapped * blend[:, None]
    return out


def repaint_lids(color, normal, rims, drawn=False):
    """The texture step painted an open eye on the skin, lash shadow and all, and a closing lid would stretch it over the eye. So skin takes its place, grown in from around it, a lash line goes along the rim, and the
    bake's mess over the eye goes flat. rims: the upper and lower arcs of each eye in pixels of the map, corner to corner. drawn: the map around the rims is the portrait itself, its lash line where the lids are:
    only what lies between the lids gives way, and no lash line is drawn over the portrait's own."""
    import cv2
    color, normal = color.copy(), None if normal is None else normal.copy()
    rng = np.random.default_rng(3)
    for upper, lower in rims:
        points = np.vstack([upper, lower[::-1]])
        if not np.isfinite(points).all():
            raise ValueError('Eyelid UV coordinates must be finite')
        span = float(np.ptp(points, axis=0).max())
        if span > min(color.shape[:2]) * .25:
            raise ValueError('Eyelid UV span exceeds one quarter of the atlas')
        jumps = np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1)
        if span <= 0 or jumps.max() > span * .5:
            raise ValueError('Eyelid UV rim is discontinuous')
        pad = int(span * 0.6)
        x0, y0 = np.maximum(np.floor(points.min(axis=0)).astype(int) - pad, 0)
        x1, y1 = np.ceil(points.max(axis=0)).astype(int) + pad
        x1, y1 = min(x1, color.shape[1]), min(y1, color.shape[0])
        shift = np.array([x0, y0], float)
        crop = color[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(points - shift).astype(np.int32)], 255)
        # the painted lash shadow along the upper lid, a narrower band along the lower
        if not drawn:
            cv2.polylines(mask, [np.round(upper - shift).astype(np.int32)], False, 255, max(int(span * 0.26), 3), cv2.LINE_AA)
            cv2.polylines(mask, [np.round(lower - shift).astype(np.int32)], False, 255, max(int(span * 0.07), 3), cv2.LINE_AA)
        # the painted white often reaches past the rim: what is near it and has lost the skin's colour goes as well
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        off_rim = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
        skin = off_rim > span * 0.32
        if skin.any() and not drawn:
            pale = (off_rim <= span * 0.32) & (chroma < 0.62 * np.median(chroma[skin])) & (lab[..., 0] > 0.72 * np.median(lab[..., 0][skin]))
            mask = np.where(cv2.dilate(pale.astype(np.uint8), np.ones((max(int(span * 0.04), 3),) * 2, np.uint8)) > 0, 255, mask).astype(np.uint8)
        light = crop.astype(float).sum(axis=2)
        lash = np.median(crop[(mask > 0) & (light <= np.percentile(light[mask > 0], 5))], axis=0)
        if drawn:
            # the portrait painted the lids itself, their margins in the lids' own skin: only the old relief goes
            if normal is not None:
                flat = np.array([128.0, 128.0, 255.0])
                area = cv2.GaussianBlur(cv2.dilate(mask, np.ones((max(int(span * 0.12), 3),) * 2, np.uint8)), (0, 0), max(span * 0.03, 1.0)).astype(np.float32)[..., None] / 255
                normal[y0:y1, x0:x1] = np.clip(normal[y0:y1, x0:x1] * (1 - area) + flat * area, 0, 255).astype(np.uint8)
            continue
        filled = cv2.inpaint(crop, mask, min(max(int(span * 0.05), 3), 32), cv2.INPAINT_TELEA).astype(np.float32)
        # the skin's own grain, so the patch does not read as a smear
        soft = cv2.GaussianBlur(mask, (0, 0), max(span * 0.015, 1.0)).astype(np.float32) / 255
        ring = (cv2.dilate(mask, np.ones((max(int(span * 0.1), 3),) * 2, np.uint8)) > 0) & (mask == 0)
        grain = float(np.std(crop[ring].astype(float) - cv2.GaussianBlur(crop, (0, 0), 3).astype(float)[ring])) if ring.any() else 2.0
        noise = cv2.GaussianBlur(rng.normal(0, 1, crop.shape[:2]).astype(np.float32), (0, 0), 1.0)
        filled += (noise / max(float(noise.std()), 1e-6) * grain * soft)[..., None]
        # the lash line: heavy along the upper rim, faint along the lower, fading into both corners
        ink = np.zeros(crop.shape[:2], np.float32)
        for arc, heavy, strength in () if drawn else ((upper, 0.024, 0.75), (lower, 0.01, 0.3)):
            arc_px = arc - shift
            count = len(arc_px)
            for k in range(count - 1):
                place = (k + 0.5) / (count - 1)
                taper = float(np.sin(np.pi * place) ** 0.5)
                cv2.line(ink, tuple(np.round(arc_px[k]).astype(int).tolist()), tuple(np.round(arc_px[k + 1]).astype(int).tolist()), strength * taper, max(int(span * heavy * taper), 1), cv2.LINE_AA)
        ink = cv2.GaussianBlur(ink, (0, 0), max(span * 0.008, 1.0))[..., None]
        painted = crop * (1 - soft[..., None]) + filled * soft[..., None]
        color[y0:y1, x0:x1] = np.clip(painted * (1 - ink) + lash * ink, 0, 255).astype(np.uint8)
        if normal is not None:
            flat = np.array([128.0, 128.0, 255.0])
            area = cv2.GaussianBlur(cv2.dilate(mask, np.ones((max(int(span * 0.12), 3),) * 2, np.uint8)), (0, 0), max(span * 0.03, 1.0)).astype(np.float32)[..., None] / 255
            normal[y0:y1, x0:x1] = np.clip(normal[y0:y1, x0:x1] * (1 - area) + flat * area, 0, 255).astype(np.uint8)
    return color, normal


# ---------------------------------------------------------------- the region

# The oval of ICT's face (its centimetres) that an expression moves, from well above the brows (a drawn brow is built as a shelf, and all of it has to go) to under the chin, ears and scalp left out
OVAL = {'middle': 0.15, 'up': 10.6, 'down': 9.6}


def in_oval(v0):
    y = v0[:, 1] - OVAL['middle']
    reach = np.where(y > 0, OVAL['up'], OVAL['down'])
    # wide at the eyes, for the lids to move freely out to their corners; narrower below, as the surface in front of the ears turns away
    half_width = 6.2 + 1.2 * smooth(0.0, 2.5, v0[:, 1])
    return (v0[:, 0] / half_width) ** 2 + (y / reach) ** 2 < 1


def islands(faces, count):
    """Which connected piece each vertex belongs to; UV seams split vertices, so these are the map's islands."""
    rows = np.r_[faces[:, 0], faces[:, 1]]
    cols = np.r_[faces[:, 1], faces[:, 2]]
    return connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, count)), directed=False)[1]


def seam_vertices(count, faces):
    """Vertices on an open edge of this piece of the mesh: UV seams split vertices, so a seam is an open edge too."""
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, used = np.unique(edges, axis=0, return_counts=True)
    seam = np.zeros(count, bool)
    seam[unique[used == 1].ravel()] = True
    return seam


def weld_connectivity(points, faces, tolerance):
    """Unify coincident render splits for topology, retaining face order."""
    if tolerance <= 0 or not np.isfinite(points).all():
        raise ValueError('Head weld requires finite points and positive tolerance')
    keys = np.rint(points / tolerance).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    welded = inverse[faces]
    if np.any((welded[:, 0] == welded[:, 1]) | (welded[:, 1] == welded[:, 2]) | (welded[:, 2] == welded[:, 0])):
        raise ValueError('Head weld would collapse a triangle')
    return first, welded


def skin_uv_chart(points, faces, uv, anchors, tolerance):
    """Find the chart containing facial anchors, ignoring normal-only splits."""
    if tolerance <= 0 or not np.isfinite(points).all() or not np.isfinite(uv).all():
        raise ValueError('Face chart requires finite positions and UVs')
    keys = np.column_stack((np.rint(points / tolerance), np.rint(uv / 2e-7))).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    chart_faces = inverse[faces]
    labels = islands(chart_faces, int(inverse.max()) + 1)
    face_labels = labels[chart_faces[:, 0]]
    triangle, _, _ = fit.closest_on_mesh(anchors, points, faces)
    chosen = np.bincount(face_labels[triangle]).argmax()
    return np.flatnonzero(face_labels == chosen)


def island_uvs(head_points, head_ids, head_faces, uv, chart, positions, source, faces, first_new, own_map, tolerance):
    """The map's coordinates of the new faces, whatever way the map is cut. A map has islands; a face has all three corners on one of them or it is smeared across the map between two. The new
    face lies over the old one wherever the old one's islands happened to end, so each new face is given to one island and every corner its place on that island, and a vertex whose faces went to
    different islands is split, one copy for each, as any vertex on a seam of the map is.
    head_points, head_ids, head_faces: the head's vertices (their ids in the whole mesh) and faces; uv: the whole mesh's map; chart: the head faces of the island the face's features lie on, which
    own_map was read from. positions, source, faces: the finished mesh (a vertex of the person has its id in source, a new one -1 - its place in own_map); first_new: where the new faces begin.
    Returns every vertex's place on the map, the faces, and for each added copy the vertex it is a copy of."""
    keys = np.column_stack((np.rint(head_points / tolerance), np.rint(uv[head_ids] / 2e-7))).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    labels = islands(inverse[head_faces], int(inverse.max()) + 1)
    face_island = labels[inverse[head_faces[:, 0]]]
    main = int(np.bincount(face_island[chart]).argmax())
    # each vertex's own island and place: a person's vertex has them already, a new one takes those of the face it lies on (on the features' island, the place the face step read for it)
    count = len(positions)
    island = np.full(count, -1, np.int64)
    place = np.zeros((count, 2))
    of_head = np.full(int(max(source.max(), head_ids.max())) + 1, -1, np.int64)
    of_head[head_ids[head_faces.ravel()]] = np.repeat(face_island, 3)
    old = source >= 0
    island[old] = of_head[source[old]]
    place[old] = uv[source[old]]
    new = np.flatnonzero(~old)
    tri, bary, _ = fit.closest_on_mesh(positions[new], head_points, head_faces)
    island[new] = face_island[tri]
    place[new] = (uv[head_ids[head_faces[tri]]] * bary[..., None]).sum(axis=1)
    on_main = island[new] == main
    place[new[on_main]] = own_map[-1 - source[new[on_main]]]
    # each new face to one island: the one its corners of the person's own are on, or most of its corners
    faces = faces.copy()
    fresh = faces[first_new:]
    corner_island = island[fresh]
    corner_old = old[fresh]
    chosen = np.empty(len(fresh), np.int64)
    for row in range(len(fresh)):
        mine = corner_island[row]
        votes = mine[corner_old[row] & (mine >= 0)]
        if not len(votes):
            votes = mine[mine >= 0]
        values, counts = np.unique(votes, return_counts=True)
        chosen[row] = main if main in values[counts == counts.max()] else values[counts.argmax()]
    stray = corner_island != chosen[:, None]
    copies, copy_of, copy_place = {}, [], []
    if stray.any():
        rows, corners = np.nonzero(stray)
        vertices = fresh[rows, corners]
        wanted = chosen[rows]
        placed = np.zeros((len(rows), 2))
        for label in np.unique(wanted):
            pick = wanted == label
            piece = head_faces[face_island == label]
            tri, bary, _ = fit.closest_on_mesh(positions[vertices[pick]], head_points, piece)
            placed[pick] = (uv[head_ids[piece[tri]]] * bary[..., None]).sum(axis=1)
        for row, corner, vertex, label, where in zip(rows.tolist(), corners.tolist(), vertices.tolist(), wanted.tolist(), placed):
            key = (vertex, label)
            if key not in copies:
                copies[key] = count + len(copy_of)
                copy_of.append(vertex)
                copy_place.append(where)
            fresh[row, corner] = copies[key]
    faces[first_new:] = fresh
    if copy_of:
        place = np.vstack([place, np.array(copy_place)])
    return place, faces, np.array(copy_of, np.int64), int(len(np.unique(chosen)))


def biggest_piece(faces, count):
    labels = islands(faces, count)
    return faces[labels[faces[:, 0]] == np.bincount(labels[faces[:, 0]]).argmax()]


def perimeter(points, loop):
    return float(np.linalg.norm(points[loop] - points[np.roll(loop, -1)], axis=1).sum())


# ---------------------------------------------------------------- the sewing

def open_edges(faces, removed):
    """The hole a set of removed faces leaves, as directed edges of the kept faces around it."""
    owner = {}
    for index, (a, b, c) in enumerate(faces.tolist()):
        owner[(a, b)] = index
        owner[(b, c)] = index
        owner[(c, a)] = index
    edges = []
    for (a, b), index in owner.items():
        other = owner.get((b, a))
        if not removed[index] and other is not None and removed[other]:
            edges.append((a, b))
    return edges


def clean_removal(faces, removed, locked, main_only):
    """Teeth of kept faces sticking into the hole go, and kept pieces it encloses; what touches a seam stays. A clean hole has one clean rim."""
    removed = removed.copy()
    for _ in range(8):
        owner = {}
        for index, (a, b, c) in enumerate(faces.tolist()):
            owner[(a, b)] = index
            owner[(b, c)] = index
            owner[(c, a)] = index
        changed = False
        for index, (a, b, c) in enumerate(faces.tolist()):
            if removed[index] or locked[index]:
                continue
            open_sides = sum(1 for edge in ((b, a), (c, b), (a, c)) if edge in owner and removed[owner[edge]])
            if open_sides >= 2:
                removed[index] = True
                changed = True
        if not changed:
            break
    # what the hole cut off: scraps of the old surface left inside it, some with a small hole of their own in them
    kept = np.nonzero(~removed)[0]
    labels = islands(faces[kept], int(faces.max()) + 1)
    pieces = labels[faces[kept, 0]]
    sizes = np.bincount(pieces)
    biggest = int(sizes.argmax())
    for piece in np.unique(pieces):
        members = kept[pieces == piece]
        if piece != biggest and len(members) < 300 and (main_only[members].all()):
            removed[members] = True
    # and the odd pocket apart from the hole stays as it was
    gone = np.nonzero(removed)[0]
    labels = islands(faces[gone], int(faces.max()) + 1)
    pieces = labels[faces[gone, 0]]
    removed[gone[pieces != np.bincount(pieces).argmax()]] = False
    return removed


def walk(edges):
    """Directed edges into closed loops, longest first."""
    going = {}
    for a, b in edges:
        going.setdefault(a, []).append(b)
    loops = []
    while going:
        start = next(iter(going))
        loop, here = [start], going[start].pop()
        if not going[start]:
            del going[start]
        while here != start and here in going:
            loop.append(here)
            onward = going[here].pop()
            if not going[here]:
                del going[here]
            here = onward
        if here == start and len(loop) >= 3:
            loops.append(loop)
    return sorted(loops, key=len, reverse=True)


def signed_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def bridge(outer, outer_points, inner, inner_points):
    """Two closed loops running the same way, the outer one around the inner: the band of triangles between them with the least total diagonal length, by dynamic programming. Each corner is (0, index in outer) or
    (1, index in inner)."""
    start = int(np.linalg.norm(outer_points - inner_points[0], axis=1).argmin())
    outer = list(outer[start:]) + list(outer[:start])
    outer_points = np.roll(outer_points, -start, axis=0)
    m, n = len(outer), len(inner)
    # the path runs round once, from pair (0, 0) back to it
    a = np.vstack([outer_points, outer_points[:1]])
    b = np.vstack([inner_points, inner_points[:1]])
    length = np.linalg.norm(a[:, None] - b[None], axis=2)
    best = np.full((m + 1, n + 1), np.inf)
    came = np.zeros((m + 1, n + 1), np.int8)
    best[0, 0] = 0.0
    for i in range(m + 1):
        for j in range(n + 1):
            if i and best[i - 1, j] + length[i, j] < best[i, j]:
                best[i, j] = best[i - 1, j] + length[i, j]
                came[i, j] = 0
            if j and best[i, j - 1] + length[i, j] < best[i, j]:
                best[i, j] = best[i, j - 1] + length[i, j]
                came[i, j] = 1
    triangles = []
    i, j = m, n
    while i or j:
        if came[i, j] == 0 and i:
            triangles.append(((0, outer[(i - 1) % m]), (0, outer[i % m]), (1, inner[j % n])))
            i -= 1
        else:
            triangles.append(((1, inner[j % n]), (1, inner[(j - 1) % n]), (0, outer[i % m])))
            j -= 1
    return triangles[::-1]


def fill_band(strip, rim_points, rim, at, first, rows=3):
    """The band between the person's rim and ICT's edge in rows, not in long thin triangles that catch every light: each rung of the strip gets points along it, new vertices numbered from `first`, to be laid on the
    person's own surface. Returns the band's triangles, corners as in `bridge`, and where the new points start from."""
    where = {int(vertex): rim_points[at_] for at_, vertex in enumerate(rim)}
    rungs, grown = {}, []

    def rung(outer, inner):
        key = (int(outer), int(inner))
        if key not in rungs:
            start = first + len(grown)
            rungs[key] = [(1, start + row) for row in range(rows)]
            for row in range(rows):
                share = (row + 1) / (rows + 1)
                grown.append(where[key[0]] * (1 - share) + at[key[1]] * share)
        return rungs[key]

    band = []
    for one, two, three in strip:
        if one[0] == 0:
            near = [one] + rung(one[1], three[1]) + [three]
            far = [two] + rung(two[1], three[1]) + [three]
        else:
            near = [one] + rung(three[1], one[1])[::-1] + [three]
            far = [two] + rung(three[1], two[1])[::-1] + [three]
        for row in range(rows):
            band.append((near[row], far[row], far[row + 1]))
            band.append((near[row], far[row + 1], near[row + 1]))
        band.append((near[rows], far[rows], near[rows + 1]))
    return band, np.array(grown)


def settle_band(band, grown, points, surface, rim, at, first, rounds=12):
    """Evens the band's points out between its two fixed edges, on the person's surface: a rung drawn straight from a jagged rim can land on the wrong side of its neighbour, and a triangle turned over shows as a black
    speck. Returns where each landed: its triangle, weights and position."""
    count = len(grown)
    number = {int(vertex): count + at_ for at_, vertex in enumerate(rim)}
    fixed = [points[int(vertex)] for vertex in rim]

    def node(corner):
        kind, index = corner
        if kind == 0:
            return number[int(index)]
        if index >= first:
            return int(index) - first
        if -1 - int(index) not in number:
            number[-1 - int(index)] = count + len(fixed)
            fixed.append(at[int(index)])
        return number[-1 - int(index)]

    triangles = np.array([[node(corner) for corner in triangle] for triangle in band], np.int64)
    position = np.vstack([grown, np.array(fixed)])
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    tree = cKDTree(points[surface].mean(axis=1))
    tri, bary, _ = fit.closest_on_mesh(position[:count], points, surface, tree=tree)
    position[:count] = (points[surface[tri]] * bary[..., None]).sum(axis=1)
    for step in range(rounds):
        total, neighbours = np.zeros_like(position), np.zeros(len(position))
        for one, two in ((0, 1), (1, 0)):
            np.add.at(total, edges[:, one], position[edges[:, two]])
            np.add.at(neighbours, edges[:, one], 1)
        position[:count] = position[:count] * 0.4 + 0.6 * total[:count] / np.maximum(neighbours[:count, None], 1)
        if step % 3 == 2 or step == rounds - 1:
            tri, bary, _ = fit.closest_on_mesh(position[:count], points, surface, tree=tree)
            position[:count] = (points[surface[tri]] * bary[..., None]).sum(axis=1)
    return tri, bary, position[:count]


def graft(points, faces, normals, r, v0, ftri, hh, cm):
    """What to take out of the person's head and what to put in. points, faces, normals: the head's own, in local indices. r: ICT's face on it. cm: one ICT centimetre in the mesh's units.
    Returns the removed faces, ICT's faces to add, the stitch between them, where each ICT vertex landed, and how much of an expression each may take."""
    tri, bary, dist = fit.closest_on_mesh(r, points, faces)
    labels = islands(faces, len(points))
    seam = seam_vertices(len(points), faces)
    face_label = labels[faces[:, 0]]
    oval = in_oval(v0)
    main = np.bincount(face_label[tri[oval]]).argmax()
    good = oval & (face_label[tri] == main) & ~seam[faces[tri]].any(axis=1) & (dist < 0.05 * hh)
    # trimmed from the outside only: a bad vertex in the middle of the face would leave a hole in it
    whole = ftri[oval[ftri].all(axis=1)]
    edge = max(fit.boundary_loops(whole), key=lambda loop: perimeter(r, np.asarray(loop)))
    bad = ~good[whole].all(axis=1)
    if bad.any():
        bad_faces = np.nonzero(bad)[0]
        labels_bad = islands(whole[bad_faces], len(v0))
        pieces_bad = labels_bad[whole[bad_faces, 0]]
        reaches_edge = np.unique(labels_bad[edge])
        bad[bad_faces[~np.isin(pieces_bad, reaches_edge)]] = False
    patch = biggest_piece(whole[~bad], len(v0))
    # the same winding as the person's skin
    corner_normals = fit.vertex_normals(r, patch)
    landed = (normals[faces[tri]] * bary[..., None]).sum(axis=1)
    used = np.unique(patch)
    if float((corner_normals[used] * landed[used]).sum(axis=1).mean()) < 0:
        patch = patch[:, [0, 2, 1]]
    loops = fit.boundary_loops(patch)
    outer = max(loops, key=lambda loop: perimeter(r, np.asarray(loop)))
    # the outermost rings of ICT's faces give way to the stitch: the person's jagged edge stops at the first and ICT's at the third, so the two never cross and no stitch triangle folds over
    ring = np.isin(patch, outer).any(axis=1)
    inner_patch = patch
    for _ in range(3):
        edge_loop = max(fit.boundary_loops(inner_patch), key=lambda loop: perimeter(r, np.asarray(loop)))
        inner_patch = biggest_piece(inner_patch[~np.isin(inner_patch, edge_loop).any(axis=1)], len(v0))
    inner = max(fit.boundary_loops(inner_patch), key=lambda loop: perimeter(r, np.asarray(loop)))
    # what of the person lies under the patch goes; nothing on a seam
    near_tri, _, near = fit.closest_on_mesh(points[faces].mean(axis=1), r, patch)
    locked = seam[faces].any(axis=1) | (face_label != main)
    # (how near does not matter: what lies past the patch has its nearest point on the ring. The distance only keeps out the far side of the head)
    removed = clean_removal(faces, (near < 0.15 * hh) & ~ring[near_tri] & ~locked, locked, face_label == main)
    holes = walk(open_edges(faces, removed))
    if not holes:
        raise RuntimeError('The face found no place on the head to go.')
    # kept faces have the hole on their right: reversed, the rim runs the way the patch's own edge does
    rim = holes[0][::-1]
    if signed_area(points[rim]) * signed_area(r[inner]) < 0:
        rim = rim[::-1]
    # holes the main one did not take in are closed from their own corners
    small = []
    for loop in holes[1:]:
        for k in range(1, len(loop) - 1):
            small.append((loop[0], loop[k + 1], loop[k]))
    kept_ids = np.unique(inner_patch)
    still = cKDTree(r[inner]).query(r[kept_ids])[0]
    moves = np.ones(len(v0))
    # slowly enough that a jaw dropping does not crease along the patch's edge: the eyes and lips are well inside this
    moves[kept_ids] = smooth(0.0, 2.6 * cm, still)
    # the edge of the patch comes down onto the person's surface, easing over two centimetres, so the stitch has no step in it
    at = r.copy()
    landing = (points[faces[tri]] * bary[..., None]).sum(axis=1)
    onto = (1 - smooth(0.0, 2.0 * cm, still))[:, None]
    at[kept_ids] = r[kept_ids] * (1 - onto) + landing[kept_ids] * onto
    stitch, grown = fill_band(bridge(rim, points[rim], list(inner), at[inner]), points[rim], rim, at, len(v0))
    # the band's own vertices lie on the person's surface and do not move: they are read as any of ICT's that landed there
    own_faces = np.nonzero(face_label == main)[0]
    grown_tri, grown_bary, grown_at = settle_band(stitch, grown, points, faces[own_faces], rim, at, len(v0))
    grown_tri = own_faces[grown_tri]
    return dict(removed=removed, patch=inner_patch, ids=np.r_[kept_ids, len(v0) + np.arange(len(grown))], at=np.vstack([at, grown_at]), stitch=stitch, small=small, tri=np.r_[tri, grown_tri], bary=np.vstack([bary, grown_bary]),
                moves=np.r_[moves, np.zeros(len(grown))], r=np.vstack([r, grown_at]), holes=[len(loop) for loop in holes], rim=len(rim), inner=len(inner), grown=len(grown))
