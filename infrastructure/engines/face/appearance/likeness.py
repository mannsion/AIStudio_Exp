"""The portrait leads. The one drawn portrait says where the face's features are, how big its eyes are and what its skin looks like; the head the steps before built says only how deep things lie.
A texture step repaints a face over its own geometry and a generator turns a drawn lash into a shelf: read from there, a drawn face comes back as someone else."""
import numpy as np
from scipy import ndimage

# MediaPipe's points that sit on the same place of any face, drawn or built: nose, lips, the corners of the eyes and the centres of the irises
NOSE = [1, 2, 4, 5, 6, 19, 94, 97, 98, 168, 195, 197, 326, 327, 129, 358, 49, 279, 48, 278, 64, 294]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EYES = [468, 473, 33, 133, 362, 263]
STABLE = NOSE + LIPS + EYES
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / max(b - a, 1e-12), 0, 1)
    return t * t * (3 - 2 * t)


def similarity(source, target):
    """The turn, scale and shift (no mirror) that take 2D points onto others, least squares: as one complex factor and one complex offset."""
    zs, zt = source[:, 0] + 1j * source[:, 1], target[:, 0] + 1j * target[:, 1]
    ms, mt = zs.mean(), zt.mean()
    factor = ((zt - mt) * np.conj(zs - ms)).sum() / max(float((np.abs(zs - ms) ** 2).sum()), 1e-18)
    return factor, mt - factor * ms


def moved(sim, points):
    z = sim[0] * (points[:, 0] + 1j * points[:, 1]) + sim[1]
    return np.c_[z.real, z.imag]


class Lead:
    """Portrait pixels to the head's front plane (x right, y up) and back. Fitted on the stable points only, the worst of them left out once."""

    def __init__(self, marks, shape, view_marks, view_xy):
        self.height, self.width = shape[:2]
        picture = self.pixels(marks)
        ids = np.array(STABLE)
        sim = similarity(picture[ids], view_xy[ids])
        error = np.linalg.norm(moved(sim, picture[ids]) - view_xy[ids], axis=1)
        ids = ids[error <= np.quantile(error, 0.8)]
        self.sim = similarity(picture[ids], view_xy[ids])
        self.back = (1 / self.sim[0], -self.sim[1] / self.sim[0])
        self.scale = float(abs(self.sim[0]))
        self.error = float(np.sqrt((np.linalg.norm(moved(self.sim, picture[ids]) - view_xy[ids], axis=1) ** 2).mean()))
        self.face_width = float(np.linalg.norm(moved(self.sim, picture[[234]]) - moved(self.sim, picture[[454]])))

    def pixels(self, marks):
        """Normalised picture points as pixels with y up, the way the head's plane runs."""
        return np.c_[marks[:, 0] * self.width, -marks[:, 1] * self.height]

    def to_head(self, pixels):
        """Picture pixels (x right, y down) onto the head's plane."""
        return moved(self.sim, np.c_[pixels[:, 0], -pixels[:, 1]])

    def to_picture(self, xy):
        """The head's plane back to picture pixels (x right, y down)."""
        out = moved(self.back, xy)
        return np.c_[out[:, 0], -out[:, 1]]


def _runs(flags):
    """Start and end (exclusive) of each run of True in a 1D array."""
    edge = np.diff(np.r_[0, flags.astype(np.int8), 0])
    return np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0]


def drawn_eye(picture, lid, iris, outer=None):
    """An eye as it is drawn. MediaPipe reads a drawn eye as a real one and hands back a real one's size; the drawing itself says where the lids end and how big the iris is.
    picture: RGB. lid: MediaPipe's rim in pixels, iris: its centre and four edge points. Returns the rim as a closed polygon in pixels (the upper arc from the picture's left corner to its right, then the
    lower arc back), the iris's centre and radius, and whether the drawing was read (otherwise these are MediaPipe's own).
    outer: the side of the picture this eye's outer corner is on, 'left' or 'right', when that is known."""
    import cv2
    centre0 = iris[0].astype(float)
    radius0 = float(np.linalg.norm(iris[1:] - iris[0], axis=1).mean())
    def fallback(why):
        return dict(rim=lid.astype(float), centre=centre0, radius=radius0, read=False, why=why, lash=0.0)
    low, high = lid.min(axis=0), lid.max(axis=0)
    wide, tall = high - low
    if wide < 12 or tall < 4:
        return fallback('too small')
    h, w = picture.shape[:2]
    x0, x1 = int(max(low[0] - 0.45 * wide, 0)), int(min(high[0] + 0.45 * wide, w))
    y0, y1 = int(max(low[1] - 0.9 * tall, 0)), int(min(high[1] + 0.8 * tall, h))
    lab = cv2.cvtColor(picture[y0:y1, x0:x1].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # the skin of the cheek just under the eye
    under = picture[int(min(high[1] + 0.9 * tall, h - 2)):int(min(high[1] + 1.7 * tall, h)), int(low[0]):int(high[0])]
    if under.size < 30:
        return fallback('no cheek under it')
    skin = np.median(cv2.cvtColor(under.astype(np.float32) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3), axis=0)
    inside = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.round(lid - [x0, y0]).astype(np.int32)], 1)
    inside = inside > 0
    # skin is as bright as the cheek and as coloured; an eye is darker (lash, iris, pupil) or paler in colour (its white, even in shade). Sure of it first, then what touches that and is nearly so
    light, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    skin_chroma = float(np.hypot(skin[1], skin[2]))
    sure = (light < 0.6 * skin[0]) | (chroma < skin_chroma - 4.5)
    nearly = (light < 0.75 * skin[0]) | (chroma < skin_chroma - 3.0)
    if (sure & inside).sum() < 20:
        return fallback('nothing pale between the lids')
    if not (inside & (chroma < skin_chroma - 4.5) & (light >= 0.6 * skin[0])).any():
        return fallback('its white is the colour of the skin')
    labels, count = ndimage.label(nearly)
    keep = np.unique(labels[sure & inside])
    eye = np.isin(labels, keep[keep > 0])
    if not eye.any():
        return fallback('no eye found')
    reach = max(int(wide * 0.02) | 1, 3)
    eye = cv2.morphologyEx(eye.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    ink = light < 0.45 * skin[0]
    shade = light < 0.72 * skin[0]
    pale = (chroma < skin_chroma - 3.0) & ~ink
    # a white drawn warm (in a lid's shade, or tinted like the skin) is not pale, but between MediaPipe's lids what is light is still the white
    light_in = inside & ~shade
    cx, cy = int(round(centre0[0] - x0)), int(round(centre0[1] - y0))
    # ---- the iris: the dark disc the white ends against, read on the rows where its sides show
    disc = cv2.morphologyEx((shade & eye).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(int(radius0 * 0.5) | 1, 3),) * 2)) > 0
    edge = []
    for y in range(max(int(cy - 0.9 * radius0), 0), min(int(cy + 1.0 * radius0) + 1, disc.shape[0])):
        starts, ends = _runs(disc[y])
        holds = [(a, b) for a, b in zip(starts, ends) if a <= cx < b]
        if not holds:
            continue
        a, b = holds[0]
        # a side that ends against a lid or a lash is not the iris's own: the white must show beside it (pale, or light between the lids below the lash line's reach)
        clear = y >= cy - 0.35 * radius0
        if a > 2 and (pale[y, a - 3:a].any() or (clear and light_in[y, a - 3:a].all())):
            edge.append((a, y))
        if b + 3 <= disc.shape[1] and (pale[y, b:b + 3].any() or (clear and light_in[y, b:b + 3].all())):
            edge.append((b - 1, y))
    centre, radius = centre0 - [x0 + 0.5, y0 + 0.5], radius0
    sides = float((np.array(edge, float)[:, 0] < centre[0]).mean()) if edge else 0.0
    if len(edge) >= 10 and min(sides, 1 - sides) < 0.2:
        # one side of the iris only: an arc cannot tell a big iris further off from a small one close by. MediaPipe's centre holds and the drawing gives the size
        found = float(np.median(np.linalg.norm(np.array(edge, float) - centre, axis=1)))
        if 0.85 * radius0 <= found <= 2.0 * radius0:
            radius = found
    elif len(edge) >= 10:
        points = np.array(edge, float)
        # the drawn round is the one most of the sides lie on. A lid's shadow or a lash carries some of them off together, and a least-squares round would follow those: three sides at a time name a round,
        # and the round the most sides agree with is the iris
        close = max(1.5, 0.04 * radius0)
        picks = np.random.default_rng(0).integers(0, len(points), size=(600, 3))
        picks = picks[(picks[:, 0] != picks[:, 1]) & (picks[:, 0] != picks[:, 2]) & (picks[:, 1] != picks[:, 2])]
        a, b, c = points[picks[:, 0]], points[picks[:, 1]], points[picks[:, 2]]
        cross = 2 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        fine = np.abs(cross) > 1e-6
        a, b, c, cross = a[fine], b[fine], c[fine], cross[fine]
        ab, ac = (b ** 2).sum(axis=1) - (a ** 2).sum(axis=1), (c ** 2).sum(axis=1) - (a ** 2).sum(axis=1)
        middles = np.c_[(ab * (c[:, 1] - a[:, 1]) - ac * (b[:, 1] - a[:, 1])) / cross, (ac * (b[:, 0] - a[:, 0]) - ab * (c[:, 0] - a[:, 0])) / cross]
        sizes = np.linalg.norm(a - middles, axis=1)
        fine = (sizes >= 0.85 * radius0) & (sizes <= 2.0 * radius0) & (np.linalg.norm(middles - centre, axis=1) < radius0)
        middles, sizes = middles[fine], sizes[fine]
        if len(sizes):
            agree = np.abs(np.linalg.norm(points[None] - middles[:, None], axis=2) - sizes[:, None]) <= close
            best = int(agree.sum(axis=1).argmax())
            near = agree[best]
            for _ in range(2):
                if near.sum() < 10:
                    break
                solved = np.linalg.lstsq(np.c_[2 * points[near], np.ones(int(near.sum()))], (points[near] ** 2).sum(axis=1), rcond=None)[0]
                found = float(np.sqrt(max(solved[2] + solved[0] ** 2 + solved[1] ** 2, 0)))
                near = np.abs(np.linalg.norm(points - solved[:2], axis=1) - found) <= close
                if 0.85 * radius0 <= found <= 2.0 * radius0 and np.linalg.norm(solved[:2] - (centre0 - [x0 + 0.5, y0 + 0.5])) < radius0:
                    centre, radius = solved[:2], found
    rows, columns = eye.shape
    yy, xx = np.mgrid[0:rows, 0:columns]
    iris_disc = ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius ** 2) & eye
    # ---- the opening: the white beside the iris, and the iris as far as the lids let it show
    labels, count = ndimage.label(pale & eye & ~iris_disc)
    around = ndimage.binary_dilation(iris_disc, iterations=max(int(radius * 0.25), 2))
    keep = np.unique(labels[around])
    white = np.isin(labels, keep[keep > 0])
    shown = white | iris_disc
    span = np.arange(columns)
    upper, lower, clean, lid_below = np.full(columns, np.nan), np.full(columns, np.nan), np.zeros(columns, bool), np.zeros(columns, bool)
    reach_up = max(int(0.35 * tall), 2)
    # a sliver of pale beside the iris is the start of a white drawn warm, not a white with a lid at its end
    solid = white.sum(axis=0) >= max(3, int(0.1 * tall))
    lashes = []
    for x in range(columns):
        at = np.nonzero(shown[:, x])[0]
        if not len(at):
            continue
        upper[x], lower[x] = at[0], at[-1]
        # the bottom of what shows is a lid's edge where the white ends, or where a lid cuts the iris short of its own round
        lid_below[x] = (white[at[-1], x] and solid[x]) or (abs(x - centre[0]) < 0.8 * radius and at[-1] < centre[1] + np.sqrt(max(radius ** 2 - (x - centre[0]) ** 2, 0.0)) - max(2.0, 0.1 * radius))
        # where the white itself is on top, that is the lid; where the iris is, the lash line has run into it
        clean[x] = white[at[0], x] and solid[x]
        if clean[x]:
            # right under a lid the white lies in its shadow and is no longer pale: the lid's edge is the lash line just above
            above = np.nonzero(ink[max(at[0] - reach_up, 0):at[0], x])[0]
            if len(above):
                upper[x] = max(at[0] - reach_up, 0) + above[-1] + 1
                # how thick the lash line is drawn here: the ink that ends at the lid's edge, as far up as it runs unbroken
                top_of = int(upper[x]) - 1
                while top_of > 0 and ink[top_of - 1, x]:
                    top_of -= 1
                lashes.append(int(upper[x]) - top_of)
    seen = np.isfinite(upper)
    centre_out = centre + [x0 + 0.5, y0 + 0.5]
    lash = float(np.median(lashes)) if len(lashes) >= 6 else 0.0
    starts, ends = _runs(seen)
    holds = [(s, e) for s, e in zip(starts, ends) if s <= centre[0] < e]
    known = clean & seen
    if not holds or known.sum() < 6:
        return dict(rim=lid.astype(float), centre=centre_out, radius=radius, read=False, why='no white beside the iris', lash=lash)
    s, e = holds[0]
    xs = np.arange(s, e)
    known = clean[xs]
    if known.sum() < 6:
        return dict(rim=lid.astype(float), centre=centre_out, radius=radius, read=False, why='no white beside the iris', lash=lash)
    # under the lash line the iris has no top of its own, and the ink of the one cannot be told from the dark of the other. The lash line's top shows above the iris too, though, and the lid's edge lies as far
    # under it there as it does where the white shows it (on either side, or on the one side that has a white to show)
    grain = int(np.clip(lash * 0.5, 3, 7)) | 1
    band = (cv2.morphologyEx((ink & eye).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grain, grain))) > 0) | iris_disc
    tops = np.zeros(len(xs))
    for i, x in enumerate(xs):
        row = int(upper[x]) - (1 if known[i] else 0)
        if known[i] and not band[max(row, 0), x]:
            row += 1
        while row > 0 and band[row - 1, x]:
            row -= 1
        tops[i] = row
    thick = np.interp(xs, xs[known], ndimage.median_filter((upper[xs] - tops)[known], size=9, mode='nearest'))
    upper_line = np.where(known, upper[xs], np.maximum(tops + thick, upper[xs]))
    size = max(int(wide * 0.07) | 1, 3)

    def even(values):
        return ndimage.gaussian_filter1d(ndimage.median_filter(values, size=size, mode='nearest'), max((e - s) * 0.03, 1.0), mode='nearest')
    # the lower lid the same way: where the iris's own round is the bottom, the lid runs on from the columns that show it
    low_known = lid_below[xs]
    lower_line = np.interp(xs, xs[low_known], lower[xs][low_known]) if low_known.sum() >= 6 else None
    upper_line, lower_line = even(upper_line), even(lower_line) if lower_line is not None else None
    # where each lid shows in the drawing: the columns that have the white right under it, or right over it
    spans = ((xs[known][0], xs[known][-1]), (xs[low_known][0], xs[low_known][-1]) if lower_line is not None else None)
    # The corners. At the inner one the white stops short of the lids' corner (it is tinted like skin there, and MediaPipe's corner holds); at the outer one the lids meet where the white ends, and
    # the corner goes to the white's tip. And wherever the white runs on past MediaPipe's corner the eye is drawn wider than MediaPipe read it, and the corner goes out to the tip: what lay between
    # would be painted on the lid as white
    rim = lid.astype(float).copy()
    left, right = int(rim[:, 0].argmin()), int(rim[:, 0].argmax())
    count = len(rim)
    one = [(left + i) % count for i in range((right - left) % count + 1)]
    two = [(left - i) % count for i in range((left - right) % count + 1)]
    over, under = (one, two) if rim[one, 1].mean() < rim[two, 1].mean() else (two, one)
    ends = [float(rim[left, 0]), float(rim[right, 0])]
    moved = [False, False]
    for side, (tip, name) in enumerate(((x0 + s - 0.5, 'left'), (x0 + e + 0.5, 'right'))):
        past = tip < ends[side] - 0.5 if side == 0 else tip > ends[side] + 0.5
        if lower_line is not None and (past or (outer == name and abs(tip - ends[side]) < 0.2 * wide)):
            ends[side] = float(np.clip(tip, ends[side] - 0.25 * wide, ends[side] + 0.25 * wide))
            moved[side] = True
    if any(moved):
        rim[:, 0] = ends[0] + (rim[:, 0] - rim[left, 0]) * (ends[1] - ends[0]) / max(rim[right, 0] - rim[left, 0], 1e-9)
        for corner, end, there in ((left, 0, moved[0]), (right, -1, moved[1])):
            if there:
                rim[corner, 1] = y0 + 0.5 + (upper_line[end] + lower_line[end]) / 2
    corners = (rim[left, 0] - x0 - 0.5, rim[right, 0] - x0 - 0.5)
    for arc, drawn, span in ((over, upper_line, spans[0]), (under, lower_line, spans[1])):
        if span is None:
            continue
        # MediaPipe's own arc, to carry the drawing's correction past the columns that show the lid
        order = np.argsort(rim[arc, 0])
        own_x, own_y = rim[arc, 0][order] - x0 - 0.5, rim[arc, 1][order].copy()
        for index in arc[1:-1]:
            x = rim[index, 0] - x0 - 0.5
            if span[0] <= x <= span[1]:
                # where the drawing shows the lid, the lid is there: right up to the last column that shows it, or the white past MediaPipe's arc would be painted on the lid
                shift = np.interp(x, xs, drawn) + y0 + 0.5 - rim[index, 1]
            else:
                # past that the lid keeps MediaPipe's own run, moved as far as the last column showed and less and less toward the corner, which holds
                end, corner = (span[0], corners[0]) if x < span[0] else (span[1], corners[1])
                carried = np.interp(end, xs, drawn) + y0 + 0.5 - np.interp(end, own_x, own_y)
                shift = carried * float(np.clip((x - corner) / (end - corner), 0.0, 1.0)) if abs(end - corner) > 1e-9 else 0.0
            rim[index, 1] += float(np.clip(shift, -0.45 * tall, 0.45 * tall))
    centre = centre_out
    return dict(rim=rim, centre=centre, radius=radius, read=True, lash=lash)


def drawn_over(picture, rim, brow):
    """How far above the upper lid's edge the eye's own lines are drawn (the lash line, the lashes that stand up from it, a crease), and how far above it the brow begins: both in pixels, over the
    middle of the eye. A closing lid carries the first down with it as one piece and stretches only the plain skin between that and the brow.
    picture: RGB. rim: the lids' rim in pixels (drawn_eye's). brow: the lower edge of the brow over this eye, in pixels."""
    left, right = int(rim[:, 0].argmin()), int(rim[:, 0].argmax())
    count = len(rim)
    one = [(left + i) % count for i in range((right - left) % count + 1)]
    two = [(left - i) % count for i in range((left - right) % count + 1)]
    upper = one if rim[one, 1].mean() < rim[two, 1].mean() else two
    arc = rim[upper][np.argsort(rim[upper, 0], kind='stable')]
    wide, tall = float(arc[-1, 0] - arc[0, 0]), float(np.ptp(rim[:, 1]))
    h, w = picture.shape[:2]
    xs = np.arange(int(arc[0, 0] + 0.1 * wide), int(arc[-1, 0] - 0.1 * wide) + 1)
    xs = xs[(xs >= 0) & (xs < w)]
    if len(xs) < 8 or len(brow) < 2:
        return dict(over=0.0, brow=0.0)
    lid = np.interp(xs, arc[:, 0], arc[:, 1])
    order = np.argsort(brow[:, 0], kind='stable')
    room = lid - np.interp(xs, brow[order, 0], brow[order, 1])
    far = float(room.min())
    if far < 0.3 * tall:
        return dict(over=0.0, brow=max(far, 0.0))
    import cv2
    top, bottom = int(max((lid - room).min(), 0)), int(min(lid.max() + 2, h))
    light = cv2.cvtColor(picture[top:bottom, xs[0]:xs[-1] + 1].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    # a line is darker than the skin over and under it; a lid's shading is not: against the skin as it runs up the column without its lines
    ground = ndimage.median_filter(light, size=(max(int(0.35 * far) | 1, 5), 1), mode='nearest')
    line = ground - light > 2.0
    over = np.zeros(len(xs))
    for i in range(len(xs)):
        # (the quarter under the brow is the brow's own: its lower hairs are no part of the eye)
        first, last = int(lid[i] - 0.75 * room[i]) - top, int(lid[i]) - top
        rows = np.flatnonzero(line[max(first, 0):max(last, 0), i])
        if len(rows):
            over[i] = last - (max(first, 0) + rows[0])
    return dict(over=float(np.percentile(over, 90)), brow=far)


def around_eyes(xy, eyes, inner=0.8, outer=1.15, wide=1.0):
    """How much a point of the head's plane belongs to an eye and its brow: 1 from under the lower lid to over the brow, fading out around. eyes: (centre, width) pairs; wide: how much further it reaches sideways."""
    weight = np.zeros(len(xy))
    for centre, width in eyes:
        offset = (xy - (np.asarray(centre[:2]) + [0.0, 0.42 * width])) / [wide * width, 1.05 * width]
        weight = np.maximum(weight, 1 - smooth(inner, outer, np.linalg.norm(offset, axis=1)))
    return weight


def melt(points, faces, eyes, height, tolerance, rounds=60):
    """A generator builds a drawn lash line and a drawn brow as shelves standing off the face. Around each eye the head's surface is evened until nothing that small stands on it;
    a face without shelves is left as it is. Returns the points, and how far the furthest of them moved. Points that coincide (a map's seam splits them) move as one."""
    keys = np.rint(points / tolerance).astype(np.int64)
    _, first, same = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    whole, points, faces = points, points[first], same[faces]
    weight = around_eyes(points[:, :2], eyes)
    for centre, width in eyes:
        # the front of the head only: behind the face lies the back of the skull
        weight *= np.where(np.linalg.norm(points[:, :2] - np.asarray(centre[:2]), axis=1) < 3 * width, smooth(-1.4 * width, -0.6 * width, points[:, 2] - centre[2]), 1.0)
    if not (weight > 0).any():
        return whole, 0.0
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    count = np.zeros(len(points))
    for side in (0, 1):
        np.add.at(count, edges[:, side], 1)

    def evened(values, times):
        values = values.copy()
        for _ in range(times):
            total = np.zeros_like(values)
            for side, other in ((0, 1), (1, 0)):
                np.add.at(total, edges[:, side], values[edges[:, other]])
            values += 0.5 * weight[:, None] * (total / np.maximum(count, 1)[:, None] - values)
        return values
    # a shelf moves far in a few rounds; the hollow of an eye hardly at all
    quick = np.linalg.norm(evened(points, 6) - points, axis=1)
    if float(np.quantile(quick[weight > 0.5], 0.98)) < 0.0018 * height:
        return whole, 0.0
    out = evened(points, rounds)
    return out[same], float(np.linalg.norm(out - points, axis=1).max())


def paint(color, normal, occlusion, positions, uv, faces, rebuilt, picture, lead, oval, eyes, relief=1.0, rims=(), tone=None):
    """The portrait onto the face's own map, straight through the one fit that placed the lids: every drawn feature lands where the face was built for it. The face's skin is the portrait's from the oval of the
    face inward, fading out toward it and where the surface turns away; its tone is moved to the body's, as the map around the face has it. Around the eyes the baked relief of the old lids and brows goes flat.
    positions, uv: the head's vertices and theirs on the map (image coordinates); faces: all of the head's that may lie in the face (the forehead over the brows and the cheeks are still the person's own
    faces, and wear the same portrait); rebuilt: which of them are new, and lose the old relief around the eyes; relief: how much of it they keep elsewhere (none on a face that had shelves:
    its baked relief is the shelves'); oval, eyes: on the head's plane; rims: the lids' rims there. What of a lid lies between the rims (its margin, and what a closing lid brings down over the eye)
    is the lid's own skin, not the eye that was drawn there. tone: the broad tone another call of this found (a face painted on two maps takes one tone on both).
    Returns the maps, what was done, that tone, and which texels of the map were painted."""
    import cv2
    h, w = color.shape[:2]
    xyz = positions[faces]
    face_normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    length = np.linalg.norm(face_normal, axis=1)
    tri_uv = uv[faces]
    turn = face_normal[:, 2] / np.maximum(length, 1e-14)
    stretch = np.linalg.norm(tri_uv - np.roll(tri_uv, 1, axis=1), axis=2).max(axis=1)
    keep = (length > 1e-14) & (stretch < 0.12) & ((tri_uv >= 0) & (tri_uv <= 1)).all(axis=(1, 2))
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError('The face has no compact place on the map')
    low = np.maximum(np.floor(tri_uv[indices].min(axis=(0, 1)) * [w, h]).astype(int) - 2, 0)
    high = np.minimum(np.ceil(tri_uv[indices].max(axis=(0, 1)) * [w, h]).astype(int) + 2, [w, h])
    width, height = (high - low).tolist()
    depth = np.full((height, width), -np.inf, np.float32)
    world = np.zeros((height, width, 2), np.float32)
    facing = np.zeros((height, width), np.float32)
    renewed = np.zeros((height, width), bool)
    for index in indices:
        pixel = tri_uv[index] * [w, h] - low
        first = np.maximum(np.floor(pixel.min(axis=0) - 0.5).astype(int), 0)
        last = np.minimum(np.ceil(pixel.max(axis=0) + 0.5).astype(int), [width, height])
        if np.any(last <= first):
            continue
        a, b, c = pixel
        area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(area) < 1e-12:
            continue
        xx, yy = np.meshgrid(np.arange(first[0], last[0]) + 0.5, np.arange(first[1], last[1]) + 0.5)
        one = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / area
        two = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / area
        three = 1 - one - two
        hit = (one >= -1e-4) & (two >= -1e-4) & (three >= -1e-4)
        if not hit.any():
            continue
        at = np.stack((one[hit], two[hit], three[hit]), axis=1) @ xyz[index]
        rows, cols = np.nonzero(hit)
        rows, cols = rows + first[1], cols + first[0]
        nearer = at[:, 2] > depth[rows, cols]
        rows, cols = rows[nearer], cols[nearer]
        depth[rows, cols] = at[nearer, 2]
        world[rows, cols] = at[nearer, :2]
        facing[rows, cols] = turn[index]
        renewed[rows, cols] = rebuilt[index]
    painted = np.isfinite(depth)
    if not painted.any():
        raise ValueError('The face has no place on the map')
    py, px = np.nonzero(painted)
    at = world[py, px].astype(np.float64)
    # how far inside the oval of the face each texel lies, on the head's plane
    span = max(float(np.ptp(oval, axis=0).max()), 1e-9)
    cell = span / 480
    origin = oval.min(axis=0) - 16 * cell
    grid = np.zeros((int(np.ptp(oval[:, 1]) / cell) + 33, int(np.ptp(oval[:, 0]) / cell) + 33), np.uint8)
    cv2.fillPoly(grid, [np.round((oval - origin) / cell).astype(np.int32)], 1)
    inside = ndimage.distance_transform_edt(grid) * cell
    deep = ndimage.map_coordinates(inside, [(at[:, 1] - origin[1]) / cell, (at[:, 0] - origin[0]) / cell], order=1, mode='constant', cval=0.0)
    # (around an eye the portrait holds whichever way the skin faces and however near the oval's edge: half a lash line over the old one is worse than a stretched one)
    weight = np.maximum(smooth(0.015 * lead.face_width, 0.125 * lead.face_width, deep) * smooth(0.2, 0.55, facing[py, px]), around_eyes(at, eyes, 0.6, 0.9, wide=1.5) * (facing[py, px] > 0.02))
    source = lead.to_picture(at)
    ph, pw = picture.shape[:2]
    legal = (source[:, 0] >= 0) & (source[:, 0] <= pw - 1) & (source[:, 1] >= 0) & (source[:, 1] <= ph - 1)
    weight = weight * legal

    def read(image):
        return np.stack([ndimage.map_coordinates(image[:, :, channel], [np.clip(source[:, 1], 0, ph - 1), np.clip(source[:, 0], 0, pw - 1)], order=1, mode='nearest') for channel in range(3)], axis=1).astype(np.float32)
    # the portrait's skin alone: its lash lines and brows closed away, and carried on past the face's own edge. A head is wider than its drawing where its sides turn away (and MediaPipe's oval
    # runs a little wide of a drawn jaw): what lies there in the picture is white paper, hair or an ear, and what belongs there is more of the same skin
    small = max(int(round(pw / 512)), 1)
    less = picture[::small, ::small].astype(np.float32)
    closed = np.stack([ndimage.grey_closing(less[:, :, channel], size=(int(0.03 * less.shape[1]) | 1,) * 2) for channel in range(3)], axis=-1)
    face = np.zeros(less.shape[:2], np.uint8)
    cv2.fillPoly(face, [np.round(lead.to_picture(oval) / small).astype(np.int32)], 1)
    known = (face > 0) & (less.min(axis=2) <= 243)
    known = ndimage.binary_erosion(known, iterations=max(int(0.012 * less.shape[1]), 1))
    skin_only, lid_skin, off_face = None, None, np.zeros(len(py))
    between = np.zeros(len(py), bool)
    if known.any() and len(rims):
        eyes_drawn = np.zeros(less.shape[:2], np.uint8)
        rim_grid = np.zeros(grid.shape, np.uint8)
        for number, (rim, _) in enumerate(rims):
            in_picture = lead.to_picture(np.asarray(rim, float)) / small
            # (well past the rim: the lash lines and their shadows are no lid skin either)
            cv2.fillPoly(eyes_drawn, [np.round(in_picture.mean(axis=0) + (in_picture - in_picture.mean(axis=0)) * [1.3, 1.8]).astype(np.int32)], 1)
            cv2.fillPoly(rim_grid, [np.round((np.asarray(rim, float) - origin) / cell).astype(np.int32)], number + 1)
        bare = known & (eyes_drawn == 0)
        if bare.any():
            _, nearest = ndimage.distance_transform_edt(~bare, return_indices=True)
            lids = closed[nearest[0], nearest[1]]
            lids = np.stack([ndimage.gaussian_filter(lids[:, :, channel], 0.012 * less.shape[1]) for channel in range(3)], axis=-1)
            at_small = [np.clip(source[:, 1] / small, 0, less.shape[0] - 1), np.clip(source[:, 0] / small, 0, less.shape[1] - 1)]
            lid_skin = np.stack([ndimage.map_coordinates(lids[:, :, channel], at_small, order=1, mode='nearest') for channel in range(3)], axis=1).astype(np.float32)
            which = ndimage.map_coordinates(rim_grid, [(at[:, 1] - origin[1]) / cell, (at[:, 0] - origin[0]) / cell], order=0, mode='constant', cval=0)
            between = which > 0
            for number, (rim, lash) in enumerate(rims):
                # toward the upper lid the margin is as dark as the lash line it carries: a closed eye is that line
                rim = np.asarray(rim, float)
                left, right = int(rim[:, 0].argmin()), int(rim[:, 0].argmax())
                count = len(rim)
                one = [(left + i) % count for i in range((right - left) % count + 1)]
                two = [(left - i) % count for i in range((left - right) % count + 1)]
                over, under = (one, two) if rim[one, 1].mean() > rim[two, 1].mean() else (two, one)
                mine = which == number + 1
                if not mine.any() or lash <= 0:
                    continue

                def height(arc, x):
                    order = np.argsort(rim[arc, 0])
                    return np.interp(x, rim[arc, 0][order], rim[arc, 1][order])
                share = (at[mine, 1] - height(under, at[mine, 0])) / np.maximum(height(over, at[mine, 0]) - height(under, at[mine, 0]), 1e-9)
                line = lead.to_picture(rim[over[len(over) // 5:len(over) - len(over) // 5]] + [0.0, 0.5 * lash])
                ink = np.median(np.stack([ndimage.map_coordinates(picture[:, :, channel], [np.clip(line[:, 1], 0, ph - 1), np.clip(line[:, 0], 0, pw - 1)], order=1, mode='nearest') for channel in range(3)], axis=1), axis=0)
                dark = smooth(0.45, 0.7, share)[:, None]
                # (the lower margin lies in the fold between lid and eye: its skin a shade darker, or it reads as a white line drawn around the eye)
                lid_skin[mine] = lid_skin[mine] * 0.8 * (1 - dark) + ink * dark
    if known.any():
        far, nearest = ndimage.distance_transform_edt(~known, return_indices=True)
        carried = closed[nearest[0], nearest[1]]
        carried = np.stack([ndimage.gaussian_filter(carried[:, :, channel], 0.006 * less.shape[1]) for channel in range(3)], axis=-1)
        at_small = [np.clip(source[:, 1] / small, 0, less.shape[0] - 1), np.clip(source[:, 0] / small, 0, less.shape[1] - 1)]
        skin_only = np.stack([ndimage.map_coordinates(carried[:, :, channel], at_small, order=1, mode='nearest') for channel in range(3)], axis=1).astype(np.float32)
        # how far past the face's edge a texel reads the picture, in picture widths
        off_face = ndimage.map_coordinates(far.astype(np.float32), at_small, order=1, mode='nearest') / less.shape[1]
    drawn = read(picture)
    if lid_skin is not None and between.any():
        drawn[between] = lid_skin[between]
        weight = np.where(between & legal, 1.0, weight)
    existing = color[py + low[1], px + low[0]].astype(np.float32)
    if skin_only is not None:
        # a lash line drawn for the front is smeared along a temple that turns away: there the portrait gives its skin, not its ink. So it does wherever the picture has no face to give
        graze = np.maximum((1 - smooth(0.3, 0.72, facing[py, px])) * around_eyes(at, eyes, 0.6, 0.9, wide=1.5), smooth(0.0, 0.006, off_face))
        drawn = drawn * (1 - graze[:, None]) + skin_only * graze[:, None]
    # the body's tone: the map and the portrait differ broadly (one skin, two paintings of it). The portrait keeps its features and takes the map's broad tone, read on the head's plane so no seam of the map shows in it
    offset = np.zeros(3, np.float32)
    field = np.zeros((len(py), 3), np.float32)
    told = legal & (deep > 0) & (facing[py, px] > 0.2)
    if tone is None and told.sum() >= 64:
        differ = existing[told] - drawn[told]
        offset = np.median(differ, axis=0)
        differ = np.clip(differ, offset - 28, offset + 28)
        size = lead.face_width / 72
        corner = at[told].min(axis=0) - 2 * size
        cells = np.floor((at[told] - corner) / size).astype(int)
        shape = (int(cells[:, 1].max()) + 3, int(cells[:, 0].max()) + 3)
        total, share = np.zeros(shape + (3,), np.float32), np.zeros(shape, np.float32)
        np.add.at(total, (cells[:, 1], cells[:, 0]), differ)
        np.add.at(share, (cells[:, 1], cells[:, 0]), 1)
        sigma = 0.16 * lead.face_width / size
        total = np.stack([ndimage.gaussian_filter(total[..., channel], sigma, mode='constant') for channel in range(3)], axis=-1)
        share = ndimage.gaussian_filter(share, sigma, mode='constant')
        broad = np.where(share[..., None] > 1e-4, total / np.maximum(share, 1e-4)[..., None], offset)
        tone = dict(broad=broad, corner=corner, size=size, offset=offset)
    if tone is not None:
        offset = tone['offset']
        shape = tone['broad'].shape[:2]
        where = np.clip(np.floor((at - tone['corner']) / tone['size']).astype(int), 0, [shape[1] - 1, shape[0] - 1])
        field = tone['broad'][where[:, 1], where[:, 0]]
    result = color.copy()
    result[py + low[1], px + low[0]] = np.clip(existing * (1 - weight[:, None]) + (drawn + field) * weight[:, None], 0, 255).astype(np.uint8)
    flat = np.maximum(around_eyes(at, eyes) * (facing[py, px] > 0.05), 1 - relief) * renewed[py, px]
    flattened = normal
    if normal is not None and normal.shape[:2] == color.shape[:2]:
        flattened = normal.copy()
        old = flattened[py + low[1], px + low[0]].astype(np.float32)
        flattened[py + low[1], px + low[0]] = np.clip(old * (1 - flat[:, None]) + np.array([128.0, 128.0, 255.0]) * flat[:, None], 0, 255).astype(np.uint8)
    lit = occlusion
    if occlusion is not None and occlusion.shape[:2] == color.shape[:2]:
        lit = occlusion.copy()
        old = lit[py + low[1], px + low[0], 0].astype(np.float32)
        lit[py + low[1], px + low[0], 0] = np.clip(old * (1 - flat) + 255.0 * flat, 0, 255).astype(np.uint8)
    owned = np.zeros(color.shape[:2], bool)
    owned[py + low[1], px + low[0]] = True
    return result, flattened, lit, {'paintedPixels': int((weight > 0.5).sum()), 'uvBounds': [int(low[0]), int(low[1]), int(high[0]), int(high[1])],
                                    'colorOffset': [round(float(value), 2) for value in offset], 'fit': round(lead.error / max(lead.face_width, 1e-9), 4)}, tone, owned


def own_chart(canonical, used):
    """The new face's place on a map of its own: ICT's neutral face unrolled around an upright axis behind it, the same layout for every person. The person's map is cut wherever the unwrap
    cut it (through an eye, along a lash), and a face laid over those cuts cannot borrow its places from it."""
    x, y, z = canonical[:, 0], canonical[:, 1], canonical[:, 2]
    back = float(np.quantile(z[used], 0.02)) - 6.0
    reach = float(np.median(np.hypot(x[used], z[used] - back)))
    across, up = np.arctan2(x, z - back) * reach, y
    span = max(float(np.ptp(across[used])), float(np.ptp(up[used])), 1e-9)
    # (room around it: the stitch that sews the face in is drawn on this map too, a little past the face's own edge)
    return np.c_[(across - (across[used].min() + across[used].max()) / 2) / span * 0.86 + 0.5, 0.5 - (up - (up[used].min() + up[used].max()) / 2) / span * 0.86]


def chart_beyond(points, known_points, known_uv, near=12):
    """A place on the face's own map for points that lie just past its edge (the stitch's own vertices, the rim of the person's surface it is sewn to): the map carried on from the nearest of the
    face's own vertices, as flat as it is there."""
    from scipy.spatial import cKDTree
    _, nearest = cKDTree(known_points).query(points, k=min(near, len(known_points)))
    out = np.zeros((len(points), 2))
    for index, (point, around) in enumerate(zip(points, np.atleast_2d(nearest))):
        local, places = known_points[around], known_uv[around]
        middle, place = local.mean(axis=0), places.mean(axis=0)
        # the map's slope there: least squares, held down a little so three vertices in a line cannot tilt it
        design = local - middle
        solved = np.linalg.solve(design.T @ design + np.eye(3) * 1e-9 * max(float((design ** 2).sum()), 1e-18), design.T @ (places - place))
        out[index] = place + (point - middle) @ solved
    return np.clip(out, 0.002, 0.998)


def chart_points(size, positions, uv, faces):
    """Where on the surface each texel of a chart lies: rows, columns and points, the nearest surface (highest z) where two faces share a texel."""
    depth = np.full((size, size), -np.inf, np.float32)
    world = np.zeros((size, size, 3), np.float32)
    xyz, tri_uv = positions[faces], uv[faces] * size
    for corners, pixel in zip(xyz, tri_uv):
        first = np.maximum(np.floor(pixel.min(axis=0) - 0.5).astype(int), 0)
        last = np.minimum(np.ceil(pixel.max(axis=0) + 0.5).astype(int), size)
        if np.any(last <= first):
            continue
        a, b, c = pixel
        area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(area) < 1e-12:
            continue
        xx, yy = np.meshgrid(np.arange(first[0], last[0]) + 0.5, np.arange(first[1], last[1]) + 0.5)
        one = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / area
        two = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / area
        three = 1 - one - two
        hit = (one >= -1e-4) & (two >= -1e-4) & (three >= -1e-4)
        if not hit.any():
            continue
        at = np.stack((one[hit], two[hit], three[hit]), axis=1) @ corners
        rows, cols = np.nonzero(hit)
        rows, cols = rows + first[1], cols + first[0]
        nearer = at[:, 2] > depth[rows, cols]
        depth[rows[nearer], cols[nearer]] = at[nearer, 2]
        world[rows[nearer], cols[nearer]] = at[nearer]
    rows, cols = np.nonzero(np.isfinite(depth))
    return rows, cols, world[rows, cols].astype(np.float64)


def own_map(size, positions, uv, faces, texture, person_uv, head_points, head_ids, head_faces):
    """The face's own map before the portrait goes on it: every texel the colour the person's map has at the nearest point of the head. Around the face's edge that is the skin it has to run into;
    further in it only says how light the body's skin is. Returns the map and which of its texels the face owns."""
    import fit
    rows, cols, points = chart_points(size, positions, uv, faces)
    tri, bary, _ = fit.closest_on_mesh(points, head_points, head_faces)
    place = (person_uv[head_ids[head_faces[tri]]] * bary[..., None]).sum(axis=1)
    h, w = texture.shape[:2]
    colours = np.stack([ndimage.map_coordinates(texture[:, :, channel], [place[:, 1] * h - 0.5, place[:, 0] * w - 0.5], order=1, mode='nearest') for channel in range(3)], axis=1)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[rows, cols] = np.clip(colours, 0, 255).astype(np.uint8)
    owned = np.zeros((size, size), bool)
    owned[rows, cols] = True
    return canvas, owned


def spread(picture, owned):
    """What a chart does not own takes the colour of its nearest texel: no dark line where a renderer reads a little past a chart's edge."""
    if owned.all() or not owned.any():
        return picture
    nearest = ndimage.distance_transform_edt(~owned, return_distances=False, return_indices=True)
    return picture[nearest[0], nearest[1]]


def eye_picture(base, picture, eye, share):
    """An eyeball's picture with the drawn iris on it: base is the eyeball seen from the front with its pupil in the middle, share the iris's radius as a part of the picture's width. What a lid covers
    of the drawn iris goes on under it as it was at the lid's edge."""
    from PIL import Image
    out = np.asarray(base.convert('RGB')).astype(np.float32).copy()
    size = out.shape[0]
    reach = share * size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) + 0.5
    du, dv = (xx - size / 2) / reach, (yy - size / 2) / reach
    rho = np.hypot(du, dv)
    take = rho < 1.1
    radius, centre = float(eye['radius']), np.asarray(eye['centre'], float)
    # a little inside the rim: its very edge is lash and shadow
    rim = np.asarray(eye['rim'], float)
    rim = rim.mean(axis=0) + (rim - rim.mean(axis=0)) * 0.92
    left, right = int(rim[:, 0].argmin()), int(rim[:, 0].argmax())
    count = len(rim)
    one = [(left + i) % count for i in range((right - left) % count + 1)]
    two = [(left - i) % count for i in range((left - right) % count + 1)]
    over, under = (one, two) if rim[one, 1].mean() < rim[two, 1].mean() else (two, one)
    source = centre + np.c_[du[take], dv[take]] * radius
    x = np.clip(source[:, 0], rim[left, 0] + 1, rim[right, 0] - 1)

    def along(arc):
        order = np.argsort(rim[arc, 0])
        return np.interp(x, rim[arc, 0][order], rim[arc, 1][order])
    top, bottom = along(over), along(under)
    y = np.clip(source[:, 1], np.minimum(top, bottom), np.maximum(top, bottom))
    h, w = picture.shape[:2]
    colours = np.stack([ndimage.map_coordinates(picture[:, :, channel], [np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], order=1, mode='nearest') for channel in range(3)], axis=1).astype(np.float32)
    blend = (1 - smooth(0.96, 1.08, rho[take]))[:, None]
    out[take] = out[take] * (1 - blend) + colours * blend
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
