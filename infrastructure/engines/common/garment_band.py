"""Conservative, periodic bandeau labels on a UV-rasterized torso surface."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def clip_to_native_roi(coarse_mask, uv_triangles, in_roi):
    """Allow atlas edits only where native-resolution ownership is wholly inside the ROI."""
    from PIL import Image, ImageDraw
    size = coarse_mask.shape[0]
    if coarse_mask.shape != (size, size):
        raise ValueError('The atlas mask must be square.')
    def coverage(selected):
        image = Image.new('1', (size, size))
        draw = ImageDraw.Draw(image)
        for triangle in np.asarray(uv_triangles)[selected]:
            draw.polygon([tuple(p * size) for p in triangle], fill=1)
        return np.asarray(image, dtype=bool)
    in_roi = np.asarray(in_roi, dtype=bool)
    return np.asarray(coarse_mask, dtype=bool) & coverage(in_roi) & ~coverage(~in_roi)


def bandeau_labels(points, color, valid, ambiguous, bins=180, edge_close=False):
    points = np.asarray(points, dtype=np.float64)
    color = np.asarray(color, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    ambiguous = np.asarray(ambiguous, dtype=bool)
    if points.shape[-1] != 3 or color.shape != points.shape or valid.shape != points.shape[:-1] or ambiguous.shape != valid.shape:
        raise ValueError('Surface, color and ownership arrays must have matching dimensions.')
    usable = valid & ~ambiguous
    if usable.sum() < 100:
        raise ValueError('Insufficient unambiguous surface samples.')
    values = points[usable]
    center = np.median(values[:, [0, 2]], axis=0)
    height = np.ptp(values[:, 1])
    floor = values[:, 1].min()
    if height <= 0:
        raise ValueError('The surface has no height.')
    y = (points[..., 1] - floor) / height
    radial = np.hypot(points[..., 0] - center[0], points[..., 2] - center[1])
    angle = np.mod(np.arctan2(points[..., 2] - center[1], points[..., 0] - center[0]), 2 * np.pi)
    index = np.minimum((angle * bins / (2 * np.pi)).astype(np.int32), bins - 1)
    luminance = color[..., :3] @ np.array([.2126, .7152, .0722])
    roi = usable & (y > .53) & (y < .79) & (radial < height * .22)
    dark = roi & (luminance < .20) & (np.max(color, axis=-1) - np.min(color, axis=-1) < .12)
    low = np.full(bins, np.nan)
    high = np.full(bins, np.nan)
    edges = np.linspace(.53, .79, 105)
    for i in range(bins):
        sample = y[dark & (index == i)]
        if len(sample) >= 8:
            histogram, _ = np.histogram(sample, bins=edges)
            density = gaussian_filter1d(histogram.astype(float), sigma=1)
            occupied = density >= max(.3, density.max() * .15)
            transitions = np.diff(np.r_[False, occupied, False].astype(np.int8))
            starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
            runs = [(start, end) for start, end in zip(starts, ends) if histogram[start:end].sum() >= 5 and end - start >= 3]
            if runs:
                start, end = runs[-1]
                run = sample[(sample >= edges[start]) & (sample <= edges[end])]
                if len(run) >= 5:
                    low[i], high[i] = np.quantile(run, [.005, .995])
    known = np.isfinite(low) & np.isfinite(high) & ((high - low) > .025)
    if known.sum() < bins * .5:
        raise ValueError('The dark bandeau boundary lacks sufficient angular coverage.')
    x = np.arange(bins)
    wrapped = np.r_[x[known] - bins, x[known], x[known] + bins]
    def curve(values):
        data = np.tile(values[known], 3)
        return gaussian_filter1d(np.interp(x, wrapped, data), sigma=3, mode='wrap')
    low, high = curve(low), curve(high)
    expected = roi & (y >= low[index]) & (y <= high[index])
    confident_skin = luminance > .30
    confident_cloth = luminance < .20
    # Only clear disagreements change; unknown edge colors remain untouched.
    distance = np.minimum(np.abs(y - low[index]), np.abs(y - high[index]))
    warm_skin = confident_skin & (color[..., 0] - color[..., 1] > .06) & (color[..., 1] - color[..., 2] > .025)
    # Preserve the original hems and neutral cloth highlights. A warm skin-like
    # region can span several UV islands, so its component size is not evidence.
    to_cloth = expected & warm_skin & (distance > .006)
    to_skin = np.zeros_like(to_cloth)
    if edge_close:
        from scipy.ndimage import binary_closing
        rows = np.clip(((y - .53) / .26 * 256).astype(np.int32), 0, 255)
        occupancy = np.zeros((bins, 256), dtype=bool)
        occupancy[index[dark], rows[dark]] = True
        wrapped = np.pad(occupancy, ((2, 2), (0, 0)), mode='wrap')
        closed = binary_closing(wrapped, structure=np.ones((3, 3), dtype=bool))[2:-2]
        added = closed & ~occupancy
        to_cloth |= roi & warm_skin & (distance < .012) & added[index, rows]
    neutral_cloth = confident_cloth & ((np.max(color, axis=-1) - np.min(color, axis=-1)) < .045)
    return {'toCloth': to_cloth, 'toSkin': to_skin, 'curveMask': roi & (distance < .002), 'clothSamples': expected & neutral_cloth,
            'skinSamples': roi & ~expected & confident_skin, 'knownBins': int(known.sum()),
            'low': low, 'high': high, 'center': center, 'floor': floor, 'height': height, 'ambiguousTexels': int((valid & ambiguous).sum())}
