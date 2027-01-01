"""RTMW-x (384 x 288, 133 COCO-WholeBody points): rtmlib's explicit `rtmw-x` checkpoint, the `end2end.onnx` of OpenMMLab's
rtmw-x_simcc-cocktail13_pt-ucoco_270e-384x288 SDK zip. Its SDK pipeline is DWPose's (288 x 384 input, the box grown by 25 %,
RGB mean/std, SimCC split ratio 2), so the crop is shared with `dwpose.py`. Scores follow rtmlib (the mean of both axes'
peaks), and every point carries its `spread`: the SimCC peak's second moment, in picture pixels."""
import numpy as np

from .dwpose import crop_matrix, invert_points, make_crop, split_wholebody
from .yolo import COCO17, keypoint, r1

SPLIT = 2.0
# Bins either side of the peak that count toward its spread: 3 sigma of the SimCC label (6.0 / 6.93 input px) at split 2.
WINDOW = 40


def peak_spread(v: np.ndarray, peak: np.ndarray) -> np.ndarray:
    """Standard deviation (bins) of the positive response within `WINDOW` bins of each peak; NaN with no response.
    `v` [N,K,L], `peak` [N,K] -> [N,K]."""
    length = v.shape[-1]
    offs = np.arange(-WINDOW, WINDOW + 1)
    idx = peak[..., None] + offs
    inside = (idx >= 0) & (idx < length)
    w = np.take_along_axis(v, np.clip(idx, 0, length - 1), axis=-1)
    w = np.where(inside, np.maximum(w, 0.0), 0.0).astype(np.float64)
    total = w.sum(axis=-1)
    safe = np.where(total > 0, total, 1.0)
    mean = (w * offs).sum(axis=-1) / safe
    var = (w * offs ** 2).sum(axis=-1) / safe - mean ** 2
    return np.where(total > 0, np.sqrt(np.maximum(var, 0.0)), np.nan)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray):
    """SimCC vectors [N,133,576] and [N,133,768] -> crop-space points [N,133,2], scores [N,133] (rtmlib: the mean of the
    x and y peaks) and spread [N,133] in crop pixels (the root mean square of both axes' second moments)."""
    x = np.asarray(simcc_x, np.float32)
    y = np.asarray(simcc_y, np.float32)
    xs, ys = x.argmax(axis=-1), y.argmax(axis=-1)
    score = 0.5 * (x.max(axis=-1) + y.max(axis=-1))
    pts = np.stack([xs / SPLIT, ys / SPLIT], axis=-1)
    sx, sy = peak_spread(x, xs), peak_spread(y, ys)
    spread = np.sqrt((sx ** 2 + sy ** 2) / 2) / SPLIT
    return pts, score, spread


def _spread_onto(points: list, spread: np.ndarray, start: int) -> None:
    for i, k in enumerate(points):
        s = spread[start + i]
        if np.isfinite(s):
            k["spread"] = r1(s)


def with_spread(read: dict, spread: np.ndarray) -> dict:
    """Puts each point's spread (picture pixels, [133]) on the keypoints of a `split_wholebody` dict (and its `body`)."""
    _spread_onto(read["feet"], spread, 17)
    if read["face"]:
        _spread_onto(read["face"]["landmarks"], spread, 23)
    for hand in read["hands"]:
        _spread_onto(hand["points"], spread, 91 if hand["side"] == "left" else 112)
    if "body" in read:
        _spread_onto(read["body"], spread, 0)
    return read


def run_rtmw(model, rgb: np.ndarray, boxes: list, conf: float, body: bool = False, raw: bool = False) -> list:
    """One batch for every box (x, y, w, h) -> a `split_wholebody` dict each (same order as `boxes`), its points with
    their spread; `body` adds the 17 body points and their mean score (a subject read without a person detector); `raw`
    answers each box's unclipped picture points [133,2] and scores [133] instead."""
    if not boxes:
        return []
    h, w = rgb.shape[:2]
    mats = [crop_matrix(b) for b in boxes]
    batch = np.stack([make_crop(rgb, m) for m in mats]).astype(np.float32)
    outs = model.run(batch)
    pts, scores, spread = decode_simcc(outs[0], outs[1])
    result = []
    for i, m in enumerate(mats):
        p = invert_points(m, pts[i])
        if raw:  # test-time augmentation maps these back itself
            result.append((p, scores[i]))
            continue
        p[:, 0], p[:, 1] = np.clip(p[:, 0], 0, w), np.clip(p[:, 1], 0, h)
        read = split_wholebody(p, scores[i], conf)
        if body:
            read["body"] = [keypoint(n, p[j, 0], p[j, 1], scores[i, j]) for j, n in enumerate(COCO17)]
            read["score"] = float(scores[i, :17].mean())
        result.append(with_spread(read, spread[i] / m[0, 0]))
    return result
