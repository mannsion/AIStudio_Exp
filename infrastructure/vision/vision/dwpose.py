"""DWPose (133 whole-body points) on the people a pose analyzer found: crop each person, run the batch, decode SimCC,
map back to the picture, and split the points into face, hands and feet."""
import math

import cv2
import numpy as np

from .yolo import COCO17, box_dict, keypoint, r1, r3

IN_W, IN_H = 288, 384
PAD = 1.25
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
MAX_PEOPLE = 12

FEET = ["left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"]
# iBUG 68 order; "right"/"left" are the subject's.
FACE_GROUPS = [("jaw", 17), ("right_brow", 5), ("left_brow", 5), ("nose", 9), ("right_eye", 6), ("left_eye", 6),
               ("mouth_outer", 12), ("mouth_inner", 8)]
FACE_NAMES = [f"{g}_{i}" for g, n in FACE_GROUPS for i in range(n)]
HAND_NAMES = ["wrist"] + [f"{f}_{i}" for f in ("thumb", "index", "middle", "ring", "little") for i in range(1, 5)]
RIGHT_EYE, LEFT_EYE = range(36, 42), range(42, 48)


def crop_matrix(box):
    """Affine (2x3) mapping a person box (x, y, w, h), grown by 25 % and fixed to 288:384, onto the 288 x 384 input."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    cw, ch = max(w, 1.0) * PAD, max(h, 1.0) * PAD
    if cw > ch * IN_W / IN_H:
        ch = cw * IN_H / IN_W
    else:
        cw = ch * IN_W / IN_H
    s = IN_W / cw
    return np.array([[s, 0, IN_W / 2 - cx * s], [0, s, IN_H / 2 - cy * s]], np.float64)


def invert_points(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Crop-space points [n,2] -> picture pixels (the crop transform is a scale and a shift)."""
    s = matrix[0, 0]
    return np.stack([(xy[:, 0] - matrix[0, 2]) / s, (xy[:, 1] - matrix[1, 2]) / s], axis=1)


def make_crop(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Warp the original picture to one normalized 3x384x288 float32 input."""
    crop = cv2.warpAffine(rgb, matrix, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0)).astype(np.float32)
    return ((crop - MEAN) / STD).transpose(2, 0, 1)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray):
    """SimCC vectors [N,133,576] and [N,133,768] -> crop-space points [N,133,2] (split ratio 2) and scores [N,133]."""
    x = np.asarray(simcc_x)
    y = np.asarray(simcc_y)
    xs, ys = x.argmax(axis=-1), y.argmax(axis=-1)
    score = np.minimum(x.max(axis=-1), y.max(axis=-1))
    pts = np.stack([xs / 2.0, ys / 2.0], axis=-1)
    return pts, score


def _box_of(pts, idx):
    xs, ys = pts[idx, 0], pts[idx, 1]
    return box_dict(xs.min(), ys.min(), xs.max(), ys.max())


def _named(names, pts, scores, offset=0):
    return [keypoint(n, pts[offset + i, 0], pts[offset + i, 1], scores[offset + i]) for i, n in enumerate(names)]


def split_wholebody(pts: np.ndarray, scores: np.ndarray, conf: float) -> dict:
    """133 picture-space points -> {'face': dict|None, 'hands': [...], 'feet': [6 keypoints]} as in contracts/api.ts."""
    feet = _named(FEET, pts, scores, 17)
    return {"face": _face(pts[23:91], scores[23:91], conf), "hands": _hands(pts, scores, conf), "feet": feet}


def _face(pts, scores, conf):
    """68 points -> face (box from the confident ones, eyes, mouth) or None when the face is not confident."""
    if float(scores.mean()) < conf:
        return None
    sure = np.where(scores >= conf)[0]
    if len(sure) == 0:
        return None

    def eye(idx):
        idx = list(idx)
        return [r1(pts[idx, 0].mean()), r1(pts[idx, 1].mean())] if float(scores[idx].mean()) >= conf else None

    mouth = None
    if float(scores[48:68].mean()) >= conf:
        width = math.dist(pts[48], pts[54])
        gap = math.dist(pts[62], pts[66])
        mouth = {"center": [r1(pts[48:60, 0].mean()), r1(pts[48:60, 1].mean())],
                 "left": [r1(pts[54, 0]), r1(pts[54, 1])], "right": [r1(pts[48, 0]), r1(pts[48, 1])],
                 "open": r3(gap / width) if width > 0 else 0.0}
    return {"box": _box_of(pts, sure), "score": r3(scores.mean()), "landmarks": _named(FACE_NAMES, pts, scores),
            "eyes": {"left": eye(LEFT_EYE), "right": eye(RIGHT_EYE)}, "mouth": mouth}


def _hands(pts, scores, conf):
    out = []
    for side, start in (("left", 91), ("right", 112)):
        p, s = pts[start:start + 21], scores[start:start + 21]
        sure = np.where(s >= conf)[0]
        if len(sure) and float(s.mean()) >= conf:
            out.append({"side": side, "box": _box_of(p, sure), "score": r3(s.mean()), "points": _named(HAND_NAMES, p, s)})
    return out


def run_dwpose(model, rgb: np.ndarray, boxes: list, conf: float, body: bool = False, raw: bool = False) -> list:
    """One batch for every person box (x, y, w, h) -> a `split_wholebody` dict each (same order as `boxes`); `body` adds
    the 17 body points and their mean score (a subject read without a person detector); `raw` answers each box's
    unclipped picture points [133,2] and scores [133] instead."""
    if not boxes:
        return []
    h, w = rgb.shape[:2]
    mats = [crop_matrix(b) for b in boxes]
    batch = np.stack([make_crop(rgb, m) for m in mats]).astype(np.float32)
    outs = model.run(batch)
    pts, scores = decode_simcc(outs[0], outs[1])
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
        result.append(read)
    return result
