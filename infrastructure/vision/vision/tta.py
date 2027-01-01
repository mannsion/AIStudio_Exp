"""Test-time augmentation for the pose readers (`tta=`): each augmentation turns the picture about its centre (flip
horizontally, roll +-10 degrees, scale 0.8 / 1.25) onto a canvas that holds all of it, reads every subject box again
there, and maps the 133 points back into the original picture. A flipped reading swaps left and right back with the
COCO-WholeBody flip pairs (mmpose's flip indices). The identity reading is the person itself; these come beside it."""
import cv2
import numpy as np

from .dwpose import FACE_NAMES, FEET, HAND_NAMES
from .yolo import COCO17, keypoint

IDS = ("flip", "roll+10", "roll-10", "scale0.8", "scale1.25")
# The 133 points' names: the identity reading's, hands prefixed by their side so every name is unique.
NAMES = COCO17 + FEET + FACE_NAMES + [f"left_hand_{n}" for n in HAND_NAMES] + [f"right_hand_{n}" for n in HAND_NAMES]

# COCO-WholeBody left/right pairs (mmpose coco_wholebody): body, feet, face (iBUG 68 mirrored), then hand to hand.
_FACE_PAIRS = ([(i, 16 - i) for i in range(8)] + [(17 + i, 26 - i) for i in range(5)] + [(31, 35), (32, 34)]
               + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]
               + [(48, 54), (49, 53), (50, 52), (55, 59), (56, 58), (60, 64), (61, 63), (65, 67)])
FLIP_PAIRS = ([(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]
              + [(23 + a, 23 + b) for a, b in _FACE_PAIRS] + [(91 + i, 112 + i) for i in range(21)])
FLIP_INDEX = np.arange(133)
for _a, _b in FLIP_PAIRS:
    FLIP_INDEX[_a], FLIP_INDEX[_b] = _b, _a


class BadTta(Exception):
    """`tta=` named an augmentation the service does not know; the message is a sentence for the app to show."""


def parse_tta(text) -> list:
    """The `tta` query (comma-separated ids) -> the ids in order, each once; [] when absent."""
    ids = []
    for part in (text or "").split(","):
        aug = part.strip().replace(" ", "+")  # an unencoded '+' arrives as a space
        if not aug:
            continue
        if aug not in IDS:
            raise BadTta(f"Unknown augmentation '{aug}'; the service knows: {', '.join(IDS)}.")
        if aug not in ids:
            ids.append(aug)
    return ids


def apply(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Points [n,2] through an affine [2,3]."""
    return np.asarray(xy, np.float64) @ matrix[:, :2].T + matrix[:, 2]


def augment_matrix(aug: str, width: int, height: int):
    """The augmentation about the picture's centre -> (matrix [2,3] original -> augmented pixels, canvas (w, h)); the
    canvas is shifted and sized to hold the whole augmented picture, so no point is cut off."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    if aug == "flip":
        m = np.array([[-1.0, 0.0, 2 * cx], [0.0, 1.0, 0.0]])
    elif aug.startswith("roll"):
        m = cv2.getRotationMatrix2D((cx, cy), float(aug[4:]), 1.0)
    else:
        m = cv2.getRotationMatrix2D((cx, cy), 0.0, float(aug[5:]))
    corners = apply(m, [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    lo, hi = np.floor(corners.min(axis=0)), np.ceil(corners.max(axis=0))
    m = m.astype(np.float64)
    m[:, 2] -= lo
    return m, (int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1)


def augment_box(aug: str, matrix: np.ndarray, box) -> tuple:
    """A subject box (x, y, w, h) in the augmented picture: the box around its turned corners. A scale keeps the box's
    size about its moved centre (the reader's crop would otherwise undo the scale): the subject fills more or less of it."""
    x, y, w, h = box
    c = apply(matrix, [[x, y], [x + w, y], [x, y + h], [x + w, y + h]])
    (x1, y1), (x2, y2) = c.min(axis=0), c.max(axis=0)
    if aug.startswith("scale"):
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        return float(mx - w / 2), float(my - h / 2), float(w), float(h)
    return float(x1), float(y1), float(x2 - x1), float(y2 - y1)


def restore(aug: str, matrix: np.ndarray, pts: np.ndarray, scores: np.ndarray):
    """Augmented-picture points [133,2] and scores [133] -> the original picture's, a flip's left and right swapped back."""
    p = apply(cv2.invertAffineTransform(matrix), pts)
    if aug == "flip":
        p, scores = p[FLIP_INDEX], np.asarray(scores)[FLIP_INDEX]
    return p, scores


def read_augmented(reader, model, rgb: np.ndarray, boxes: list, ids: list) -> list:
    """Each augmentation in `ids`: one reader batch over every box -> per box `[{id, keypoints}]` (133 named points in
    the original picture's pixels, `ids` order)."""
    out = [[] for _ in boxes]
    if not boxes:
        return out
    h, w = rgb.shape[:2]
    for aug in ids:
        m, size = augment_matrix(aug, w, h)
        picture = cv2.warpAffine(rgb, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        reads = reader(model, picture, [augment_box(aug, m, b) for b in boxes], 0.0, raw=True)
        for i, (pts, scores) in enumerate(reads):
            p, s = restore(aug, m, pts, scores)
            p[:, 0], p[:, 1] = np.clip(p[:, 0], 0, w), np.clip(p[:, 1], 0, h)
            out[i].append({"id": aug, "keypoints": [keypoint(n, p[j, 0], p[j, 1], s[j]) for j, n in enumerate(NAMES)]})
    return out
