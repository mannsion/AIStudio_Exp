"""DINOv3 ViT-S/16 features (onnx-community's ungated export of facebook/dinov3-vits16-pretrain-lvd1689m): the subject box
cut out (or the whole picture) and resized to 224 x 224, ImageNet mean/std as the model's own preprocessor, one run. The
model answers 1 CLS + 4 register + 196 patch tokens of 384 (`last_hidden_state`, after the final norm); the registers
are left out. The patches are row by row over the 14 x 14 grid, so two pictures' patch features compare place by place."""
import cv2
import numpy as np

SIZE = 224
GRID = 14
REGISTERS = 4
DIM = 384
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop(rgb: np.ndarray, box=None) -> np.ndarray:
    """The pixels of the box (x, y, w, h, already cut to the picture), at least one pixel; the whole picture without one."""
    if box is None:
        return rgb
    h, w = rgb.shape[:2]
    x, y, bw, bh = box
    x1, y1 = min(max(int(np.floor(x)), 0), w - 1), min(max(int(np.floor(y)), 0), h - 1)
    x2, y2 = max(min(int(np.ceil(x + bw)), w), x1 + 1), max(min(int(np.ceil(y + bh)), h), y1 + 1)
    return rgb[y1:y2, x1:x2]


def dino_input(rgb: np.ndarray, box=None) -> np.ndarray:
    """RGB picture -> the model's 1x3x224x224 float32 input (antialiased when shrinking, as the HF processor)."""
    part = crop(rgb, box)
    shrink = part.shape[0] > SIZE or part.shape[1] > SIZE
    img = cv2.resize(np.ascontiguousarray(part), (SIZE, SIZE), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def tokens_of(outputs) -> np.ndarray:
    """The token sequence [tokens, 384] of the first picture: the first 3-D output (`last_hidden_state`)."""
    for out in outputs:
        a = np.asarray(out)
        if a.ndim == 3:
            return a[0]
    raise ValueError("The DINOv3 model gave no token sequence.")


def features(tokens: np.ndarray) -> dict:
    """[1 + 4 + 196, 384] tokens -> `{cls, patches, grid}` (the contract's `VisionFeatures`), rounded to 4 decimals."""
    t = np.asarray(tokens, np.float64)
    if t.shape != (1 + REGISTERS + GRID * GRID, DIM):
        raise ValueError(f"The DINOv3 model gave tokens of shape {list(t.shape)}, not [{1 + REGISTERS + GRID * GRID}, {DIM}].")
    return {"cls": np.round(t[0], 4).tolist(), "patches": np.round(t[1 + REGISTERS:], 4).tolist(), "grid": [GRID, GRID]}


def run_dino(model, rgb: np.ndarray, box=None) -> dict:
    """The picture's (or the box's) DINOv3 features."""
    return features(tokens_of(model.run(dino_input(rgb, box))))
