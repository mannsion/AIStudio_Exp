"""Decode whatever picture arrives into an RGB uint8 array, with plain-sentence errors."""
import io
import os

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = int(os.environ.get("VISION_MAX_PIXELS", 80_000_000))
Image.MAX_IMAGE_PIXELS = None  # our own check below, so a big picture is a clear 422 and not a warning
FORMATS = {"PNG", "JPEG", "MPO", "WEBP"}
BACKGROUND = (114, 114, 114, 255)


class ImageError(Exception):
    """A picture problem with the HTTP status and code the app gets."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def decode(data: bytes) -> np.ndarray:
    """PNG, JPEG or WebP bytes -> HxWx3 uint8 RGB. Transparency goes over grey 114, 16-bit and float data is scaled."""
    if not data:
        raise ImageError(415, "not_a_picture", "The request body is empty; send a PNG, JPEG or WebP picture.")
    try:
        im = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, ValueError):
        # a PNG, JPEG or WebP signature that does not open is a damaged picture, anything else is not a picture at all
        if signature(data):
            raise ImageError(422, "bad_picture", "The picture could not be decoded: the file is damaged or cut short.")
        raise ImageError(415, "not_a_picture", "That is not a picture the service reads; send a PNG, JPEG or WebP.")
    if im.format not in FORMATS:
        raise ImageError(415, "not_a_picture", "That is not a picture the service reads; send a PNG, JPEG or WebP.")
    w, h = im.size
    if w < 2 or h < 2:
        raise ImageError(422, "bad_picture", f"The picture is only {w} x {h} pixels; it needs at least 2 x 2.")
    if w * h > MAX_PIXELS:
        raise ImageError(422, "too_large", f"The picture is {w} x {h} pixels ({w * h / 1e6:.0f} MP); the limit is {MAX_PIXELS / 1e6:.0f} MP.")
    try:
        im.load()
        im = ImageOps.exif_transpose(im)
        return to_rgb(im)
    except ImageError:
        raise
    except Exception as e:  # truncated or corrupt data, odd modes
        raise ImageError(422, "bad_picture", f"The picture could not be decoded ({e.__class__.__name__}).")


def signature(data: bytes) -> bool:
    """Whether the bytes start like a PNG, JPEG or WebP file."""
    return data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff") or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def to_rgb(im: Image.Image) -> np.ndarray:
    """Any Pillow mode -> RGB uint8."""
    if im.mode.startswith("I") or im.mode == "F":
        a = np.asarray(im, dtype=np.float32)
        top = float(a.max()) if a.size else 0.0
        scale = 255.0 / 65535.0 if top > 255 else (255.0 if im.mode == "F" and top <= 1 else 1.0)
        g = np.clip(a * scale, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.stack([g, g, g], axis=-1))
    if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        base = Image.new("RGBA", rgba.size, BACKGROUND)
        return np.asarray(Image.alpha_composite(base, rgba).convert("RGB"))
    return np.asarray(im.convert("RGB"))
