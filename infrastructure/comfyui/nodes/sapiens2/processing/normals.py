"""Sapiens2 normals to the AIStudio normal map: OpenGL camera space, encoded (n + 1) / 2, flat background.

Sapiens2 predicts unnormalised per-pixel normals in its camera frame; its demo (`tools/vis/vis_normal.py`, the
`facebook/sapiens2-normal` Space) shows them as RGB = (n + 1) / 2 with surfaces facing the camera blue, so z points toward
the camera, and in a right-handed frame with x to the image's right that makes y up: the OpenGL camera frame.
`SAPIENS_TO_OPENGL` holds the per-axis signs from Sapiens2's frame to AIStudio's (+x right, +y up, +z toward the camera);
every conversion goes through it, so a measured correction is one edit.
"""

import torch
import torch.nn.functional as functional

SAPIENS_TO_OPENGL = (1.0, 1.0, 1.0)
BACKGROUND = (0.0, 0.0, 1.0)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def normalise_pixels(picture):
    """C x H x W RGB in [0, 1] to Sapiens2's input (ImageNet mean and std, as its preprocessor_config.json)."""
    mean = torch.tensor(IMAGE_MEAN, dtype=picture.dtype, device=picture.device)[:, None, None]
    std = torch.tensor(IMAGE_STD, dtype=picture.dtype, device=picture.device)[:, None, None]
    return (picture - mean) / std


def unit(normals, eps=1e-8):
    """L2-normalise a 3 x H x W field (a zero vector stays zero)."""
    return functional.normalize(normals, p=2, dim=0, eps=eps)


def blend(total, weight_total):
    """The weighted mean of the overlapping windows, as unit vectors."""
    if bool((weight_total <= 0).any()):
        raise ValueError("Some pixels were covered by no window.")
    return unit(total / weight_total)


def to_opengl(normals):
    """Sapiens2 camera-frame normals (3 x H x W) to +x right, +y up, +z toward the camera, unit length."""
    signs = torch.tensor(SAPIENS_TO_OPENGL, dtype=normals.dtype, device=normals.device)[:, None, None]
    return unit(normals * signs)


def resize_normals(normals, height, width):
    """A 3 x h x w normal field resized to height x width (bilinear, then renormalised)."""
    if normals.shape[1:] == (height, width):
        return normals
    resized = functional.interpolate(normals[None], size=(height, width), mode="bilinear", align_corners=False)[0]
    return unit(resized)


def person_mask(mask, height, width):
    """A ComfyUI MASK (H x W, or 1 x H x W; white = the person) as a boolean H x W at the picture's size."""
    if mask.dim() == 3:
        mask = mask[0]
    if mask.shape != (height, width):
        mask = functional.interpolate(mask[None, None].float(), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return mask > 0.5


def encode(normals, keep=None):
    """3 x H x W unit normals to an H x W x 3 picture (n + 1) / 2; outside `keep` the background (0.5, 0.5, 1.0)."""
    if keep is not None:
        background = torch.tensor(BACKGROUND, dtype=normals.dtype, device=normals.device)[:, None, None]
        normals = torch.where(keep[None].to(normals.device), normals, background.expand_as(normals))
    return ((normals + 1.0) / 2.0).clamp(0.0, 1.0).permute(1, 2, 0)
