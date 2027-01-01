"""Sapiens2 body-part classes (docs/SEG.md: 28 parts and the background) and their gray values.

Each class is drawn as one gray value, `class * GRAY_STEP / 255` in every channel, so a label reads back exactly as
`round(gray * 255 / GRAY_STEP)` and neighbouring classes stay visibly apart.
"""

import torch

CLASSES = (
    "Background", "Apparel", "Eyeglass", "Face_Neck", "Hair", "Left_Foot", "Left_Hand", "Left_Lower_Arm",
    "Left_Lower_Leg", "Left_Shoe", "Left_Sock", "Left_Upper_Arm", "Left_Upper_Leg", "Lower_Clothing", "Right_Foot",
    "Right_Hand", "Right_Lower_Arm", "Right_Lower_Leg", "Right_Shoe", "Right_Sock", "Right_Upper_Arm",
    "Right_Upper_Leg", "Torso", "Upper_Clothing", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue",
)
GRAY_STEP = 9


def class_table():
    """The table the node's description shows: one class per line, its id, name and gray value (0-255)."""
    return "\n".join(f"{index} {name}: gray {index * GRAY_STEP}" for index, name in enumerate(CLASSES))


def encode_labels(labels):
    """H x W class ids to an H x W x 3 gray picture in [0, 1]."""
    if labels.dtype.is_floating_point:
        raise ValueError("Labels must be integer class ids.")
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= len(CLASSES)):
        raise ValueError(f"Labels must be class ids from 0 to {len(CLASSES) - 1}.")
    gray = labels.to(torch.float32) * (GRAY_STEP / 255.0)
    return gray[..., None].expand(*labels.shape, 3).contiguous()


def decode_labels(picture):
    """An H x W x 3 gray picture back to H x W class ids."""
    return torch.round(picture[..., 0] * 255.0 / GRAY_STEP).to(torch.int64)


def person(labels):
    """Every pixel that is not the background, as a float H x W mask (1 = the person)."""
    return (labels != 0).to(torch.float32)
