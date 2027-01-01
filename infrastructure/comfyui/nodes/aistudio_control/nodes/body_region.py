import logging

from ..processing.region import PEOPLE, REGIONS, region_maps


class AIStudioBodyRegion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pose": ("POSE_KEYPOINT",),
                "region": (list(REGIONS), {"default": "hips"}),
                "people": (list(PEOPLE), {"default": "largest"}),
                "grow": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "reference": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("mask", "reference")
    FUNCTION = "find"
    CATEGORY = "AIStudio/Control"
    DESCRIPTION = (
        "A body region (hips: waist to upper thighs; chest: collarbones to under the bust) from DWPreprocessor's keypoints, as a mask "
        "the size of the image, turned with the torso. A reference lineart map (a front view of the object alone, white lines on black) "
        "is placed in the region, its width the region's and its top at the region's top, and comes out as a control map; the mask "
        "covers it too. Nobody found: an empty mask."
    )

    def find(self, image, pose, region, people, grow, reference=None):
        import numpy as np
        import torch

        height, width = int(image.shape[1]), int(image.shape[2])
        drawing = reference[0].cpu().numpy() if reference is not None else None
        mask, placed, found = region_maps(pose, width, height, region, people, float(grow), drawing)
        if not found:
            logging.info("AIStudioBodyRegion: no %s found; the mask is empty.", region)
        control = np.repeat(placed[:, :, None], 3, axis=2)
        return (torch.from_numpy(mask)[None], torch.from_numpy(control)[None])
