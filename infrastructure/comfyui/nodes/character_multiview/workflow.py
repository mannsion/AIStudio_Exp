import json
import math
import os
import tempfile
from pathlib import Path

import folder_paths
import numpy as np
import torch
from PIL import Image
from PIL import ImageOps
from PIL.PngImagePlugin import PngInfo
from nodes import CheckpointLoaderSimple

from .nodes import _image_batch


class AIStudioCharacterCheckpoint(CheckpointLoaderSimple):
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING")
    RETURN_NAMES = ("model", "clip", "vae", "checkpoint")
    CATEGORY = "AIStudio/Character"

    def load_checkpoint(self, ckpt_name):
        return (*super().load_checkpoint(ckpt_name), ckpt_name)


class AIStudioCharacterView:
    VIEWS = {
        "front view": (0.0, "front"),
        "left profile view": (90.0, "left"),
        "back view": (180.0, "back"),
        "right profile view": (-90.0, "right"),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"view": (list(cls.VIEWS),)}}

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("view_prompt", "camera_yaw", "filename")
    FUNCTION = "select"
    CATEGORY = "AIStudio/Character"

    def select(self, view):
        yaw, filename = self.VIEWS[view]
        return (view, yaw, filename)


class AIStudioCharacterAddView:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",), "mask": ("MASK",), "name": ("STRING",)},
            "optional": {"views": ("CHARACTER_VIEWS",)},
        }

    RETURN_TYPES = ("CHARACTER_VIEWS",)
    FUNCTION = "append"
    CATEGORY = "AIStudio/Character"

    def append(self, image, mask, name, views=None):
        if not name or name in AIStudioFrameCharacterViews.VIEWS:
            raise ValueError("An additional view requires a distinct non-cardinal name.")
        result = list(views or ())
        if any(entry[0] == name for entry in result):
            raise ValueError(f"Duplicate character view: {name}.")
        result.append((name, image, mask))
        return (tuple(result),)


class AIStudioFrameCharacterViews:
    SIZE = 1024
    MARGIN = 0.03
    VIEWS = ("front", "left", "back", "right")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"front": ("IMAGE",), "front_mask": ("MASK",)},
            "optional": {
                "framing": (("align_feet", "preserve_canvas"), {"default": "align_feet"}),
                "additional_views": ("CHARACTER_VIEWS",),
                **{
                name: (kind,)
                for view in cls.VIEWS[1:]
                for name, kind in ((view, "IMAGE"), (f"{view}_mask", "MASK"))
                },
            },
        }

    RETURN_TYPES = ("IMAGE",) * 5
    RETURN_NAMES = (*VIEWS, "additional_views")
    FUNCTION = "frame"
    CATEGORY = "AIStudio/Character"

    def frame(self, front, front_mask, framing="align_feet", additional_views=None, **views):
        if framing not in ("align_feet", "preserve_canvas"):
            raise ValueError(f"Unsupported character framing mode: {framing}.")
        if additional_views and framing != "preserve_canvas":
            raise ValueError("Additional camera views require preserve_canvas framing.")
        supplied = {"front": (front, front_mask)}
        for view in self.VIEWS[1:]:
            image, mask = views.get(view), views.get(f"{view}_mask")
            if (image is None) != (mask is None):
                raise ValueError(f"{view} requires both an image and its foreground mask.")
            if image is not None:
                supplied[view] = (image, mask)
        extra_names = []
        for name, image, mask in additional_views or ():
            if name in supplied:
                raise ValueError(f"Duplicate character view: {name}.")
            supplied[name] = (image, mask)
            extra_names.append(name)

        prepared = {}
        for view, (image, mask) in supplied.items():
            pixels = _image_batch(image, 1, view)[0, :, :, :3]
            if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
                raise ValueError(f"{view}_mask must be a foreground MASK tensor.")
            if mask.ndim == 3:
                if mask.shape[0] != 1:
                    raise ValueError(f"{view}_mask requires exactly one mask.")
                mask = mask[0]
            if tuple(mask.shape) != tuple(pixels.shape[:2]) or not torch.isfinite(mask).all().item():
                raise ValueError(f"{view}_mask must match its image and contain finite values.")
            alpha = mask.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1).numpy()
            ys, xs = np.nonzero(alpha > 0.01)
            if not len(xs):
                raise ValueError(f"No foreground detected in {view}; refusing to save an empty character view.")
            height, width = alpha.shape
            extent = max(width, height)
            # Measure in one aspect-preserving square coordinate system. A narrow
            # profile must retain the same scale as the outstretched front view.
            bounds = ((xs.min() + (extent - width) / 2) / extent,
                      (ys.min() + (extent - height) / 2) / extent,
                      (xs.max() + 1 + (extent - width) / 2) / extent,
                      (ys.max() + 1 + (extent - height) / 2) / extent)
            rgba = np.concatenate((pixels.detach().cpu().numpy(), alpha[:, :, None]), axis=2)
            prepared[view] = (Image.fromarray((rgba * 255).round().astype(np.uint8)), bounds, extent)

        if framing == "preserve_canvas":
            # Camera metadata describes the original canvas. Silhouette crops,
            # per-view recentering and floor alignment would change that camera.
            if any(image.width != image.height for image, _, _ in prepared.values()):
                raise ValueError("Camera views must use square canvases.")
            results = {}
            for view, (image, _, _) in prepared.items():
                foreground = image.resize((self.SIZE, self.SIZE), Image.Resampling.LANCZOS)
                background = Image.new("RGBA", (self.SIZE, self.SIZE), (224, 224, 224, 255))
                background.alpha_composite(foreground)
                results[view] = torch.from_numpy(np.asarray(background.convert("RGB")).copy()).float().unsqueeze(0) / 255
            extras = torch.cat([results[name] for name in extra_names], dim=0) if extra_names else results["front"]
            return (*tuple(results.get(view, results["front"]) for view in self.VIEWS), extras)

        side = max(max(bounds[2] - bounds[0], bounds[3] - bounds[1])
                   for _, bounds, _ in prepared.values()) / (1 - 2 * self.MARGIN)
        results = {}
        for view, (image, bounds, extent) in prepared.items():
            center_x = (bounds[0] + bounds[2]) / 2
            # Translate each view to a common floor line without changing scale.
            left = (center_x - side / 2) * extent - (extent - image.width) / 2
            top = (bounds[3] - side * (1 - self.MARGIN)) * extent - (extent - image.height) / 2
            right, bottom = left + side * extent, top + side * extent
            padding = (max(0, math.ceil(-left)), max(0, math.ceil(-top)),
                       max(0, math.ceil(right - image.width)), max(0, math.ceil(bottom - image.height)))
            padded = ImageOps.expand(image, border=padding, fill=(0, 0, 0, 0))
            box = (left + padding[0], top + padding[1], right + padding[0], bottom + padding[1])
            cropped = padded.resize((self.SIZE, self.SIZE), Image.Resampling.LANCZOS, box=box)
            background = Image.new("RGBA", (self.SIZE, self.SIZE), (224, 224, 224, 255))
            background.alpha_composite(cropped)
            results[view] = torch.from_numpy(np.asarray(background.convert("RGB")).copy()).float().unsqueeze(0) / 255
        return (*tuple(results.get(view, results["front"]) for view in self.VIEWS), results["front"])


class AIStudioSaveCharacterImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE",), "filename_prefix": ("STRING", {"default": "front"})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Character"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save_images(self, images, filename_prefix, prompt=None, extra_pnginfo=None):
        if not filename_prefix or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in filename_prefix):
            raise ValueError("Use a plain image name without folders or an extension.")
        if len(images) != 1:
            raise ValueError("Each fixed character filename requires exactly one image.")
        directory = Path(folder_paths.get_output_directory())
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"{filename_prefix}.png"
        metadata = PngInfo()
        if prompt is not None:
            metadata.add_text("prompt", json.dumps(prompt))
        for key, value in (extra_pnginfo or {}).items():
            metadata.add_text(key, json.dumps(value))
        pixels = np.clip(images[0].detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
            Image.fromarray(pixels).save(temporary, format="PNG", pnginfo=metadata)
            os.replace(temporary, directory / filename)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return {"ui": {"images": [{"filename": filename, "subfolder": "", "type": "output"}]}}
