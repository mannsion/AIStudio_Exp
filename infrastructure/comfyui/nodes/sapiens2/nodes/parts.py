"""Sapiens2 body-part labels at the picture's own size, one gray value per class, and the person mask."""

import comfy.model_management as model_management
import comfy.utils
from comfy_api.latest import IO
import torch
import torch.nn.functional as functional

from .load import Sapiens2
from ..processing.models import require_task
from ..processing.normals import normalise_pixels
from ..processing.parts import class_table, encode_labels, person
from ..processing.tiling import WINDOW


def labels_of(model, device, picture):
    """One H x W x 3 picture to H x W class ids: resized to 1024 x 768 as Sapiens2's segmentation preprocessor does
    (no padding), its logits resized back to the picture's size before the arg-max."""
    height, width = picture.shape[:2]
    source = picture[..., :3].permute(2, 0, 1)[None].float()
    work = functional.interpolate(source, size=WINDOW, mode="bilinear", align_corners=False, antialias=True)[0]
    pixels = normalise_pixels(work.clamp(0.0, 1.0))[None].to(device=device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model.module(pixel_values=pixels).logits.float()
        logits = functional.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits[0].argmax(dim=0).cpu()


class AIStudioSapiens2Parts(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AIStudioSapiens2Parts",
            display_name="Sapiens2 Parts",
            category="image/sapiens2",
            description="Body-part labels at the input's size: each pixel's class drawn as gray class x 9 (of 255) in "
                        "every channel; person is every pixel that is not the background.\n" + class_table(),
            inputs=[
                Sapiens2.Input("model", tooltip="The seg-1b model from Sapiens2 Load."),
                IO.Image.Input("image"),
            ],
            outputs=[IO.Image.Output(display_name="parts"), IO.Mask.Output(display_name="person")],
        )

    @classmethod
    def execute(cls, model, image):
        require_task(model, "seg")
        count = image.shape[0]
        progress = comfy.utils.ProgressBar(count)
        pictures, masks = [], []
        with model.on_device() as device:
            for index in range(count):
                model_management.throw_exception_if_processing_interrupted()
                labels = labels_of(model, device, image[index])
                pictures.append(encode_labels(labels))
                masks.append(person(labels))
                progress.update_absolute(index + 1, count)
        return IO.NodeOutput(torch.stack(pictures), torch.stack(masks))
