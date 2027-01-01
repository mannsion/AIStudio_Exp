"""Sapiens2 surface normals at the picture's own size, in the OpenGL camera frame."""

import comfy.model_management as model_management
import comfy.utils
from comfy_api.latest import IO
from PIL import Image
import torch
import torch.nn.functional as functional

from .load import Sapiens2
from ..processing import normals as normal_maps
from ..processing.models import require_task
from ..processing.tiling import MAX_SIZE, MIN_SIZE, WINDOW, add_window, cut_window, plan_tiles, window_weights

PREVIEW_SIZE = 512


def preview(normals):
    """A window's normals as the JPEG preview ComfyUI streams while the node runs."""
    picture = normal_maps.encode(normals.float().cpu())
    return "JPEG", Image.fromarray((picture.numpy() * 255.0).round().astype("uint8")), PREVIEW_SIZE


def predict(model, device, tile):
    pixels = normal_maps.normalise_pixels(tile)[None].to(device=device, dtype=model.dtype)
    with torch.inference_mode():
        prediction = model.module(pixel_values=pixels).normals.float()
    if prediction.shape[-2:] != WINDOW:
        prediction = functional.interpolate(prediction, size=WINDOW, mode="bilinear", align_corners=False)
    return prediction[0]


def normal_map(model, device, picture, size, keep, progress, done, total):
    """One H x W x 3 picture to its H x W x 3 normal map; `done` windows already counted on `progress`."""
    height, width = picture.shape[:2]
    plan = plan_tiles(height, width, size)
    source = picture[..., :3].permute(2, 0, 1)[None].float()
    work = functional.interpolate(source, size=(plan.height, plan.width), mode="bilinear", align_corners=False,
                                  antialias=True)[0].clamp(0.0, 1.0).to(device)
    weights = window_weights(plan).to(device)
    total_normals = torch.zeros((3, plan.height, plan.width), device=device)
    total_weight = torch.zeros((1, plan.height, plan.width), device=device)
    for window in plan.windows:
        model_management.throw_exception_if_processing_interrupted()
        prediction = predict(model, device, cut_window(work, window))
        add_window(total_normals, total_weight, prediction, weights, window)
        done += 1
        progress.update_absolute(done, total, preview(normal_maps.unit(prediction)))
    blended = normal_maps.blend(total_normals, total_weight)
    camera = normal_maps.to_opengl(normal_maps.resize_normals(blended, height, width))
    return normal_maps.encode(camera, keep).cpu(), done


class AIStudioSapiens2Normal(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AIStudioSapiens2Normal",
            display_name="Sapiens2 Normal",
            category="image/sapiens2",
            description="Per-pixel surface normals of a person, at the input's size. The picture's long edge is worked "
                        "at `size` and covered by Sapiens2's 1024 x 768 windows (a quarter overlap, blended); an edge "
                        "shorter than its window is padded black. Output: OpenGL camera space (+x right, +y up, +z "
                        "toward the camera) encoded (n + 1) / 2; outside the mask the background (0.5, 0.5, 1.0).",
            inputs=[
                Sapiens2.Input("model", tooltip="A normal model from Sapiens2 Load (normal-1b or normal-5b)."),
                IO.Image.Input("image"),
                IO.Int.Input("size", default=2048, min=MIN_SIZE, max=MAX_SIZE, step=16,
                             tooltip="Long edge, in pixels, the picture is worked at."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="The person (white); Sapiens2 Parts' person mask. Without it every pixel is kept."),
            ],
            outputs=[IO.Image.Output(display_name="normal")],
        )

    @classmethod
    def execute(cls, model, image, size, mask=None):
        require_task(model, "normal")
        count, height, width = image.shape[:3]
        windows = len(plan_tiles(height, width, size).windows)
        total = count * windows
        progress = comfy.utils.ProgressBar(total)
        maps = []
        done = 0
        with model.on_device() as device:
            for index in range(count):
                keep = None
                if mask is not None:
                    frame = mask[min(index, mask.shape[0] - 1)] if mask.dim() == 3 else mask
                    keep = normal_maps.person_mask(frame, height, width).to(device)
                result, done = normal_map(model, device, image[index], size, keep, progress, done, total)
                maps.append(result)
        return IO.NodeOutput(torch.stack(maps))
