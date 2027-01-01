"""Render the Make pose editor's OpenPose body using the upstream PoseBridge renderer."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from ..processing.pose import frames_from_json


class AIStudioKreaPoseFromJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pose_json": ("STRING",), "width": ("INT",), "height": ("INT",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "AIStudio/Control"

    def convert(self, pose_json, width, height):
        renderer_path = Path(__file__).resolve().parents[2] / "aistudio-krea2-pose" / "renderer.py"
        spec = importlib.util.spec_from_file_location("aistudio_krea_pose_renderer", renderer_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Krea 2 Pose renderer is unavailable")
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        frame = frames_from_json(pose_json, int(width), int(height))[0]
        people = []
        for person in frame["people"]:
            body = person["pose_keypoints_2d"]
            points = [body[i:i + 3] for i in range(0, len(body), 3)]
            people.append([points[index] for index in renderer.COCO_TO_BODY18])
        image = renderer.render_coco17_people((int(width), int(height)), people)
        return (torch.from_numpy(np.asarray(image).copy()).float().unsqueeze(0) / 255.0,)
