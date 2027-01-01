from ..processing.pose import frames_from_json


class AIStudioPoseFromJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_json": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 1}),
            }
        }

    RETURN_TYPES = ("POSE_KEYPOINT",)
    RETURN_NAMES = ("keypoints",)
    FUNCTION = "convert"
    CATEGORY = "AIStudio/Control"
    DESCRIPTION = (
        "OpenPose JSON ({canvas_width, canvas_height, people: [{pose_keypoints_2d, ...}]}) to POSE_KEYPOINT frames "
        "drawn on a width x height canvas. Coordinates are scaled from the JSON's canvas; missing parts stay hidden."
    )

    def convert(self, pose_json, width, height):
        return (frames_from_json(pose_json, int(width), int(height)),)
