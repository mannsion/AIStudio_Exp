from ..processing.track import frames_from_track


class AIStudioPoseTrackFromJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_track_json": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 1}),
            }
        }

    RETURN_TYPES = ("POSE_KEYPOINT",)
    RETURN_NAMES = ("keypoints",)
    FUNCTION = "convert"
    CATEGORY = "AIStudio/Control"
    DESCRIPTION = (
        "A pose track {width, height, frames, keys: [{frame, pose: OpenPose JSON}]} to one POSE_KEYPOINT frame per video frame: "
        "joints move in straight lines between keys (a joint hidden at either key stays hidden), and the first and last "
        "poses are held. Feed it to SDPoseDrawKeypoints for a control video."
    )

    def convert(self, pose_track_json, width, height):
        return (frames_from_track(pose_track_json, int(width), int(height)),)
