"""AIStudio control: pose JSON to the POSE_KEYPOINT frames ComfyUI's SDPoseDrawKeypoints draws, so a pose that is data
(the app's pose editor, an agent, an OpenPose export) becomes a ControlNet image without a detector or a source image; a pose
track (poses keyed at frames) becomes one pose per video frame, for a control video. A layout track (colour boxes keyed at
frames) becomes the RGB layout control video, and a saved latent file is listed as a run output. A body region (hips, chest)
found from DWPose's keypoints becomes the mask a detailer redraws, with a reference drawing placed in it as its control map."""

from .nodes.body_region import AIStudioBodyRegion
from .nodes.krea_pose_from_json import AIStudioKreaPoseFromJSON
from .nodes.latent_output import AIStudioLatentOutput
from .nodes.layout_track_frames import AIStudioLayoutTrackFrames
from .nodes.pose_from_json import AIStudioPoseFromJSON
from .nodes.pose_track_from_json import AIStudioPoseTrackFromJSON

NODE_CLASS_MAPPINGS = {
    "AIStudioPoseFromJSON": AIStudioPoseFromJSON,
    "AIStudioKreaPoseFromJSON": AIStudioKreaPoseFromJSON,
    "AIStudioPoseTrackFromJSON": AIStudioPoseTrackFromJSON,
    "AIStudioLayoutTrackFrames": AIStudioLayoutTrackFrames,
    "AIStudioLatentOutput": AIStudioLatentOutput,
    "AIStudioBodyRegion": AIStudioBodyRegion,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioPoseFromJSON": "AIStudio Pose From JSON",
    "AIStudioKreaPoseFromJSON": "AIStudio Krea Pose From JSON",
    "AIStudioPoseTrackFromJSON": "AIStudio Pose Track From JSON",
    "AIStudioLayoutTrackFrames": "AIStudio Layout Track Frames",
    "AIStudioLatentOutput": "AIStudio Latent Output",
    "AIStudioBodyRegion": "AIStudio Body Region",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
