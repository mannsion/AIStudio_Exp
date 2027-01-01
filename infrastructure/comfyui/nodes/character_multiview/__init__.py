from .nodes import AIStudioCharacterSheet, AIStudioMultiView
from .pose import AIStudioPoseGuide
from .refinement import AIStudioDetailerHook, AIStudioFaceIdentity
from .workflow import AIStudioCharacterAddView, AIStudioCharacterCheckpoint, AIStudioCharacterView, AIStudioFrameCharacterViews, AIStudioSaveCharacterImage

NODE_CLASS_MAPPINGS = {
    "AIStudioCharacterView": AIStudioCharacterView,
    "AIStudioCharacterCheckpoint": AIStudioCharacterCheckpoint,
    "AIStudioCharacterAddView": AIStudioCharacterAddView,
    "AIStudioSaveCharacterImage": AIStudioSaveCharacterImage,
    "AIStudioFrameCharacterViews": AIStudioFrameCharacterViews,
    "AIStudioMultiView": AIStudioMultiView,
    "AIStudioCharacterSheet": AIStudioCharacterSheet,
    "AIStudioPoseGuide": AIStudioPoseGuide,
    "AIStudioDetailerHook": AIStudioDetailerHook,
    "AIStudioFaceIdentity": AIStudioFaceIdentity,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioCharacterView": "VIEW — Front / Left / Back / Right",
    "AIStudioCharacterCheckpoint": "Character Checkpoint (shared across views)",
    "AIStudioCharacterAddView": "Collect Additional Character View",
    "AIStudioSaveCharacterImage": "Save Character Image (overwrite)",
    "AIStudioFrameCharacterViews": "Frame Character Views (1024 square, shared scale)",
    "AIStudioMultiView": "Character Multi-view (MV-Adapter / CorrAdapter)",
    "AIStudioCharacterSheet": "Character Reference and Views",
    "AIStudioPoseGuide": "Character Pose Guide",
    "AIStudioDetailerHook": "Character Regional Detailer Hook",
    "AIStudioFaceIdentity": "Character Regional Face Identity",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
