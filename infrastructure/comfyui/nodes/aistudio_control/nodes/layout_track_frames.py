from ..processing.layout import layout_frames


class AIStudioLayoutTrackFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "track_json": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "convert"
    CATEGORY = "AIStudio/Control"
    DESCRIPTION = (
        "A layout track {width, height, frames, entities: [{name, color, keys: [{frame, box}]}]} to one RGB frame per video frame: "
        "white, with each entity's box (thousandths of the frame, top-left) filled in its colour and moved linearly between its keys. "
        "Feed it to MiniMaxH3FunControlNetApply as the layout control video."
    )

    def convert(self, track_json):
        import torch

        return (torch.from_numpy(layout_frames(track_json)),)
