import os


class AIStudioLatentOutput:
    """Lists a latent file that a node wrote into ComfyUI's output folder under the history key `latents`, so the app can fetch it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "list_file"
    CATEGORY = "AIStudio/Control"
    OUTPUT_NODE = True
    DESCRIPTION = "Lists a latent file in ComfyUI's output folder (the path a latent save node gives) as an output of the run."

    def list_file(self, path):
        import folder_paths

        root = os.path.realpath(folder_paths.get_output_directory())
        full = os.path.realpath(str(path).strip())
        if os.path.commonpath([root, full]) != root or full == root:
            raise ValueError("The latent must be a file in ComfyUI's output folder.")
        if not os.path.isfile(full):
            raise ValueError(f"The latent file {full} was not written.")
        folder = os.path.relpath(os.path.dirname(full), root).replace(os.sep, "/")
        return {"ui": {"latents": [{"filename": os.path.basename(full), "subfolder": "" if folder == "." else folder, "type": "output"}]}}
