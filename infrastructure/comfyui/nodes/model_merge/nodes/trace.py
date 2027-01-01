import json
import os
import re

from ..merging.trace import ATTACHMENT, TraceState, make_wrapper, parse_spec

SUBFOLDER = "merge-traces"
NAME = re.compile(r"[^A-Za-z0-9._-]+")


class AIStudioMergeTrace:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "spec": ("STRING", {"multiline": True, "default": '{"v":1,"modules":[],"blocks":[],"grid":32,"buckets":4}'}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "AIStudio/Merge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # the trace state is made here and read after sampling: a cached run would hand the save node an old one
        return float("nan")

    def apply(self, model, spec):
        state = TraceState(parse_spec(spec))
        patched = model.clone()
        patched.set_attachments(ATTACHMENT, state)
        previous = patched.model_options.get("model_function_wrapper")
        patched.set_model_unet_function_wrapper(make_wrapper(state, previous))
        return (patched,)


class AIStudioMergeTraceSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                # the decoded image: its only job is to make ComfyUI run this node after the sampler
                "image": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "trace"}),
                "render": ("STRING", {"default": ""}),
                "arch": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Merge"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, model, image, filename_prefix, render, arch):
        import folder_paths

        state = getattr(model, "attachments", {}).get(ATTACHMENT)
        if state is None:
            raise ValueError("The model carries no trace: run it through AIStudioMergeTrace first.")
        if state.error:
            raise ValueError(f"The tracer failed while sampling: {state.error}")
        header, data = state.finalize(render, arch, image.shape[2], image.shape[1])
        directory = os.path.join(folder_paths.get_temp_directory(), SUBFOLDER)
        os.makedirs(directory, exist_ok=True)
        name = NAME.sub("-", str(filename_prefix or "")).strip("-.") or "trace"
        with open(os.path.join(directory, f"{name}.bin"), "wb") as handle:
            handle.write(data)
        with open(os.path.join(directory, f"{name}.json"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(header, separators=(",", ":")))
        files = [{"filename": f"{name}{suffix}", "subfolder": SUBFOLDER, "type": "temp"} for suffix in (".bin", ".json")]
        return {"ui": {"traces": files}}
