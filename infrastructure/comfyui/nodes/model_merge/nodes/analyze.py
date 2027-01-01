import json
import os

from ..merging import analysis

SUBFOLDER = "aistudio-merge"


def _progress():
    import comfy.utils

    bar = comfy.utils.ProgressBar(1)

    def report(done, total):
        bar.total = max(total, 1)
        bar.update_absolute(done, max(total, 1))

    return report


class AIStudioMergeAnalyze:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"spec": ("STRING", {"multiline": True, "default": ""})}}

    RETURN_TYPES = ()
    FUNCTION = "analyze"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/merge"

    @classmethod
    def IS_CHANGED(cls, spec, **kwargs):
        try:
            return analysis.parse_spec(spec).key
        except ValueError:
            return float("nan")

    def analyze(self, spec):
        import folder_paths

        parsed = analysis.parse_spec(spec)
        result = analysis.RESULTS.get(parsed.key)
        if result is None:
            result = analysis.run(parsed, progress=_progress())
        # the tag is not part of the key: a cached result is served under the tag of the run that asked
        result = {**result, "tag": parsed.tag}
        analysis.RESULTS.put(parsed.key, result)
        directory = os.path.join(folder_paths.get_temp_directory(), SUBFOLDER)
        os.makedirs(directory, exist_ok=True)
        name = f"analysis-{parsed.key}.json"
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            json.dump(result, handle)
        return {"ui": {"files": [{"filename": name, "subfolder": SUBFOLDER, "type": "temp"}]}}
