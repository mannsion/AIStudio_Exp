"""Model Merge: merges models inside ComfyUI (every method, per-block and per-element weights, quantized sources dequantized on
the fly), keeps a merged candidate in RAM until the app saves it, and saves it into Weightroom's inbox. Model Studio's Merge Exp
drives these nodes through the merge workflows."""

from .nodes.analyze import AIStudioMergeAnalyze
from .nodes.merge import AIStudioMerge, AIStudioMergeReport
from .nodes.save import AIStudioMergeSave

try:  # the activation trace nodes are a separate module; the pack loads without them
    from .nodes.trace import AIStudioMergeTrace, AIStudioMergeTraceSave
except ImportError as error:
    import logging

    AIStudioMergeTrace = AIStudioMergeTraceSave = None
    logging.warning("aistudio-merge: trace nodes not registered: %s", error)

try:
    from . import routes  # noqa: F401
except Exception as error:  # the routes need ComfyUI's server; the nodes work without them
    import logging

    logging.warning("aistudio-merge: cache routes not registered: %s", error)

NODE_CLASS_MAPPINGS = {
    "AIStudioMerge": AIStudioMerge,
    "AIStudioMergeReport": AIStudioMergeReport,
    "AIStudioMergeSave": AIStudioMergeSave,
    "AIStudioMergeAnalyze": AIStudioMergeAnalyze,
}
if AIStudioMergeTrace is not None:
    NODE_CLASS_MAPPINGS["AIStudioMergeTrace"] = AIStudioMergeTrace
    NODE_CLASS_MAPPINGS["AIStudioMergeTraceSave"] = AIStudioMergeTraceSave

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioMerge": "Model Merge — Merge (RAM candidate)",
    "AIStudioMergeReport": "Model Merge — Report",
    "AIStudioMergeSave": "Model Merge — Save to Weightroom inbox",
    "AIStudioMergeAnalyze": "Model Merge — Analyze (compare, decompose, contribution)",
}
if AIStudioMergeTrace is not None:
    NODE_DISPLAY_NAME_MAPPINGS["AIStudioMergeTrace"] = "Model Merge — Trace activations"
    NODE_DISPLAY_NAME_MAPPINGS["AIStudioMergeTraceSave"] = "Model Merge — Save activation trace"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
