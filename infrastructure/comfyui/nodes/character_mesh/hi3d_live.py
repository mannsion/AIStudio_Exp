"""Hi3D refine that lands each pass's mesh as a file the moment it exists.

Wraps T8's Hi3DRefine (looked up when the node runs, so all of its behaviour
stays). With a snapshot prefix, every mesh the pipeline extracts goes to
write_snapshot as phase hi3d-512, hi3d-1024, hi3d-1536 by pass order. The hook
sits on the model's _load for the duration of the call, so the pipeline it
returns is observed even when it is loaded fresh, and it is always undone.
"""

import numpy as np

from .snapshot import write_snapshot

PHASES = ("hi3d-512", "hi3d-1024", "hi3d-1536")


class AIStudioHi3DRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("HI3D_MODEL",),
                "image": ("IMAGE",),
                "mesh": ("MESH",),
                "resolution": ([512, 1024, 1536], {"default": 512}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**53 - 1}),
            },
            "optional": {
                "mask": ("MASK",),
                "snapshot_prefix": ("STRING", {"default": ""}),
                "snapshot_height_m": ("FLOAT", {"default": 1.63, "min": 0.1, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("MESH", "STRING")
    RETURN_NAMES = ("refined_mesh", "report_json")
    FUNCTION = "refine"
    CATEGORY = "AIStudio/Mesh"

    def refine(self, model, image, mesh, resolution, steps, seed, mask=None, snapshot_prefix="", snapshot_height_m=1.63):
        import nodes

        refiner = nodes.NODE_CLASS_MAPPINGS["Hi3DRefine"]()
        if not snapshot_prefix:
            return refiner.refine(model, image, mesh, resolution, steps, seed, mask)

        wrapped = []  # (pipeline, had_own_attribute, previous)
        had_load = "_load" in vars(model)
        previous_load = vars(model).get("_load")
        original_load = model._load
        count = [0]

        def snapshot(result):
            index = count[0]
            count[0] += 1
            if index >= len(PHASES):
                return
            try:
                write_snapshot(
                    np.asarray(result.vertices),
                    np.asarray(result.faces),
                    snapshot_prefix,
                    PHASES[index],
                    snapshot_height_m,
                )
            except Exception as error:
                print("[AIStudioHi3DRefine] Snapshot " + PHASES[index] + " skipped: " + str(error), flush=True)

        def load(*args, **kwargs):
            pipeline = original_load(*args, **kwargs)
            if all(entry[0] is not pipeline for entry in wrapped):
                own = vars(pipeline)
                wrapped.append((pipeline, "_extract_mesh" in own, own.get("_extract_mesh")))
                extract = pipeline._extract_mesh

                def observed(*a, _extract=extract, **kw):
                    result = _extract(*a, **kw)
                    snapshot(result)
                    return result

                pipeline._extract_mesh = observed
            return pipeline

        model._load = load
        try:
            return refiner.refine(model, image, mesh, resolution, steps, seed, mask)
        finally:
            if had_load:
                model._load = previous_load
            else:
                vars(model).pop("_load", None)
            for pipeline, had_own, previous in wrapped:
                if had_own:
                    pipeline._extract_mesh = previous
                else:
                    vars(pipeline).pop("_extract_mesh", None)


NODE_CLASS_MAPPINGS = {"AIStudioHi3DRefine": AIStudioHi3DRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"AIStudioHi3DRefine": "AIStudio Hi3D Refine (live snapshots)"}
