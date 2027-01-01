"""Import and atomic export operations. All calls run on Blender's main thread."""

import bpy


ASSET_EXTENSIONS = {".glb", ".blend"}


def load_asset(context, input_path):
    source = context.resolve_input(input_path, ASSET_EXTENSIONS)
    context.check_cancelled()
    if source.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    else:
        bpy.ops.import_scene.gltf(filepath=str(source), disable_bone_shape=True)
    context.check_cancelled()
    return source


def save_asset(context, output_path):
    destination = context.resolve_output(output_path, ASSET_EXTENSIONS)
    with context.atomic_output(destination, ASSET_EXTENSIONS) as temporary:
        if destination.suffix.lower() == ".blend":
            bpy.ops.wm.save_as_mainfile(filepath=str(temporary), check_existing=False)
        else:
            bpy.ops.export_scene.gltf(
                filepath=str(temporary),
                export_format="GLB",
                check_existing=False,
                export_skins=True,
                export_morph=True,
                export_animations=True,
                export_extras=True,
                export_yup=True,
                export_apply=False,
            )
    return {"path": str(destination), "bytes": destination.stat().st_size}


def import_asset(context, arguments):
    context.progress(0.05, "Importing source")
    source = load_asset(context, arguments["input_path"])
    context.progress(0.65, "Saving imported Blender scene")
    output = arguments["output_path"]
    if not output.lower().endswith(".blend"):
        raise ValueError("Import output must be a .blend file")
    saved = save_asset(context, output)
    return {"source": str(source), "output": saved, "objects": len(bpy.data.objects)}


def export_asset(context, arguments):
    context.progress(0.05, "Loading source")
    source = load_asset(context, arguments["input_path"])
    context.progress(0.65, "Exporting scene")
    saved = save_asset(context, arguments["output_path"])
    return {"source": str(source), "output": saved}
