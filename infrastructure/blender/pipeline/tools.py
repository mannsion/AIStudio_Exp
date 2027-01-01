"""Named, bounded Blender tools ready for a local agent adapter. Every handler is lazy: the pool's supervisor reads this table
for names and schemas without bpy, and a worker imports a tool's module when it first runs it."""


def _lazy(module, name):
    """Import a tool only when it is asked for (in a worker, where bpy exists)."""
    def handler(context, arguments):
        from importlib import import_module
        return getattr(import_module(f".{module}", __package__), name)(context, arguments)
    handler.__name__ = name
    return handler
from server.registry import parameters


NAME = {"type": "string", "minLength": 1, "maxLength": 128}


TOOLS = {
    "render_set": {
        "handler": _lazy("set_stage", "render_set"),
        "description": "Render a staged shot's metric set from its camera: a depth plate, a clay pass, an outline pass and the camera facts. Geometry is in metres; no model, no randomness.",
        "parameters": parameters({"spec": {"type": "object"}}, ["spec"]),
    },
    "render_character": {
        "handler": _lazy("character_stage", "render_character"),
        "description": "Render an uploaded character GLB (canonical frame, metres) from CharacterShots: beauty, clay, normal, depth (16-bit PNG millimetres, planar) and mask passes, each with its canonical camera record.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "bake_surface": {
        "handler": _lazy("surface_stage", "bake_surface"),
        "description": "Bake normal, ambient occlusion, curvature, position and thickness maps from an uploaded high-poly body onto its uploaded UV'd low-poly surface (canonical frame, metres) and save the surface as a .blend.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "remesh_quadriflow": {
        "handler": _lazy("surface_stage", "remesh_quadriflow"),
        "description": "Quad-remesh an uploaded body with Blender's QuadriFlow at a target face count (the surface stage's last remesher).",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "bone_heat": {
        "handler": _lazy("rig_stage", "bone_heat"),
        "description": "Bind an uploaded surface to an armature built from joints (heads, tails, parents) with Blender's automatic weights (bone heat) and return the weights per vertex.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "export_rigged": {
        "handler": _lazy("rig_stage", "export_rigged"),
        "description": "Build a rigged character from an uploaded surface, its joints, skin weights and pose correctives (shape keys with drivers) and export it as GLB and .blend.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "face_rig": {
        "handler": _lazy("face_stage", "face_rig"),
        "description": "Rig an uploaded body's face: eyeballs with irises, lids as shape keys sliding over the eyeballs, gaze bones, the jaw and face bones, measuring blink closure, lid intersections and jaw travel.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "export_character": {
        "handler": _lazy("finish_stage", "export_character"),
        "description": "Assemble the finished character from its uploaded parts (rigged body, face, tissue morphs, textures, clips, colliders, LODs) and export glTF 2.0 and .blend.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "render_turntable": {
        "handler": _lazy("finish_stage", "render_turntable"),
        "description": "Render an uploaded character: a turntable, matched views of given cameras and each clip, beauty pass, Cycles CPU.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "export_tissue": {
        "handler": _lazy("tissue_stage", "export_tissue"),
        "description": "Add active-tissue morph targets (per-joint, per-activation modes) and jiggle parameters to an uploaded rigged character and export it.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "export_clips": {
        "handler": _lazy("motion_stage", "export_clips"),
        "description": "Put clips (per-frame joint rotations and root motion, morph-weight tracks) on an uploaded rigged character as glTF animations, one per clip, and render a check.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "build_ragdoll": {
        "handler": _lazy("colliders_stage", "build_ragdoll"),
        "description": "Build capsule colliders from bone radii and the stored joint limits, run a Bullet drop test and report whether it stays finite and settles.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "look_body": {
        "handler": _lazy("body_look", "look_body"),
        "description": "Render Cycles looks of an anatomy build (body.glb, layers.glb, UDIM maps) at named views or cameras: skin, clay or tissue layers, with optional normal, depth, curvature and mask passes.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "render_human": {
        "handler": _lazy("human_render", "render_human"),
        "description": "Path trace the peak human engine's skin (uploaded mesh.npz and UV maps) with Cycles' random walk from a camera under a calibrated light rig (flat, portrait or grazing): frames of samples averaged, no denoiser.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "bake_body_maps": {
        "handler": _lazy("body_bake", "bake_body_maps"),
        "description": "Bake the high-resolution skin onto the canonical body's UDIM tiles (normal, displacement, AO, curvature, cavity, thickness) and merge the texture stage's procedural maps.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "rig_body": {
        "handler": _lazy("body_rig", "rig_body"),
        "description": "Build the production rig of an anatomy build as human.blend: armature, joint limits from the derived ranges, IK, eyes and jaw, muscle actuators and corrective shape keys.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "hair_body": {
        "handler": _lazy("body_hair", "hair_body"),
        "description": "Grow scalp hair, brows and lashes as hair curves on a rigged body's human.blend with the Principled Hair BSDF.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "export_body": {
        "handler": _lazy("body_export", "export_body"),
        "description": "Export a finished human.blend as GLB, FBX and USD, and render a Cycles turntable.",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "render_body_passes": {
        "handler": _lazy("body_passes", "render_body_passes"),
        "description": "Render a finished human.blend, posed or over a clip, from given cameras: a beauty PNG and a multilayer EXR per shot with the asked passes (normal, depth, AO, cryptomatte, motion vectors, albedo).",
        "parameters": parameters({"spec": {"type": "object"}, "uploads": NAME}, ["spec", "uploads"]),
    },
    "render_shot": {
        "handler": _lazy("shot_stage", "render_shot"),
        "description": "Render a staged shot's previz from its camera over every frame: a depth video of the set and the people at true scale, a clay video, both ends' stills and the camera facts. Geometry in metres; no model, no randomness.",
        "parameters": parameters({"spec": {"type": "object"}}, ["spec"]),
    },
}

