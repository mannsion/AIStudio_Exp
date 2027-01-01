"""The rig_body test; driven by Verify-BodyRig.ps1.

A synthetic skinned body (capsule-like cylinders on a humanoid armature whose joints carry the plan's ids, anatomy frame, mm) is
authored in Blender and written as body.glb with scene extras holding limits for two joints; two eyeball volumes make layers.glb,
muscles.json has two strands, baked.glb one morph target named for a joint pose, and one albedo tile is the map. rig_body runs
through the server's JobContext with every option on:

- human.blend, rig.json and rig.png exist; the maps are saved as relative `//<map>_<UDIM>.png` paths, never packed;
- the limits are installed (two joints), every IK chain (both arms, both legs) reaches its control in the check pose;
- both eyes are parented to the head bone and track the gaze control; the jaw control copies into the jaw bone;
- two muscle bones stretch to their helper bones; one shape key exists, driven by the elbow's rotation;
- a 12-frame walk clip (hip and knee tracks, the root moving forward, the left foot planted with pins on frames 0-5) becomes the action
  `walk` with its frame range, keys bones, has a `clips` row and its foot-slide check is ok, and the armature is left with no action;
- every check of the result is ok and a broken spec is refused.
"""

import json
import math
from pathlib import Path
import sys
import threading

import bmesh
import bpy
from mathutils import Matrix, Vector

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "bodyrig"
# joint id: (parent, head in the anatomy frame: mm, Y-up, subject's left +X)
JOINTS = {
    "pelvis": (None, (0, 1000, 0)),
    "lumbosacral": ("pelvis", (0, 1050, 0)),
    "atlanto_occipital": ("lumbosacral", (0, 1550, 0)),
    "tmj": ("atlanto_occipital", (0, 1600, 40)),
}
for _s, _x in (("L", 170), ("R", -170)):
    JOINTS[f"glenohumeral_{_s}"] = ("lumbosacral", (_x, 1450, 0))
    JOINTS[f"humeroulnar_{_s}"] = (f"glenohumeral_{_s}", (_x, 1170, 0))
    JOINTS[f"wrist_{_s}"] = (f"humeroulnar_{_s}", (_x, 900, 0))
for _s, _x in (("L", 90), ("R", -90)):
    JOINTS[f"hip_{_s}"] = ("pelvis", (_x, 950, 0))
    JOINTS[f"knee_{_s}"] = (f"hip_{_s}", (_x, 520, 0))
    JOINTS[f"ankle_{_s}"] = (f"knee_{_s}", (_x, 80, 0))
# DOFs on the left, per joint; the right side turns about the mirrored frame (X and Z flipped), so X and Z signs flip with it.
DOFS = {
    "glenohumeral": [("flexion", "X", -1), ("abduction", "Z", 1), ("rotation", "Y", -1)],
    "humeroulnar": [("flexion", "X", -1)],
    "hip": [("flexion", "X", -1), ("abduction", "Z", 1), ("rotation", "Y", -1)],
    "knee": [("flexion", "X", 1)],
    "wrist": [("flexion", "X", -1)],
    "ankle": [("dorsiflexion", "X", -1)],
    "tmj": [("opening", "X", 1)],
}
LIMITS = {"humeroulnar_L": {"flexion": [-4.7, 150.0]}, "knee_L": {"flexion": [0.0, 140.0]}}
COOKED = "humeroulnar_L.flexion@90"


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def blender(mm):
    return Vector((mm[0] / 1000, -mm[2] / 1000, mm[1] / 1000))


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_body():
    """The synthetic body: an armature of JOINTS and one cylinder mesh per bone, rigidly weighted."""
    children = {}
    for name, (parent, _) in JOINTS.items():
        if parent:
            children.setdefault(parent, []).append(name)
    arm_data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    tails = {}
    for name, (parent, head) in JOINTS.items():
        bone = arm_data.edit_bones.new(name)
        kids = children.get(name)
        tail = blender(JOINTS[kids[0]][1]) if kids else blender(head) + Vector((0, 0, -0.04))
        if name == "pelvis":
            tail = blender(head) + Vector((0, 0, 0.05))
        bone.head, bone.tail = blender(head), tail
        tails[name] = (bone.head.copy(), tail)
    for name, (parent, _) in JOINTS.items():
        if parent:
            arm_data.edit_bones[name].parent = arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    bm = bmesh.new()
    owner = []
    for name, (head, tail) in tails.items():
        direction = tail - head
        length = max(direction.length, 0.02)
        radius = 0.11 if name in ("pelvis", "lumbosacral") else 0.045
        rotation = Vector((0, 0, 1)).rotation_difference(direction.normalized()).to_matrix().to_4x4()
        made = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=8, radius1=radius, radius2=radius, depth=length,
                                     matrix=Matrix.Translation((head + tail) / 2) @ rotation)
        owner += [(v.index, name) for v in made["verts"]]
    mesh = bpy.data.meshes.new("body")
    bm.to_mesh(mesh)
    bm.free()
    body = bpy.data.objects.new("body", mesh)
    bpy.context.scene.collection.objects.link(body)
    groups = {n: body.vertex_groups.new(name=n) for n in JOINTS}
    for index, name in owner:
        groups[name].add([index], 1.0, "REPLACE")
    body.parent = arm
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm
    mesh.uv_layers.new(name="UVMap")
    return arm, body


def export(path, **options):
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_extras=True, export_yup=True, **options)


def skeleton_json():
    joints = {}
    for name, (parent, head) in JOINTS.items():
        base, _, side = name.rpartition("_")
        left = side != "R"
        rows = [[1, 0, 0, head[0]], [0, 1, 0, head[1]], [0, 0, 1, head[2]], [0, 0, 0, 1]]
        if not left:
            rows = [[-1, 0, 0, head[0]], [0, 1, 0, head[1]], [0, 0, -1, head[2]], [0, 0, 0, 1]]
        key = base if side in ("L", "R") else name
        dofs = [{"name": d, "axis": a, "sign": s if left or a == "Y" else -s} for d, a, s in DOFS.get(key, [])]
        joints[name] = {"center": list(head), "frame": rows, "type": "hinge" if base in ("humeroulnar", "knee") else "ball", "dofs": dofs, "parent": parent, "child": name, "pose": {}}
    ligaments = [{"id": "knee_collateral_l", "from": {"joint": "hip_L", "point": [100, 900, 20]}, "to": {"joint": "knee_L", "point": [100, 540, 20]}},
                 {"id": "broken", "from": "ghost.a", "to": "ghost.b"}]
    return {"schema": "aistudio.body-skeleton/1", "plan": "test", "sex": "F", "bones": {"pelvis": {"frame": joints["pelvis"]["frame"]}}, "joints": joints,
            "ligaments": ligaments, "landmarks": {}, "statureMm": 1700.0}


def strand(joint_a, joint_b, id_, a, b):
    return {"id": id_, "group": "test", "side": "L", "strands": [{"points": [list(a), list(b)], "radiusMm": [20, 20], "origin": {"joint": joint_a},
                                                                 "insertion": {"joint": joint_b}, "restLengthMm": math.dist(a, b)}]}


def clip_json():
    """A synthetic `aistudio.body-clip/1`: 12 frames at 30 fps, the pelvis sinking 40 mm and moving forward, the left ankle pinned on 0-5."""
    count = 12
    sway = [math.sin(2 * math.pi * i / count) for i in range(count)]
    tracks = {"hip_L.flexion": [20 * v for v in sway], "hip_R.flexion": [-20 * v for v in sway],
              "knee_L.flexion": [20 + 20 * v for v in sway], "knee_R.flexion": [20 - 20 * v for v in sway], "ghost_L.flexion": [0.0] * count}
    frames = []
    for i in range(count):
        planted = i < 6
        frames.append({"t": i / 30, "root": {"translation": [0.0, -40.0, 10.0 * i], "rotation": [0.0, 0.0, 0.0]}, "joints": {},
                       "support": {"feet": ["L"] if planted else [], "polygon": [], "pins": {"L": [90.0, 80.0, 0.0]} if planted else {}},
                       "com": [0.0, 0.0, 0.0], "zmp": [0.0, 0.0], "margin": 10.0})
    return {"schema": "aistudio.body-clip/1", "motion": "walk", "fps": 30, "frameCount": count, "seconds": count / 30, "joints": list(JOINTS),
            "balanced": True, "minMarginMm": 10.0, "plan": "test", "tracks": tracks, "frames": frames}


def verify_body_rig(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)

    fresh()
    arm, body = build_body()
    bpy.context.scene["aistudioBody"] = {"plan": "test", "limits": LIMITS}
    export(uploads / "body.glb", export_skins=True, export_morph=False)
    # baked.glb: the same mesh with one morph target named for the elbow's pose
    body.modifiers.remove(body.modifiers[0])
    body.parent = None
    body.shape_key_add(name="Basis", from_mix=False)
    key = body.shape_key_add(name=COOKED, from_mix=False)
    for v in key.data:
        v.co.z += 0.005
    for o in bpy.context.scene.objects:
        o.select_set(o is body)
    export(uploads / "baked.glb", use_selection=True, export_morph=True, export_skins=False)

    fresh()
    for side, x in (("L", 32), ("R", -32)):
        mesh = bpy.data.meshes.new(f"eye_{side}")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.012)
        bm.to_mesh(mesh)
        bm.free()
        eye = bpy.data.objects.new(f"eye_{side}", mesh)
        eye.location = blender((x, 1650, 80))
        eye["layer"] = "volume"
        bpy.context.scene.collection.objects.link(eye)
    export(uploads / "layers.glb")

    fresh()
    image = bpy.data.images.new("albedo_1001.png", 4, 4)
    image.filepath_raw = str(uploads / "albedo_1001.png")
    image.file_format = "PNG"
    image.save()

    (uploads / "walk.json").write_text(json.dumps(clip_json()), encoding="utf-8")
    (uploads / "skeleton.json").write_text(json.dumps(skeleton_json()), encoding="utf-8")
    muscles = {"schema": "aistudio.body-muscles/1", "units": "mm, the anatomy frame (Y-up, as skeleton.json)", "muscles": [
        strand("glenohumeral_L", "humeroulnar_L", "biceps_brachii_l", (200, 1430, 30), (190, 1180, 30)),
        strand("hip_L", "knee_L", "rectus_femoris_l", (110, 930, 30), (100, 530, 30)),
    ]}
    (uploads / "muscles.json").write_text(json.dumps(muscles), encoding="utf-8")

    from pipeline import body_rig as module
    from pipeline.body_rig import rig_body

    spec = {"body": "body.glb", "skeleton": "skeleton.json", "layers": "layers.glb", "muscles": "muscles.json", "baked": "baked.glb",
            "maps": {"files": ["albedo_1001.png"]}, "clips": ["walk.json"], "limits": True, "ik": True, "muscleRig": True, "correctives": True,
            "face": {"eyes": True, "jaw": True}}
    context = JobContext(workspace, _FakeJob("verify-rig"), _FakeStore())
    for broken in ({**spec, "limits": "yes"}, {**spec, "body": "../escape.glb"}, {**spec, "face": {"eyes": True}}):
        try:
            rig_body(context, {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")

    result = rig_body(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    job_dir = workspace / "jobs" / "verify-rig"
    for name in ("human.blend", "rig.json", "rig.png"):
        assert (job_dir / name).stat().st_size > 0, name
    assert {Path(f["name"]).name for f in result["files"]} == {"human.blend", "rig.json", "rig.png"}, result["files"]
    assert result["limits"] == 2, result
    assert sorted(result["ikChains"]) == ["arm_L", "arm_R", "leg_L", "leg_R"], result["ikChains"]
    reach = {c["name"]: c for c in result["checks"] if ".reach" in c["name"]}
    assert len(reach) == 4 and all(c["ok"] for c in reach.values()), reach
    assert len(result["clips"]) == 1, result["clips"]
    row = result["clips"][0]
    assert row["name"] == "walk" and row["motion"] == "walk" and row["frames"] == 12 and row["fps"] == 30 and row["keyed"] > 0, row
    assert row["missing"] == ["ghost_L.flexion"], row
    slide = [c for c in result["checks"] if c["name"] == "clip walk foot slide"]
    assert len(slide) == 1 and slide[0]["ok"] and slide[0]["value"] == row["footSlideMm"] <= 5.0, (slide, row)
    failed = [c for c in result["checks"] if not c["ok"]]
    assert not failed, failed
    assert result["muscles"] == 2 and result["shapeKeys"] == 1 and result["correctives"] == 1, result

    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    # the DOF axis map export_body keys the ML Deformer's tracks through: every joint DOF on a bone-local axis with its sign
    axes = json.loads(rig["aistudio_axes"])
    assert axes.get("knee_L") and all(entry["axis"] in (0, 1, 2) and abs(entry["sign"]) == 1.0 for entry in axes["knee_L"].values()), axes.get("knee_L")
    action = bpy.data.actions["walk"]
    assert action.use_fake_user and action.use_frame_range and action.frame_start == 1 and action.frame_end == 12, (action.frame_start, action.frame_end)
    assert rig.animation_data is None or rig.animation_data.action is None
    eyes = [o for o in bpy.data.objects if o.name.startswith("eye_")]
    assert len(eyes) == 2 and all(e.parent is rig and e.parent_type == "BONE" and e.parent_bone == "atlanto_occipital" for e in eyes), eyes
    assert all(any(c.type == "DAMPED_TRACK" and c.subtarget == "gaze" for c in e.constraints) for e in eyes)
    assert any(c.type == "COPY_ROTATION" and c.subtarget == "jaw" for c in rig.pose.bones["tmj"].constraints)
    assert not rig.data.bones["jaw"].use_deform and rig.data.collections["controls"].bones
    muscle_bones = [p for p in rig.pose.bones if "aistudio_muscle" in p.keys()]
    assert len(muscle_bones) == 2 and all(any(c.type == "STRETCH_TO" and c.volume == "VOLUME_XZX" for c in p.constraints) for p in muscle_bones)
    body_mesh = next(o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys)
    keys = body_mesh.data.shape_keys
    assert len(keys.key_blocks) == 2 and keys.animation_data and len(keys.animation_data.drivers) == 1
    # the rig layers
    assert rig.pose.ik_solver == "ITASC" and rig.pose.ik_param.mode == "SIMULATION" and rig.pose.ik_param.solver == "SDLS" and result["solver"] == "ITASC"
    assert all(any(c.type == "IK" and c.ik_type == "COPY_POSE" for c in rig.pose.bones[f"{j}_{s}"].constraints) for j in ("humeroulnar", "knee") for s in "LR")
    assert result["jointTypes"] > 0 and max(rig.pose.bones["knee_L"].ik_stiffness_x, rig.pose.bones["knee_L"].ik_stiffness_y, rig.pose.bones["knee_L"].ik_stiffness_z) > 0.9
    assert min(rig.pose.bones["knee_L"].ik_stiffness_x, rig.pose.bones["knee_L"].ik_stiffness_y, rig.pose.bones["knee_L"].ik_stiffness_z) == 0.0
    assert sorted(result["splineIk"]) == ["neck", "spine"], result["splineIk"]
    for group, bone in (("spine", "lumbosacral"), ("neck", "atlanto_occipital")):
        curve = bpy.data.objects[f"{group}_curve"]
        spline = curve.data.splines[0]
        assert spline.type == "NURBS" and spline.order_u == 4 and len(spline.points) >= 4, group
        assert any(c.type == "SPLINE_IK" and c.target == curve and c.xz_scale_mode == "VOLUME_PRESERVE" for c in rig.pose.bones[bone].constraints), group
    assert result["ligaments"] == 1, result["ligaments"]
    tether = [p for p in rig.pose.bones if any(c.type == "LIMIT_DISTANCE" and c.limit_mode == "LIMITDIST_INSIDE" for c in p.constraints)]
    assert len(tether) == 1 and tether[0].name.startswith("lig."), tether
    for p in muscle_bones:
        bone = rig.data.bones[p.name]
        assert 8 <= bone.bbone_segments <= 16 and bone.bbone_handle_type_start == "RELATIVE" and bone.bbone_handle_type_end == "RELATIVE", p.name
        assert module.activation_key(p.name) in rig.keys() and "activation" not in p.keys()
        assert any(c.type == "STRETCH_TO" and c.volume == "VOLUME_XZX" for c in p.constraints), p.name
    drivers = {(d.data_path, d.array_index): d.driver.expression for d in rig.animation_data.drivers}
    name = muscle_bones[0].name
    assert (f'pose.bones["{name}"].scale', 0) not in drivers  # the Stretch To keeps the volume; a self-driver would be a cycle
    for prop in ("bbone_scalein", "bbone_scaleout"):
        for axis in (0, 2):
            assert drivers[(f'pose.bones["{name}"].{prop}', axis)] == "1+0.35*a", (prop, axis)
    rig[module.activation_key(name)] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    assert abs(rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[name].bbone_scalein[0] - 1.35) < 1e-6
    assert result["fascia"] and {"fascia", "fascia_proxy"} <= set(bpy.data.objects.keys())
    wrap = next(m for m in bpy.data.objects["fascia"].modifiers if m.type == "SHRINKWRAP")
    assert wrap.wrap_method == "TARGET_PROJECT" and wrap.wrap_mode == "ON_SURFACE" and wrap.offset > 0 and wrap.target == bpy.data.objects["fascia_proxy"]
    assert result["cage"] and result["cage"]["vertices"] > 0 and {"cage", "skin_sim"} <= set(bpy.data.objects.keys())
    assert any(m.type == "SURFACE_DEFORM" and m.is_bound for m in bpy.data.objects["skin_sim"].modifiers) == result["cage"]["bound"]
    assert not result["membrane"] and not any(m.type == "CLOTH" for o in bpy.data.objects for m in o.modifiers)
    assert all(bpy.data.objects[n].hide_render and n in bpy.data.collections["simulation"].objects for n in ("fascia", "fascia_proxy", "cage", "skin_sim"))
    assert result["dualQuaternion"] and all(m.use_deform_preserve_volume for m in body_mesh.modifiers if m.type == "ARMATURE")
    assert all(i.source != "TILED" or i.filepath.startswith("//") for i in bpy.data.images)
    return {"status": "passed", "bones": result["bones"], "limits": result["limits"], "warnings": result["warnings"], "seconds": result["seconds"]}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_body_rig(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
