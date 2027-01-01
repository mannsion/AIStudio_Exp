"""The ragdoll test for colliders_stage (3d-implementation.md §11 S15); driven by Verify-CollidersStage.ps1.

A small standing figure in the canonical frame (+Y up, metres) is uploaded as the app's `RagdollSpec`: hips, a spine, two thighs
and two shins, the spine a swing-twist joint, the hips ball joints (their 90° swing must be clamped on Bullet's middle axis and
reported) and the knees hinges. `build_ragdoll` runs directly through the server's JobContext:

- broken specs are refused (a radius past half the length, a joint to a missing body, a path out of the uploads);
- the drop from standing stays finite, settles within 3 s, no body centre outruns twice a free fall from its height and no
  capsule sinks more than 2% of its height below the ground;
- the .blend is written; each joint carries its stored limit, and the knee's hinge range reaches Bullet negated and reversed.
"""

import json
import math
from pathlib import Path
import sys
import threading

import bpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "colliders"
HEIGHT = 1.5
DOWN = [1, 0, 0, 0, -1, 0, 0, 0, -1]
UP = [1, 0, 0, 0, 1, 0, 0, 0, 1]
BALL_HIP = {"type": "swing-twist", "swing": [75, 90], "twist": [-45, 45]}
SPINE = {"type": "swing-twist", "swing": [40, 25], "twist": [-5, 5]}
KNEE = {"type": "hinge", "range": [0, 140]}


def box(limit):
    if limit["type"] == "hinge":
        return {"x": list(limit["range"]), "y": [0, 0], "z": [0, 0]}
    return {"x": [-limit["swing"][0], limit["swing"][0]], "y": list(limit["twist"]), "z": [-limit["swing"][1], limit["swing"][1]]}


def joint(joint_id, parent, anchor, frame, limit):
    return {"id": joint_id, "parent": parent, "child": joint_id, "anchor": anchor, "frame": frame, "box": box(limit), "limit": limit}


SPEC = {
    "heightM": HEIGHT,
    "bodies": [
        {"id": "hips", "head": [0, 0.95, 0], "tail": [0, 1.1, 0], "radius": 0.07, "mass": 10},
        {"id": "spine", "head": [0, 1.1, 0], "tail": [0, 1.5, 0], "radius": 0.1, "mass": 25},
        {"id": "hip.l", "head": [0.1, 0.92, 0], "tail": [0.1, 0.5, 0], "radius": 0.06, "mass": 9},
        {"id": "hip.r", "head": [-0.1, 0.92, 0], "tail": [-0.1, 0.5, 0], "radius": 0.06, "mass": 9},
        {"id": "knee.l", "head": [0.1, 0.5, 0], "tail": [0.1, 0.05, 0], "radius": 0.05, "mass": 4},
        {"id": "knee.r", "head": [-0.1, 0.5, 0], "tail": [-0.1, 0.05, 0], "radius": 0.05, "mass": 4},
    ],
    "joints": [
        joint("spine", "hips", [0, 1.1, 0], UP, SPINE),
        joint("hip.l", "hips", [0.1, 0.92, 0], DOWN, BALL_HIP),
        joint("hip.r", "hips", [-0.1, 0.92, 0], DOWN, BALL_HIP),
        joint("knee.l", "hip.l", [0.1, 0.5, 0], DOWN, KNEE),
        joint("knee.r", "hip.r", [-0.1, 0.5, 0], DOWN, KNEE),
    ],
    "filters": [["spine", "hip.l"]],
    "test": {
        "seconds": 5, "fps": 60, "substeps": 10, "iterations": 40, "settleSpeed": 0.1, "clearance": 0.005,
        "friction": 0.65, "restitution": 0.02, "linearDamping": 0.12, "angularDamping": 0.32, "margin": 0.001,
    },
}


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def verify_colliders_stage(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)

    from pipeline.colliders_stage import build_ragdoll

    # ---- refusals
    fat = json.loads(json.dumps(SPEC))
    fat["bodies"][0]["radius"] = 0.2
    orphan = json.loads(json.dumps(SPEC))
    orphan["joints"][0]["parent"] = "nobody"
    for name, broken in (("fat.json", fat), ("orphan.json", orphan)):
        (uploads / name).write_text(json.dumps(broken), encoding="utf-8")
    context = JobContext(workspace, _FakeJob("verify-refuse"), _FakeStore())
    for spec in ({"ragdoll": "fat.json"}, {"ragdoll": "orphan.json"}, {"ragdoll": "../escape.json"}):
        try:
            build_ragdoll(context, {"spec": spec, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError(f"a broken spec must be refused: {spec}")

    # ---- the drop
    (uploads / "ragdoll.json").write_text(json.dumps(SPEC), encoding="utf-8")
    context = JobContext(workspace, _FakeJob("verify-drop"), _FakeStore())
    result = build_ragdoll(context, {"spec": {"ragdoll": "ragdoll.json"}, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    assert result["bodies"] == 6 and result["joints"] == 5 and result["filters"] == 1, result
    assert result["finite"] is True, result
    assert result["settled"] is True and result["settleS"] <= 3, result
    assert result["maxSpeed"] <= 2 * math.sqrt(2 * 9.81 * HEIGHT), result
    assert result["maxPenetration"] <= 0.02 * HEIGHT, result
    assert sorted(result["clamped"]) == ["hip.l", "hip.r"], result
    assert abs(result["massKg"] - 61) < 1e-9, result
    blend = workspace / result["blend"]
    assert blend.is_file() and blend.stat().st_size > 0
    assert {Path(item["name"]).name for item in result["files"]} == {"ragdoll.blend"}

    # the scene the tool left: stored limits on the joints, the knee's range negated and reversed on Bullet's X
    knee = bpy.data.objects["Joint.knee.l"]
    assert json.loads(knee["aistudio_limit"]) == KNEE
    constraint = knee.rigid_body_constraint
    assert constraint.type == "GENERIC" and constraint.object1.name == "Body.hip.l" and constraint.object2.name == "Body.knee.l"
    assert abs(math.degrees(constraint.limit_ang_x_lower) + 140) < 1e-4 and abs(math.degrees(constraint.limit_ang_x_upper)) < 1e-4
    assert constraint.limit_ang_y_lower == constraint.limit_ang_y_upper == 0
    hip = bpy.data.objects["Joint.hip.l"].rigid_body_constraint
    assert abs(math.degrees(hip.limit_ang_y_upper) - 89) < 1e-4, "the middle axis is clamped short of 90 degrees"
    assert sum(1 for obj in bpy.data.objects if obj.get("collision_exclusion")) == 1

    return {"status": "passed", "settleS": result["settleS"], "maxSpeed": result["maxSpeed"], "maxPenetration": result["maxPenetration"]}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_colliders_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
