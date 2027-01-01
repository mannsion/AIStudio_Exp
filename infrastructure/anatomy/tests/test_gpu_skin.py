"""The skin simulation the correctives are fitted to (anatomy/plan/sim/gpu_skin.py): a cylinder limb over two bones bent 90° at
its elbow with the xpbd engine on the CPU keeps its volume within 2 % and no skin vertex enters a bone; the bind pose returns
body.glb exactly; the same pose twice gives the same skin; an engine that cannot run says why. Temporary folders only."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("pygltflib")
pytest.importorskip("igl")

from anatomy.math.chamfer import signed_distance  # noqa: E402
from anatomy.ops.repair import volume  # noqa: E402
from anatomy.plan.sim import gpu_skin  # noqa: E402

SKIN_R, BONE_R = 0.04, 0.012
HALF, BONE_IN, BONE_OUT = 0.18, 0.03, 0.15  # skin from -HALF to HALF along x; bones from ±BONE_IN to ±BONE_OUT
TETS = 6000


def tube(x0, x1, radius, segments, rings):
    """A closed cylinder along x (side rings plus a fan cap at each end), wound outward."""
    x = np.linspace(x0, x1, rings)
    a = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    side = np.stack([np.repeat(x[:, None], segments, 1), np.repeat(np.cos(a)[None] * radius, rings, 0),
                     np.repeat(np.sin(a)[None] * radius, rings, 0)], -1).reshape(-1, 3)
    V = np.concatenate([side, [[x0, 0.0, 0.0], [x1, 0.0, 0.0]]])
    first, last = len(side), len(side) + 1
    F = []
    for r in range(rings - 1):
        for s in range(segments):
            i, j = r * segments + s, r * segments + (s + 1) % segments
            F += [[i, j, i + segments], [j, j + segments, i + segments]]
    for s in range(segments):
        F.append([first, (s + 1) % segments, s])
        top = (rings - 1) * segments
        F.append([last, top + s, top + (s + 1) % segments])
    F = np.asarray(F, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        F = F[:, ::-1].copy()
    return V, F


def rz(degrees):
    t = np.radians(degrees)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def limb(tmp_path_factory):
    from anatomy.plan import export
    from anatomy.plan.body_glb import write_body_glb

    folder = tmp_path_factory.mktemp("limb")
    V, F = tube(-HALF, HALF, SKIN_R, 32, 37)
    t = np.clip((V[:, 0] + BONE_IN) / (2 * BONE_IN), 0.0, 1.0)
    share = t * t * (3 - 2 * t)  # the elbow's weight: 0 on the upper arm, 1 on the forearm, smooth across the gap
    bind = np.repeat(np.eye(4)[None], 2, axis=0)
    write_body_glb(folder / "body.glb", V * 1000.0, F, np.zeros((len(F), 3, 2)), np.full(len(F), 1001), ["root", "elbow"],
                   [-1, 0], bind, np.stack([1 - share, share], 1), np.tile([0, 1], (len(V), 1)), {})
    skeleton = {"schema": "aistudio.body-skeleton/1", "sex": "F",
                "bones": {"upper": {"frame": np.eye(4).tolist(), "joint": None},
                          "lower": {"frame": np.eye(4).tolist(), "joint": "elbow"}},
                "joints": {"elbow": {"center": [0.0, 0.0, 0.0], "frame": np.eye(4).tolist(), "type": "hinge",
                                     "parent": "upper", "child": "lower", "pose": {},
                                     "dofs": [{"name": "flexion", "axis": "Z", "sign": 1, "norm": {"both": [0, 150]}}]}}}
    (folder / "skeleton.json").write_text(json.dumps(skeleton))
    upper = tube(-BONE_OUT, -BONE_IN, BONE_R, 16, 9)
    lower = tube(BONE_IN, BONE_OUT, BONE_R, 16, 9)
    export.write_glb(folder / "layers.glb", [
        {"name": "upper", "vertices_mm": upper[0] * 1000.0, "faces": upper[1], "layer": "bone", "extras": {"bone": "upper"}},
        {"name": "lower", "vertices_mm": lower[0] * 1000.0, "faces": lower[1], "layer": "bone", "extras": {"bone": "lower"}},
    ])
    return {"body": folder / "body.glb", "skeleton": folder / "skeleton.json", "layers": folder / "layers.glb",
            "V": V, "F": F, "upper": upper, "lower": lower}


def run(limb, pose, engine="xpbd"):
    return gpu_skin.simulate(limb["body"], limb["skeleton"], limb["layers"], pose, engine, device=torch.device("cpu"),
                             target_tets=TETS)


def test_bent_limb_keeps_volume_and_stays_out_of_its_bones(limb):
    vertices, metrics = run(limb, {"elbow": {"flexion": 90.0}})
    V, F = limb["V"], limb["F"]
    assert vertices.shape == V.shape and np.isfinite(vertices).all()
    assert abs(volume(vertices, F) / volume(V, F) - 1.0) < 0.02
    assert abs(metrics["volumeChange"]) < 0.02
    assert metrics["steps"] == 12 and metrics["iterations"] >= 12 and metrics["tets"] > 0

    # no skin vertex inside either bone, the forearm's turned by the bend
    upper, lower = limb["upper"], limb["lower"]
    turned = lower[0] @ rz(90.0).T
    assert signed_distance(vertices, upper[0], upper[1]).min() > -1e-4
    assert signed_distance(vertices, turned, lower[1]).min() > -1e-4
    assert metrics["maxPenetrationMm"] < 0.1

    # the forearm went with its bone: its far end now points along +y
    end = np.abs(V[:, 0] - HALF) < 1e-9
    assert np.linalg.norm(vertices[end].mean(axis=0) - rz(90.0) @ np.array([HALF, 0.0, 0.0])) < 0.015
    # the upper arm's far end stayed
    start = np.abs(V[:, 0] + HALF) < 1e-9
    assert np.linalg.norm(vertices[start].mean(axis=0) - V[start].mean(axis=0)) < 0.005


def test_bind_pose_returns_the_body_and_a_pose_repeats_exactly(limb):
    rest, metrics = run(limb, {})
    assert np.allclose(rest, limb["V"], atol=1e-7)
    assert metrics["maxPenetrationMm"] == 0.0
    a, _ = run(limb, {"elbow": {"flexion": 30.0}})
    b, _ = run(limb, {"elbow": {"flexion": 30.0}})
    assert np.array_equal(a, b)


def test_engines_that_cannot_run_say_why(limb):
    with pytest.raises(ValueError, match="engine must be"):
        run(limb, {}, engine="bullet")
    with pytest.raises(ValueError, match="engine must be"):
        run(limb, {}, engine="warp")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="uipc"):
            run(limb, {}, engine="uipc")


def test_a_pose_on_an_unknown_dof_is_refused(limb):
    with pytest.raises(ValueError, match="elbow.twist"):
        run(limb, {"elbow": {"twist": 10.0}})


def test_muscle_map_keeps_volume_and_rides_its_bones():
    turn = np.eye(4)
    turn[:3, :3] = rz(60.0)
    origin, insertion = np.array([-0.1, 0.0, 0.0]), np.array([0.1, 0.0, 0.0])
    m = gpu_skin.muscle_map(origin, insertion, np.eye(4), turn)
    assert np.isclose(np.linalg.det(m[:3, :3]), 1.0)
    assert np.allclose(m[:3, :3] @ origin + m[:3, 3], origin)
    assert np.allclose(m[:3, :3] @ insertion + m[:3, 3], rz(60.0) @ insertion)
