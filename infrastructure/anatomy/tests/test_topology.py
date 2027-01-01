"""The `topology` op on a capsule person with landmarks: every designed loop exists and is a closed edge loop of the quad mesh,
quads at least 0.95 of the faces, UDIM tiles by region, the files written. The designed loops alone: a finger gets one section
per joint, crossing loops are shrunk (with their twin) or dropped, a missing landmark skips its set with a log line. The QuadWild
and Instant Meshes rungs are forced off, so the isotropic rung always runs."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("pymeshlab")
pytest.importorskip("open3d")
pytest.importorskip("xatlas")
trimesh = pytest.importorskip("trimesh")
measure = pytest.importorskip("skimage.measure")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import remesh, topology  # noqa: E402
from anatomy.plan import loops  # noqa: E402

VOXEL = 7.0
SMOOTH = 15.0
HEAD = np.array([0.0, 1620.0, 0.0])
HEAD_R = 100.0

# (a, b, radius) mm, character frame: +Y up, +Z front, the person's left at +X
CAPSULES = [
    ((0, 950, 0), (0, 1400, 0), 150),  # torso
    ((0, 1380, 0), (0, 1540, 0), 55),  # neck
    ((0, 1620, 0), (0, 1620, 0), HEAD_R),  # head
]
JOINTS = {
    "c7_t1": (0, 1420, 0), "c4_c5": (0, 1470, 0), "atlanto_occipital": (0, 1560, 0),
    "lumbosacral": (0, 980, 0), "l2_l3": (0, 1080, 0), "t12_l1": (0, 1150, 0),
}
for sign, side in ((1, "L"), (-1, "R")):
    gh, el, wr, hd = (190 * sign, 1360, 0), (330 * sign, 1110, 0), (420 * sign, 860, 0), (455 * sign, 740, 0)
    hip, kn, an, toe = (95 * sign, 920, 0), (105 * sign, 500, 0), (112 * sign, 90, 0), (115 * sign, 40, 160)
    CAPSULES += [(gh, el, 45), (el, wr, 38), (wr, hd, 30), (hip, kn, 72), (kn, an, 52), ((112 * sign, 60, 0), toe, 38)]
    JOINTS.update({f"glenohumeral_{side}": gh, f"humeroulnar_{side}": el, f"wrist_{side}": wr,
                   f"hip_{side}": hip, f"knee_{side}": kn, f"ankle_{side}": an})


def on_head(az: float, el: float) -> np.ndarray:
    a, e = math.radians(az), math.radians(el)
    return HEAD + HEAD_R * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])


def on_pelvis(y: float, z: float) -> np.ndarray:
    d = np.array([0.0, y, z])
    return np.array([0.0, 950.0, 0.0]) + 150.0 * d / np.linalg.norm(d)


def landmarks() -> dict:
    points = {f"joint:{k}": np.asarray(v, float) for k, v in JOINTS.items()}
    for side, sign in (("L", 1), ("R", -1)):
        points[f"eye_inner_{side}"] = on_head(9 * sign, 5)
        points[f"eye_outer_{side}"] = on_head(26 * sign, 5)
        points[f"nostril_{side}"] = on_head(7 * sign, -12)
        points[f"mouth_corner_{side}"] = on_head(14 * sign, -28)
        points[f"ear_{side}"] = on_head(90 * sign, 0)
        points[f"nipple_{side}"] = np.array([95.0 * sign, 1250.0, math.sqrt(150 ** 2 - 95 ** 2)])
    points.update({"lip_upper": on_head(0, -24), "lip_lower": on_head(0, -32), "navel": np.array([0.0, 1050.0, 150.0]),
                   "clitoris": on_pelvis(-0.8, 0.6), "urethra": on_pelvis(-0.88, 0.47), "introitus": on_pelvis(-0.94, 0.34),
                   "anus": on_pelvis(-0.95, -0.31)})
    return points


def person() -> tuple[np.ndarray, np.ndarray]:
    """The capsules' smooth union (log-sum-exp, SMOOTH mm) extracted at VOXEL mm."""
    lo, hi = np.array([-530.0, -20.0, -190.0]), np.array([530.0, 1745.0, 235.0])
    axes = [np.arange(lo[k], hi[k] + VOXEL, VOXEL) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    acc = np.zeros(len(grid))
    for a, b, r in CAPSULES:
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        t = np.clip((grid - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(grid - (a + t[:, None] * ab), axis=1) - r
        acc += np.exp(-np.clip(d, -400, 400) / SMOOTH)
    sdf = (-SMOOTH * np.log(np.maximum(acc, 1e-300))).reshape([len(x) for x in axes])
    V, F, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(VOXEL,) * 3)
    return V + lo, F.astype(np.int64)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("topology")
    V, F = person()
    save_glb(folder / "detail.glb", V / 1000, F)
    points = landmarks()
    (folder / "landmarks.json").write_text(json.dumps({"schema": "aistudio.landmarks/1",
                                                       "points": {k: (v / 1000).tolist() for k, v in points.items()}}))
    (folder / "skeleton.json").write_text(json.dumps({"joints": {k: {} for k in JOINTS}}))
    states = []
    job = Job("t", "topology", {"mesh": "detail.glb", "landmarks": "landmarks.json", "skeleton": "skeleton.json",
                                "targetFaces": 40000, "lods": [40000, 10000, 2000]},
              ["detail.glb", "landmarks.json", "skeleton.json"], folder, publish=states.append)
    saved = remesh.binary
    remesh.binary = lambda name: None
    try:
        result = topology.run(job)
    finally:
        remesh.binary = saved
    return result, folder, states


EXPECTED = ["eye_L.lid", "eye_R.lid", "mouth.lip_line", "nostril_L", "nostril_R", "ear_L.rim", "ear_R.rim", "nipple_L", "nipple_R",
            "navel", "introitus", "labia_minora", "anus", "neck.1", "waist.1",
            *[f"{g}_{s}.{k}" for s in "LR" for g, k in (("shoulder", 1), ("elbow", 1), ("wrist", 2), ("hip", 1), ("knee", 1),
                                                         ("ankle", 2))]]


def test_every_designed_loop_exists_and_is_closed(built):
    result, folder, _ = built
    ids = [x["id"] for x in result["loops"]]
    assert set(EXPECTED) <= set(ids)
    assert all(x["closed"] for x in result["loops"]), [x["id"] for x in result["loops"] if not x["closed"]]
    assert all(x["lengthMm"] > 0 for x in result["loops"])
    doc = json.loads((folder / "loops.json").read_text())
    assert doc["schema"] == "aistudio.loops/1" and [x["id"] for x in doc["loops"]] == ids
    assert all(len(x["points"]) >= loops.MIN_POINTS for x in doc["loops"])


def test_quads_tiles_and_files(built):
    result, folder, states = built
    assert result["quadShare"] >= 0.95
    assert {1001, 1002, 1003, 1004, 1005} <= set(result["tiles"]) and max(result["tiles"]) <= 1010
    assert result["lods"][0] == result["faces"] and all(b < a for a, b in zip(result["lods"], result["lods"][1:]))
    for name in ("body.glb", "uv.png", "loops.json", "lod0.glb", "lod1.glb", "lod2.glb", "regions.npz", "keypoints.json"):
        assert (folder / name).is_file()
    v, f = load_mesh(folder / "body.glb")
    assert len(f) == 2 * result["faces"] - round(result["faces"] * (1 - result["quadShare"]))
    assert np.ptp(v[:, 1]) == pytest.approx(1.72, abs=0.02)  # metres
    last = states[-1]
    numbers = {(n["id"], n["on"]): n["value"] for n in last["numbers"]}
    assert numbers[("quadShare", None)] == pytest.approx(result["quadShare"])
    assert numbers[("loopsClosed", None)] == len(result["loops"])
    assert any(p["name"] == "uv.png" and p["kind"] == "uv" for p in last["pictures"])


def test_udim_layout_matches_the_tiles(built):
    from pygltflib import GLTF2

    _, folder, _ = built
    gltf = GLTF2().load_binary(str(folder / "body.glb"))
    blob = gltf.binary_blob()
    prim = gltf.meshes[0].primitives
    acc = gltf.accessors[prim[0].attributes.TEXCOORD_0]
    view = gltf.bufferViews[acc.bufferView]
    uv = np.frombuffer(blob, "<f4", acc.count * 2, view.byteOffset).reshape(-1, 2)
    for p in prim:
        tile = gltf.materials[p.material].extras["udim"]
        ia = gltf.accessors[p.indices]
        idx = np.frombuffer(blob, "<u4", ia.count, gltf.bufferViews[ia.bufferView].byteOffset)
        got = 1001 + np.floor(uv[idx, 0]).astype(int) + 10 * np.floor(1 - uv[idx, 1]).astype(int)
        assert np.all(got == tile)


def finger() -> tuple[np.ndarray, np.ndarray, dict]:
    """A 100 mm finger of radius 9 along +X, its joints 25 mm apart."""
    mesh = trimesh.creation.capsule(height=100.0, radius=9.0, count=[48, 48])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    points = {f"joint:{j}_L": np.array([x, 0.0, 0.0]) for j, x in (("mcp2", -25.0), ("pip2", 0.0), ("dip2", 25.0))}
    return np.asarray(mesh.vertices), np.asarray(mesh.faces), points


def test_a_finger_gets_a_section_at_every_joint():
    V, F, points = finger()
    lines = []
    out = loops.design(V, F, points, {"mcp2_L", "pip2_L", "dip2_L"}, lambda p: 1.5, lines.append)
    by_id = {x.id: x for x in out}
    assert set(by_id) == {"mcp2_L", "pip2_L", "dip2_L"}
    for jid, x in by_id.items():
        assert x.region == "finger"
        assert x.length == pytest.approx(2 * math.pi * 9.0, rel=0.03)
        assert np.abs(x.points[:, 0] - points[f"joint:{jid}"][0]).max() < 1e-6
    assert any("eye_L: no landmark" in line for line in lines)


def circle(radius: float, z: float = 0.0, x: float = 0.0) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    return np.stack([x + radius * np.cos(t), radius * np.sin(t), np.full(64, z)], 1)


def test_crossing_loops_are_shrunk_with_their_twin_or_dropped():
    log = []
    same = [loops.Loop("a.0", "eye", "a", "ring", circle(10), 10), loops.Loop("a.1", "eye", "a", "ring", circle(10.5), 10.5)]
    kept = loops.resolve(same, lambda p: 1.0, log.append)
    assert [x.id for x in kept] == ["a.0"] and any("a.1" in line and "dropped" in line for line in log)

    def ring(radius, x=0.0):
        return lambda scale: circle(radius * scale, x=x)

    others = [loops.Loop("ring_L", "eye", "eye_L", "ring", circle(10, x=0), 10, ring(10)),
              loops.Loop("ring_R", "eye", "eye_R", "ring", circle(10, x=-40), 10, ring(10, x=-40)),
              loops.Loop("big", "ear", "ear", "ring", circle(20, x=25), 20, ring(20, x=25))]
    log.clear()
    kept = loops.resolve(others, lambda p: 1.0, log.append)
    assert {x.id for x in kept} == {"ring_L", "ring_R", "big"}
    big = next(x for x in kept if x.id == "big")
    assert big.scale < 1 and np.linalg.norm(big.points[:, :2] - [25, 0], axis=1).max() < 15 - 1.0
    sections = [loops.Loop("s0", "knee", "knee_L", "section", circle(10), 10), loops.Loop("s1", "hip", "hip_L", "section", circle(10.2), 10.2)]
    assert [x.id for x in loops.resolve(sections, lambda p: 1.0, log.append)] == ["s0"]


def test_a_one_size_mesh_cannot_hold_a_density_boost():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=100.0)
    v, polys = np.asarray(sphere.vertices), remesh.pad(np.asarray(sphere.faces))
    e = remesh.median_edge(v, polys)
    boost = [{"point": v[0].tolist(), "radius": 50.0, "scale": 3.0}]
    assert "density asks" in topology.too_coarse(v, polys, boost, lambda p: e / 3.0)
    assert topology.too_coarse(v, polys, boost, lambda p: e) is None
    assert topology.too_coarse(v, polys, [], lambda p: e / 3.0) is None


def test_hair_regions_follow_the_hairline_the_ears_and_the_mons():
    ears = {"ear_L": [75.0, 1600.0, 0.0], "ear_R": [-75.0, 1600.0, 0.0]}
    face = {f"face_{k}": [0.0, 1620.0, 90.0] for k in range(17, 27)}
    face.update({"face_33": [0.0, 1560.0, 100.0], "face_8": [0.0, 1500.0, 85.0]})
    eyes = {"eye_inner_L": [15.0, 1600.0, 90.0], "eye_outer_L": [45.0, 1600.0, 85.0],
            "eye_inner_R": [-15.0, 1600.0, 90.0], "eye_outer_R": [-45.0, 1600.0, 85.0]}
    points = {k: np.asarray(v, np.float64) for k, v in {**ears, **face, **eyes, "pubic_symphysis": [0.0, 900.0, 60.0]}.items()}
    v = np.array([
        [0.0, 1700.0, 0.0],     # crown: scalp
        [0.0, 1650.0, 95.0],    # forehead below the hairline: face
        [0.0, 1570.0, -90.0],   # nape above its hairline: scalp
        [0.0, 1540.0, -90.0],   # below the nape's hairline: skin
        [80.0, 1610.0, 0.0],    # by the ear: skin
        [0.0, 920.0, 80.0],     # the mons: pubic
        [0.0, 920.0, 40.0],     # behind the pubic symphysis: skin
        [0.0, 1200.0, 0.0],     # the chest: skin
        [0.0, 1580.0, 110.0],   # the nose tip (the face's front)
        [0.0, 1640.0, -100.0],  # the back of the head
    ])
    labels = topology.hair_regions(v, points)
    names = [topology.HAIR_REGIONS[k] for k in labels]
    assert names[:8] == ["scalp", "face", "scalp", "skin", "skin", "pubic", "skin", "skin"]
    # without the face's landmarks no head region is placed
    assert set(topology.hair_regions(v, {"pubic_symphysis": points["pubic_symphysis"]})[:5]) == {0}


def test_keypoints_are_the_whole_body_points_in_order():
    doc = topology.keypoints_doc({"nose": np.array([0.0, 1.0, 2.0]), "face_8": np.array([3.0, 4.0, 5.0])})
    assert len(doc["points"]) == 133
    assert doc["points"][0] == {"mm": [0.0, 1.0, 2.0]} and doc["points"][23 + 8] == {"mm": [3.0, 4.0, 5.0]}
    assert doc["points"][1] == {}

