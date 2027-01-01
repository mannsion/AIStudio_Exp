import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")
pytest.importorskip("trimesh")

from anatomy import flesh  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import tissue  # noqa: E402
from anatomy.tets import save_cage  # noqa: E402

"""Active tissue on a two-segment box limb along +x (an elbow at x = 0.08, hinge about +z, so the flexor side is +y): a pinned
bone core, muscle around it and fat outside. Driving the flexor alone bulges the +y side outward and keeps every region's
volume; more effort bulges more; the sweep writes modes that rebuild the bent limb."""

LENGTH = 0.16
HALF = 0.03
BONES = [
    {"id": "upper", "parent": None,"head": [0, 0, 0], "tail": [LENGTH / 2, 0, 0], "radius": 0.01},
    {"id": "lower", "parent": "upper", "head": [LENGTH / 2, 0, 0], "tail": [LENGTH, 0, 0], "radius": 0.01},
]
ELBOW = {"id": "lower", "kind": "hinge", "axis": [0, 0, 1], "range": [0, 0], "compartments": 2}


def box_cage(cells=(8, 6, 6), low=(0.0, -HALF, -HALF), high=(LENGTH, HALF, HALF)):
    axes = [np.linspace(lo, hi, n + 1) for lo, hi, n in zip(low, high, cells)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    def index(i, j, k):
        return (i * (cells[1] + 1) + j) * (cells[2] + 1) + k

    tets = []
    for i in range(cells[0]):
        for j in range(cells[1]):
            for k in range(cells[2]):
                for order in permutations(range(3)):
                    corner = [0, 0, 0]
                    path = [index(i, j, k)]
                    for axis in order:
                        corner[axis] += 1
                        path.append(index(i + corner[0], j + corner[1], k + corner[2]))
                    tets.append(path)
    tets = np.array(tets, np.int64)
    e = vertices[tets[:, 1:]] - vertices[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return vertices, tets


def boundary(tets):
    """Outward boundary triangles of a positively oriented tet mesh."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    keys = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inverse.ravel()] == 1]


def write_limb(folder):
    vertices, tets = box_cage()
    radial = np.abs(vertices[:, 1:]).max(axis=1)
    pinned = np.where(radial <= 0.01 + 1e-9, np.where(vertices[:, 0] <= LENGTH / 2 + 1e-9, 0, 1), -1)
    centre = vertices[tets].mean(axis=1)
    depth = np.abs(centre[:, 1:]).max(axis=1)
    region = np.where(depth < 0.01, 2, np.where(depth < 0.02, 1, 0)).astype(np.uint8)
    faces = boundary(tets)
    used, local = np.unique(faces, return_inverse=True)
    owner = np.full(len(vertices), -1)
    corner = np.full(len(vertices), -1)
    for slot in range(4):
        owner[tets[:, slot]] = np.arange(len(tets))
        corner[tets[:, slot]] = slot
    embed_bary = np.zeros((len(used), 4))
    embed_bary[np.arange(len(used)), corner[used]] = 1.0
    save_cage(folder / "cage.npz", {
        "vertices": vertices, "tets": tets, "tetBone": (centre[:, 0] > LENGTH / 2).astype(np.int32), "tetRegion": region,
        "pinnedBone": pinned.astype(np.int32), "embedTet": owner[used], "embedBary": embed_bary,
        "boneCapsules": np.array([b["head"] + b["tail"] + [0.01] for b in BONES], np.float64),
        "boneIds": np.array([b["id"] for b in BONES]),
    })
    save_glb(folder / "surface.glb", vertices[used], local.reshape(-1, 3))
    return vertices[used]


def run(folder, **params):
    params = {"bones": BONES, "joints": [ELBOW], "sigmaMaxPa": 3e3, "iterations": 400, **params}
    progress = []
    job = Job("j", "tissue", params, ["cage.npz", "surface.glb"], folder,
              report=lambda stage, value, maximum: progress.append(stage))
    result = tissue.run(job)
    assert progress[-1] == "done"
    return job, result


def states(folder, joint, surface):
    modes = np.fromfile(folder / f"{joint['id']}.modes.f32", dtype="<f4")
    mean = np.fromfile(folder / f"{joint['id']}.mean.f32", dtype="<f4").reshape(len(surface), 3)
    coeff = np.fromfile(folder / f"{joint['id']}.coeff.f32", dtype="<f4").reshape(joint["states"], joint["k"])
    modes = modes.reshape(joint["k"], len(surface), 3)
    return surface + mean + np.einsum("sk,kva->sva", coeff, modes)


def test_flexor_bulges_its_side_and_keeps_volume(tmp_path):
    surface = write_limb(tmp_path)
    job, result = run(tmp_path, angles=1)
    assert job.outputs == ["lower.modes.f32", "lower.mean.f32", "lower.coeff.f32"]
    (joint,) = result["joints"]
    assert joint["states"] == 5 and 1 <= joint["k"] <= 5 and joint["variance"] >= 0.99
    assert 0.98 <= joint["volumeRatio"]["min"] <= joint["volumeRatio"]["max"] <= 1.02
    for region in result["regions"].values():
        assert 0.98 <= region["volumeRatio"]["min"] <= region["volumeRatio"]["max"] <= 1.02
    assert joint["bulge"]["active"] > 0
    assert joint["monotonicSignChanges"] == 0
    assert joint["relaxedFlexed"] > 0
    # From the written modes: the flexor (states 1, 2) lifts the +y belly, a = 1 more than a = 0.5, and moves the −y belly less.
    rebuilt = states(tmp_path, joint, surface)
    belly = (np.abs(surface[:, 0] - LENGTH / 4) < 0.02) | (np.abs(surface[:, 0] - 3 * LENGTH / 4) < 0.02)
    top = belly & np.isclose(surface[:, 1], HALF)
    bottom = belly & np.isclose(surface[:, 1], -HALF)
    lift = [float((rebuilt[s, top, 1] - rebuilt[0, top, 1]).mean()) for s in (1, 2)]
    assert 0 < lift[0] < lift[1]
    drop = float(np.abs(rebuilt[2, bottom, 1] - rebuilt[0, bottom, 1]).mean())
    assert drop < lift[1]


def test_sweep_rebuilds_the_bent_limb(tmp_path):
    surface = write_limb(tmp_path)
    _, result = run(tmp_path, angles=3, joints=[{**ELBOW, "range": [0, 20]}], stiffness={"fat": 2.0})
    (joint,) = result["joints"]
    assert joint["states"] == 15 and joint["variance"] >= 0.99
    rebuilt = states(tmp_path, joint, surface)
    tip = np.isclose(surface[:, 0], LENGTH) & (np.abs(surface[:, 1:]).max(axis=1) < 0.011)
    turn = np.radians(20)
    expected_y = (LENGTH / 2) * np.sin(turn)
    # State 10 is the last angle's rest state: the core of the far end has swung up by the hinge.
    assert rebuilt[10, tip, 1].mean() == pytest.approx(expected_y, rel=0.1)
    assert rebuilt[0, tip, 1].mean() == pytest.approx(0, abs=2e-3)


def test_fat_fraction_relabels_the_shell(tmp_path):
    write_limb(tmp_path)
    _, result = run(tmp_path, angles=1, fatFraction=0.3)
    fat = result["regions"]["fat"]
    assert fat["share"] == pytest.approx(tissue.SHELL_SHARE * 0.3, abs=0.02)
    assert result["regions"]["deep"]["tets"] > 0


def test_helpers():
    mean, modes, coeff, variance = tissue.principal_modes(np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]))
    assert len(modes) == 1 and variance == pytest.approx(1.0)
    np.testing.assert_allclose(mean + coeff @ modes, [[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]], atol=1e-12)
    assert tissue.sign_changes([0, 1, 2]) == 0 and tissue.sign_changes([0, 1, 0.5]) == 1
    dirs = tissue.directions([np.array([0.0, 0.0, 1.0])], np.array([1.0, 0.0, 0.0]), (0, 120))
    np.testing.assert_allclose(dirs, [[0, 1, 0], [0, -1, 0]])
    np.testing.assert_allclose(tissue.directions([np.array([0.0, 0.0, 1.0])], np.array([1.0, 0.0, 0.0]), (-120, 0))[0],
                               [0, -1, 0])
    with pytest.raises(ValueError, match="along its bone"):
        tissue.directions([np.array([1.0, 0.0, 0.0])], np.array([1.0, 0.0, 0.0]), (0, 90))


def test_segment_masses():
    # One right tet of unit legs at density 1 and a capsule of no radius: m = 1/6, centroid 1/4, inertia about it 1/80 and 1/480.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float64)
    one = tissue.segment_masses(vertices, np.array([[0, 1, 2, 3]]), np.array([0]), np.array([1.0]),
                                np.array([[0, 0, 0, 0, 1, 0, 0.0]]), ["b"])["b"]
    assert one["mass"] == pytest.approx(1 / 6)
    np.testing.assert_allclose(one["centre"], [0.25] * 3)
    inertia = np.reshape(one["inertia"], (3, 3))
    np.testing.assert_allclose(np.diag(inertia), [1 / 80] * 3, rtol=1e-12)
    np.testing.assert_allclose(inertia[0, 1], 1 / 480, rtol=1e-12)
    # A capsule alone: a cylinder and a sphere of bone density, centred on the segment.
    r, length = 0.02, 0.3
    alone = tissue.segment_masses(vertices, np.zeros((0, 4), np.int64), np.zeros(0, np.int64), np.zeros(0),
                                  np.array([[0, 0, 0, 0, length, 0, r]]), ["b"])["b"]
    assert alone["mass"] == pytest.approx(tissue.BONE_DENSITY * np.pi * r * r * (length + 4 / 3 * r))
    np.testing.assert_allclose(alone["centre"], [0, length / 2, 0])
    inertia = np.reshape(alone["inertia"], (3, 3))
    assert inertia[1, 1] < inertia[0, 0] == pytest.approx(inertia[2, 2])


def test_segments_weigh_the_limb(tmp_path):
    write_limb(tmp_path)
    _, result = run(tmp_path, angles=1)
    vertices, tets = box_cage()
    centre = vertices[tets].mean(axis=1)
    depth = np.abs(centre[:, 1:]).max(axis=1)
    _, density = flesh.tet_materials(np.where(depth < 0.01, 2, np.where(depth < 0.02, 1, 0)))
    volume = np.abs(np.linalg.det(vertices[tets][:, 1:] - vertices[tets][:, :1])) / 6
    capsules = 2 * tissue.BONE_DENSITY * np.pi * 0.01 ** 2 * (LENGTH / 2 + 4 / 3 * 0.01)
    segments = result["segments"]
    assert set(segments) == {"upper", "lower"}
    assert sum(s["mass"] for s in segments.values()) == pytest.approx(float((volume * density).sum()) + capsules)
    assert 0 < segments["upper"]["centre"][0] < LENGTH / 2 < segments["lower"]["centre"][0] < LENGTH
    for s in segments.values():
        inertia = np.reshape(s["inertia"], (3, 3))
        np.testing.assert_allclose(inertia, inertia.T, atol=1e-15)
        assert np.linalg.eigvalsh(inertia).min() > 0


def test_rejects_a_root_joint(tmp_path):
    write_limb(tmp_path)
    with pytest.raises(ValueError, match="root bone"):
        run(tmp_path, joints=[{**ELBOW, "id": "upper"}])
