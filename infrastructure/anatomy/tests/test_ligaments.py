"""Ligaments on a straight square 'arm' along X: a lattice block (|y|, |z| ≤ 0.1) split into Kuhn tets, the axis line pinned as
the deep band, the upper arm from x = −1 to 0 and the forearm from 0 to 1, the elbow a hinge about +Z that turns the forearm
toward +Y. Bending, a band on the side faces (z = ±0.1, along the hinge axis) changes length least, the inner face (+Y)
shortens and the outer face (−Y) lengthens; a shell path between patches on the inner side has a positive moment arm over the
whole range and one on the outer side a negative one. With the skin moved in to the inner layer and the patches on the outer one, a path
starting outside it is marked outside."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("open3d")
pytest.importorskip("scipy")
pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import ligaments  # noqa: E402
from anatomy.tets import save_cage  # noqa: E402

NX, NY = 41, 5
STEP = 0.05
BONES = [
    {"id": "upper", "parent": None, "head": [-1.0, 0.0, 0.0], "tail": [0.0, 0.0, 0.0], "radius": 0.1},
    {"id": "fore", "parent": "upper", "head": [0.0, 0.0, 0.0], "tail": [1.0, 0.0, 0.0], "radius": 0.1},
]
JOINTS = [{"id": "fore", "kind": "hinge", "axis": [0.0, 0.0, 1.0], "range": [0.0, 40.0]}]
EPS = 1e-6


def lattice():
    xs = np.linspace(-1.0, 1.0, NX)
    ys = (np.arange(NY) - NY // 2) * STEP
    idx = np.arange(NX * NY * NY).reshape(NX, NY, NY)
    grid = np.stack(np.meshgrid(xs, ys, ys, indexing="ij"), axis=-1).reshape(-1, 3)
    tets = []
    for i, j, k in itertools.product(range(NX - 1), range(NY - 1), range(NY - 1)):
        for perm in itertools.permutations(range(3)):
            p = np.array([i, j, k])
            corners = [idx[tuple(p)]]
            for a in perm:
                p = p.copy()
                p[a] += 1
                corners.append(idx[tuple(p)])
            tets.append(corners)
    return grid, np.asarray(tets, np.int64), idx


def block_surface(grid, idx, lo, hi):
    """The boundary of the block |y|, |z| ≤ its index range [lo, hi], quads split min corner to max corner (as the tets are)."""
    quads = []
    for i in (0, NX - 1):
        for j, k in itertools.product(range(lo, hi), range(lo, hi)):
            quads.append(([(i, j, k), (i, j + 1, k), (i, j + 1, k + 1), (i, j, k + 1)], [1.0 if i else -1.0, 0, 0]))
    for j in (lo, hi):
        for i, k in itertools.product(range(NX - 1), range(lo, hi)):
            quads.append(([(i, j, k), (i + 1, j, k), (i + 1, j, k + 1), (i, j, k + 1)], [0, 1.0 if j == hi else -1.0, 0]))
    for k in (lo, hi):
        for i, j in itertools.product(range(NX - 1), range(lo, hi)):
            quads.append(([(i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k)], [0, 0, 1.0 if k == hi else -1.0]))
    faces = []
    for corners, outward in quads:
        q = [idx[c] for c in corners]
        a, b, c = grid[q[0]], grid[q[1]], grid[q[2]]
        tris = [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        if np.cross(b - a, c - a) @ np.asarray(outward) < 0:
            tris = [t[::-1] for t in tris]
        faces += tris
    faces = np.asarray(faces, np.int64)
    used, remapped = np.unique(faces, return_inverse=True)
    return used, remapped.reshape(-1, 3)


def write_arm(folder, lo=0, hi=NY - 1, capsule=0.02):
    grid, tets, idx = lattice()
    used, faces = block_surface(grid, idx, lo, hi)
    home = {}
    for t, tet in enumerate(tets):
        for c, v in enumerate(tet):
            home.setdefault(int(v), (t, c))
    embed_tet = np.array([home[int(v)][0] for v in used], np.int64)
    embed_bary = np.zeros((len(used), 4))
    embed_bary[np.arange(len(used)), [home[int(v)][1] for v in used]] = 1.0
    axis = (np.abs(grid[:, 1]) < EPS) & (np.abs(grid[:, 2]) < EPS)
    pinned = np.where(axis, (grid[:, 0] >= 0).astype(np.int32), -1).astype(np.int32)
    centroids = grid[tets].mean(axis=1)
    save_cage(folder / ligaments.CAGE, {
        "vertices": grid, "tets": tets, "tetBone": (centroids[:, 0] >= 0).astype(np.int32),
        "tetRegion": np.ones(len(tets), np.uint8), "pinnedBone": pinned, "embedTet": embed_tet, "embedBary": embed_bary,
        "boneCapsules": np.array([[-1, 0, 0, 0, 0, 0, capsule], [0, 0, 0, 1, 0, 0, capsule]], np.float64),
        "boneIds": np.array(["upper", "fore"]),
    })
    save_glb(folder / ligaments.SURFACE, grid[used], faces)
    return grid[used]


def run(folder, **params):
    job = Job("l", ligaments.OP, {"bones": BONES, "joints": JOINTS, "patches": 8, **params}, [ligaments.SURFACE, ligaments.CAGE], folder)
    return ligaments.run(job)


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    folder = tmp_path_factory.mktemp("arm")
    skin = write_arm(folder)
    return skin, run(folder)


def test_bands_side_faces_hold_inner_shortens_outer_lengthens(arm):
    skin, result = arm
    assert result["joints"][0]["id"] == "fore" and len(result["joints"][0]["angles"]) == ligaments.SAMPLES
    side, inner, outer = [], [], []
    for band in result["bands"]:
        a, b = skin[band["from"]], skin[band["to"]]
        assert band["vertices"][0] == band["from"] and band["vertices"][-1] == band["to"]
        assert a[0] < 0 < b[0]
        if abs(abs(a[2]) - 0.1) < EPS and abs(abs(b[2]) - 0.1) < EPS and abs(a[1]) < 0.1 - EPS and abs(b[1]) < 0.1 - EPS:
            side.append(band)
        elif abs(a[1] - 0.1) < EPS and abs(b[1] - 0.1) < EPS and abs(a[2]) < 0.1 - EPS and abs(b[2]) < 0.1 - EPS:
            inner.append(band)
        elif abs(a[1] + 0.1) < EPS and abs(b[1] + 0.1) < EPS and abs(a[2]) < 0.1 - EPS and abs(b[2]) < 0.1 - EPS:
            outer.append(band)
    assert side and inner and outer
    assert max(b["lengthChange"] for b in side) < min(b["lengthChange"] for b in inner + outer)
    assert all(b["lengths"][-1] < b["lengths"][0] for b in inner)
    assert all(b["lengths"][-1] > b["lengths"][0] for b in outer)


def test_pairs_moment_arms_follow_the_side(arm):
    _, result = arm
    where = {p["id"]: np.asarray(p["position"]) for p in result["patches"]}
    assert {p["id"].split(":")[0] for p in result["patches"]} == {"upper", "fore"}
    assert sum(p["id"].startswith("upper:") for p in result["patches"]) == 8
    flexors = [p for p in result["pairs"] if where[p["from"]][1] > 0.02 and where[p["to"]][1] > 0.02]
    extensors = [p for p in result["pairs"] if where[p["from"]][1] < -0.02 and where[p["to"]][1] < -0.02]
    assert flexors and extensors
    assert all(min(p["momentArm"]) > 0 for p in flexors)
    assert all(max(p["momentArm"]) < 0 for p in extensors)
    for pair in result["pairs"]:
        assert len(pair["momentArm"]) == len(pair["lengths"]) == ligaments.SAMPLES
        assert pair["volume"] > 0 and 0 <= pair["fill"] <= 1 and 2 <= len(pair["path"]) <= ligaments.PATH_POINTS
    assert sum(p["inside"] for p in result["pairs"]) >= 0.9 * len(result["pairs"])


def test_a_path_outside_a_thin_skin_is_marked(tmp_path):
    # The skin moved in to the inner layer while the capsules reach the outer one: the patches snap to shell vertices outside it.
    write_arm(tmp_path, 1, NY - 2, capsule=0.09)
    result = run(tmp_path)
    assert result["pairs"] and not all(p["inside"] for p in result["pairs"])


def test_bad_params_are_refused(tmp_path):
    write_arm(tmp_path)
    with pytest.raises(ValueError, match="patches"):
        run(tmp_path, patches=9)
    with pytest.raises(ValueError, match="axis"):
        run(tmp_path, joints=[{"id": "fore", "kind": "hinge", "range": [0, 40]}])
    with pytest.raises(ValueError, match="parent"):
        run(tmp_path, joints=[{"id": "upper", "kind": "ball", "range": [0, 40]}])
    with pytest.raises(ValueError, match="other bones"):
        run(tmp_path, bones=[{**BONES[0], "id": "arm"}, {**BONES[1], "parent": "arm"}])
