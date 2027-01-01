"""View copies of a layers GLB (anatomy/plan/decimate.py): the budget is split by area within each mesh's floor and size, a
view GLB keeps every mesh with its name, layer and extras, meets the budget and keeps the scene extras."""

import numpy as np

from anatomy.plan import decimate, export


def sphere(n: int, radius: float, centre=(0.0, 0.0, 0.0)):
    """A UV sphere in mm with about 2 n² triangles."""
    lat = np.linspace(0, np.pi, n + 1)[1:-1]
    lon = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    V = [[0, 0, radius], [0, 0, -radius]]
    for a in lat:
        for b in lon:
            V.append([radius * np.sin(a) * np.cos(b), radius * np.sin(a) * np.sin(b), radius * np.cos(a)])
    V = np.array(V) + np.array(centre)
    F = []
    m = 2 * n
    ring = lambda i, j: 2 + i * m + j % m
    for j in range(m):
        F.append([0, ring(0, j), ring(0, j + 1)])
        F.append([1, ring(n - 2, j + 1), ring(n - 2, j)])
    for i in range(n - 2):
        for j in range(m):
            F.append([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)])
            F.append([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)])
    return V, np.array(F, np.int64)


def test_allocate_within_budget_floor_and_size():
    counts = [100_000, 100_000, 50, 400_000]
    out = decimate.allocate([4.0, 1.0, 1.0, 1.0], counts, 100_000, floor=300)
    assert sum(out) <= 100_000
    assert out[2] == 50
    assert all(300 <= o <= c for o, c in zip(out, counts) if c >= 300)
    assert out[0] > out[1]


def test_allocate_leaves_a_small_file_alone():
    assert decimate.allocate([1.0, 2.0], [10, 20], 1000) == [10, 20]


def test_view_glb_keeps_every_mesh_and_meets_the_budget(tmp_path):
    big, small = sphere(60, 100.0), sphere(8, 20.0, (300.0, 0, 0))
    meshes = [
        {"name": "muscle:big", "vertices_mm": big[0], "faces": big[1], "layer": "muscle", "extras": {"part": "big"}},
        {"name": "bone_small", "vertices_mm": small[0], "faces": small[1], "layer": "bone", "extras": {"bone": "small"}},
    ]
    src, dst = tmp_path / "layers.glb", tmp_path / "layers.view.glb"
    export.write_glb(src, meshes, extras={"aistudioBody": {"schema": 1}})
    before, after = decimate.write_view_glb(src, dst, budget=3000, floor=100)
    assert before == len(big[1]) + len(small[1])
    assert after <= 3000
    out = {m["name"]: m for m in export.read_glb_meshes(dst)}
    assert set(out) == {"muscle:big", "bone_small"}
    assert out["muscle:big"]["extras"]["layer"] == "muscle" and out["muscle:big"]["extras"]["part"] == "big"
    assert out["bone_small"]["extras"]["bone"] == "small"
    assert len(out["bone_small"]["faces"]) >= min(100, len(small[1]))
    assert len(out["muscle:big"]["faces"]) < len(big[1])
    from anatomy.gltf_rig import load_gltf
    assert load_gltf(dst)[0].scenes[0].extras["aistudioBody"]["schema"] == 1
