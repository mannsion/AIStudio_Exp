import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("pymeshlab")
pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import repair  # noqa: E402

"""The repair op on a sphere with a hole and a stray box beside it: the hole is closed, the stray piece is measured and dropped
(or kept with `keep: 'all'`), and what is written is a closed manifold of about the sphere's volume."""

RADIUS = 0.5


def holed_sphere_and_stray():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    # The hole: two faces that share an edge, so the boundary is a quad.
    first = 0
    neighbour = next(int(b) for a, b in sphere.face_adjacency if int(a) == first)
    keep = np.ones(len(sphere.faces), bool)
    keep[[first, neighbour]] = False
    v1, f1 = np.asarray(sphere.vertices), np.asarray(sphere.faces)[keep]
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    v2 = np.asarray(box.vertices) + [2.0, 0.0, 0.0]
    f2 = np.asarray(box.faces) + len(v1)
    return np.concatenate([v1, v2]), np.concatenate([f1, f2])


def run_on(tmp_path, params):
    vertices, faces = holed_sphere_and_stray()
    assert not trimesh.Trimesh(vertices, faces, process=True).is_watertight
    save_glb(tmp_path / "raw.glb", vertices, faces)
    progress = []
    job = Job("j", "repair", params, ["raw.glb"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    return repair.run(job), job, progress


def test_closes_the_hole_and_drops_the_stray_piece(tmp_path):
    result, job, progress = run_on(tmp_path, {})
    sphere_volume = 4 / 3 * np.pi * RADIUS ** 3
    assert result["watertight"] is True and result["components"] == 1 and result["dropped"] == 1
    assert len(result["pieces"]) == 2 and result["pieces"][0] > result["pieces"][1]
    assert abs(result["pieces"][1] - 0.001) < 1e-4
    assert abs(result["volume"] - sphere_volume) / sphere_volume < 0.05
    assert result["genus"] == 0
    assert job.outputs == ["repaired.glb"] and progress[-1] == "done"
    v, f = load_mesh(tmp_path / "repaired.glb")
    assert len(v) == result["vertices"] and len(f) == result["faces"]
    written = trimesh.Trimesh(v, f, process=True)
    assert written.is_watertight and written.bounds[1][0] < RADIUS + 1e-3


def test_keep_all_keeps_every_piece_closed(tmp_path):
    result, _, _ = run_on(tmp_path, {"keep": "all"})
    assert result["watertight"] is True and result["components"] == 2 and result["dropped"] == 0
    v, f = load_mesh(tmp_path / "repaired.glb")
    assert v[:, 0].max() > 1.9


def test_pieces_split_by_shared_edges():
    faces = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]])
    groups = repair.pieces(faces)
    assert [sorted(g.tolist()) for g in groups] == [[0, 1], [2]]


def test_rejects_an_unknown_keep(tmp_path):
    job = Job("j", "repair", {"keep": "some"}, ["raw.glb"], tmp_path)
    with pytest.raises(ValueError, match="keep"):
        repair.run(job)


def test_a_proxy_is_decimated_from_the_repaired_mesh(tmp_path):
    import trimesh
    sphere = trimesh.creation.icosphere(subdivisions=5)
    from anatomy.mesh import save_glb, load_mesh
    from anatomy.job import Job
    from anatomy.ops import repair
    save_glb(tmp_path / "in.glb", sphere.vertices, sphere.faces)
    job = Job(id="j", op="repair", params={"mesh": "in.glb", "proxyFaces": 2000}, inputs=["in.glb"], folder=tmp_path)
    result = repair.run(job)
    assert result["proxy"] is not None and result["proxy"]["faces"] <= 2200
    pv, pf = load_mesh(tmp_path / "proxy.glb")
    assert len(pf) == result["proxy"]["faces"] and len(pf) < len(sphere.faces)


def test_a_hole_left_open_is_closed_by_a_fan_from_its_centre():
    box = trimesh.creation.box(extents=[1, 1, 1])
    faces = np.asarray(box.faces)[2:]  # one side's two triangles gone: a square hole
    loops = repair.boundary_loops(faces)
    assert len(loops) == 1 and len(loops[0]) == 4
    v, f, closed = repair.close_loops(np.asarray(box.vertices, np.float64), faces)
    assert closed == 1 and len(v) == len(box.vertices) + 1 and len(f) == len(faces) + 4
    manifold = repair.as_manifold(v, f)
    assert manifold is not None and manifold.genus() == 0


def test_dense_marching_cubes_micro_tunnels_reconstruct_to_genus_zero(tmp_path):
    import manifold3d

    outer = manifold3d.Manifold.sphere(0.5, 220)
    # A hairline 2 mm micro-tunnel (like a marching-cubes fold artefact) giving genus 1 on a >20k-face mesh.
    pin = manifold3d.Manifold.cylinder(1.2, 0.001, 0.001, 12).translate([0.2, 0.0, -0.6])
    tunneled = outer - pin
    assert int(tunneled.genus()) == 1
    m = tunneled.to_mesh()
    v = np.asarray(m.vert_properties, np.float64)[:, :3]
    f = np.asarray(m.tri_verts, np.int64)
    save_glb(tmp_path / "dense.glb", v, f)
    job = Job("j", "repair", {"mesh": "dense.glb", "keep": "largest"}, ["dense.glb"], tmp_path)
    result = repair.run(job)
    assert result["watertight"] is True and result["genus"] == 0
    sphere_volume = 4 / 3 * np.pi * 0.5 ** 3
    assert abs(result["volume"] - sphere_volume) / sphere_volume < 0.02
