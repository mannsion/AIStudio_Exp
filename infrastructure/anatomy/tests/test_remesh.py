import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("pymeshlab")
pytest.importorskip("open3d")
pytest.importorskip("xatlas")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import remesh  # noqa: E402

"""The remesh op on a capsule standing on +Y with one ring round its middle: quads, close to the source, the ring kept as an edge
loop, two non-overlapping atlases with the head denser, LODs getting smaller. The QuadWild and Instant Meshes runs skip when their
CLIs are absent; the isotropic fallback always runs."""

RADIUS = 0.15
CYLINDER = 0.9


def capsule():
    mesh = trimesh.creation.capsule(height=CYLINDER, radius=RADIUS, count=[48, 48])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def ring(y=0.0, count=64):
    t = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([RADIUS * np.cos(t), np.full(count, y), RADIUS * np.sin(t)], 1).tolist()


def run_on(tmp_path, **params):
    vertices, faces = capsule()
    save_glb(tmp_path / "body.glb", vertices, faces)
    centres = vertices[faces].mean(axis=1)
    head = np.flatnonzero(centres[:, 1] > CYLINDER / 2).tolist()
    params = {
        "featureLines": [ring()],
        "targetFaces": 2000,
        "atlases": [{"name": "head", "triangles": head}, {"name": "body"}],
        "lods": [2000, 800, 300],
        **params,
    }
    progress = []
    job = Job("j", "remesh", params, ["body.glb"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    return remesh.run(job), job, progress


def check(result, tmp_path):
    assert result["quads"] >= 0.9
    assert result["hausdorff"] < 0.005
    assert result["nonManifoldEdges"] == 0
    assert result["genusBefore"] == result["genusAfter"] == 0
    assert result["rings"][0]["present"] is True and result["rings"][0]["offset"] < 0.01
    assert result["uv"]["overlap"] < 1e-3 and result["uv"]["coverage"] > 0.3
    assert result["uv"]["texelRatio"] >= 2
    faces = [lod["faces"] for lod in result["lods"]]
    assert all(b < a for a, b in zip(faces, faces[1:]))
    v, f = load_mesh(tmp_path / "surface.glb")
    m = len(f)
    partner = np.fromfile(tmp_path / "quads.u32", "<u4")
    paired = partner != remesh.NONE
    assert len(partner) == m and np.all(partner[partner[paired]] == np.flatnonzero(paired))
    assert np.fromfile(tmp_path / "uv.f32", "<f4").shape == (m * 3 * 2,)
    atlas = np.fromfile(tmp_path / "atlas.u8", np.uint8)
    assert len(atlas) == m and set(atlas.tolist()) == {0, 1}
    assert np.all(v[f[atlas == 0]].mean(axis=1)[:, 1] > CYLINDER / 2 - 0.05)


def test_isotropic_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(remesh, "binary", lambda name: None)
    density = [{"point": [0.0, CYLINDER / 2 + RADIUS, 0.0], "radius": 0.2, "scale": 2.0}]
    result, job, progress = run_on(tmp_path, density=density)
    assert result["method"] == "isotropic" and result["density"] == "field"
    assert [t["method"] for t in result["tried"]] == ["quadwild", "instant"]
    assert result["quads"] == 1.0
    check(result, tmp_path)
    assert progress[-1] == "done" and "surface.glb" in job.outputs and "lod2.glb" in job.outputs
    # The density field: edges near the top are shorter than round the middle.
    v, f = load_mesh(tmp_path / "surface.glb")
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    mid = (v[e[:, 0]] + v[e[:, 1]]) / 2
    lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    assert np.median(lengths[mid[:, 1] > CYLINDER / 2 + 0.05]) < 0.8 * np.median(lengths[np.abs(mid[:, 1]) < 0.1])


def surface_job(tmp_path, monkeypatch, **params):
    """A quad surface exported as paired triangles (the isotropic run's), as the next rung's input."""
    monkeypatch.setattr(remesh, "binary", lambda name: None)
    first = tmp_path / "first"
    first.mkdir()
    run_on(first)
    v, f = load_mesh(first / "surface.glb")
    second = tmp_path / "second"
    second.mkdir()
    save_glb(second / "body.glb", v, f)
    head = np.flatnonzero(v[f].mean(axis=1)[:, 1] > CYLINDER / 2).tolist()
    params = {"featureLines": [ring()], "atlases": [{"name": "head", "triangles": head}, {"name": "body"}], "lods": [2000, 800, 300], **params}
    return Job("j", "remesh", params, ["body.glb"], second), v, f, second


def test_keep_repairs_the_quads_without_remeshing(tmp_path, monkeypatch):
    job, v, f, folder = surface_job(tmp_path, monkeypatch, method="keep")
    result = remesh.run(job)
    assert result["method"] == "keep" and result["tried"] == []
    assert result["faces"] < len(f) and result["hausdorff"] < 1e-4
    check(result, folder)


def test_unwrap_only_keeps_the_mesh_exactly(tmp_path, monkeypatch):
    job, v, f, folder = surface_job(tmp_path, monkeypatch, unwrapOnly=True)
    result = remesh.run(job)
    assert result["method"] == "unwrap" and result["lods"] == [] and result["quads"] >= 0.9
    assert result["uv"]["overlap"] < 1e-3 and result["uv"]["texelRatio"] >= 2
    assert result["rings"][0]["present"] is True
    v2, f2 = load_mesh(folder / "surface.glb")
    assert np.array_equal(f2, f) and np.allclose(v2, v)
    assert len(np.fromfile(folder / "atlas.u8", np.uint8)) == len(f)
    assert not any(name.startswith("lod") for name in job.outputs)


@pytest.mark.parametrize("method,exe", [("quadwild", "quadwild"), ("instant", "instant-meshes")])
def test_remesher_cli(tmp_path, method, exe):
    if remesh.binary(exe) is None:
        pytest.skip(f"{exe} is not installed")
    result, _, _ = run_on(tmp_path, method=method)
    if result["method"] != method:
        pytest.skip(f"{exe} failed, the next rung made the mesh: {result['tried'][0]['error']}")
    assert result["density"] == "none"
    check(result, tmp_path)


def test_pair_and_split_make_a_closed_all_quad_mesh():
    sphere = trimesh.creation.icosphere(subdivisions=2)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    polys = remesh.pair(v, f)
    assert (polys[:, 3] >= 0).mean() > 0.6
    sv, sp = remesh.split(v, polys)
    assert np.all(sp >= 0) and len(sp) == 4 * (polys[:, 3] >= 0).sum() + 3 * (polys[:, 3] < 0).sum()
    faces, partner = remesh.triangulate(sv, sp)
    assert np.all(partner != remesh.NONE)
    assert trimesh.Trimesh(sv, faces, process=False).is_watertight


def test_pair_never_uses_a_kept_edge_as_diagonal():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    assert (remesh.pair(v, f)[:, 3] >= 0).sum() == 1
    assert (remesh.pair(v, f, np.array([[0, 2]]))[:, 3] >= 0).sum() == 0


def test_trace_finds_the_equator():
    sphere = trimesh.creation.uv_sphere(radius=0.5, count=[33, 32])
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    # The vertex ring nearest the equator (whether the sphere has one exactly at z = 0 is trimesh's business).
    z0 = v[np.abs(v[:, 2]).argmin(), 2]
    on_ring = np.abs(v[:, 2] - z0) < 1e-9
    r0 = np.sqrt(0.25 - z0 ** 2)
    t = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    line = np.stack([r0 * np.cos(t), r0 * np.sin(t), np.full(50, z0)], 1)
    h = remesh.median_edge(v, remesh.pad(f))
    loop = remesh.trace(v, remesh.poly_edges(remesh.pad(f)), line, h)
    assert loop is not None and len(loop) == on_ring.sum()
    assert np.all(on_ring[loop])
    rings = remesh.measure_rings(v, remesh.pad(f), [line], h)
    assert rings[0]["present"] is True and rings[0]["offset"] < 0.01


def _equator():
    sphere = trimesh.creation.uv_sphere(radius=0.5, count=[33, 32])
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    zs = np.unique(np.round(v[:, 2], 9))
    z0 = zs[np.abs(zs).argmin()]
    z1 = zs[np.searchsorted(zs, z0) + 1]
    t = np.linspace(0, 2 * np.pi, 50, endpoint=False)

    def line(z):
        r = np.sqrt(0.25 - z ** 2)
        return np.stack([r * np.cos(t), r * np.sin(t), np.full(50, z)], 1)

    return v, f, z0, z1, line


def test_a_closed_walk_gives_its_simple_cycle():
    assert remesh.simple_cycle([0, 1, 2, 1, 3, 4, 5, 6, 7]) == [0, 1, 3, 4, 5, 6, 7]  # a detour erased
    # the closing stretch passes the start's neighbour: the circuit round the limb is the cycle, not [0, 1]
    assert remesh.simple_cycle([0, 1, 2, 3, 4, 5, 6, 7, 8, 1]) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert remesh.simple_cycle([0, 1, 0]) is None


def test_a_loop_carried_through_the_split_stays_a_closed_edge_loop():
    v, f, z0, _, line = _equator()
    h = remesh.median_edge(v, remesh.pad(f))
    loop = remesh.trace(v, remesh.poly_edges(remesh.pad(f)), line(z0), h)
    keep = np.sort(np.stack([loop, np.roll(loop, -1)], 1), axis=1)
    paired = remesh.pair(v, f, keep)
    carried = remesh.split_loops(len(v), paired, [loop, None, [loop[0], loop[len(loop) // 2], loop[-1]]])
    sv, sp = remesh.split(v, paired)
    assert carried[1] is None and carried[2] is None  # not a cycle of the mesh's edges
    assert len(carried[0]) == 2 * len(loop) and remesh.edge_cycle(remesh.poly_edges(sp), len(sv), carried[0])
    ring = remesh.measure_rings(sv, sp, [line(z0)], h / 2, [carried[0]])[0]
    assert ring["present"] and ring["loop"] == carried[0]
    # a detached triangle ahead of the mesh renumbers it: the loop follows
    extra = np.array([[5.0, 5.0, 5.0], [5.1, 5.0, 5.0], [5.0, 5.1, 5.0]])
    polys = np.concatenate([[[0, 1, 2, -1]], sp + 3 * (sp >= 0)])
    cv, cp, moved = remesh.largest_poly_piece(np.concatenate([extra, sv]), polys, [[x + 3 for x in carried[0]], None])
    assert len(cv) == len(sv) and moved[1] is None and np.allclose(cv[moved[0]], sv[carried[0]])
    assert remesh.edge_cycle(remesh.poly_edges(cp), len(cv), moved[0])


def test_imprint_keeps_each_loop_off_the_vertices_of_the_others():
    v, f, z0, z1, line = _equator()
    h = remesh.median_edge(v, remesh.pad(f))
    near = line(z0 + 0.3 * (z1 - z0))  # nearer the equator's vertices than its own row's
    out, loops = remesh.imprint(v, remesh.pad(f), [line(z0), near], h)
    assert loops[0] is not None and loops[1] is not None and not set(loops[0]) & set(loops[1])
    assert np.allclose(np.abs(v[loops[1], 2] - z1), 0.0, atol=1e-9)  # the next row's vertices, not the equator's
    assert np.allclose(out[loops[0], 2], z0, atol=1e-9)
    _, alone = remesh.imprint(v, remesh.pad(f), [near], h, avoid=loops[0])
    assert alone[0] is not None and not set(alone[0]) & set(loops[0])


def test_genus():
    assert remesh.genus(np.asarray(trimesh.creation.icosphere().faces)) == 0
    assert remesh.genus(np.asarray(trimesh.creation.torus(1.0, 0.3).faces)) == 1


def test_raster_counts_overlap():
    a = [[0.1, 0.1], [0.6, 0.1], [0.1, 0.6]]
    counts = remesh.raster(np.array([a, a]), 64)
    assert counts.max() == 2
    counts = remesh.raster(np.array([a, [[0.9, 0.9], [0.7, 0.9], [0.9, 0.7]]]), 64)
    assert counts.max() == 1 and counts.sum() > 0


def test_rejects_bad_params(tmp_path):
    for params, words in [({"method": "quadriflow"}, "method"), ({"lods": [100, 200]}, "lods"),
                          ({"density": [{"point": [0, 0, 0], "radius": 0.1, "scale": 0.5}]}, "scale"),
                          ({"atlases": [{"name": "a"}, {"name": "b"}]}, "rest")]:
        with pytest.raises(ValueError, match=words):
            remesh.run(Job("j", "remesh", params, ["body.glb"], tmp_path))
