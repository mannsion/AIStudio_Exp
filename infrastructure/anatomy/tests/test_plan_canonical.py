"""The species canonical mesh, its UVs, rig and body GLB on a synthetic body: a temporary three-bone plan (a root segment, an
upper and a lower bone with a fixed cap under it) whose skin is a smooth union of capsules around the two bones. The mesh is
closed and nearly all quads with the knee's guide ring as an edge loop; it conforms onto the same plan with the lower bone 10 %
longer (on the new skin, nothing flipped, differentiable in the dial); UVs sit inside their tiles without overlap; weights
partition unity in four influences; the GLB reads back with its joints and accessors. QuadWild and Instant Meshes are forced
off, so the isotropic fallback runs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("scipy")
pytest.importorskip("pymeshlab")
pytest.importorskip("xatlas")
pytest.importorskip("trimesh")
pytest.importorskip("pygltflib")

from anatomy.ops import remesh  # noqa: E402
from anatomy.plan import bones, canonical, field as F, frames, rig, uv  # noqa: E402
from anatomy.plan.grid import mesh_stats  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402

D = torch.float64
SKIN_R = 22.0
VOXEL = 2.0


@bones.generator("test_canon_rod")
def _rod(ctx):
    L, r = ctx.dim("max_length"), ctx.dim("radius")
    z = torch.zeros((), dtype=ctx.dtype)
    return bones.BoneShape(F.Capsule(torch.stack([z, z, z]), torch.stack([z, -L, z]), r))


def measure(v, src="test"):
    return {"both": [v, 0], "src": src}


def write_plan(folder):
    (folder / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "mini_canon", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "root": {"floor": 0}}))
    rod = {"class": "long", "generator": "test_canon_rod", "landmarks": {}}
    (folder / "bones.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root", "anchors": {"hip": {"pos": [0, -10, 0]}}},
        {**rod, "id": "upper", "frame": {"joint": "hip"}, "dims": {"max_length": measure(120), "radius": measure(8)},
         "anchors": {"knee": {"pos": [0, "-upper.max_length", 0]}}},
        {**rod, "id": "lower", "frame": {"joint": "knee"}, "dims": {"max_length": measure(100), "radius": measure(7)},
         "anchors": {"tip": {"pos": [0, "-lower.max_length", 0]}}},
        {**rod, "id": "cap", "class": "short", "frame": {"joint": "cap_fix"}, "dims": {"max_length": measure(10), "radius": measure(4)}}]}))
    (folder / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "type": "ball", "parent": "pelvis", "child": "upper", "at": "hip",
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1, "norm": {"both": [-20, 120]}, "src": "test"}]},
        {"id": "knee", "type": "hinge", "parent": "upper", "child": "lower", "at": "knee", "rest": [-15, 0, 0],
         "dofs": [{"name": "flexion", "axis": "X", "sign": 1, "norm": {"F": [0, 145], "M": [0, 140]}, "src": "test"}]},
        {"id": "cap_fix", "type": "fixed", "parent": "lower", "child": "cap", "at": "tip", "dofs": []}]}))
    (folder / "dials.json").write_text(json.dumps({"records": [
        {"id": "sex", "kind": "choice", "options": ["F", "M"], "default": "F"},
        {"id": "stature", "kind": "number", "min": 1000, "max": 2200, "default": "mean", "mean_of": "stature_mm"},
        {"id": "mass", "kind": "number", "min": 30, "max": 200, "default": "mean", "mean_of": "mass_kg"},
        {"id": "shin", "kind": "number", "min": 0.5, "max": 1.5, "default": 1.0, "applies": [{"multiply": ["lower.max_length"]}]}]}))
    (folder / "rig.json").write_text(json.dumps({"records": [
        {"id": "mini", "rings": ["knee"], "tets": 4000,
         "density": [{"point": {"joint": "cap_fix"}, "radius": 40, "scale": 2}]}]}))
    ring = [{"segment": ["knee", "cap_fix"], "t": 0, "around": a} for a in (0, 90, 180, 270, 0)]
    (folder / "seams.json").write_text(json.dumps({
        "tiles": [{"tile": 1003, "groups": ["knee"]}, {"tile": 1004, "groups": ["hip", "pelvis"]}], "default_tile": 1001,
        "records": [
            {"id": "knee_ring", "path": ring},
            {"id": "back_line", "path": [{"segment": ["hip", "knee"], "t": 0.1, "around": 180},
                                         {"segment": ["knee", "cap_fix"], "t": 0, "around": 180},
                                         {"segment": ["knee", "cap_fix"], "t": 0.9, "around": 180}]}]}))


def make_body(folder, **dials):
    plan = load_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    z = torch.zeros((), dtype=D)
    caps = []
    for b in ("upper", "lower"):
        M = sk.bones[b]
        tip = frames.apply(M, torch.stack([z, -res[f"{b}.max_length"], z]))
        caps.append(F.Capsule(M[:3, 3], tip, SKIN_R))
    return SimpleNamespace(plan=plan, res=res, skel=sk, bones=made, skin=F.Union(caps, k=4.0))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("plan")
    write_plan(folder)
    body = make_body(folder)
    out = tmp_path_factory.mktemp("canonical")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(remesh, "binary", lambda name: None)
        canon = canonical.build(body, voxel=VOXEL, target_quads=3000, out=out)
    return SimpleNamespace(folder=folder, body=body, canon=canon, out=out)


def test_the_canonical_mesh_is_closed_quads_with_the_ring_as_a_loop(built):
    c = built.canon
    stats = mesh_stats(c.vertices, c.faces)
    assert stats["watertight"] and stats["genus"] == 0 and stats["volume_mm3"] > 0
    assert c.meta["remesh"]["method"] == "isotropic"
    assert c.quad_ratio >= 0.9
    assert 1000 <= len(c.faces) / 2 <= 9000
    sdf = canonical.sdf_np(built.body.skin, c.vertices)
    assert np.abs(sdf).max() < 0.05
    assert [r["joint"] for r in c.rings] == ["knee"]
    ring = c.rings[0]
    assert ring["present"] and ring["offset"] <= VOXEL
    # the ring is the skin's section by the plane through the knee across the lower bone, around the joint
    heads, tails = (x.numpy() for x in rig.segments(c.deform, built.body.skel, built.body.bones))
    k = c.deform.ids.index("knee")
    axis = (tails[k] - heads[k]) / np.linalg.norm(tails[k] - heads[k])
    assert np.abs((ring["line"] - heads[k]) @ axis).max() < 1e-6
    assert np.linalg.norm(ring["line"] - heads[k], axis=1).min() > SKIN_R - VOXEL
    assert c.meta["plan"] == "mini_canon" and c.meta["pose"] == "A" and c.meta["sex"] == "F"

    again = canonical.load(built.out)
    for name in ("vertices", "faces", "quads", "joints", "weights", "local", "uv", "tiles", "bind"):
        np.testing.assert_array_equal(getattr(again, name), getattr(c, name))
    assert again.deform.ids == c.deform.ids and again.meta["key"] == c.meta["key"]
    np.testing.assert_allclose(again.rings[0]["line"], ring["line"])


def test_cache_keys_follow_plan_sex_and_nsfw(built):
    plan = built.body.plan
    k = canonical.cache_key(plan, "F", True)
    assert k == canonical.cache_key(plan, "F", True)
    assert k != canonical.cache_key(plan, "M", True) and k != canonical.cache_key(plan, "F", False)


def test_the_deform_skeleton_merges_fixed_joints_and_weights_partition_unity(built):
    c = built.canon
    assert c.deform.ids == ["pelvis", "hip", "knee"] and c.deform.parents == [-1, 0, 1]
    assert c.deform.members[2] == ["lower", "cap"]
    assert c.joints.shape == (len(c.vertices), 4) and c.weights.shape == (len(c.vertices), 4)
    np.testing.assert_allclose(c.weights.sum(axis=1), 1.0, atol=1e-6)
    assert (c.weights >= 0).all() and c.joints.max() < 3
    knee = c.deform.ids.index("knee")
    dense = np.zeros((len(c.vertices), 3))
    np.add.at(dense, (np.repeat(np.arange(len(c.vertices)), 4), c.joints.reshape(-1)), c.weights.reshape(-1))
    low = c.vertices[:, 1] < c.vertices[:, 1].min() + 30
    assert dense[low, knee].mean() > 0.8
    assert c.meta["weights"]["method"] in ("bbw", "heat")


def test_conform_onto_a_longer_bone_stays_on_the_skin_and_is_differentiable(built):
    c = built.canon
    shin = torch.tensor(1.1, dtype=D, requires_grad=True)
    body = make_body(built.folder, shin=shin)
    report = {}
    V = canonical.conform(c, body, report)
    assert V.shape == (len(c.vertices), 3)
    with torch.no_grad():
        d = F.evaluate(body.skin, V.detach())
    assert float(d.abs().max()) < 0.05
    own = canonical.quality(c, torch.as_tensor(c.vertices), built.body.skin)["flipped"]
    assert own <= max(1, len(c.faces) // 2000)  # the relaxed canonical mesh has (almost) no slivers
    assert report["flipped"] <= own  # conforming onto another body never flips a face
    assert 0.5 < report["edge_ratio"]["min"] and report["edge_ratio"]["max"] < 2.0
    assert float(V[:, 1].min()) < c.vertices[:, 1].min() - 5.0  # the lower bone is 10 mm longer
    V[:, 1].sum().backward()
    assert shin.grad is not None and torch.isfinite(shin.grad) and float(shin.grad.abs()) > 0


def test_uvs_sit_inside_their_tiles_without_overlap(built):
    c = built.canon
    assert c.uv.shape == (len(c.faces), 3, 2) and c.tiles.shape == (len(c.faces),)
    present = set(np.unique(c.tiles).tolist())
    assert {1003, 1004} <= present <= {1001, 1003, 1004}
    for tile in present:
        corners = c.uv[c.tiles == tile].astype(np.float64)
        corners[..., 0] -= tile - 1001
        assert corners.min() >= -1e-6 and corners.max() <= 1 + 1e-6
        assert (remesh.raster(corners) > 1).sum() == 0
    seams = {s["id"]: s for s in c.meta["uv"]["seams"]}
    assert seams["knee_ring"]["cut"] > 0 and not seams["back_line"]["missing"]


def test_around_directions_follow_the_convention():
    down = np.array([0.0, -1.0, 0.0])
    np.testing.assert_allclose(uv.around_direction(down, 0, "L"), [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(uv.around_direction(down, 90, "L"), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(uv.around_direction(down, 90, "R"), [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(uv.around_direction(down, 180, None), [0, 0, -1], atol=1e-12)
    across = np.array([-1.0, 0.0, 0.0])  # hip_L → hip_R: 90 points down
    np.testing.assert_allclose(uv.around_direction(across, 90, None), [0, -1, 0], atol=1e-12)
    back = np.array([0.0, 0.0, -1.0])  # along Z, 0 is superior
    np.testing.assert_allclose(uv.around_direction(back, 0, None), [0, 1, 0], atol=1e-12)


def test_the_body_glb_reads_back_with_its_rig(built, tmp_path):
    from anatomy.gltf_rig import load_gltf, read_rig
    from anatomy.plan.body_glb import export

    c = built.canon
    path = tmp_path / "body.glb"
    info = export(path, c, built.body)
    r = read_rig(path)
    assert r.names == c.deform.ids and r.parents.tolist() == c.deform.parents
    assert len(r.positions) == info["vertices"] >= len(c.vertices) and len(r.faces) == len(c.faces)
    assert np.abs(r.positions).max() < 1.0  # metres
    np.testing.assert_allclose(r.weights.sum(axis=1), 1.0, atol=1e-5)
    assert (r.weights[:, 4:] == 0).all() and r.joints.max() < len(c.deform.ids)
    assert r.uvs is not None and r.normals is not None
    bind = rig.bind_frames(c.deform, built.body.skel).numpy()
    np.testing.assert_allclose(r.bind, bind[:, :3, 3] / 1000, atol=1e-6)
    gltf, _ = load_gltf(path)
    assert len(gltf.meshes) == 1 and len(gltf.meshes[0].primitives) == len(set(c.tiles.tolist()))
    extras = gltf.scenes[0].extras["aistudioBody"]
    assert extras["plan"] == "mini_canon" and extras["sex"] == "F"
    assert extras["limits"] == {"hip": {"flexion": [-20.0, 120.0]}, "knee": {"flexion": [0.0, 145.0]}}


def test_the_same_inputs_give_the_same_topology(built, tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(remesh, "binary", lambda name: None)
        again = canonical.build(make_body(built.folder), voxel=VOXEL, target_quads=3000, out=tmp_path)
    np.testing.assert_array_equal(again.faces, built.canon.faces)
    np.testing.assert_array_equal(again.quads, built.canon.quads)
    # topology only: the skin weights come from a tet mesh fTetWild builds in parallel, which is not reproducible
    assert again.meta["key"] == built.canon.meta["key"]


def test_the_cache_key_changes_with_the_algorithm_version(built, monkeypatch):
    plan = built.body.plan
    k = canonical.cache_key(plan, "F", True)
    monkeypatch.setattr(canonical, "VERSION", canonical.VERSION + 1)
    assert canonical.cache_key(plan, "F", True) != k


def test_the_extraction_is_never_finer_than_the_floor(built):
    assert built.canon.meta["extract_voxel"] == max(VOXEL, canonical.EXTRACT_VOXEL)


def test_conform_onto_a_much_longer_and_wider_body_reports_a_small_residual(built):
    c = built.canon
    body = make_body(built.folder, shin=torch.tensor(1.5, dtype=D))
    report = {}
    with torch.no_grad():
        V = canonical.conform(c, body, report)
    assert report["residual"]["max"] < 0.5 and report["residual"]["p99"] <= report["residual"]["max"]
    assert report["flipped"] <= report["flipped_before_repair"] <= max(2, len(c.faces) // 100)
    with torch.no_grad():
        d = F.evaluate(body.skin, V)
    assert float(d.abs().max()) < 0.5


def test_repair_flips_only_moves_the_flipped_neighbourhood(built):
    c = built.canon
    skin = built.body.skin
    p = torch.as_tensor(c.vertices, dtype=D).clone()
    k = len(p) // 2
    # one vertex dragged sideways past its neighbours: its faces turn over
    f = torch.as_tensor(c.faces, dtype=torch.long)
    ring = f[(f == k).any(1)].reshape(-1)
    ring = ring[ring != k]
    nrm = canonical._unit_normals(skin, p[k:k + 1])[0]
    away = p[ring[0]] - p[k]
    away = away - nrm * (away @ nrm)
    p[k] = p[k] + 2.5 * away
    bad = canonical.flipped_faces(c, p, skin)
    assert bool(bad.any())
    e = torch.as_tensor(canonical._edges(c.faces), dtype=torch.long)
    deg = torch.zeros(len(p), dtype=D).index_add(0, e.reshape(-1), torch.ones(e.numel(), dtype=D))
    fixed = canonical.repair_flips(c, p, bad, e, deg, skin)
    assert int(canonical.flipped_faces(c, fixed, skin).sum()) < int(bad.sum())
    far = torch.linalg.norm(p - p[k], dim=-1) > 60.0
    assert bool((fixed[far] == p[far]).all())


def test_largest_poly_piece_drops_detached_components_and_unreferenced_vertices():
    v = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
        [50.0, 50.0, 50.0],
        [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0],
    ])
    polys = np.array([
        [0, 1, 2, 3],
        [1, 4, 5, 2],
        [7, 8, 9, -1],
    ], np.int64)
    cv, cp = remesh.largest_poly_piece(v, polys)
    assert len(cv) == 6 and len(cp) == 2
    assert set(cp[cp >= 0].tolist()) == set(range(6))
