"""grow_bust and grow_graft on synthetic figures: the carrier standing in a T pose as the views stage's quick guess (in the
generator's frame, with a shard beside it), and as the body's sculpt (a double walled shell, the guide renderer's 1.1 larger). The
bust must come out closed, without its arms, in the unit frame; a stand-in bust sculpt (the body's own bust region, subdivided
so its triangles are not the body's, moved, scaled, turned and roughened) must be found again by the registrations and grafted
back with no step at the seam and nothing doubled; hair hanging across the cut must be zipped, and hair on one side only must
fail the graft."""

import json

import numpy as np
import pytest

from anatomy.grow import bust as B
from anatomy.grow import carrier
from anatomy.grow.cli import run
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.meshio import Part, read_mesh, read_parts, write_glb
from anatomy.grow.sections import Slicer
from anatomy.ops.grow_mold import edge_facts, signed_volume

WALL = 0.003  # the synthetic sculpt's shell: its inner wall this far inside the outer (a generator's is 2 to 3 thousandths)
SCALE, TURN_DEG, SHIFT, RELIEF = 1.07, 4.0, np.array([0.02, -0.03, 0.015]), 0.004


def _figure():
    """The carrier in a T pose as a guess: 0.9 units tall, floor at -0.445, centred on x and on its depth (a guess's frame)."""
    V, F = skin_mesh(carrier.pose(carrier.default_fit(1.7, "t")).vertices)
    V = V / np.ptp(V[:, 1]) * 0.9
    V = V - np.array([0.0, V[:, 1].min() + 0.445, 0.5 * (V[:, 2].min() + V[:, 2].max())])
    return V, F


def _shell(V, F):
    """A double walled sculpt of a closed mesh: the outer wall and an inner one WALL inside, wound inward."""
    inner = V - WALL * B.vertex_normals(V, F)
    return np.concatenate([V, inner]), np.concatenate([F, F[:, ::-1] + len(V)])


def _turn() -> np.ndarray:
    from scipy.spatial.transform import Rotation

    axis = np.array([0.3, 1.0, 0.2])
    return Rotation.from_rotvec(np.radians(TURN_DEG) * axis / np.linalg.norm(axis)).as_matrix()


# a texture whose red rises with u and green with v (sRGB, as a guess's texture is): a colour says where on the texture it came from
_GRADIENT = np.stack([*np.meshgrid(np.arange(256), np.arange(256)[::-1], indexing="xy"), np.full((256, 256), 128)], axis=-1).astype(np.uint8)


def _planar_uv(V):
    """The figure's front projection as its UVs: u across, v up, each over its own extent."""
    lo, hi = V.min(axis=0), V.max(axis=0)
    return np.stack([(V[:, 0] - lo[0]) / (hi[0] - lo[0]), (V[:, 1] - lo[1]) / (hi[1] - lo[1])], axis=1)


@pytest.fixture(scope="module")
def busted(tmp_path_factory):
    V, F = _figure()
    shard = np.array([[0.49, 0.2, 0.0], [0.5, 0.2, 0.0], [0.5, 0.21, 0.0], [0.49, 0.2, 0.01]])  # a pixel-aligned guess's shard
    src = tmp_path_factory.mktemp("guess")
    write_glb(src / "guess.glb", [Part("guess", V, F, uv=_planar_uv(V), face_uv=F, texture=_GRADIENT), Part("shard", shard, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]))])
    out = tmp_path_factory.mktemp("bust")
    result = run("grow_bust", src, out, {}, quiet=True)
    return out, result, (V, F)


def test_bust_is_closed_armless_and_in_the_unit_frame(busted):
    out, result, (V, F) = busted
    parts = read_parts(out / "bust.glb")
    assert [p.name for p in parts] == ["bust"]
    Vb, Fb = parts[0].vertices, parts[0].faces
    assert edge_facts(Fb) == {"open": 0, "nonManifold": 0, "sameDirection": 0}
    assert signed_volume(Vb, Fb) > 0
    lo, hi = Vb.min(axis=0), Vb.max(axis=0)
    assert np.max(hi - lo) == pytest.approx(B.FRAME_FILL, rel=1e-6)
    assert np.allclose(0.5 * (lo + hi), 0.0, atol=1e-6)
    facts = json.loads((out / "bust.json").read_text())
    assert facts["schema"] == B.SCHEMA
    gates = json.loads((out / "bust.metrics.json").read_text())["gates"]
    assert all(g["ok"] for g in gates), [g for g in gates if not g["ok"]]
    # back in the guess's frame the bust lies on the figure: its head's top is the figure's, nothing below the armpits' cut
    G = B.apply(np.asarray(facts["similarity"]["matrix"]), Vb)
    m = facts["measured"]
    assert G[:, 1].max() == pytest.approx(V[:, 1].max(), abs=0.004)
    assert G[:, 1].min() >= m["armpit"] - 0.002
    assert m["crotch"] < m["armpit"] < m["neck"]["y"] < m["top"]
    # the arms are gone: below the neck nothing lies past either arm's root plane, and the bust is far narrower than the span
    for side in ("L", "R"):
        plane = facts["cuts"][f"arm{side}"]
        low = G[G[:, 1] < m["neck"]["y"] - 0.005]
        assert ((low - plane["point"]) @ np.asarray(plane["normal"])).max() < 0.004
    assert np.ptp(G[:, 0]) < 0.4 * np.ptp(V[:, 0])
    # the face is several times larger in the bust's views than in the whole figure's
    assert facts["bust"]["facePx"] > 3.0 * facts["bust"]["facePxWhole"]
    assert 0.3 < facts["bust"]["headShare"] < 0.8
    assert (out / "bust.look.png").stat().st_size > 10_000
    assert not (out / "look.png").exists()


def test_bust_carries_the_guess_colours(busted):
    """Each bust vertex has the guess's texture colour where it lies on the guess: the gradient read back at its place."""
    out, _, (V, F) = busted
    part = read_parts(out / "bust.glb")[0]
    assert part.colors is not None
    facts = json.loads((out / "bust.json").read_text())
    assert facts["paint"]["from"] == "texture"
    G = B.apply(np.asarray(facts["similarity"]["matrix"]), part.vertices)
    lo, hi = V.min(axis=0), V.max(axis=0)
    expected = np.stack([(G[:, 0] - lo[0]) / (hi[0] - lo[0]), (G[:, 1] - lo[1]) / (hi[1] - lo[1])], axis=1)
    error = np.abs(part.colors[:, :2] - expected)
    assert np.median(error) < 0.02 and np.quantile(error, 0.95) < 0.06, (np.median(error), np.quantile(error, 0.95))
    gates = {g["id"]: g for g in json.loads((out / "bust.metrics.json").read_text())["gates"]}
    assert gates["coloured"]["ok"]


def test_paint_reads_textures_and_vertex_colours_where_the_file_puts_them(tmp_path):
    """Through a GLB and back: a textured square's corners and a vertex-coloured one's centre give the colours the file holds
    there (the UV convention is the file's, not a guess)."""
    square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    texture = np.zeros((2, 2, 3), np.uint8)
    texture[0, 0], texture[0, 1], texture[1, 0], texture[1, 1] = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)
    write_glb(tmp_path / "t.glb", [Part("t", square, faces, uv=square[:, :2], face_uv=faces, texture=texture),
                                   Part("c", square + [0.0, 0.0, 5.0], faces, colors=np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]], float))])
    parts = read_parts(tmp_path / "t.glb")
    # v up from the image's bottom row: (0, 0) is the bottom-left texel, (1, 1) the top-right
    probes = np.array([[0.1, 0.1, 0.01], [0.9, 0.9, 0.01], [0.1, 0.9, 0.01], [0.5, 0.5, 5.01]])
    colours, facts = B.paint(probes, parts)
    assert facts["from"] == "texture and vertex colours"
    assert np.allclose(colours[:3], [[0, 0, 1], [0, 1, 0], [1, 0, 0]], atol=0.02), colours
    assert np.allclose(colours[3], [0.5, 0, 0.5], atol=0.05), colours
    assert B.paint(probes, [Part("bare", square, faces)])[0] is None


def test_cut_rules_on_the_carrier(busted):
    """The neck lies under the chin and above the shoulders' line, the arms' roots where the carrier's arms meet its trunk."""
    out, _, (V, F) = busted
    m = json.loads((out / "bust.json").read_text())["measured"]
    h = m["height"]
    assert 0.80 < (m["neck"]["y"] - m["floor"]) / h < 0.90
    assert m["chin"] is not None and m["neck"]["y"] <= m["chin"]
    for side, sign in (("L", 1.0), ("R", -1.0)):
        root = np.asarray(m["arms"][side]["root"])
        assert 0.03 * h < sign * root[0] < 0.12 * h
        assert abs(m["arms"][side]["direction"][0]) > 0.9  # a T pose's arm runs along x


def _graft_inputs(folder, busted, hair_body: bool = False, hair_bust: bool = False) -> dict:
    """The body's sculpt (the figure 1.1 larger, double walled, maybe with a curtain of hair behind the neck reaching past the
    cut) and a stand-in for the bust's sculpt: the body's own bust region, subdivided, carried into the unit frame by a
    similarity other than bust.json's, roughened along a direction field. Returns the truth: where the stand-in belongs."""
    import trimesh

    out, _, (V, F) = busted
    facts = json.loads((out / "bust.json").read_text())
    m = facts["measured"]
    Vs, Fs = _shell(V * B.ALIGNED_SCALE, F)
    parts = [Part("body", Vs, Fs)]
    neck_y, r, z = (m["neck"][k] * B.ALIGNED_SCALE for k in ("y", "radius", "z"))
    ring = Vs[:len(V)][(np.abs(Vs[:len(V), 1] - neck_y) < 0.5 * r) & (np.abs(Vs[:len(V), 0]) < 0.5 * r)]
    back = float(ring[:, 2].min())
    hair = trimesh.creation.box(extents=(1.2 * r, 4.5 * r, 0.004), transform=trimesh.transformations.translation_matrix(
        [0.0, neck_y + 0.25 * r, back - 0.0035]))
    hv, hf = np.asarray(hair.vertices, np.float64), np.asarray(hair.faces, np.int64)
    if hair_body:
        parts.append(Part("hair", hv, hf))
    write_glb(folder / "sculpt.glb", parts)
    # the stand-in: what of the body's sculpt lies inside the bust's cuts, in the guess's frame
    G = Vs / B.ALIGNED_SCALE
    planes = facts["cuts"]
    keep = G[:, 1] >= planes["bottom"]["point"][1]
    for side in ("L", "R"):
        keep &= B.arm_away(G, planes[f"arm{side}"]) <= 0
    Vk, Fk = B.compact(Vs, Fs[keep[Fs].all(axis=1)])
    if hair_bust:
        Vk, Fk = np.concatenate([Vk, hv]), np.concatenate([Fk, hf + len(Vk)])
    Vk, Fk = trimesh.remesh.subdivide(Vk, Fk)  # other triangles than the body's
    to_unit = np.linalg.inv(np.asarray(facts["similarity"]["matrix"]))
    U = B.apply(to_unit, Vk / B.ALIGNED_SCALE)
    R = _turn()
    U = (B.ALIGNED_SCALE * SCALE) * U @ R.T + SHIFT
    d = U - U.mean(axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    U = U + (RELIEF * np.sin(90.0 * U[:, 0]) * np.sin(110.0 * U[:, 1]))[:, None] * d
    write_glb(folder / "bust.sculpt.glb", [Part("bust", U, Fk)])
    for name in ("bust.json", "bust.glb"):
        (folder / name).write_bytes((out / name).read_bytes())

    def truth(P: np.ndarray) -> np.ndarray:
        unit = (np.asarray(P) - SHIFT) @ R / (B.ALIGNED_SCALE * SCALE)
        return B.ALIGNED_SCALE * B.apply(np.asarray(facts["similarity"]["matrix"]), unit)

    return {"truth": truth, "neck_y": neck_y, "radius": r, "hair": (hv, hf)}


def _loops_at(V, F, y, near):
    return [l for l in Slicer(V, F).horizontal(y) if l.area > 0 and l.perimeter > 0.01 and near(l)]


@pytest.fixture(scope="module")
def grafted(tmp_path_factory, busted):
    src = tmp_path_factory.mktemp("graft-in")
    case = _graft_inputs(src, busted)
    out = tmp_path_factory.mktemp("graft")
    result = run("grow_graft", src, out, {}, quiet=True)
    return out, result, case, src


def test_graft_finds_the_head_and_leaves_no_step(grafted):
    out, result, case, src = grafted
    facts = json.loads((out / "graft.json").read_text())
    gates = json.loads((out / "graft.metrics.json").read_text())["gates"]
    assert all(g["ok"] for g in gates), [g for g in gates if not g["ok"]]
    assert (out / "graft.look.png").stat().st_size > 10_000 and not (out / "look.png").exists()
    r = case["radius"]
    # the registration put the stand-in where it belongs (the relief is a few thousandths; the similarity is far finer)
    U, _, _ = read_mesh(src / "bust.sculpt.glb")
    got = B.apply(np.asarray(facts["head"]["matrix"]), U)
    want = case["truth"](U)
    head = want[:, 1] > case["neck_y"]
    error = np.linalg.norm(got - want, axis=1)[head]
    start = np.linalg.norm(B.apply(np.asarray(facts["head"]["start"]), U) - want, axis=1)[head]
    assert np.median(start) > 0.1 * r  # the start was well off ...
    assert np.median(error) < 0.03 * r and error.max() < 0.1 * r  # ... and the registration found it
    # the seam: both walls zipped, nothing left without a partner, no step
    seam = facts["seam"]
    assert sorted(p["winding"] for p in seam["pairs"]) == ["inner", "outer"]
    assert seam["lonelyBody"] == [] and seam["lonelyBust"] == []
    assert max(p["step"] for p in seam["pairs"]) < 0.05 * r


def test_graft_is_one_surface_with_one_head(grafted):
    out, _, case, src = grafted
    V, F, _ = read_mesh(out / "sculpt.glb")
    facts = json.loads((out / "graft.json").read_text())
    y0, y1 = facts["band"]["from"], facts["band"]["to"]
    # the zip closed the cut: no open edge anywhere (the body's walls and the stand-in's head were closed apart from the cut)
    assert edge_facts(F)["open"] == 0
    # one neck through the band and above it (two walls), never a second sheet of the old head beside the new one
    axis = np.asarray(facts["neck"]["axis"])
    about = lambda l: np.hypot(l.centroid[0] - axis[0], l.centroid[2] - axis[1]) < 2.0 * case["radius"]
    for y in (y0 - 0.2 * case["radius"], y0 + 0.01 * case["radius"], 0.5 * (y0 + y1)):
        sl = Slicer(V, F)
        walls = [l for l in sl.horizontal(y) if abs(l.area) > 1e-6 and about(l)]
        assert len(walls) == 2, (y, [l.area for l in walls])
    # the new head is the stand-in's: its top is where the stand-in's top belongs, the old head is gone
    U, _, _ = read_mesh(src / "bust.sculpt.glb")
    assert V[:, 1].max() == pytest.approx(case["truth"](U)[:, 1].max(), abs=0.1 * case["radius"])
    assert facts["headSize"]["oldLeftFaces"] == 0


def test_hair_across_the_cut_is_zipped(tmp_path, busted):
    src = tmp_path / "in"
    src.mkdir()
    case = _graft_inputs(src, busted, hair_body=True, hair_bust=True)
    out = tmp_path / "out"
    run("grow_graft", src, out, {}, quiet=True)
    facts = json.loads((out / "graft.json").read_text())
    gates = {g["id"]: g for g in json.loads((out / "graft.metrics.json").read_text())["gates"]}
    assert all(g["ok"] for g in gates.values()), [g for g in gates.values() if not g["ok"]]
    assert len(facts["seam"]["pairs"]) == 3  # the neck's two walls and the hair
    # above the cut the hair is one sheet (the bust's), not the body's beside it
    V, F, _ = read_mesh(out / "sculpt.glb")
    hv = case["hair"][0]
    y = facts["band"]["from"] + 0.5 * (facts["band"]["to"] - facts["band"]["from"])
    behind = lambda l: abs(l.centroid[0]) < case["radius"] and l.centroid[2] < float(hv[:, 2].max()) + 0.002
    sheets = [l for l in Slicer(V, F).horizontal(y) if l.area > 0 and behind(l) and l.hi[1] - l.lo[1] < 0.01]
    assert len(sheets) == 1


def test_hair_on_one_side_only_fails(tmp_path, busted):
    src = tmp_path / "in"
    src.mkdir()
    _graft_inputs(src, busted, hair_body=True, hair_bust=False)
    out = tmp_path / "out"
    run("grow_graft", src, out, {}, quiet=True)
    gates = {g["id"]: g for g in json.loads((out / "graft.metrics.json").read_text())["gates"]}
    assert not gates["seam_lonely"]["ok"]  # the body's hair would end open at the cut: a hole
    assert gates["seam_lonely"]["value"] >= 1


# --------------------------------------------------------------------------------------------------------- the pieces


def _head_points(count: int, seed: int) -> np.ndarray:
    """Points on a head-like surface: an ellipsoid with a nose, so a turn about any axis shows."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(count, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nose = 0.3 * np.exp(-((d[:, 0] / 0.25) ** 2 + ((d[:, 1] + 0.1) / 0.3) ** 2)) * (d[:, 2] > 0)
    return d * np.array([0.07, 0.1, 0.08]) * (1.0 + nose)[:, None]


def test_umeyama_and_trimmed_registration_recover_a_similarity():
    P = _head_points(4000, 1)
    M = B.similarity_matrix(1.13, _turn(), np.array([0.01, -0.02, 0.03]))
    assert np.allclose(B.umeyama(P, B.apply(M, P)), M, atol=1e-9)
    # the other side drawn with other points, a fifth of them belonging to nothing on this side (hair, a stump)
    rng = np.random.default_rng(2)
    Q = np.concatenate([B.apply(M, _head_points(12000, 3)), rng.normal(size=(3000, 3)) * 0.05 + np.array([0.0, -0.15, 0.0])])
    # 6 % large, 4 degrees off and shifted by a tenth of the head: as far off as the guess leaves a bust (measured 0.003 to 0.011)
    start = B.similarity_matrix(1.06, _turn().T, np.array([0.006, -0.008, 0.005])) @ M
    reg = B.register(P, Q, start)
    moved = B.apply(reg["matrix"], P)
    assert np.linalg.norm(moved - B.apply(M, P), axis=1).max() < 0.002  # 2 % of the head's size, from 4 % off at the start
    assert np.linalg.norm(B.apply(start, P) - B.apply(M, P), axis=1).max() > 0.01


def test_clip_loops_and_zip_close_a_tube():
    import trimesh

    tube = trimesh.creation.cylinder(radius=0.05, height=0.2, sections=48)
    tube = tube.subdivide().subdivide()
    V, F = np.asarray(tube.vertices, np.float64)[:, [0, 2, 1]], np.asarray(tube.faces, np.int64)[:, ::-1]
    assert signed_volume(V, F) > 0
    Va, Fa, Ea = B.clip(V, F, 0.013, keep_above=False)
    Vb, Fb, Eb = B.clip(V + np.array([0.0, 0.0, 0.0]), F, 0.013, keep_above=True)
    la, lb = B.loops(Ea), B.loops(Eb + len(Va))
    assert len(la) == 1 and len(lb) == 1
    Vall = np.concatenate([Va, Vb])
    assert np.sign(B.loop_area(Vall[la[0]])) != np.sign(B.loop_area(Vall[lb[0]]))
    strip = B.zip_loops(la[0], lb[0], Vall)
    Fall = np.concatenate([Fa, Fb + len(Va), strip])
    assert edge_facts(B.compact(Vall, Fall)[1]) == {"open": 0, "nonManifold": 0, "sameDirection": 0}
    assert signed_volume(Vall, Fall) == pytest.approx(signed_volume(V, F), rel=1e-6)


def test_ease_lands_on_the_body_at_the_cut_and_leaves_the_band_top():
    import trimesh

    body = trimesh.creation.cylinder(radius=0.05, height=0.2, sections=64).subdivide().subdivide()
    Vb, Fb = np.asarray(body.vertices, np.float64)[:, [0, 2, 1]], np.asarray(body.faces, np.int64)[:, ::-1]
    bust = trimesh.creation.cylinder(radius=0.053, height=0.2, sections=40).subdivide().subdivide()  # 6 % wider
    Vs, Fs = np.asarray(bust.vertices, np.float64)[:, [0, 2, 1]], np.asarray(bust.faces, np.int64)[:, ::-1]
    y0, y1 = 0.0, 0.03
    eased, facts = B.ease(Vs, Fs, np.arange(len(Fs)), (Vb, Fb), np.arange(len(Fb)), y0, y1, 0.25 * 0.05, 0.5 * 0.05)
    radius = np.hypot(eased[:, 0], eased[:, 2])
    side = np.abs(Vs[:, 1]) < 0.099
    at_cut = side & (np.abs(Vs[:, 1] - y0) < 1e-9)
    above = side & (Vs[:, 1] >= y1)
    assert at_cut.any() and above.any()
    assert np.abs(radius[at_cut] - 0.05).max() < 5e-4  # on the body's surface
    assert np.allclose(eased[above], Vs[above])  # untouched at and above the band's top
    mid = side & (Vs[:, 1] > y0) & (Vs[:, 1] < y1)
    assert np.all((radius[mid] > 0.05 - 5e-4) & (radius[mid] < 0.053 + 1e-9))  # in between, never past either
