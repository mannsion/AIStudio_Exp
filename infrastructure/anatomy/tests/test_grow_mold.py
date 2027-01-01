"""grow_mold on a synthetic sculpt: the carrier standing in a T pose, in the generator's frame, turned to face -z, wound inward,
with an inner shell and a stray piece. The mold must come out one closed solid, front +z, at the asked height. And the rebuild
on synthetic double walls (the generator's sheet thickened, as its remesh makes them): the mold is the sheet, on a face turned
off the grid too, keeps toes a few lattice steps apart, a thin rim at its thickness and a sheet at THIN steps."""

import json

import numpy as np
import pytest

from anatomy.grow import carrier
from anatomy.grow.cli import run
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.meshio import Part, read_mesh, write_glb
from anatomy.ops.grow_mold import edge_facts, signed_volume


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    fit = carrier.default_fit(1.7, "t")
    V, F = skin_mesh(carrier.pose(fit).vertices)
    centre = np.array([0.0, V[:, 1].min(), 0.5 * (V[:, 2].min() + V[:, 2].max())])
    G = (V - centre) / np.ptp(V[:, 1]) * np.array([-1.0, 1.0, -1.0])  # unit height, facing -z
    inner = 0.4 * (G - G.mean(axis=0)) + G.mean(axis=0)  # a shell inside the body
    stray = G[:200] * 0.02 + np.array([3.0, 0.0, 0.0])
    Vs = np.concatenate([G, inner, stray])
    Fs = np.concatenate([F[:, ::-1], F + len(G), F[:50] % 200 + 2 * len(G)])
    src = tmp_path_factory.mktemp("in")
    write_glb(src / "sculpt.glb", [Part("sculpt", Vs, Fs)])
    out = tmp_path_factory.mktemp("out")
    result = run("grow_mold", src, out, {"height_m": 1.6}, quiet=True)  # the default budget: the surface gates are set at it
    return out, result, V


def test_mold_is_one_closed_solid(made):
    out, result, _ = made
    V, F, _ = read_mesh(out / "mold.glb")
    assert len(F) <= 400_000
    edges = edge_facts(F)
    assert edges == {"open": 0, "nonManifold": 0, "sameDirection": 0}
    assert signed_volume(V, F) > 0
    gates = {g["id"]: g for g in json.loads((out / "mold.metrics.json").read_text())["gates"]}
    assert all(g["ok"] for g in gates.values()), [g for g in gates.values() if not g["ok"]]


def test_mold_frame_and_measures(made):
    out, result, original = made
    facts = json.loads((out / "mold.json").read_text())
    V, F, _ = read_mesh(out / "mold.glb")
    assert facts["turnedHalf"] is True
    assert facts["pose"]["class"] == "t"
    assert V[:, 1].min() == pytest.approx(0.0, abs=1e-9)
    assert V[:, 1].max() == pytest.approx(1.6, abs=1e-6)
    assert abs(facts["pose"]["arms"]["L"]["fromHangingDeg"] - 90.0) < 6.0
    # the toes point to +z: the feet reach farther in front of the heels than the body's back
    feet = V[V[:, 1] < 0.03]
    assert feet[:, 2].max() > 0.15 and feet[:, 2].min() > -0.01
    # the same body as the carrier it was made from (scaled to 1.6 m): its volume, and one loop per leg below the crotch
    scale = 1.6 / np.ptp(original[:, 1])
    c = carrier.load()
    _, faces = skin_mesh(original)
    assert signed_volume(V, F) == pytest.approx(signed_volume(original * scale, faces), rel=0.04)
    row = min(facts["sections"], key=lambda r: abs(r["y"] - 0.5 * facts["crotchY"]))
    assert len([l for l in row["loops"] if l["area"] > 1e-4]) == 2
    assert facts["quality"]["shellsIn"] >= 3


def _box(centre, size, subdivide: int = 0):
    import trimesh

    mesh = trimesh.creation.box(extents=size)
    for _ in range(subdivide):
        mesh = mesh.subdivide()
    return np.asarray(mesh.vertices) + np.asarray(centre), np.asarray(mesh.faces, np.int64)


def test_rebuild_keeps_a_narrow_gap_open():
    """Two blocks three voxels apart (touching thighs) stay two solids: no closing seals the gap."""
    from anatomy.ops.grow_mold import CELL, components, rebuild

    a = _box([-0.56, 2.0, 0.0], [1.0, 4.0, 1.0])
    b = _box([0.56, 2.0, 0.0], [1.0, 4.0, 1.0])
    V = np.concatenate([a[0], b[0]])
    F = np.concatenate([a[1], b[1] + len(a[0])])
    RV, RF, field, facts = rebuild(V, F, step=0.01)
    assert 0.12 / (CELL * 0.01) == pytest.approx(3.0, abs=0.1)
    pieces = np.unique(components(len(RV), RF))
    assert len(pieces) == 2
    assert RV[:, 0].max() > 1.05 and RV[:, 0].min() < -1.05
    gap = RV[np.abs(RV[:, 0]) < 0.05]
    assert not len(gap)  # nothing of the surface lies in the gap's middle


def test_rebuild_fills_a_body_behind_a_holed_wall():
    """A hollow block with a hole in one wall (the flood gets in) is filled by enclosure: its volume is the block's."""
    from anatomy.ops.grow_mold import rebuild, signed_volume

    V, F = _box([0.0, 2.0, 0.0], [2.0, 4.0, 2.0], subdivide=3)
    centre = V[F].mean(axis=1)
    hole = (centre[:, 0] > 0.99) & (np.abs(centre[:, 1] - 2.0) < 0.25) & (np.abs(centre[:, 2]) < 0.15)
    assert hole.any()
    RV, RF, field, facts = rebuild(V, F[~hole], step=0.01)
    assert facts["voxelsEnclosed"] + facts["voxelsDeep"] > 0  # the flood got in and enclosure decided
    assert signed_volume(RV, RF) == pytest.approx(16.0, rel=0.03)


def _sculpt(sdf, lo, hi, eps: float, res: float):
    """A sculpt as the generator makes one: its sheet (the zero of `sdf`) thickened into a hollow double wall, every wall `eps`
    from the sheet (the marching cubes of |sdf| at eps), wound outward of the wall's solid."""
    from skimage.measure import marching_cubes

    from anatomy.ops.grow_mold import signed_volume

    axes = [np.arange(l, h + res, res) for l, h in zip(lo, hi)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    v, f, _, _ = marching_cubes(np.abs(sdf(P.reshape(-1, 3))).reshape(P.shape[:3]), eps)
    V = v * res + np.asarray(lo, np.float64)
    F = f.astype(np.int64)
    return (V, F[:, ::-1].copy()) if signed_volume(V, F) < 0 else (V, F)


def _box_sdf(centre, half, turn=None):
    centre, half = np.asarray(centre, np.float64), np.asarray(half, np.float64)

    def sdf(P):
        q = P - centre
        if turn is not None:
            q = q @ turn
        d = np.abs(q) - half
        return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)

    return sdf


def test_a_double_wall_comes_out_as_its_sheet():
    """A sphere's sheet thickened into a double wall (as the generator's remesh does): the mold is the sheet, not the outer
    wall (the old rebuild stood the whole body a wall's half outside the generator's surface)."""
    from anatomy.ops.grow_mold import rebuild

    eps, step = 0.02, 0.01
    V, F = _sculpt(lambda P: np.linalg.norm(P, axis=1) - 1.0, [-1.1] * 3, [1.1] * 3, eps, 0.008)
    RV, RF, field, facts = rebuild(V, F, step=step)
    assert field.eps == pytest.approx(eps, rel=0.05)
    r = np.linalg.norm(RV, axis=1)
    assert np.abs(r - 1.0).max() < 0.15 * step


def test_a_part_with_a_thinner_wall_is_read_at_its_own_thickness():
    """A body's double wall and, above it, a part sculpted on its own at a quarter of the size and set in (the head ring's head,
    grafted on): its wall is a quarter as thick. Each is read at its own thickness, so both come out as their sheets; read with
    the body's thickness the small part's sheet was looked for three quarters of the body's half wall too deep."""
    from anatomy.ops.grow_mold import rebuild

    body_eps, head_eps, step = 0.03, 0.0075, 0.01
    centre = np.array([0.0, 1.6, 0.0])
    BV, BF = _sculpt(lambda P: np.linalg.norm(P, axis=1) - 1.0, [-1.1] * 3, [1.1] * 3, body_eps, 0.012)
    HV, HF = _sculpt(lambda P: np.linalg.norm(P - centre, axis=1) - 0.3, centre - 0.35, centre + 0.35, head_eps, 0.003)
    V, F = np.concatenate([BV, HV]), np.concatenate([BF, HF + len(BV)])
    RV, RF, field, facts = rebuild(V, F, step=step)
    assert field.eps == pytest.approx(body_eps, rel=0.05)
    assert field.eps_second == pytest.approx(head_eps, rel=0.1)
    assert 0.03 < field.second_share < 0.2
    at = V[F].mean(axis=1)
    assert np.median(field.eps_face[at[:, 1] > 1.25]) == pytest.approx(head_eps, rel=0.1)
    assert np.median(field.eps_face[at[:, 1] < 0.9]) == pytest.approx(body_eps, rel=0.05)
    # the field is zero on each sheet (the old single thickness read the small part's sheet as 0.0225 inside the wall)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(2000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    assert np.abs(field.values(centre + 0.3 * d)).max() < 0.25 * head_eps
    assert np.abs(field.values(d[d[:, 1] < 0.8])).max() < 0.25 * head_eps
    # and the mold is the two sheets
    head = RV[:, 1] > 1.25
    assert head.any() and (~head).any()
    assert np.abs(np.linalg.norm(RV[head] - centre, axis=1) - 0.3).max() < 0.3 * step
    assert np.abs(np.linalg.norm(RV[~head], axis=1) - 1.0).max() < 0.15 * step


def test_one_wall_thickness_has_no_second():
    """A sculpt as the generator made it has one thickness: no second is found, and every face has the first."""
    from anatomy.ops.grow_mold import rebuild

    V, F = _sculpt(lambda P: np.linalg.norm(P, axis=1) - 1.0, [-1.1] * 3, [1.1] * 3, 0.02, 0.008)
    _, _, field, _ = rebuild(V, F, step=0.01)
    assert field.eps_second == 0.0
    assert np.all(field.eps_face == field.eps)


def test_a_face_turned_off_the_grid_stays_on_the_sheet():
    """A block turned so its faces look along (1, 1, 1) and (-1, -1, -1), double walled: every face of the mold lies on the
    sheet. The old rebuild contoured the voxels half a voxel off along (-1, -1, -1), so the faces turned that way stood up to
    1.4 voxels out, past its snap's reach, as lumps."""
    from scipy.spatial.transform import Rotation

    from anatomy.ops.grow_mold import rebuild

    turn = Rotation.align_vectors([[1.0, 1.0, 1.0]], [[0.0, 0.0, 1.0]])[0].as_matrix()
    sdf = _box_sdf([0.0, 0.0, 0.0], [0.5, 0.4, 0.3], turn)
    eps, step = 0.012, 0.01
    V, F = _sculpt(sdf, [-0.8] * 3, [0.8] * 3, eps, 0.006)
    RV, RF, field, facts = rebuild(V, F, step=step)
    q = np.abs(RV @ turn) - np.array([0.5, 0.4, 0.3])
    faces = np.sum(q > -3.0 * step, axis=1) == 1  # on a face, three steps from its edges
    off = np.abs(sdf(RV[faces]))
    assert faces.sum() > 10_000
    assert np.percentile(off, 99) < 0.1 * step
    assert off.max() < 0.2 * step


def test_toes_closer_than_the_old_voxel_stay_apart():
    """Two toes whose sheets are three steps apart, double walled (the walls a step apart across the gap): the mold keeps them
    two, its gap the sheets' (the old voxels, four steps and blurred by one, fused them). Sheets closer than the wall, whose
    outer walls run together across the gap, stay joined as the sculpt shows them."""
    from anatomy.ops.grow_mold import components, rebuild

    step, eps = 0.01, 0.01
    for gap, pieces in ((0.03, 2), (0.012, 1)):
        a = _box_sdf([-(0.1 + gap / 2), 0.0, 0.0], [0.1, 0.5, 0.06])
        b = _box_sdf([0.1 + gap / 2, 0.0, 0.0], [0.1, 0.5, 0.06])
        V, F = _sculpt(lambda P: np.minimum(a(P), b(P)), [-0.3, -0.55, -0.1], [0.3, 0.55, 0.1], eps, 0.004)
        RV, RF, field, facts = rebuild(V, F, step=step)
        sizes = np.bincount(components(len(RV), RF)[RF[:, 0]])
        assert int((sizes > 0.01 * len(RF)).sum()) == pieces, gap  # (specks at the blocks' knife edges are dropped as stray)
        if pieces == 2:
            inner = RV[(np.abs(RV[:, 1]) < 0.45) & (np.abs(RV[:, 2]) < 0.05)]
            assert np.abs(inner[:, 0]).min() == pytest.approx(gap / 2, abs=0.15 * step)


def test_a_thin_rim_is_kept():
    """A wall with a rim three steps thick standing two centimetres off it (a lid's rim, an ear's) keeps the rim at its
    thickness (the old voxels were four steps, blurred by one); a sheet with no inside (a lash) keeps THIN steps."""
    from anatomy.ops.grow_mold import THIN, rebuild

    step, eps = 0.01, 0.012
    body = _box_sdf([0.0, 0.0, 0.0], [0.3, 0.5, 0.1])
    rim = _box_sdf([0.0, 0.0, 0.11], [0.2, 0.015, 0.03])
    lash = lambda P: np.maximum(np.abs(P[:, 1] + 0.15) - 1e-9, np.maximum(np.abs(P[:, 0]) - 0.2, np.abs(P[:, 2] - 0.13) - 0.03))
    V, F = _sculpt(lambda P: np.minimum(np.minimum(body(P), rim(P)), lash(P)), [-0.35, -0.55, -0.15], [0.35, 0.55, 0.22], eps, 0.003)
    RV, RF, field, facts = rebuild(V, F, step=step)
    for y0, half, z in ((0.0, 0.015, 0.125), (-0.15, 0.5 * THIN * step, 0.14)):
        band = RV[(np.abs(RV[:, 2] - z) < 0.01) & (np.abs(RV[:, 0]) < 0.15) & (np.abs(RV[:, 1] - y0) < 0.05)]
        assert len(band), y0
        assert band[:, 1].max() - y0 == pytest.approx(half, abs=0.25 * step)
        assert y0 - band[:, 1].min() == pytest.approx(half, abs=0.25 * step)


def test_digits_count_the_pieces_a_section_cuts():
    from anatomy.grow.sections import Slicer
    from anatomy.ops.grow_mold import digit_loops

    a = _box([-0.02, 0.0, 0.0], [0.015, 0.01, 0.1])
    b = _box([0.02, 0.0, 0.0], [0.015, 0.01, 0.1])
    two = Slicer(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + len(a[0])]))
    one = Slicer(*_box([0.0, 0.0, 0.0], [0.055, 0.01, 0.1]))
    planes = [np.array([0.0, 0.0, 0.04]), np.array([0.0, 0.0, 0.03])]
    axis = np.array([0.0, 0.0, 1.0])
    near = lambda c: abs(c[0]) < 0.06
    assert digit_loops(two, planes, axis, near, 1e-6) == [2, 2]
    assert digit_loops(one, planes, axis, near, 1e-6) == [1, 1]
    assert digit_loops(two, planes, axis, lambda c: c[0] > 0, 1e-6) == [1, 1]


def test_digits_count_a_join_only_where_the_mold_spans_two_toes():
    """Two toes apart in the sculpt: a mold that keeps them scores no join, one that fuses them scores one, and a mold whose
    toe ends short of a section (a tip standing past it by the wall) is no join."""
    from anatomy.grow.sections import Slicer
    from anatomy.ops.grow_mold import _overlap, pieces

    a = _box([-0.02, 0.0, 0.0], [0.015, 0.01, 0.1])
    b = _box([0.02, 0.0, 0.0], [0.015, 0.01, 0.1])
    short = _box([0.02, 0.0, -0.03], [0.015, 0.01, 0.04])
    sculpt = Slicer(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + len(a[0])]))
    o = np.array([0.0, 0.0, 0.03])
    axis = np.array([0.0, 0.0, 1.0])
    near = lambda c: True
    s = pieces(sculpt, o, axis, near, 1e-6)

    def joined(mold: Slicer) -> int:
        return sum(max(0, sum(_overlap(g, h, o, axis) for h in s) - 1) for g in pieces(mold, o, axis, near, 1e-6))

    assert joined(sculpt) == 0
    assert joined(Slicer(*_box([0.0, 0.0, 0.0], [0.055, 0.01, 0.1]))) == 1
    assert joined(Slicer(np.concatenate([a[0], short[0]]), np.concatenate([a[1], short[1] + len(a[0])]))) == 0
