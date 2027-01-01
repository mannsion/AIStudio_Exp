"""The skin solve (anatomy/grow/skin.py) on a synthetic mold: the fitted carrier with a known smooth bump on the belly, a
hair cap over the scalp and fused mitten hands. The skin must reach the bump, stay under the hair, keep five fingers, and
neither fold nor cross itself."""

import numpy as np
import pytest

from anatomy.grow import carrier
from anatomy.grow import skin as solver
from anatomy.grow.fitting import skin_mesh


@pytest.fixture(scope="module")
def solved():
    c = carrier.load()
    fit = carrier.default_fit(1.6, "t")
    prior = carrier.pose(fit).vertices
    V, F = skin_mesh(prior)
    skin = c.regions["skin"]
    normals = solver.vertex_normals(V, F)
    belly = np.array([0.0, 0.95, V[:, 2].max()])
    bump = 0.012 * np.exp(-np.sum((V - belly) ** 2, axis=1) / 0.07 ** 2)
    M = V + bump[:, None] * normals
    # a hair cap: the scalp lifted 25 mm, as its own shell
    local = np.full(len(prior), -1)
    local[skin] = np.arange(len(skin))
    scalp = local[c.regions["scalp"]]
    cap_faces = F[np.isin(F, scalp).all(axis=1)]
    cap = M + 0.025 * normals
    # mitten hands: each hand's vertices pulled to their mean across the palm (the fingers fused)
    for region in ("fingers_l", "fingers_r"):
        ids = local[c.regions[region]]
        M[ids] = 0.5 * M[ids] + 0.5 * M[ids].mean(axis=0)
    Vm = np.concatenate([M, cap])
    Fm = np.concatenate([F, cap_faces + len(M)])
    mold = solver.Mold(Vm, Fm)
    sf = solver.skin_faces(c)
    shoulders = min(prior[c.regions["neck"], 1])
    hair = solver.mark_hair(mold, prior, sf, shoulders, solver.head_faces(c, sf))
    result = solver.solve(mold, prior, {}, solver.Settings())
    return c, prior, result, hair, bump, local, normals


def test_reaches_the_bump_and_follows_the_body(solved):
    c, prior, result, hair, bump, local, normals = solved
    V = result.vertices
    skin = c.regions["skin"]
    order = np.argsort(bump)[-30:]
    top = skin[order]
    moved = np.einsum("ij,ij->i", V[top] - prior[top], normals[order])
    assert bump[order].mean() > 0.004
    assert moved.mean() > 0.75 * bump[order].mean()
    trusted = np.unique(np.concatenate([c.regions[r] for r in solver.TRUSTED]))
    dev = np.abs(result.deviation[trusted][np.isfinite(result.deviation[trusted])])
    assert dev.mean() < 0.0015


def test_hair_is_found_and_the_scalp_stays_under_it(solved):
    c, prior, result, hair, bump, local, normals = solved
    assert hair > 100
    scalp = c.regions["scalp"]
    lift = np.einsum("ij,ij->i", result.vertices[scalp] - prior[scalp], normals[local[scalp]])
    assert lift.max() < 0.025 - solver.HAIR_MIN + 0.002


def test_clean_topology_and_fingers(solved):
    c, prior, result, hair, bump, local, normals = solved
    faces = solver.skin_faces(c)
    assert solver.flipped(result.vertices, prior, faces) == 0
    assert solver.self_intersections(result.vertices, faces, prior, solver.contact_vertices(c)) == 0
    assert solver.digits_apart(result.vertices) == {"fingers_L": 5, "fingers_R": 5, "toes_L": 5, "toes_R": 5}
    assert solver.roughness(result.vertices, prior, c.faces.astype(np.int64), c.regions["skin"]) < 0.001


def test_roughness_sees_noise(solved):
    c, prior, result, *_ = solved
    noisy = prior + np.random.default_rng(1).normal(0.0, 0.001, prior.shape)
    assert solver.roughness(noisy, prior, c.faces.astype(np.int64), c.regions["skin"]) > 0.0015


def test_held_vertices_stay_where_the_solve_started(solved):
    c, prior, result, hair, bump, local, normals = solved
    # the belly's vertices held: the bump is not followed there, and is everywhere else
    belly = np.array([0.0, 0.95, prior[c.regions["torso"], 2].max()])
    torso = c.regions["torso"]
    hold = torso[np.linalg.norm(prior[torso] - belly, axis=1) < 0.05]
    assert len(hold) > 10
    from anatomy.grow.fitting import skin_mesh

    V, F = skin_mesh(prior)
    mold = solver.Mold(V + (bump[:, None] * normals), F)
    held = solver.solve(mold, prior, {}, solver.Settings(), hold=hold).vertices
    assert np.abs(held[hold] - prior[hold]).max() < 0.0006
    free = result.vertices
    assert np.linalg.norm(free[hold] - prior[hold], axis=1).mean() > 0.004


def test_the_mouths_bag_is_pressed_into_the_sculpts_room_without_turning_over():
    import open3d as o3d

    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    feats = carrier.features()
    seam = prior[feats["lip_seam"]].mean(axis=0)
    # a sculpt with a small jaw: a closed box about the mouth, 12 mm of it under the lip line and 25 mm behind it
    box = o3d.geometry.TriangleMesh.create_box(0.2, 0.1 + 0.012, 0.025 + 0.02)
    box.translate(np.array([-0.1, seam[1] - 0.012, seam[2] - 0.025]))
    mold = solver.Mold(np.asarray(box.vertices), np.asarray(box.triangles))
    out, scales = solver.stylised_prior(mold, prior, {}, pictured=True, mouth_placed=True)  # the mouth already seated
    bag = np.setdiff1d(c.regions["mouth"], feats["lip_seam"])
    assert prior[bag, 1].min() < seam[1] - 0.02, "the carrier's bag no longer reaches under the box"
    assert out[bag, 1].min() > seam[1] - 0.012 and out[bag, 2].min() > seam[2] - 0.025, "the bag left the sculpt"
    assert scales["mouth_bag_down_mm"] < 12.0
    faces = solver.skin_faces(c)
    assert solver.flipped(out, prior, faces[solver.seen_faces(c, faces)]) == 0, "what can be seen is untouched"
    assert solver.flipped(out, prior, faces[~solver.seen_faces(c, faces)]) <= 3
    others = np.setdiff1d(np.arange(len(prior)), np.concatenate([bag, c.regions["ear_l"], c.regions["ear_r"]]))
    assert np.abs(out[others] - prior[others]).max() < 1e-12


def test_a_part_swung_round_is_turned_not_turned_over():
    # a strip rolled up through 150 degrees (an ear swung out, a long arm bent): its far end faces the other way, and no
    # triangle is turned over; a vertex pushed through its neighbours on the rolled part is
    nx, ny = 40, 9
    gx, gy = np.meshgrid(np.arange(nx) * 0.005, np.arange(ny) * 0.005, indexing="ij")
    flat = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)], axis=1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, c_, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c_], axis=1), np.stack([a, c_, d], axis=1)])
    length = flat[:, 0].max()
    angle = np.radians(150.0) * flat[:, 0] / length
    radius = length / np.radians(150.0)
    rolled = np.stack([radius * np.sin(angle), flat[:, 1], radius * (1.0 - np.cos(angle))], axis=1)
    normal = lambda V: np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])  # noqa: E731
    naive = np.einsum("ij,ij->i", normal(rolled), normal(flat)) < 0
    assert naive.sum() > 100, "the roll no longer turns any normal past a right angle"
    assert solver.flipped(rolled, flat, faces) == 0
    pushed = rolled.copy()
    v = idx[32, 4]
    inward = np.array([-np.sin(angle[v]), 0.0, np.cos(angle[v])])  # the roll's own normal there
    pushed[v] += 0.004 * np.array([np.cos(angle[v]), 0.0, np.sin(angle[v])]) * 3.0  # along the strip, past its neighbour
    assert solver.flipped(pushed, flat, faces) > 0
    assert np.allclose(np.cross(inward, [0.0, 1.0, 0.0]) @ np.array([np.cos(angle[v]), 0.0, np.sin(angle[v])]), -1.0)


def test_the_hold_is_light_at_the_lips_seam_and_full_away_from_it():
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    feats = carrier.features()
    piece = np.unique(np.concatenate([c.regions["lips"], c.regions["mouth"]]))
    share = solver.hold_shares(prior, piece)
    at = {int(v): k for k, v in enumerate(piece)}
    assert all(share[at[int(v)]] == solver.HOLD_LIGHT for v in feats["lip_seam"])
    borders = np.concatenate([feats["lip_border_upper"], feats["lip_border_lower"]]).astype(int)
    assert np.mean([share[at[int(v)]] == 1.0 for v in borders]) > 0.9, "the lips' borders are no longer held in place"
    assert share.min() == solver.HOLD_LIGHT and share.max() == 1.0 and np.all(np.diff(np.sort(share)) >= 0)


def test_ridges_score_cloth_edges():
    import trimesh

    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    smooth = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    b = solver.ridge_score(np.asarray(box.vertices), np.asarray(box.faces), np.asarray(box.face_normals))
    s = solver.ridge_score(np.asarray(smooth.vertices), np.asarray(smooth.faces), np.asarray(smooth.face_normals))
    assert s.max() < 0.05 and b.max() > 0.5


def test_hair_covered_counts_points_inside_the_solid():
    import trimesh

    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    inside = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.101, 0.0]])
    outside = np.array([[0.0, 0.2, 0.0]])
    share = solver.hair_covered(np.concatenate([inside, outside]), np.asarray(ball.vertices), np.asarray(ball.faces))
    assert share == pytest.approx(0.75)


@pytest.mark.parametrize("hair_faces", [0, 6])
def test_a_bald_head_makes_no_hair_and_does_not_raise(hair_faces):
    """No hair faces, or a handful (a bald head's brows the colours took for hair), make no wearable, without an exception."""
    import open3d as o3d

    outer = o3d.geometry.TriangleMesh.create_sphere(0.1, 40)
    inner = o3d.geometry.TriangleMesh.create_sphere(0.095, 40)
    mold = solver.Mold(np.asarray(outer.vertices), np.asarray(outer.triangles))
    mold.hair[:hair_faces] = True
    HV, HF, info = solver.hair_part(mold, np.asarray(inner.vertices), np.asarray(inner.triangles, np.int64))
    assert len(HF) == 0 and len(HV) == 0
    assert info["faces"] == 0 and info["volumeL"] < solver.HAIR_LEAST_M3 * 1000.0


def _long_eared(prior: np.ndarray, gain: float = 1.4, swing_deg: float = 25.0):
    """The carrier's skin as a sculpt whose ears are lengthened (by 1 + `gain` at their tips) and swung out by `swing_deg`,
    each vertex as far as it stands off the skull (none where the ear joins the head)."""
    c = carrier.load()
    V, F = skin_mesh(prior)
    local = np.full(len(prior), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    for side in ("l", "r"):
        ec = solver.carrier_ear(prior, side)
        ids = local[c.regions[f"ear_{side}"]]
        root = ec["root"]
        t = (ec["tip"] - root) / np.linalg.norm(ec["tip"] - root)
        lift = np.clip((ec["standoff"](V[ids]) - 0.002) / 0.01, 0.0, 1.0)
        w = lift * lift * (3.0 - 2.0 * lift)
        rel = V[ids] - root
        rel = rel + (w * gain * np.maximum(rel @ t, 0.0))[:, None] * t
        axis = np.cross(t, ec["out"])
        axis /= np.linalg.norm(axis)
        V[ids] = root + solver._rotate(rel, axis, np.radians(swing_deg) * w)
    return V, F


@pytest.fixture(scope="module")
def long_ears():
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    V, F = _long_eared(prior)
    mold = solver.Mold(V, F)
    out, scales, found = prior.copy(), {}, {}
    solver.ears(mold, prior, out, scales, {}, found=found)
    follow = np.concatenate([e["follow"] for e in found.values()]) if found else None
    result = solver.solve(mold, out, {}, solver.Settings(), follow=follow,
                          tips={e["tip_id"]: e["tip"] for e in found.values()})
    return c, prior, mold, out, found, result


def test_a_long_sculpt_ear_is_found_and_shaped_without_folding(long_ears):
    c, prior, mold, out, found, result = long_ears
    assert set(found) == {"l", "r"}, "the sculpt's long ears were not found"
    faces = solver.skin_faces(c)
    outer = faces[solver.seen_faces(c, faces)]
    for side, ear in found.items():
        assert ear["length"] > solver.EAR_LONG * ear["carrier"]["length"]
        root = ear["carrier"]["root"]
        ids = c.regions[f"ear_{side}"]
        below = ids[(prior[ids] - root) @ (ear["carrier"]["tip"] - root) <= 0.0]
        # the lobe and the head about the ear stay (the widening's smoothed share leaves them a fraction of a millimetre)
        assert len(below) and np.linalg.norm(out[below] - prior[below], axis=1).max() < 0.002, "the lobe grew with the blade"
        skull = ear["carrier"]["skull"]
        assert np.linalg.norm(out[skull] - prior[skull], axis=1).max() < 0.001, "the head about the ear moved"
        # the shaping brings the tip near the sculpt's; the solve takes it the rest of the way
        assert np.linalg.norm(out[ear["tip_id"]] - ear["tip"]) < 0.006, "the shaped ear's tip is not near the sculpt's"
    assert solver.flipped(out, prior, outer) == 0, "the shaping turned triangles over"
    assert solver.self_intersections(out, outer, prior, solver.contact_vertices(c)) == 0


def test_the_solve_recovers_a_long_sculpt_ear(long_ears):
    c, prior, mold, out, found, result = long_ears
    faces = solver.skin_faces(c)
    outer = faces[solver.seen_faces(c, faces)]
    V = result.vertices
    for side, ear in found.items():
        m = solver.ear_measures(V, outer, mold, ear)
        assert m["tipMm"] < 3.0, f"{side}: the ear's tip is {m['tipMm']:.1f} mm from the sculpt's"
        assert m["pastMm"] < 3.0
        assert m["sculptMm"] < 2.0 and m["skinMm"] < 2.0, f"{side}: {m}"
    assert solver.flipped(V, prior, outer) == 0
    assert solver.self_intersections(V, outer, prior, solver.contact_vertices(c)) == 0


def test_ordinary_and_hidden_ears_are_left_alone(long_ears):
    c, prior, *_ = long_ears
    V, F = skin_mesh(prior)
    out, found = prior.copy(), {}
    solver.ears(solver.Mold(V, F), prior, out, {}, {}, found=found)
    assert found == {} and np.array_equal(out, prior), "an ordinary ear was shaped"
    # the long ears under hair: no ear is found there
    V, F = _long_eared(prior)
    mold = solver.Mold(V, F)
    local = np.full(len(prior), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    ears = np.concatenate([local[c.regions["ear_l"]], local[c.regions["ear_r"]]])
    mold.hair[np.isin(F, ears).any(axis=1)] = True
    found = {}
    solver.ears(mold, prior, prior.copy(), {}, {}, found=found)
    assert found == {}, "an ear under hair was shaped"
    # nor when only the head's shape told the hair (an ear may then be a strand): the scale is held to EAR_SCALE_SHAPE
    found = {}
    solver.ears(solver.Mold(*_long_eared(prior)), prior, prior.copy(), {}, {}, solver.EAR_SCALE_SHAPE, found=found)
    assert found == {}


def _sphere_skin():
    """A low sphere (radius 0.1 m, about 6 mm edges) with UVs, and a fine mold of it: a cap from z > 0.05 stands 2.5 mm out as
    a whole (an offset the solve did not take, a step at its rim) and a small bump (1 mm, sigma 8 mm) sits on +x."""
    import trimesh

    low = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    V, F = np.asarray(low.vertices, np.float64), np.asarray(low.faces, np.int64)
    uv = np.stack([0.5 + np.arctan2(V[:, 2], V[:, 0]) / (2 * np.pi), 0.5 + np.arcsin(V[:, 1] / 0.1) / np.pi], axis=1)
    hi = trimesh.creation.icosphere(subdivisions=7, radius=0.1)
    MV, MF = np.asarray(hi.vertices, np.float64), np.asarray(hi.faces, np.int64)
    n = MV / np.linalg.norm(MV, axis=1, keepdims=True)
    tip = np.array([0.1, 0.0, 0.0])
    lift = 0.001 * np.exp(-np.sum((MV - tip) ** 2, axis=1) / (2 * 0.008 ** 2))
    lift += 0.0025 * (MV[:, 2] > 0.05)
    return V, F, uv, solver.Mold(MV + lift[:, None] * n, MF), tip


def test_detail_lies_on_the_mold_with_its_forms_and_no_step():
    """The fine surface follows the mold in full where it is measured: the bump (1 mm) and the cap standing 2.5 mm out as a
    whole (a large form the old cleaning took out as the solve's offset), its sharp rim ramped over a few millimetres."""
    V, F, uv, mold, tip = _sphere_skin()
    HV, HF, HUV, HFUV, info = solver.detail(mold, V, F, uv, F.copy(), np.ones(len(V)))
    from anatomy.grow import relief

    fine = relief.subdivided(V, F, uv, F)
    assert np.array_equal(HF, fine.faces) and len(HUV) == len(fine.uv)
    r = np.linalg.norm(HV, axis=1)
    at_tip = int(np.argmin(np.linalg.norm(fine.vertices - tip, axis=1)))
    assert abs(r[at_tip] - 0.101) < 0.15e-3, f"the bump's top is {(r[at_tip] - 0.1) * 1000:.2f} mm out, not 1"
    plain = (fine.vertices[:, 2] < 0.03) & (np.linalg.norm(fine.vertices - tip, axis=1) > 0.04)
    assert np.abs(r[plain] - 0.1).max() < 0.15e-3
    cap = fine.vertices[:, 2] > 0.07
    assert np.abs(r[cap] - 0.1025).max() < 0.2e-3, "the cap was not followed"
    assert info["residualP95Mm"] < 0.2
    assert info["stepAfterMm"] < info["stepBeforeMm"]  # the rim is a ramp, not the rays' step ...
    assert info["slopeMax"] < 1.0  # ... never steeper than 45 degrees an edge


def test_detail_drops_a_crumb():
    """A spike on the mold (a crumb: 3 mm out over a few of its vertices) is not followed."""
    V, F, uv, mold, tip = _sphere_skin()
    MV = mold.V.copy()
    spot = np.array([0.0, -0.1, 0.0])
    n = MV / np.linalg.norm(MV, axis=1, keepdims=True)
    MV += (0.003 * (np.linalg.norm(MV - spot, axis=1) < 0.0025))[:, None] * n
    crumb = solver.Mold(MV, mold.F)
    HV, *_, info = solver.detail(crumb, V, F, uv, F.copy(), np.ones(len(V)))
    near = np.linalg.norm(HV - spot, axis=1) < 0.004
    assert (np.linalg.norm(HV[near], axis=1) - 0.1).max() < 0.5e-3


def test_detail_keeps_the_held_parts():
    V, F, uv, mold, tip = _sphere_skin()
    allow = np.where(V[:, 0] > 0.07, 0.0, 1.0)  # the bump's side held
    HV, HF, *_ = solver.detail(mold, V, F, uv, F.copy(), np.ones(len(V)), allow=allow)
    from anatomy.grow import relief

    fine = relief.subdivided(V, F, uv, F)
    at_tip = int(np.argmin(np.linalg.norm(fine.vertices - tip, axis=1)))
    assert np.linalg.norm(HV[at_tip]) - 0.1 < 0.2e-3, "the bump on the held side was followed"


def test_the_cranium_under_the_hair_is_the_skulls_not_the_hairs():
    # the sculpt: the carrier with its scalp lifted 8 mm by hair that rises into a bun 30 mm high at the back (one closed
    # solid, the scalp's faces hair): the cranium under it keeps the fitted skull's form, placed by the bare head and inside
    # the hair; the bun never shapes it
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    V, F = skin_mesh(prior)
    local = np.full(len(prior), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    normals = solver.vertex_normals(V, F)
    scalp = local[c.regions["scalp"]]
    top = V[scalp].mean(axis=0) + np.array([0.0, 0.08, -0.05])
    bun = 0.03 * np.exp(-np.sum((V - top) ** 2, axis=1) / 0.04 ** 2)
    lift = np.zeros(len(V))
    lift[scalp] = 1.0
    A = solver.adjacency(len(V), F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(4):  # the hair's edge eased onto the skin
        lift = 0.5 * lift + 0.5 * (A @ lift) / deg
    mold = solver.Mold(V + ((0.008 + bun) * lift)[:, None] * normals, F)
    mold.hair = np.isin(F, scalp).all(axis=1)
    ring = np.setdiff1d(local[c.regions["head"]], scalp)
    X, info = solver.cranium(mold, V, F, scalp, ring)
    assert info["covered"] == len(scalp) and all(0.96 < s < 1.04 for s in info["scale"])
    assert info["insideMm"] >= solver.HAIR_MIN * 1000.0 - 1.0
    under_bun = bun[scalp] > 0.015
    off = np.einsum("ij,ij->i", X - V[scalp], normals[scalp])
    assert under_bun.any() and np.abs(off[under_bun]).max() < 0.004, "the bun pulled the cranium up"
    assert solver.cranium(mold, V, F, np.zeros(0, np.int64), ring) == (None, {})


def test_thin_slabs_of_the_sculpt_are_marked():
    import trimesh

    body = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    fin = trimesh.creation.box(extents=(0.001, 0.06, 0.04))
    fin.apply_translation((0.0, 0.0, 0.07))
    slab = trimesh.creation.box(extents=(0.06, 0.06, 0.004))
    slab.apply_translation((0.0, 0.0, -0.08))
    V = np.concatenate([body.vertices, fin.vertices, slab.vertices])
    n1, n2 = len(body.vertices), len(fin.vertices)
    F = np.concatenate([body.faces, fin.faces + n1, slab.faces + n1 + n2])
    mold = solver.Mold(V, F)
    nb, nf = len(body.faces), len(fin.faces)
    big = mold.face_area > 1e-4
    assert not mold.thin[:nb].any(), "a solid is no slab"
    assert mold.thin[nb:nb + nf][big[nb:nb + nf]].all(), "a 1 mm fin is a slab"
    assert not mold.thin[nb + nf:].any(), "4 mm is surface"


def test_folds_about_counts_only_what_turned_about_the_given_vertices():
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    faces = solver.skin_faces(c)
    seen = solver.seen_faces(c, faces)
    contact = solver.contact_vertices(c)
    tip = int(carrier.features()["nose_tip"][0])
    folded = prior.copy()
    folded[tip] -= np.array([0.0, 0.0, 0.03])
    assert solver.folds_about(prior, prior, faces, seen, np.array([tip]), contact) == 0
    assert solver.folds_about(folded, prior, faces, seen, np.array([tip]), contact) > 0
    far = c.regions["foot_l"][:5]
    assert solver.folds_about(folded, prior, faces, seen, far, contact) == 0


def test_a_seated_piece_is_held_and_its_outer_part_follows_the_sculpt(solved):
    c, prior, result, hair, bump, local, normals = solved
    belly = np.array([0.0, 0.95, prior[c.regions["torso"], 2].max()])
    torso = c.regions["torso"]
    d = np.linalg.norm(prior[torso] - belly, axis=1)
    ids = torso[d < 0.06]
    share = np.where(d[d < 0.06] < 0.03, 1.0, 0.5)
    V, F = skin_mesh(prior)
    mold = solver.Mold(V + (bump[:, None] * normals), F)
    got = solver.solve(mold, prior, {}, solver.Settings(), seat=(ids, share)).vertices
    full = ids[share >= 1.0]
    assert np.abs(got[full] - prior[full]).max() < 0.001
    outer = ids[share < 1.0]
    assert np.linalg.norm(got[outer] - prior[outer], axis=1).mean() > 0.1 * np.linalg.norm(result.vertices[outer] - prior[outer], axis=1).mean()


def _capped_head(lift_mm: float, bun_mm: float):
    """The carrier's skin and a sculpt of it: its scalp lifted by `lift_mm` of hair (every scalp face hair) rising into a bun `bun_mm`
    high at the back, the hair's edge eased onto the skin. Returns the skin, its faces, the sculpt, the scalp and the bun's height."""
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    V, F = skin_mesh(prior)
    local = np.full(len(prior), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    normals = solver.vertex_normals(V, F)
    scalp = local[c.regions["scalp"]]
    top = V[scalp].mean(axis=0) + np.array([0.0, 0.08, -0.05])
    bun = bun_mm / 1000.0 * np.exp(-np.sum((V - top) ** 2, axis=1) / 0.04 ** 2)
    lift = np.zeros(len(V))
    lift[scalp] = 1.0
    A = solver.adjacency(len(V), F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(4):
        lift = 0.5 * lift + 0.5 * (A @ lift) / deg
    mold = solver.Mold(V + ((lift_mm / 1000.0 + bun) * lift)[:, None] * normals, F)
    mold.hair = np.isin(F, scalp).all(axis=1)
    return V, F, mold, scalp, bun, normals, local, c


def test_the_cranium_under_a_tight_cap_is_where_the_sculpt_says_not_the_fitted_skulls():
    # a head sculpted on its own: the hair is a cap on the skull, so the skull lies CAP_THICKNESS inside the hair's surface wherever the
    # fitted skull is too small or too big (here 14 mm of hair over it: 10 mm out), and a bun on top never shapes it
    V, F, mold, scalp, bun, normals, local, c = _capped_head(14.0, 30.0)
    ring = np.setdiff1d(local[c.regions["head"]], scalp)
    X, info = solver.cranium_cap(mold, V, F, scalp, ring)
    off = np.einsum("ij,ij->i", X - V[scalp], normals[scalp])
    free = bun[scalp] < 0.0005
    assert info["covered"] == len(scalp) and info["scale"] == [1.0, 1.0, 1.0] and info["hitShare"] > 0.99
    want = 0.014 - solver.CAP_THICKNESS  # (the hair thins out toward its edge: the skull is not past it anywhere, and at it in the middle)
    assert free.any() and abs(float(np.median(off[free])) - want) < 0.002 and off[free].max() < want + 0.0015, "the skull is not under the cap"
    under_bun = bun[scalp] > 0.015
    assert under_bun.any() and off[under_bun].max() < 0.014 + 0.012, "the bun lifted the skull"
    depth = solver.cap_depth(mold, V, F, scalp)  # the fitted skull is inside the hair by 14 mm ...
    assert np.median(depth) > 0.009
    moved = V.copy()
    moved[scalp] = X
    assert abs(float(np.median(solver.cap_depth(mold, moved, F, scalp))) - solver.CAP_THICKNESS) < 0.0015  # ... and the placed one by the cap
    assert solver.cranium_cap(mold, V, F, np.zeros(0, np.int64), ring) == (None, {})


def test_a_cap_over_the_skull_is_a_hair_solid_and_the_thin_shell_is_not_lost():
    import open3d as o3d

    outer = o3d.geometry.TriangleMesh.create_sphere(0.1, 40)
    inner = o3d.geometry.TriangleMesh.create_sphere(0.096, 40)  # a cap 4 mm thick
    mold = solver.Mold(np.asarray(outer.vertices), np.asarray(outer.triangles))
    mold.hair[:] = True
    skin_v, skin_f = np.asarray(inner.vertices), np.asarray(inner.triangles, np.int64)
    HV, HF, info = solver.hair_part(mold, skin_v, skin_f, cap=True)
    assert len(HF) > 0 and info["volumeL"] > 0.6 * (4.0 / 3.0 * np.pi * (0.1 ** 3 - 0.096 ** 3)) * 1000.0
    assert solver.hair_covered(np.asarray(outer.vertices), HV, HF) > 0.98
    # and sheets that enclose nothing (a bun's strands, a nape's wisps) are hair too
    sheet = o3d.geometry.TriangleMesh.create_sphere(0.1, 40)
    keep = np.asarray(sheet.triangles)[np.asarray(sheet.vertices)[np.asarray(sheet.triangles)].mean(axis=1)[:, 2] > 0.0]
    open_mold = solver.Mold(np.asarray(sheet.vertices), keep)  # the front half of a sphere: no inside at all
    open_mold.hair[:] = True
    OV, OF, oinfo = solver.hair_part(open_mold, skin_v, skin_f, cap=True)
    assert len(OF) > 0 and solver.hair_covered(np.asarray(sheet.vertices)[np.unique(keep)], OV, OF) > 0.9


def test_head_gaps_reads_how_far_the_skins_head_lies_inside_the_sculpts():
    c = carrier.load()
    V = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    faces = solver.skin_faces(c)
    normals = solver.vertex_normals(V, faces)
    head = np.setdiff1d(np.union1d(c.regions["head"], c.regions["face"]), np.union1d(c.regions["ear_l"], c.regions["ear_r"]))
    for gap in (0.005, -0.003):
        mold = solver.Mold(V + gap * normals, faces)
        got = solver.head_gaps(V, faces, mold, head)
        assert len(got["rows"]) >= 6
        # a skin 5 mm inside the sculpt reads about 5 mm; 3 mm outside it reads outside by about 3
        if gap > 0:
            assert 3.0 < got["medianMm"] < 7.0 and got["outsideMm"] < 1.0
        else:
            assert got["outsideMm"] > 1.5


def test_the_bare_face_keeps_its_own_stiffness_and_only_the_hair_raises_it():
    log_rho = np.log(np.array([0.01, 0.05, 0.1, 1.0, 4.0]))  # the nose, the face, the head, a body's, an ear's
    assert np.allclose(solver.scalp_stiffness(log_rho, np.zeros(5)), log_rho)  # no hair near: untouched
    assert np.allclose(solver.scalp_stiffness(log_rho, np.ones(5)), np.log(solver.HAIR_STIFFNESS))  # under it: the scalp's
    half = solver.scalp_stiffness(log_rho, np.full(5, 0.5))
    assert np.all(half > log_rho[0]) and half[0] < np.log(solver.HAIR_STIFFNESS)  # in between: between


def test_the_mouth_bag_stays_under_the_noses_base():
    # a small face's nose sits close over its lip: a bag pressed up 18 mm passed through the skin under the nostrils
    c = carrier.load()
    feats = carrier.features()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    import open3d as o3d

    V, F = skin_mesh(prior)
    solid = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V * 1.4), o3d.utility.Vector3iVector(F.astype(np.int32)))  # roomy: no wall near
    mold = solver.Mold(np.asarray(solid.vertices), np.asarray(solid.triangles))
    out, scales = solver.stylised_prior(mold, prior, {}, {}, pictured=True, mouth_placed=True)
    seam_y = float(out[feats["lip_seam"], 1].mean())
    base_y = float(out[np.asarray(feats["nose_base"], np.int64), 1].min())
    bag_top = float(out[np.setdiff1d(c.regions["mouth"], feats["lip_seam"]), 1].max())
    assert bag_top <= base_y - solver.MOUTH_BAG_NOSE + 1e-6 or scales["mouth_bag_up_mm"] <= solver.MOUTH_BAG_LEAST * 1000.0 + 1e-6
