"""The sculpt's relief as a cleaned height and a tangent-space normal map (anatomy/grow/relief.py), on synthetic planes: a bump
comes back with its slope and sign where it is, a step leaves no ridge, a held part stays flat, a mirrored UV island turns its
tangents' handedness, texels outside the charts copy the chart, and the contact sheet shades with the map."""

import numpy as np
import pytest

from anatomy.grow import look, relief
from anatomy.grow.meshio import Part

SIZE = 0.1  # metres: each plane's side
N = 41  # vertices along a side (2.5 mm edges; 0.6 mm once subdivided twice)
MAP = 256


def plane(x0: float, u0: float, mirror: bool = False):
    s = np.linspace(-SIZE / 2, SIZE / 2, N)
    X, Y = np.meshgrid(s, s)
    V = np.stack([X.ravel() + x0, Y.ravel(), np.zeros(X.size)], axis=1)
    i = np.arange(N * N).reshape(N, N)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])  # facing +z
    u = (X.ravel() + SIZE / 2) / SIZE * 0.4
    uv = np.stack([u0 + (0.4 - u if mirror else u), 0.05 + (Y.ravel() + SIZE / 2) / SIZE * 0.9], axis=1)
    return V, F, uv


def two_planes():
    """Island A (u along +x) at x = -0.06, island B (u along -x: mirrored) at x = +0.06, apart in UV."""
    Va, Fa, uva = plane(-0.06, 0.05)
    Vb, Fb, uvb = plane(0.06, 0.55, mirror=True)
    V = np.concatenate([Va, Vb])
    F = np.concatenate([Fa, Fb + len(Va)])
    return V, F, np.concatenate([uva, uvb]), F.copy()


def bump(P: np.ndarray, centre, height=0.001, sigma=0.006) -> np.ndarray:
    return height * np.exp(-np.sum((P[:, :2] - np.asarray(centre)) ** 2, axis=1) / (2 * sigma ** 2))


def bump_normal(p, centre, height=0.001, sigma=0.006) -> np.ndarray:
    h = bump(np.asarray(p)[None], centre, height, sigma)[0]
    g = -h * (np.asarray(p[:2]) - np.asarray(centre)) / sigma ** 2
    n = np.array([-g[0], -g[1], 1.0])
    return n / np.linalg.norm(n)


def locate(V, F, p):
    """The triangle of the flat mesh under (x, y) and its barycentrics."""
    a, b, c = V[F[:, 0], :2], V[F[:, 1], :2], V[F[:, 2], :2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    l0 = ((b[:, 1] - c[:, 1]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[1] - c[:, 1])) / den
    l1 = ((c[:, 1] - a[:, 1]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1])) / den
    l2 = 1 - l0 - l1
    k = int(np.flatnonzero((l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9))[0])
    return k, np.array([[l0[k], l1[k], l2[k]]])


def decoded(V, F, uv, m: relief.Map, p) -> np.ndarray:
    part = Part("skin", V, F, uv=uv, face_uv=F, normals=m.normals, tangents=m.tangents, normal_map=m.image)
    k, w = locate(V, F, p)
    return look.mapped_normals(part, np.array([k]), w, m.normals)[0]


@pytest.fixture(scope="module")
def bumped():
    """A bump on each island, measured everywhere (no unknown, nothing held)."""
    V, F, uv, FUV = two_planes()
    fine = relief.subdivided(V, F, uv, FUV)
    centres = [(-0.06 + 0.01, 0.005), (0.06 + 0.01, 0.005)]
    h = bump(fine.vertices, centres[0]) + bump(fine.vertices, centres[1])
    cleaned, info = relief.clean(fine, h, np.ones(len(h), bool))
    m = relief.bake(V, F, uv, FUV, fine, cleaned, size=MAP)
    return V, F, uv, FUV, fine, centres, cleaned, info, m


def test_a_bump_comes_back_with_its_slope_and_sign(bumped):
    V, F, uv, FUV, fine, centres, cleaned, info, m = bumped
    top = np.argmin(np.sum((fine.vertices[:, :2] - centres[0]) ** 2, axis=1))
    # the 20 mm average and the 3 mm grain take out a little of a 6 mm bump
    assert 0.65e-3 < cleaned[top] < 1.0e-3
    raised = relief.solver.vertex_normals(fine.vertices + cleaned[:, None] * fine.normals, fine.faces)
    for c in centres:  # both islands: the plain one and the mirrored one
        for dx, dy in ((0.006, 0.0), (-0.006, 0.0), (0.0, 0.006), (0.004, -0.004)):
            p = np.array([c[0] + dx, c[1] + dy, 0.0])
            k, w = locate(fine.vertices, fine.faces, p)
            want = w[0] @ raised[fine.faces[k]]
            want /= np.linalg.norm(want)
            got = decoded(V, F, uv, m, p)
            assert np.degrees(np.arccos(np.clip(got @ want, -1, 1))) < 1.5, (c, dx, dy, got, want)
            # leaning the bump's way, nearly as steeply
            exact = bump_normal(p, c)
            assert np.sign(got[0]) == np.sign(exact[0]) or abs(exact[0]) < 1e-6
            assert np.sign(got[1]) == np.sign(exact[1]) or abs(exact[1]) < 1e-6
            assert 0.6 < np.linalg.norm(got[:2]) / np.linalg.norm(exact[:2]) < 1.05
        far = np.array([c[0] - 0.035, c[1] - 0.035, 0.0])
        np.testing.assert_allclose(decoded(V, F, uv, m, far), [0, 0, 1], atol=0.01)
    # on island A, u runs along +x: the map's red rises on the bump's +x flank (the normal leans toward +x)
    px = int((0.05 + (0.016 + SIZE / 2) / SIZE * 0.4) * MAP)
    py = int((1 - (0.05 + (0.005 + SIZE / 2) / SIZE * 0.9)) * MAP)
    assert m.image[py, px, 0] > 135 and abs(int(m.image[py, px, 1]) - 128) < 4
    assert 3.0 < m.info["tiltMaxDeg"] < 7.0  # the bump's steepest flank: atan(0.1) = 5.8 degrees, a little less cleaned


def test_a_step_leaves_no_ridge():
    V, F, uv, FUV = two_planes()
    fine = relief.subdivided(V, F, uv, FUV)
    # a patch moved as a whole 3 mm off the base, nothing measured around it (the solve standing off the mold)
    disc = np.linalg.norm(fine.vertices[:, :2] - (-0.06, 0.0), axis=1) < 0.03
    hi = fine.vertices + np.where(disc, 0.003, 0.0)[:, None] * fine.normals
    h, known = relief.heights(fine, hi)
    assert known.sum() == disc.sum()
    cleaned, info = relief.clean(fine, h, known)
    assert info["stepBeforeMm"] > 2.9
    assert info["stepAfterMm"] < 0.15
    assert np.abs(cleaned).max() < 0.4e-3
    # two levels both measured, a jump between them within one edge (a ray that met another layer)
    h2 = np.where(fine.vertices[:, 0] < 0.06, 0.0005, 0.0025)
    cleaned2, info2 = relief.clean(fine, h2, np.ones(len(h2), bool))
    near = np.abs(fine.vertices[:, 0] - 0.06) < 0.001
    assert info2["brokenVertices"] > 0
    assert np.abs(cleaned2[near]).max() < 2e-5
    assert np.abs(cleaned2).max() < 0.6e-3  # of the 2 mm jump only a slope over centimetres is left (tilts below)
    assert info2["stepAfterMm"] < 0.15
    m = relief.bake(V, F, uv, FUV, fine, cleaned2, size=MAP)
    assert m.info["tiltMaxDeg"] < 3.0


def test_a_held_part_stays_flat():
    V, F, uv, FUV = two_planes()
    allow = np.where(np.abs(V[:, 0] - (-0.06)) < 0.02, 0.0, 1.0)  # a strip across island A, the bump inside it
    fine = relief.subdivided(V, F, uv, FUV, allow)
    h = bump(fine.vertices, (-0.06, 0.0))
    cleaned, info = relief.clean(fine, h, np.ones(len(h), bool))
    strip = np.abs(fine.vertices[:, 0] - (-0.06)) < 0.02
    assert np.abs(cleaned[strip]).max() == 0.0
    assert info["heldTakenMm"] > 0.0
    m = relief.bake(V, F, uv, FUV, fine, cleaned, size=MAP)
    # every texel of the strip (u within 0.02 of the island's middle) is (0, 0, 1)
    u_mid = 0.05 + 0.2
    cols = slice(int((u_mid - 0.07) * MAP), int((u_mid + 0.07) * MAP))
    rows = slice(int(0.1 * MAP), int(0.9 * MAP))
    patch = m.image[rows, cols].reshape(-1, 3).astype(int)
    assert np.abs(patch - [128, 128, 255]).max() <= 1


def test_tangents_turn_their_handedness_on_a_mirrored_island():
    V, F, uv, FUV = two_planes()
    N = relief.solver.vertex_normals(V, F)
    T = relief.tangents(V, F, uv, FUV, N)
    a = V[:, 0] < 0
    np.testing.assert_allclose(T[a, :3], np.tile([1.0, 0.0, 0.0], (a.sum(), 1)), atol=1e-9)
    assert (T[a, 3] == 1.0).all()
    np.testing.assert_allclose(T[~a, :3], np.tile([-1.0, 0.0, 0.0], ((~a).sum(), 1)), atol=1e-9)
    assert (T[~a, 3] == -1.0).all()
    # either way cross(normal, tangent) * w runs along +v, which is +y on both islands
    B = np.cross(N, T[:, :3]) * T[:, 3:4]
    np.testing.assert_allclose(B, np.tile([0.0, 1.0, 0.0], (len(V), 1)), atol=1e-9)


def test_texels_outside_the_charts_copy_the_chart(bumped):
    V, F, uv, FUV, fine, centres, cleaned, info, m = bumped
    from anatomy.grow.paint import rasterise_uv

    texels = rasterise_uv(fine.uv, fine.face_uv, MAP)
    covered = np.zeros(MAP * MAP, bool)
    covered[texels.index] = True
    covered = covered.reshape(MAP, MAP)
    assert 0.3 < covered.mean() < 0.9
    from scipy import ndimage

    _, (r, c) = ndimage.distance_transform_edt(~covered, return_indices=True)
    np.testing.assert_array_equal(m.image, m.image[r, c])  # every texel is its nearest chart texel's
    # beside island A's right edge the gutter carries the edge's values, not a flat default
    edge = int(0.45 * MAP) - 1
    while not covered[MAP // 2, edge]:
        edge -= 1
    np.testing.assert_array_equal(m.image[:, edge + 1][covered[:, edge]], m.image[:, edge][covered[:, edge]])


def test_heights_read_a_fine_skin_as_stored():
    """skin.hi.glb stores one vertex per vertex and UV: heights reads it back on the subdivided topology."""
    V, F, uv, FUV = two_planes()
    FUV = FUV.copy()
    uv = np.concatenate([uv, uv[:5] + 0.001])
    FUV[0] = len(uv) - 5 + np.arange(3)  # a seam: three corners with UVs of their own
    fine = relief.subdivided(V, F, uv, FUV)
    h = bump(fine.vertices, (-0.06, 0.0))
    hi = fine.vertices + h[:, None] * fine.normals
    pairs = np.unique(np.stack([fine.faces.reshape(-1), fine.face_uv.reshape(-1)], 1), axis=0)
    assert len(pairs) > len(fine.vertices)
    got, known = relief.heights(fine, hi[pairs[:, 0]])
    np.testing.assert_allclose(got, h, atol=1e-12)
    with pytest.raises(ValueError):
        relief.heights(fine, hi[:-7])


def test_the_contact_sheet_shades_with_the_map():
    V, F, uv, FUV = two_planes()
    fine = relief.subdivided(V, F, uv, FUV)
    h = bump(fine.vertices, (-0.05, 0.005), height=0.003)  # 3 mm over 6 mm: flanks turned about 17 degrees
    cleaned, _ = relief.clean(fine, h, np.ones(len(h), bool))
    m = relief.bake(V, F, uv, FUV, fine, cleaned, size=MAP)
    focus = {"face": (np.array([-0.05, 0.005, 0.0]), 0.02, (0.0, 0.0, 1.0))}
    plain = Part("skin", V, F, uv=uv, face_uv=FUV, normals=m.normals)
    flat = Part("skin", V, F, uv=uv, face_uv=FUV, normals=m.normals, tangents=m.tangents,
                normal_map=np.tile(relief.FLAT, (MAP, MAP, 1)))
    mapped = Part("skin", V, F, uv=uv, face_uv=FUV, normals=m.normals, tangents=m.tangents, normal_map=m.image)
    a, b, c = (look.render([p], "face", 96, "clay", focus=focus).astype(int) for p in (plain, flat, mapped))
    assert np.abs(a - b).max() <= 2  # a flat map shades as no map
    assert np.abs(a - c).max() > 12  # the bump's flanks catch the light
    # the key light comes from above and the left: the bump's flank facing up is brighter than the one facing down
    column = c[:, 48].mean(axis=1)
    centre_px = 48 - int(0.005 / 0.02 * 48)  # the bump's centre, 5 mm above the frame's middle
    assert column[centre_px - 12] > column[centre_px + 12] + 5


def test_look_multiplies_vertex_colours_by_the_texture():
    V, F, uv = plane(0.0, 0.0)
    FUV = F
    tex = np.full((8, 8, 3), 128, np.uint8)
    colors = np.tile([1.0, 0.5, 0.25], (len(V), 1))
    focus = {"face": (np.array([0.0, 0.0, 0.0]), 0.02, (0.0, 0.0, 1.0))}
    both = look.render([Part("p", V, F, uv=uv, face_uv=FUV, colors=colors, texture=tex)], "face", 32, "color", focus=focus)
    only_c = look.render([Part("p", V, F, colors=colors)], "face", 32, "color", focus=focus)
    only_t = look.render([Part("p", V, F, uv=uv, face_uv=FUV, texture=tex)], "face", 32, "color", focus=focus)
    centre = (16, 16)
    np.testing.assert_allclose(both[centre].astype(float), only_c[centre].astype(float) * 128 / 255, atol=2)
    light = only_c[centre][0] / 255.0  # the light on white (the red channel of the colours is 1)
    np.testing.assert_allclose(only_t[centre].astype(float), 128 * light, atol=2)  # a texture alone draws as before


def test_bilinear_sampling_between_texel_centres():
    img = np.zeros((2, 2, 1), np.uint8)
    img[:, 1] = 255
    got = look.sample(img, np.array([[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]]))
    np.testing.assert_allclose(got[:, 0], [0.5, 0.0, 1.0], atol=1e-9)


# ------------------------------------------------------------------------------------------------------------ the fine skin


def sphere():
    import trimesh

    s = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    V, F = np.asarray(s.vertices, np.float64), np.asarray(s.faces, np.int64)
    uv = np.stack([0.5 + np.arctan2(V[:, 2], V[:, 0]) / (2 * np.pi), 0.5 + np.arcsin(V[:, 1] / 0.1) / np.pi], axis=1)
    return V, F, uv, F.copy()


def level2(V, F, uv, FUV):
    """The second subdivision level's positions (no relief): what skin.detail writes where nothing was measured."""
    return relief.subdivided(V, F, uv, FUV).vertices


def test_the_operator_is_the_first_levels_numbering():
    V, F, uv, FUV = sphere()
    source = relief.base_to_fine(F, len(V))
    X = np.random.default_rng(1).normal(size=(len(V), 4))
    *_, carried = relief.solver.subdivide(V, F, uv, FUV, X)
    np.testing.assert_allclose(relief.carry(source, X), carried)
    assert (source[:len(V), 0] == np.arange(len(V))).all() and (source[:len(V), 1] == np.arange(len(V))).all()
    # weights carried stay weights
    W = np.random.default_rng(2).random((len(V), 5))
    W /= W.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(relief.carry(source, W).sum(axis=1), 1.0)


def test_the_fine_skin_samples_the_fine_surface_and_keeps_the_seated_base():
    V, F, uv, FUV = sphere()
    hi = level2(V, F, uv, FUV)
    seat = V[:, 2] > 0.08  # a cap stands for the lids and lips
    skin = relief.fine_skin(V, F, uv, FUV, hi, seat)
    n1 = len(skin.vertices)
    assert n1 == len(V) + len(relief._edges(F)) and len(skin.faces) == 4 * len(F)
    far = skin.seat == 0
    # inscribed in the second level: on its surface, along its normal from the vertex's place on the base (no sliding)
    import open3d as o3d

    level = relief.subdivided(V, F, uv, FUV)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(hi.astype(np.float32)), o3d.core.Tensor(level.faces.astype(np.uint32)))
    gap = np.abs(scene.compute_signed_distance(o3d.core.Tensor(skin.vertices[far].astype(np.float32))).numpy())
    assert gap.max() < 2e-6
    lin = relief.carry(skin.source, V)
    off = skin.vertices - lin
    nrm = lin / np.linalg.norm(lin, axis=1, keepdims=True)
    slide = np.linalg.norm(off - np.einsum("ij,ij->i", off, nrm)[:, None] * nrm, axis=1)
    assert slide.max() < 0.05e-3  # along the normal only (the sphere's own sag aside)
    on = seat[skin.source[:, 0]] & seat[skin.source[:, 1]]
    np.testing.assert_allclose(skin.vertices[on], relief.carry(skin.source, V)[on], atol=1e-12)  # the base's own surface
    base_on = np.flatnonzero(seat)
    np.testing.assert_array_equal(skin.vertices[base_on], V[base_on])
    # the blend runs between the two surfaces, never outside them
    r = np.linalg.norm(skin.vertices, axis=1)
    lo = np.minimum(np.linalg.norm(relief.carry(skin.source, V), axis=1), np.linalg.norm(hi[:n1], axis=1))
    hi_r = np.maximum(np.linalg.norm(relief.carry(skin.source, V), axis=1), np.linalg.norm(hi[:n1], axis=1))
    assert (r >= lo - 0.05e-3).all() and (r <= hi_r + 0.05e-3).all()  # (the second level's chords sag a little)
    assert (skin.seat == 1).any() and (skin.seat == 0).any()
    # a corner rounds: the fine skin's faces turn less across their edges than the base's
    def dihedral(P, Fs):
        n = np.cross(P[Fs[:, 1]] - P[Fs[:, 0]], P[Fs[:, 2]] - P[Fs[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        from collections import defaultdict

        by = defaultdict(list)
        for k, f in enumerate(Fs):
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                by[(min(a, b), max(a, b))].append(k)
        pairs = np.array([v for v in by.values() if len(v) == 2])
        return np.degrees(np.arccos(np.clip((n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1), -1, 1)))
    assert np.median(dihedral(skin.vertices, skin.faces)) < 0.6 * np.median(dihedral(V, F))


def test_a_shape_carried_by_the_operator_is_the_shaped_base_subdivided_to_first_order():
    V, F, uv, FUV = sphere()
    seat = V[:, 2] > 0.08
    d = 0.004 * np.stack([np.sin(V[:, 1] / 0.03), np.cos(V[:, 0] / 0.04), np.sin(V[:, 2] / 0.05)], axis=1)  # smooth, 4 mm
    rest = relief.fine_skin(V, F, uv, FUV, level2(V, F, uv, FUV), seat).vertices
    shaped = relief.fine_skin(V + d, F, uv, FUV, level2(V + d, F, uv, FUV), seat).vertices
    source = relief.base_to_fine(F, len(V))
    error = np.linalg.norm((shaped - rest) - relief.carry(source, d), axis=1)
    assert error.max() < 0.1 * np.linalg.norm(d, axis=1).max()  # Loop's smoothing of a smooth shape differs a little


def test_the_fine_skins_map_holds_what_its_geometry_lacks():
    V, F, uv, FUV = two_planes()
    level = relief.subdivided(V, F, uv, FUV)
    h = bump(level.vertices, (-0.05, 0.005), height=0.001, sigma=0.002)  # narrower than the fine skin's edges carry
    hi = level.vertices + h[:, None] * level.normals
    skin = relief.fine_skin(V, F, uv, FUV, hi, np.zeros(len(V), bool))
    m = relief.fine_normal_map(skin, F, uv, FUV, hi, size=MAP)
    base = relief.bake(V, F, uv, FUV, level, h, size=MAP)
    assert 0.0 < m.info["tiltMeanDeg"] < base.info["tiltMeanDeg"]
    raised = relief.solver.vertex_normals(hi, level.faces)
    for dx, dy in ((0.002, 0.0), (-0.002, 0.0), (0.0, 0.002)):
        p = np.array([-0.05 + dx, 0.005 + dy, 0.0])
        k, w = locate(level.vertices, level.faces, p)
        want = w[0] @ raised[level.faces[k]]
        want /= np.linalg.norm(want)
        part = Part("skin", skin.vertices, skin.faces, uv=skin.uv, face_uv=skin.face_uv, normals=m.normals,
                    tangents=m.tangents, normal_map=m.image)
        kf, wf = locate(skin.vertices, skin.faces, p)
        got = look.mapped_normals(part, np.array([kf]), wf, m.normals)[0]
        assert np.degrees(np.arccos(np.clip(got @ want, -1, 1))) < 3.0, (dx, dy, got, want)


def test_on_the_carrier_the_lids_and_lips_stay_on_the_base():
    """The rig seats eyeballs and teeth against the base's lids and lips: the fine skin keeps every vertex of those parts
    (and every rim) exactly where the base has it, and the operator carries the carrier's own ids."""
    from anatomy.grow import carrier
    from anatomy.grow.fitting import skin_mesh

    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    V, F = skin_mesh(prior)
    ids = c.regions["skin"]
    keep = np.isin(c.faces, ids).all(axis=1)
    FUV = c.face_uvs[keep].astype(np.int64)
    uv = c.uvs.astype(np.float64)
    hi = relief.subdivided(V, F, uv, FUV).vertices
    seat = relief.seated(c.regions, ids)
    skin = relief.fine_skin(V, F, uv, FUV, hi, seat, relief.allowed(c.regions, ids))
    local = np.full(len(prior), -1)
    local[ids] = np.arange(len(ids))
    feats = carrier.features()
    for k in ("eye_opening_L", "eye_opening_R", "lip_seam"):
        rim = local[np.asarray(feats[k], np.int64).ravel()]
        rim = rim[rim >= 0]
        np.testing.assert_array_equal(skin.vertices[rim], V[rim])
    lids = local[c.regions["eye_l"]]
    np.testing.assert_array_equal(skin.vertices[lids], V[lids])
    # elsewhere the base vertices are the smooth surface's: the scalp moves (a faceted skull rounds)
    scalp = local[c.regions["scalp"]]
    assert np.median(np.linalg.norm(skin.vertices[scalp] - V[scalp], axis=1)) > 1e-5
    assert 50_000 < len(skin.vertices) < 60_000


def test_the_subdivisions_pull_inward_is_put_back():
    """Loop subdivision pulls a coarse convex skin inward; the cleaning keeps the base's own surface (where the solve put
    it): with nothing measured, the cleaned height lifts the subdivided surface back to the base's flat triangles' level."""
    import trimesh

    s = trimesh.creation.icosphere(subdivisions=2, radius=0.1)  # about 20 mm edges, like a thigh's
    V, F = np.asarray(s.vertices, np.float64), np.asarray(s.faces, np.int64)
    uv = np.stack([0.5 + np.arctan2(V[:, 2], V[:, 0]) / (2 * np.pi), 0.5 + np.arcsin(V[:, 1] / 0.1) / np.pi], axis=1)
    fine = relief.subdivided(V, F, uv, F)
    cleaned, info = relief.clean(fine, np.zeros(len(fine.vertices)), np.zeros(len(fine.vertices), bool))
    flat = np.linalg.norm(relief.subdivided(V, F, uv, F).vertices + fine.shrink[:, None] * fine.normals, axis=1).mean()
    pulled = np.linalg.norm(fine.vertices, axis=1).mean()
    back = np.linalg.norm(fine.vertices + cleaned[:, None] * fine.normals, axis=1).mean()
    assert flat - pulled > 0.5e-3  # the pull is real at this size ...
    assert abs(back - flat) < 0.1 * (flat - pulled)  # ... and put back
    assert info["shrinkBackMm"] > 0.5


def test_the_fit_follows_a_large_form_in_full_and_lets_the_unmeasured_die_away():
    V, F, uv, FUV = two_planes()
    fine = relief.subdivided(V, F, uv, FUV)
    P = fine.vertices
    # a broad form (3 mm over 3 cm: a pectoral) measured on island A's left part; nothing measured right of x = -0.05
    d = 0.003 * np.exp(-np.sum((P[:, :2] - (-0.08, 0.0)) ** 2, axis=1) / (2 * 0.015 ** 2))
    measured = P[:, 0] < -0.05
    d[(np.linalg.norm(P[:, :2] - (-0.09, 0.02), axis=1) < 0.0012)] += 0.004  # a crumb
    h, info = relief.fit(fine, d, measured)
    clean_d = 0.003 * np.exp(-np.sum((P[:, :2] - (-0.08, 0.0)) ** 2, axis=1) / (2 * 0.015 ** 2))
    inside = measured & (P[:, 0] < -0.06) & (np.linalg.norm(P[:, :2] - (-0.09, 0.02), axis=1) > 0.004)
    assert np.abs(h - clean_d)[inside].max() < 0.15e-3  # the form in full (of 3 mm)
    crumb = np.linalg.norm(P[:, :2] - (-0.09, 0.02), axis=1) < 0.001
    assert (h[crumb] - clean_d[crumb]).max() < 0.5e-3 and info["outliers"] > 0  # the crumb dropped
    edge = (P[:, 0] > -0.05) & (np.abs(P[:, 1]) < 0.01)
    at = lambda x: h[edge][np.argmin(np.abs(P[edge, 0] - x))]  # noqa: E731
    assert at(-0.045) > at(-0.035) > at(-0.02) and abs(at(-0.015)) < 0.25 * abs(at(-0.049))  # dies away over BAND_M
    assert info["slopeMax"] < 0.4 and info["stepAfterMm"] < 0.2


def test_a_feature_narrower_than_the_fine_skin_turns_no_triangle_over():
    """A nipple-like spike (4 mm high, 1 mm wide) on the second level: the fine skin's vertices about it, met on its walls,
    would turn triangles over; their offsets are averaged until none does."""
    V, F, uv, FUV = two_planes()
    level = relief.subdivided(V, F, uv, FUV)
    spike = bump(level.vertices, (-0.0598, 0.0013), height=0.004, sigma=0.0006)
    hi = level.vertices + spike[:, None] * level.normals
    skin = relief.fine_skin(V, F, uv, FUV, hi, np.zeros(len(V), bool))
    P, F1 = skin.vertices, skin.faces
    n = np.cross(P[F1[:, 1]] - P[F1[:, 0]], P[F1[:, 2]] - P[F1[:, 0]])
    assert (n[:, 2] > 0).all()


def test_the_fit_turns_no_triangle_over_in_a_tight_crease():
    """A valley folded at a right angle, the mold 3 mm above it everywhere: moved along its normals the two walls would
    cross in the crease. The fit lets the measurements there go and holds the surface, until no triangle turns over."""
    n = 41
    s = np.linspace(-0.05, 0.05, n)
    X, Y = np.meshgrid(s, s)
    V = np.stack([X.ravel(), Y.ravel(), np.abs(X.ravel())], axis=1)  # the crease along x = 0, opening upward
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    uv = np.stack([(X.ravel() + 0.05) * 10, (Y.ravel() + 0.05) * 10], axis=1)
    fine = relief.subdivided(V, F, uv, F)
    fine.shrink = None
    h, info = relief.fit(fine, np.full(len(fine.vertices), 0.003), np.ones(len(fine.vertices), bool))
    assert info["turnedFirst"] > 0 and info["turnedLeft"] == 0
    R = fine.vertices + h[:, None] * fine.normals
    base = np.cross(fine.vertices[fine.faces[:, 1]] - fine.vertices[fine.faces[:, 0]], fine.vertices[fine.faces[:, 2]] - fine.vertices[fine.faces[:, 0]])
    moved = np.cross(R[fine.faces[:, 1]] - R[fine.faces[:, 0]], R[fine.faces[:, 2]] - R[fine.faces[:, 0]])
    assert (np.einsum("ij,ij->i", base, moved) > 0).all()
    away = np.abs(fine.vertices[:, 0]) > 0.02
    assert np.abs(h[away] - 0.003).max() < 0.1e-3  # away from the crease the mold is followed in full
