"""The GPU package's CPU-testable core (anatomy/gpu): subdivision topology and its UV and skin carry, the spherical-harmonics
basis against a numeric reference, the fit's losses. Nothing here needs nvdiffrast or a GPU."""

import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from anatomy.gpu import light, losses, subdivide  # noqa: E402


def octahedron():
    verts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    return verts, faces


def seam_square():
    """Two triangles of one quad whose shared edge is a UV seam (each triangle its own UV island)."""
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [0.4, 0], [0.4, 0.4], [0.6, 0.6], [1, 0.6], [1, 1]], np.float32)
    corner_uv = np.array([[0, 1, 2], [3, 5, 4]])
    return faces, corner_uv, uv


def edges(faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return {tuple(x) for x in e}


def test_subdivision_counts_and_closed_topology():
    verts, faces = octahedron()
    uv = np.zeros((6, 2), np.float32)
    sub = subdivide.subdivide(faces, faces, uv)
    assert sub.faces.shape == (32, 3)
    assert sub.vertices == 6 + 12
    v, e, f = sub.vertices, len(edges(sub.faces)), sub.faces.shape[0]
    assert v - e + f == 2
    fine = sub.apply(verts)
    # every new vertex is the midpoint of its two parents
    for i in range(6, sub.vertices):
        a, b = sub.parents[i]
        assert np.allclose(fine[i], 0.5 * (verts[a] + verts[b]))
    # winding kept: child normals point the parent's way
    def normals(p, fs):
        return np.cross(p[fs[:, 1]] - p[fs[:, 0]], p[fs[:, 2]] - p[fs[:, 0]])
    parent_n = np.repeat(normals(verts, faces), 4, axis=0)
    assert (np.einsum("ij,ij->i", normals(fine, sub.faces), parent_n) > 0).all()


def test_subdivision_apply_matches_torch():
    verts, faces = octahedron()
    sub = subdivide.subdivide(faces, faces, np.zeros((6, 2), np.float32))
    batch = np.stack([verts, verts * 2])
    out = sub.apply(torch.as_tensor(batch))
    assert np.allclose(out.numpy(), sub.apply(batch))


def test_subdivision_splits_uv_seams():
    faces, corner_uv, uv = seam_square()
    sub = subdivide.subdivide(faces, corner_uv, uv)
    # 5 geometric edges, but the seam edge (0, 2) has two UV edges: 6 UV edges in all
    assert sub.vertices == 4 + 5
    assert sub.uv.shape[0] == 6 + 6
    # each corner's UV is the midpoint in UV space of its parents' corner UVs
    owner = subdivide.vertex_of_uv(sub.faces, sub.corner_uv, sub.uv.shape[0])
    assert (owner >= 0).all()
    for f in range(sub.faces.shape[0]):
        for k in range(3):
            assert owner[sub.corner_uv[f, k]] == sub.faces[f, k]
    # the seam midpoint vertex carries two different UVs, one per island
    seam_vertex = [i for i in range(4, sub.vertices) if set(sub.parents[i]) == {0, 2}][0]
    uvs = {tuple(round(float(x), 4) for x in sub.uv[j]) for j in np.nonzero(owner == seam_vertex)[0]}
    assert uvs == {(0.2, 0.2), (0.8, 0.8)}


def test_skin_weights_carry_and_sum_to_one():
    verts, faces = octahedron()
    sub = subdivide.subdivide(faces, faces, np.zeros((6, 2), np.float32))
    # vertex i weighted to joints i % 3 (0.75) and 3 (0.25)
    vertex = np.repeat(np.arange(6), 2)
    joint = np.stack([np.arange(6) % 3, np.full(6, 3)], 1).reshape(-1)
    weight = np.tile([0.75, 0.25], 6).astype(np.float32)
    v, j, w = subdivide.carry_skin(sub, vertex, joint, weight)
    total = np.bincount(v, weights=w, minlength=sub.vertices)
    assert np.allclose(total, 1.0, atol=1e-6)
    pairs = set(zip(v.tolist(), j.tolist()))
    assert len(pairs) == len(v)
    # a midpoint of vertices 0 and 2 (joints 0 and 2): 0.375 each, joint 3 merged to 0.25
    mid = [i for i in range(6, sub.vertices) if set(sub.parents[i]) == {0, 2}][0]
    got = {int(jj): float(ww) for vv, jj, ww in zip(v, j, w) if vv == mid}
    assert got == pytest.approx({0: 0.375, 2: 0.375, 3: 0.25})


def test_identity_keeps_the_mesh():
    faces, corner_uv, uv = seam_square()
    sub = subdivide.identity(faces, corner_uv, uv)
    pts = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    assert np.allclose(sub.apply(pts), pts)
    assert (sub.faces == faces).all()


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def test_sh_basis_is_orthonormal():
    n = fibonacci_sphere(200000)
    y = light.basis(n)
    gram = y.T @ y * (4 * math.pi / n.shape[0])
    assert np.allclose(gram, np.eye(9), atol=2e-3)


def test_sh_basis_matches_legendre_reference():
    # Y_l^m from the associated Legendre functions, real form, at random directions
    rng = np.random.default_rng(1)
    d = rng.normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x, y, z = d.T
    theta, phi = np.arccos(z), np.arctan2(y, x)
    ct, st = np.cos(theta), np.sin(theta)
    legendre = {(0, 0): np.ones_like(ct), (1, 0): ct, (1, 1): -st, (2, 0): 0.5 * (3 * ct ** 2 - 1),
                (2, 1): -3 * st * ct, (2, 2): 3 * st ** 2}

    def real(l, m):
        k = abs(m)
        norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - k) / math.factorial(l + k))
        p = legendre[(l, k)] * (-1) ** k  # drop the Condon-Shortley phase
        if m == 0:
            return norm * p
        if m > 0:
            return math.sqrt(2) * norm * p * np.cos(k * phi)
        return math.sqrt(2) * norm * p * np.sin(k * phi)

    order = [(0, 0), (1, -1), (1, 0), (1, 1), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2)]
    reference = np.stack([real(l, m) for l, m in order], 1)
    assert np.allclose(light.basis(d), reference, atol=1e-6)


def test_ambient_light_shades_one_and_batches():
    coeffs = light.ambient(2)
    normals = torch.nn.functional.normalize(torch.randn(2, 4, 5, 3), dim=-1)
    out = light.shade(normals, coeffs)
    assert out.shape == (2, 4, 5, 3)
    assert torch.allclose(out, torch.ones_like(out), atol=1e-6)
    # a light along +z only brightens normals facing +z
    coeffs = torch.zeros(9, 3)
    coeffs[2] = 1.0
    up = light.shade(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]), coeffs)
    assert up[0, 0] > 0 > up[1, 0]


def test_losses():
    render = torch.zeros(1, 4, 4, 3)
    target = torch.ones(1, 4, 4, 3) * 0.5
    mask = torch.zeros(1, 4, 4)
    mask[:, :2] = 1
    assert float(losses.photometric_l1(render, target, mask)) == pytest.approx(0.5)
    assert float(losses.silhouette(mask, mask)) == pytest.approx(0.0)
    assert float(losses.silhouette(1 - mask, mask)) == pytest.approx(1.0)
    psnr = losses.psnr(render, target, mask)
    assert psnr[0] == pytest.approx(10 * math.log10(1 / 0.25))
    tex = torch.zeros(4, 4, 1)
    assert float(losses.texture_tv(tex)) == 0.0
    tex[:, 2:] = 1
    assert float(losses.texture_tv(tex)) > 0


def test_laplacian_vanishes_on_linear_fields_inside():
    # a flat grid: the uniform Laplacian of positions is zero at interior vertices
    n = 5
    idx = np.arange(n * n).reshape(n, n)
    faces = np.concatenate([
        np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()], 1),
        np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1),
    ])
    gx, gy = np.meshgrid(np.arange(n), np.arange(n))
    pts = torch.tensor(np.stack([gx.ravel(), gy.ravel(), np.zeros(n * n)], 1), dtype=torch.float32)
    lap = losses.Laplacian(faces, n * n)
    out = lap(pts)
    interior = idx[1:-1, 1:-1].ravel()
    assert torch.allclose(out[interior], torch.zeros(len(interior), 3), atol=1e-6)
    assert float(lap.loss(torch.zeros(n * n, 1))) == 0.0


def test_bake_robust_colour_drops_an_outlier():
    from anatomy.gpu import bake
    colours = torch.tensor([[[0.5, 0.4, 0.3], [0.52, 0.41, 0.31], [1.0, 1.0, 1.0]]])
    weights = torch.tensor([[1.0, 1.0, 0.5]])
    mean, median, count = bake.robust_colour(colours, weights)
    assert int(count[0]) == 2
    assert torch.allclose(mean[0], torch.tensor([0.51, 0.405, 0.305]), atol=1e-4)


def test_bake_fill_keeps_known_texels_and_fills_holes():
    from anatomy.gpu import bake
    tex = torch.zeros(8, 8, 3)
    known = torch.zeros(8, 8, dtype=torch.bool)
    tex[:, :4] = 1.0
    known[:, :4] = True
    out = bake.fill(tex, known, iterations=16)
    assert torch.allclose(out[:, :4], tex[:, :4])
    assert float(out[:, 4:].min()) > 0.0
