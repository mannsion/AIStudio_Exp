"""grow_hair on the default carrier (docs/grow.md, Hair): HairDeck's file read, its head registered, the cards seated, the skinning
carried over, the file written and read back, the spring bones, and the op, on a hair drawn here in HairDeck's frame, in
temporary folders."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("anny")

from anatomy.grow import carrier, hair as H, hair_mass as M, hair_picture as HP, meshio, rig_glb as G  # noqa: E402

W = 0.1276                              # HairDeck's canonical face width
O = np.array([0.0, 0.479, 0.0258])      # its face's top (y up)
CENTRE = O - np.array([0.0, 0.547 * W, 0.0]) + np.array([0.0, 0.1 * W, -0.2 * W])
RADII = np.array([0.405, 0.5, 0.5]) * W  # its head (hairdeck/vis/head_proxy.py)


@pytest.fixture(scope="module")
def body():
    c = carrier.load()
    fit = carrier.default_fit(pose="t")
    return c, fit, carrier.pose(fit)


def blender(p: np.ndarray) -> np.ndarray:
    """The character frame's axes back to Blender's (the inverse of hair.y_up)."""
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def proxy() -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=3)
    return np.asarray(m.vertices) * RADII + CENTRE, np.asarray(m.faces, np.int64)


def _ring_faces(rings: int) -> np.ndarray:
    """hairdeck/cards/mesh.py's faces of a card of `rings` rings of four."""
    f = [[0, 2, 1], [0, 3, 2]]
    for i in range(1, rings):
        cur, prev = 4 * i, 4 * i - 4
        f += [[cur + k, prev + k, cur + (k + 1) % 4] for k in range(4)]
        f += [[prev + (k + 1) % 4, cur + (k + 1) % 4, prev + k] for k in (0, 3, 2, 1)]
        f += [[cur, cur + 1, cur + 2], [cur, cur + 2, cur + 3]]
    return np.array(f, np.int64)


def _card_path(azimuth: float, elevation: float, out: float, bottom: float, rings: int = 8) -> np.ndarray:
    """A card's control points (HairDeck's frame, y up): rooted on the ellipsoid at the azimuth (0 the face, 180 the back) and
    elevation, out to `out` times the ellipsoid's horizontal radius there, then straight down to `bottom` (y)."""
    a, e = np.radians(azimuth), np.radians(elevation)
    d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    root = CENTRE + d * RADII
    flat = np.array([np.sin(a), 0.0, np.cos(a)])
    side = CENTRE + flat * RADII * out
    side[1] = root[1]
    drop = np.linspace(root[1], bottom, rings - 1)[1:]
    return np.concatenate([root[None], [0.5 * (root + side)], [np.array([side[0], y, side[2]]) for y in drop]])[:rings]


def drawn_hair(dip: bool = True) -> dict[str, np.ndarray]:
    """A hair as HairDeck writes hair_rig.npz: six cards round the back and sides (the one at the back on a chain of four
    joints), and with `dip` a card that runs through the head; an atlas of one colour a card."""
    paths = [_card_path(az, 35.0, 1.25, CENTRE[1] - 0.8 * W) for az in (100, 130, 160, 200, 230, 260)]
    if dip:
        paths.append(_card_path(90.0, 60.0, 0.55, CENTRE[1] - 0.3 * W))  # through the side of the head
    V, F, UV, card = [], [], [], []
    for k, P in enumerate(paths):
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        across = np.cross(t, P - CENTRE)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        b = np.cross(across, t)
        rings = [[p + 0.06 * W * n, p + 0.01 * W * bb, p - 0.06 * W * n, p - 0.01 * W * bb] for p, n, bb in zip(P, across, b)]
        F.append(_ring_faces(len(P)) + len(card))
        V.extend(np.concatenate(rings))
        v = np.repeat(np.linspace(0, 1, len(P)), 4)
        UV.extend(np.stack([(8 * k + 2 + 4 * np.tile([0.0, 0.5, 1.0, 0.5], len(P))) / (8 * len(paths)), (1 + 16 * v) / 18], 1))
        card.extend([k] * (4 * len(P)))
    V, card = np.array(V), np.array(card)
    n = len(V)
    chain_J = paths[3][[1, 3, 5, 7]]  # the card straight behind the head (azimuth 200)
    on = card == 3
    vchain, vseg, vw = np.full(n, -1), np.zeros(n, np.int64), np.zeros(n)
    a, ab = chain_J[:-1], np.diff(chain_J, axis=0)
    u = np.clip(np.einsum("nsk,sk->ns", V[on, None] - a[None], ab) / (ab ** 2).sum(1), 0, 1)
    dist = np.linalg.norm(V[on, None] - (a[None] + u[..., None] * ab[None]), axis=2)
    seg = dist.argmin(axis=1)
    arc = np.r_[0, np.cumsum(np.linalg.norm(ab, axis=1))][seg] + u[np.arange(len(seg)), seg] * np.linalg.norm(ab, axis=1)[seg]
    vchain[on], vseg[on], vw[on] = 0, seg, np.clip(arc / (0.05 * W), 0, 1)
    atlas = np.repeat(np.repeat((np.arange(len(paths))[:, None] * [40, 20, 10] + [40, 30, 20]).astype(np.uint8)[None], 18, 0), 8, 1)
    return {"V": blender(V), "F": np.concatenate(F), "UV": np.array(UV), "vcard": card, "vchain": vchain, "vseg": vseg,
            "vseg2": vseg.copy(), "valpha": np.ones(n), "vw": vw, "chain_ptr": np.array([0, 4]), "chain_J": blender(chain_J),
            "stiffness": np.array([0.4]), "W": np.array(W), "canon_anchor": blender(O), "atlas": atlas}


def hair_inputs(folder, body, sculpt: bool = True):
    """grow_hair's inputs for the default carrier with the hair above: hair_rig.npz, head.glb, skin.npz, fit.json,
    skeleton.json and (with `sculpt`) a closed cap over the scalp as the sculpt's hair (12 mm of hair, closing 2 mm under the
    scalp, as the skin stage cuts it)."""
    c, fit, posed = body
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "hair_rig.npz", **drawn_hair())
    pv, pf = proxy()
    meshio.write_glb(folder / "head.glb", [meshio.Part("head_proxy", pv, pf)])
    np.savez(folder / "skin.npz", vertices=posed.vertices)
    (folder / "fit.json").write_text(json.dumps(fit))
    (folder / "skeleton.json").write_text(json.dumps({"bones": [{"name": n, "head": posed.heads[i].tolist(),
                                                                 "tail": posed.tails[i].tolist()} for i, n in enumerate(c.bones)]}))
    if sculpt:
        meshio.write_glb(folder / "sculpt-hair.glb", [meshio.Part("hair", *closed_cap(c, posed.vertices, carrier.scalp_room(), 0.012))])
    return folder


def closed_cap(c, V: np.ndarray, ids: np.ndarray, out: float, under: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """A sculpt's hair as the skin stage cuts it: a closed solid over the skin's triangles on the vertices `ids`, its outer side
    `out` along the skin's normals, its inner side `under` beneath the skin, the two stitched along the patch's edges (its holes
    too), wound outward."""
    from anatomy.grow import rig as R

    keep = np.asarray(c.faces, np.int64)[np.isin(c.faces, ids).all(axis=1)]
    used, inverse = np.unique(keep, return_inverse=True)
    f = inverse.reshape(-1, 3)
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    n = R.vertex_normals(V, skin_f)[used]
    m = len(used)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    have = {tuple(x) for x in e}
    rim = np.array([x for x in e if (x[1], x[0]) not in have], np.int64).reshape(-1, 2)
    a, b = rim[:, 0], rim[:, 1]
    middle = np.zeros((m, 3))  # its edge 2 mm past the patch's, so the patch's own edge lies inside it
    np.add.at(middle, e[:, 0], V[used][e[:, 1]])
    count = np.bincount(e[:, 0], minlength=m)[:, None]
    on_rim = np.isin(np.arange(m), a)
    spill = np.where(on_rim[:, None], V[used] - middle / np.maximum(count, 1), 0.0)
    spill -= np.einsum("ij,ij->i", spill, n)[:, None] * n
    spill = 0.002 * spill / np.maximum(np.linalg.norm(spill, axis=1, keepdims=True), 1e-12)
    v = np.concatenate([V[used] + out * n + spill, V[used] - under * n + spill])
    walls = np.concatenate([np.stack([b, a, a + m], 1), np.stack([a + m, b + m, b], 1)])
    return v, np.concatenate([f, f[:, ::-1] + m, walls])


def fine_npz(c, V: np.ndarray, out: float) -> dict[str, np.ndarray]:
    """A skin.fine.npz as the skin stage writes it (relief.fine_skin over the base), its relief `out` along the normals but on
    the seated parts (the lids and lips)."""
    from anatomy.grow import relief

    sk = c.regions["skin"]
    keep = np.isin(c.faces, sk).all(axis=1)
    local = np.full(len(V), -1, np.int64)
    local[sk] = np.arange(len(sk))
    F = local[np.asarray(c.faces, np.int64)[keep]]
    uv, fuv = np.asarray(c.uvs, np.float64), np.asarray(c.face_uvs, np.int64)[keep]
    hi = relief.subdivided(V[sk], F, uv, fuv)
    fine = relief.fine_skin(V[sk], F, uv, fuv, hi.vertices + out * hi.normals, relief.seated(c.regions, sk), relief.allowed(c.regions, sk))
    return {"vertices": fine.vertices, "faces": fine.faces, "uvs": fine.uv, "face_uvs": fine.face_uv, "source_a": sk[fine.source[:, 0]],
            "source_b": sk[fine.source[:, 1]], "face_parent": np.flatnonzero(keep)[fine.face_parent], "allowed": fine.allowed,
            "seat": fine.seat}


def signed_to(v: np.ndarray, f: np.ndarray):
    """The signed distance (negative inside) to a closed mesh, as a function of points."""
    import open3d as o3d

    scene = H._scene(v, f)
    return lambda P: scene.compute_signed_distance(o3d.core.Tensor(np.asarray(P, np.float32)), nsamples=3).numpy().astype(np.float64)


def fitted_hair(tmp_path, body):
    """grow_hair run on hair_inputs: its output folder."""
    from anatomy.grow.cli import run

    out = tmp_path / "hair-out"
    run("grow_hair", hair_inputs(tmp_path / "hair-in", body), out, {}, quiet=True)
    return out


def test_read_drawn_turns_axes_and_checks(tmp_path):
    raw = drawn_hair()
    np.savez(tmp_path / "ok.npz", **raw)
    d = H.read_drawn(tmp_path / "ok.npz")
    assert np.allclose(d.vertices, H.y_up(raw["V"])) and np.allclose(blender(d.vertices), raw["V"])
    assert d.vertices[:, 1].max() > 0.4 and len(d.chains) == 1 and len(d.chains[0]) == 4 and d.atlas.shape == (18, 56, 3)
    assert np.allclose(d.anchor, O) and d.width == pytest.approx(W)
    assert len(d.roots) == 7 and (d.ring[d.roots[:, 0]] == np.r_[0, np.cumsum([8] * 6)]).all()
    assert d.ring.max() + 1 == len(d.ring_card) == len(d.vertices) // 4
    for broken in ({"stiffness": np.array([0.4, 0.3])}, {"vcard": np.r_[raw["vcard"][1:], 0]}, {"vseg": raw["vseg"] + 9},
                   {"F": raw["F"] + len(raw["V"])}):
        np.savez(tmp_path / "bad.npz", **{**raw, **broken})
        with pytest.raises(ValueError):
            H.read_drawn(tmp_path / "bad.npz")
    np.savez(tmp_path / "bad.npz", **{k: v for k, v in raw.items() if k != "vw"})
    with pytest.raises(ValueError, match="vw"):
        H.read_drawn(tmp_path / "bad.npz")


def test_register_recovers_a_known_similarity(body):
    c, _, posed = body
    V = posed.vertices
    ids = H.cranium(V, c.regions)
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    head_f = skin_f[np.isin(skin_f, ids).all(axis=1)]
    used, inverse = np.unique(head_f, return_inverse=True)
    s, t = 0.8, np.array([0.004, 1.1, -0.006])
    proxy_v = (V[used] - t) / s  # the cranium itself, in a frame the similarity takes back exactly
    sim, reg = H.register(proxy_v, inverse.reshape(-1, 3), V, skin_f, ids)
    assert sim.scale == pytest.approx(s, abs=1e-3) and np.abs(sim.translation - t).max() < 5e-4
    assert reg["residualMm"] < 0.5 and np.allclose(sim.rotation, np.eye(3))


def test_register_places_hairdecks_head_on_the_cranium(body):
    c, _, posed = body
    V = posed.vertices
    ids = H.cranium(V, c.regions)
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    pv, pf = proxy()
    sim, reg = H.register(pv, pf, V, skin_f, ids)
    from anatomy.ops.grow_hair import RESIDUAL_MM

    assert reg["residualMm"] < RESIDUAL_MM
    placed = sim.apply(pv)
    width = np.ptp(V[ids, 0])
    assert 0.85 < np.ptp(placed[:, 0]) / width < 1.15  # an ellipsoid as wide as the skull
    assert abs(placed[:, 1].max() - V[ids, 1].max()) < 0.012 and abs(placed[:, 0].mean() - V[ids, 0].mean()) < 0.002


def test_seat_takes_every_card_out_of_the_skin_and_keeps_its_curve(body):
    c, _, posed = body
    V = posed.vertices
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    pv, pf = proxy()
    sim, _ = H.register(pv, pf, V, skin_f, H.cranium(V, c.regions))
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "h.npz", **drawn_hair())
        d = H.read_drawn(Path(folder) / "h.npz")
    placed = sim.apply(d.vertices)
    solid = H.head_solid(V, c.faces, c.regions)
    seated, stats = H.seat(placed, d.ring, d.ring_card, solid)
    assert stats["insideBefore"] > 0.05 and stats["insideAfter"] == 0 and stats["insideAfterCount"] == 0
    assert solid.signed(seated).min() >= 0.5 * H.CLEARANCE_M
    dip = d.card == 6
    assert np.abs(seated[~dip] - placed[~dip]).max() < np.abs(seated[dip] - placed[dip]).max()
    centre = np.zeros((d.ring.max() + 1, 3))
    np.add.at(centre, d.ring, seated / 4)
    rings = np.where(d.ring_card == 6)[0]
    steps = np.diff(centre[rings], axis=0)
    turn = np.einsum("ij,ij->i", steps[1:], steps[:-1]) / np.linalg.norm(steps[1:], axis=1) / np.linalg.norm(steps[:-1], axis=1)
    assert turn.min() > 0  # no ring turned back on its neighbours: the card keeps a curve
    swing = np.where(d.card == 3, H.SWING_CLEARANCE_M, H.CLEARANCE_M)  # a chain's card seated farther out: it swings
    swung, _ = H.seat(placed, d.ring, d.ring_card, solid, swing)
    assert solid.signed(swung[d.card == 3]).min() >= 0.5 * H.SWING_CLEARANCE_M and solid.signed(swung).min() >= 0.5 * H.CLEARANCE_M
    inside = posed.heads[c.bones.index("head")] + np.array([[0.0, 0.03, 0.0], [0.02, 0.05, -0.02], [-0.02, 0.06, 0.03]])
    moved, n = H.seat_points(inside, solid, H.CLEARANCE_M)
    assert n == 3 and solid.signed(moved).min() >= 0.5 * H.CLEARANCE_M


def test_weights_carry_hairdecks_skinning():
    n = 6
    chains = [np.zeros((4, 3)), np.zeros((3, 3))]
    d = H.Drawn(vertices=np.zeros((n, 3)), faces=np.zeros((0, 3), np.int64), uv=np.zeros((n, 2)), card=np.zeros(n, np.int64),
                ring=np.zeros(n, np.int64), ring_card=np.zeros(1, np.int64), chain=np.array([-1, 0, 0, 1, 1, 0]),
                seg=np.array([0, 0, 2, 1, 0, 1]), seg2=np.array([0, 1, 1, 0, 0, 1]), alpha=np.array([1, 0.7, 0.6, 0.9, 1, 1]),
                weight=np.array([0, 0.5, 1, 1, 0.25, 0]), chains=chains, stiffness=np.array([0.4, 0.3]), width=W, anchor=O, atlas=None)
    ids, w = H.weights(d)
    names = H.joint_names(chains)
    assert names == ["hair_0_0", "hair_0_1", "hair_0_2", "hair_1_0", "hair_1_1"]
    assert np.allclose(w.sum(axis=1), 1)
    assert ids[0, 0] == 0 and w[0, 0] == 1  # rides the head
    assert (ids[1] == [0, 1, 2]).all() and np.allclose(w[1], [0.5, 0.35, 0.15])
    assert (ids[2] == [0, 3, 2]).all() and np.allclose(w[2], [0.0, 0.6, 0.4])
    assert (ids[3] == [0, 5, 4]).all() and np.allclose(w[3], [0.0, 0.9, 0.1])
    assert ids[4, 1] == 4 and np.allclose(w[4], [0.75, 0.25, 0.0])  # one segment: its weight whole
    bind = H.bind_matrices([np.array([[0, 0, 0], [0, -1, 0], [1, -1, 0.0]])])
    assert np.allclose(bind[0, :3, 1], [0, -1, 0]) and np.allclose(bind[1, :3, 1], [1, 0, 0]) and np.allclose(bind[1, :3, 3], [0, -1, 0])
    assert np.allclose(bind[:, :3, :3] @ bind[:, :3, :3].transpose(0, 2, 1), np.eye(3))


def test_wearable_file_round_trips(tmp_path):
    from anatomy.grow import hair_look as L

    v = np.array([[0, 0, 0], [0.01, 0, 0], [0, -0.05, 0], [0.01, -0.05, 0.0]])
    f = np.array([[0, 2, 1], [1, 2, 3]])
    uv = np.array([[0, 1], [1, 1], [0, 0], [1, 0.0]])
    ids = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]])
    w = np.array([[0.7, 0.3, 0], [0.7, 0.3, 0], [1, 0, 0], [1, 0, 0.0]])
    colours = np.tile([0.3, 0.15, 0.1], (4, 1))
    head = np.eye(4)
    head[:3, 3] = [0, 0.02, 0]
    bind = np.concatenate([head[None], H.bind_matrices([np.array([[0, 0, 0], [0, -0.05, 0.0]])])])
    picture = np.zeros((8, 8, 4), np.uint8)
    picture[..., 3] = 255
    scalp = H.Scalp(source=np.array([5, 6, 7]), vertices=np.array([[0, 0.1, 0], [0.01, 0.1, 0], [0, 0.1, 0.01]]),
                    uv=np.array([[0, 0], [1, 0], [0, 1.0]]), faces=np.array([[0, 2, 1]]), core=np.array([True]),
                    colour=np.tile([0.3, 0.15, 0.1], (3, 1)), pictures={"base": picture, "normal": picture[..., :3]})
    path = tmp_path / "hair.cards.glb"
    H.write_wearable(path, H.Cards(vertices=v, faces=f, uv=uv, colours=colours, joint_ids=ids, weights=w), scalp,
                     ["head", "hair_0_0"], [-1, 0], bind, {"aistudioHair": {"chains": 1}})
    assert G.problems(path) == []
    back = H.read_wearable(path)
    assert back.names == ["head", "hair_0_0"] and list(back.parents) == [-1, 0]
    t = back.hair.tangents  # TANGENT: along +u (here +x), normal to the normals, unit
    assert t.shape == (4, 4) and np.allclose(t[:, :3], [1, 0, 0], atol=1e-6) and back.scalp.tangents.shape == (3, 4)
    assert np.allclose(back.vertices, v) and np.allclose(back.uv, uv) and (back.faces == f).all()
    assert np.allclose(back.bind, bind, atol=1e-6)
    dense = np.zeros((4, 2))
    np.add.at(dense, (np.repeat(np.arange(4), back.joint_ids.shape[1]), back.joint_ids.reshape(-1)), back.weights.reshape(-1))
    assert np.allclose(dense, [[0.7, 0.3], [0.7, 0.3], [0, 1], [0, 1]], atol=1e-6)
    # the cards: HairDeck's colours divided by the strand tile's mean (linear), its tile and normal map, anisotropic, double sided
    _, _, mean = L.strand_atlas()
    lin = meshio.srgb_to_linear(back.hair.colors)
    assert np.allclose(lin, meshio.srgb_to_linear(colours) / mean, atol=2e-3)
    hs = back.hair.surface
    assert hs.base.shape == (L.ATLAS_ROWS, (L.ATLAS_PATTERNS + 2) * L.ATLAS_COLS, 4) and hs.normal is not None and not hs.repeat
    assert hs.mask and hs.cutoff == pytest.approx(0.38) and hs.double_sided and not hs.blend  # the strands' alpha cuts the card
    assert hs.anisotropy == 0 and hs.specular == pytest.approx(L.HAIR_SPECULAR)
    # the scalp: its own node riding the head, its pictures, blended and clamped
    assert back.scalp is not None and np.allclose(back.scalp.vertices, scalp.vertices) and (back.scalp.joint_ids[:, 0] == 0).all()
    ss = back.scalp.surface
    assert ss.blend and not ss.repeat and not ss.double_sided and ss.base.shape == (8, 8, 4) and ss.anisotropy == 0
    import trimesh

    assert sorted(trimesh.load(str(path), force="scene", process=False).geometry) == ["hair", "scalp"]
    tree = __import__("pygltflib").GLTF2().load(str(path))
    assert set(tree.extensionsUsed) == {"KHR_materials_specular"} and not tree.extensionsRequired
    # the measured gloss is the material's, the cards' and the scalp's
    H.write_wearable(path, H.Cards(vertices=v, faces=f, uv=uv, colours=colours, joint_ids=ids, weights=w), scalp,
                     ["head", "hair_0_0"], [-1, 0], bind, None, {"roughness": 0.6, "specular": 0.2})
    back = H.read_wearable(path)
    assert back.hair.surface.roughness == pytest.approx(0.6) and back.hair.surface.specular == pytest.approx(0.2)
    assert back.scalp.surface.roughness == pytest.approx(0.6) and back.scalp.surface.specular == pytest.approx(0.2)


def _drawn(tmp_path) -> H.Drawn:
    np.savez(tmp_path / "h.npz", **drawn_hair())
    return H.read_drawn(tmp_path / "h.npz")


def test_inner_caps_dropped_and_every_card_still_closed(tmp_path):
    d = _drawn(tmp_path)
    caps = H.inner_caps(d)
    rings = np.bincount(d.ring_card)
    assert caps.sum() == 2 * int((rings - 2).sum())  # two triangles a ring, the root's and the tip's kept
    kept = d.faces[~caps]
    for k in range(int(d.card.max()) + 1):
        f = kept[d.card[kept[:, 0]] == k]
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        assert (counts == 2).all()  # a closed tube: every edge between two triangles
    V = d.vertices
    out, _ = H.outward(V, kept, d)
    assert H.outward(V, out, d)[1] == 0  # every card faces out
    turned = out.copy()
    on = d.card[turned[:, 0]] == 2
    turned[on] = turned[on][:, ::-1]
    fixed, n = H.outward(V, turned, d)
    assert n == 1 and (fixed == out).all()


def test_taper_narrows_both_ends_and_keeps_the_middle(tmp_path):
    d = _drawn(tmp_path)
    V = d.vertices * 1.3  # metres, about the solved head's size
    T = H.taper(V, d, length=0.015, root=0.2, tip_length=0.02, tip=0.3)
    width = lambda P: np.linalg.norm(P.reshape(-1, 4, 3)[:, 0] - P.reshape(-1, 4, 3)[:, 2], axis=1)
    ratio = width(T) / width(V)
    arc = H.ring_arc(H.ring_centres(V, d.ring), d.ring_card)
    first = np.r_[True, d.ring_card[1:] != d.ring_card[:-1]]
    last = np.r_[d.ring_card[1:] != d.ring_card[:-1], True]
    total = np.repeat(arc[last], np.bincount(d.ring_card))
    assert np.allclose(ratio[first], 0.2) and np.allclose(ratio[last], 0.3)
    middle = (arc > 0.015) & (total - arc > 0.02)
    assert middle.any() and np.allclose(ratio[middle], 1.0)
    assert np.allclose(H.ring_centres(T, d.ring), H.ring_centres(V, d.ring))  # the card's curve is kept


def test_card_uv_streaks_have_one_width_and_caps_have_an_area(tmp_path):
    d = _drawn(tmp_path)
    uv = H.card_uv(d.vertices, d)
    R4 = d.vertices.reshape(-1, 4, 3)
    half = 0.5 * np.linalg.norm(R4[:, 0] - R4[:, 2], axis=1)
    U = uv[:, 0].reshape(-1, 4)
    assert np.allclose(U[:, 2] - U[:, 0], 2 * half / H.TILE_U_M) and np.allclose(U[:, 1], U[:, 3])
    arc = H.ring_arc(H.ring_centres(d.vertices, d.ring), d.ring_card)
    assert np.allclose(uv[::4, 1], arc / H.TILE_V_M)
    f = d.faces[~H.inner_caps(d)]
    a = uv[f[:, 1]] - uv[f[:, 0]]
    b = uv[f[:, 2]] - uv[f[:, 0]]
    assert (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-9).all()  # no triangle without UV area


def test_colours_along_read_the_atlas_and_delit_keeps_the_hue(tmp_path):
    from anatomy.grow import hair_look as L

    d = _drawn(tmp_path)
    col = H.colours_along(d)
    expect = (np.arange(7)[:, None] * [40, 20, 10] + [40, 30, 20]).astype(np.uint8) / 255.0  # drawn_hair's atlas, as uint8
    assert np.allclose(col, expect[d.card], atol=1e-9)
    lit = np.array([[0.05, 0.03, 0.02], [0.4, 0.24, 0.16], [0.2, 0.12, 0.08]])
    out = L.delit(lit)
    y = lambda c: meshio.srgb_to_linear(c) @ [0.2126, 0.7152, 0.0722]
    assert np.ptp(y(out)) < np.ptp(y(lit)) and y(out)[2] == pytest.approx(y(lit)[2])  # the median kept, the rest pulled in
    hue = lambda c: meshio.srgb_to_linear(c) / meshio.srgb_to_linear(c).sum(axis=1, keepdims=True)
    assert np.allclose(hue(out), hue(lit), atol=1e-6)


def test_strand_tile_tiles_and_lic_follows_the_field():
    from anatomy.grow import hair_look as L

    base, normal, mean = L.strand_tile()
    g = base[..., 0].astype(np.float64)
    inner_u = np.abs(np.diff(g, axis=1)).mean()
    inner_v = np.abs(np.diff(g, axis=0)).mean()
    assert np.abs(g[:, 0] - g[:, -1]).mean() < 1.5 * inner_u and np.abs(g[0] - g[-1]).mean() < 1.5 * inner_v  # no seam
    assert inner_v < 0.5 * inner_u  # streaks: they change across (u) far more than along (v)
    assert mean == pytest.approx(float(meshio.srgb_to_linear(g / 255.0).mean()))
    n = normal.astype(np.float64) / 127.5 - 1.0
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=0.02) and (n[..., 2] > 0.3).all()
    rng = np.random.default_rng(1)
    mask = np.ones((40, 60), bool)
    field = np.zeros((40, 60, 2))
    field[..., 0] = 1.0  # along s (the rows)
    streak = L.lic(field, mask, rng.random((40, 60)))
    assert np.diff(streak[:, 10:50], axis=1).std() < 0.3 * np.diff(streak[:, 10:50], axis=0).std()


def test_footprint_is_where_the_sculpts_hair_lies_holes_closed_cheeks_left_out(body):
    c, _, posed = body
    V = posed.vertices
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    room = carrier.scalp_room()
    head = np.intersect1d(np.union1d(c.regions["head"], c.regions["neck"]), c.regions["skin"])
    top = V[room, 1].max()
    hairline = top - 0.08
    back = room[np.argmin(V[room, 2] - V[room, 1])]  # a spot at the back of the head, high up
    hole = room[np.linalg.norm(V[room] - V[back], axis=1) < 0.012]
    covered = np.setdiff1d(head[V[head, 1] > hairline], hole)  # the sculpt's hair: the head above a line, the face and cheeks too
    reach = signed_to(*closed_cap(c, V, covered, 0.004))(V)
    assert (reach[np.intersect1d(room, covered)] < 0).mean() > 0.85  # the scalp it covers lies inside it (but its rim, on its edge)
    foot, found = H.footprint(V, skin_f, room, reach, H.FOOT_M)
    assert np.isin(np.where(foot)[0], room).all()  # never the face, the ears, the eyes or the lips
    assert foot[hole].all() and found["closed"] >= len(hole)  # the hole the hair surrounds is hair
    assert not foot[np.setdiff1d(room, covered)][V[np.setdiff1d(room, covered), 1] < hairline - 0.01].any()  # below its line: no hair
    cheek = np.setdiff1d(c.regions["face"], room)
    assert len(cheek) and not foot[cheek].any()
    assert foot[np.intersect1d(room, covered)].mean() > 0.95


def test_scalp_layer_lies_over_the_skin_and_covers_where_hair_grows(body):
    c, _, posed = body
    V = posed.vertices
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    room = carrier.scalp_room()
    covered = room[V[room, 1] > V[room, 1].max() - 0.09]
    reach = signed_to(*closed_cap(c, V, covered, 0.004))
    foot, _ = H.footprint(V, skin_f, room, reach(V), H.FOOT_M)
    line = H.Hairline(V, skin_f[np.isin(skin_f, room).any(axis=1)], foot, foot & (reach(V) > 0), reach, H.FOOT_M)
    top = V[covered][np.argmax(V[covered, 1])]
    at = top + np.array([[0.0, 0.005, 0.0], [0.0, 0.004, -0.03], [0.02, 0.0, -0.02]])
    tangent = np.tile([0.0, 0.0, -1.0], (3, 1))  # combed back
    layer, made = H.scalp_layer(V, c.faces, c.face_uvs, c.uvs, skin_f, foot, room, line, at, tangent,
                                np.tile([0.3, 0.2, 0.1], (3, 1)))
    solid = H.head_solid(V, c.faces, c.regions)
    assert solid.signed(layer.vertices).min() > 0  # never under the skin
    lift = np.linalg.norm(layer.vertices - V[layer.source], axis=1)
    e = np.sort(np.concatenate([layer.faces[:, [0, 1]], layer.faces[:, [1, 2]], layer.faces[:, [2, 0]]]), axis=1)
    edges, count = np.unique(layer.source[e], axis=0, return_counts=True)
    rim = np.isin(layer.source, edges[count == 1])
    assert np.allclose(lift[foot[layer.source] & ~rim], H.LIFT_M, atol=1e-9) and np.allclose(lift[rim], H.EDGE_LIFT_M, atol=1e-9)
    want = {tuple(sorted(t)) for t in skin_f[foot[skin_f].all(axis=1)]}
    have = {tuple(sorted(t)) for t in layer.source[layer.faces[layer.core]]}
    assert want == have  # the footprint's own triangles, every one
    base = layer.pictures["base"]
    from anatomy.grow.look import sample

    inner = layer.faces[layer.core][line.signed(layer.vertices[layer.faces[layer.core]].mean(axis=1))
                                    > H.FADE_IN_M + H.HAIRLINE_WAVER_M + 0.001]
    centres = layer.uv[inner].mean(axis=1)
    assert len(inner) > 50 and (sample(base, centres)[:, 3] > 0.99).all()  # opaque where hair grows, inside its hairline
    rgb = sample(base, centres)[:, :3].mean(axis=0)
    assert rgb[0] > rgb[1] > rgb[2]  # the roots' colour
    seen, left = H.bare((V, skin_f), foot[skin_f].all(axis=1), [(layer.vertices, layer.faces)], (0.0, 1.0, 0.3),
                        top - np.array([0.0, 0.05, 0.0]), 0.15)
    assert seen > 1000 and left == 0
    assert H.bare((V, skin_f), foot[skin_f].all(axis=1), [], (0.0, 1.0, 0.3), top - np.array([0.0, 0.05, 0.0]), 0.15) == (seen, seen)


def _still(steps: int) -> np.ndarray:
    return np.broadcast_to(np.eye(4), (steps, 4, 4)).copy()


def test_spring_released_horizontally_swings_down_and_settles():
    J = np.array([[0, 0, 0], [0.05, 0, 0], [0.1, 0, 0], [0.15, 0, 0.0]])
    falling = H.Chain(joints=J, stiffness=0.0, unit=1.0, gravity=(0.0, -1.0, 0.0))
    steps = 1200
    rots, = H.simulate([falling], _still(steps), np.zeros((steps, 0, 4, 4)), np.zeros((0, 3)), np.zeros(0))
    P = H.chain_points(J, _still(steps), rots)
    assert np.allclose(np.linalg.norm(np.diff(P, axis=1), axis=2), 0.05, atol=1e-9)  # lengths kept at every step
    assert P[10, -1, 1] < -0.005 and P[-1, -1, 1] < -0.149  # it falls, and ends hanging straight down
    assert np.abs(P[-1] - P[-2]).max() < 1e-5  # settled
    # stiffness alone brings a chain released across its rest back to its rest
    hanging = np.array([[0, 0, 0], [0, -0.05, 0], [0, -0.1, 0], [0, -0.15, 0.0]])
    spring = H.Chain(joints=hanging, stiffness=1.0, unit=1.0)
    rots, = H.simulate([spring], _still(steps), np.zeros((steps, 0, 4, 4)), np.zeros((0, 3)), np.zeros(0), start=[J[1:]])
    P = H.chain_points(hanging, _still(steps), rots)
    assert P[30, -1, 1] < P[0, -1, 1] - 0.01 and np.abs(P[-1] - hanging).max() < 1e-3


def test_spring_keeps_joints_out_of_the_spheres():
    J = np.array([[0, 0, 0], [0.05, 0, 0], [0.1, 0, 0], [0.15, 0, 0.0]])
    falling = H.Chain(joints=J, stiffness=0.0, unit=1.0, gravity=(0.0, -1.0, 0.0), hit=0.01)
    centre, radius = np.array([[0.04, -0.09, 0.0]]), np.array([0.05])
    steps = 600
    rots, = H.simulate([falling], _still(steps), _still(steps)[:, None], centre, radius)
    P = H.chain_points(J, _still(steps), rots)
    gap = np.linalg.norm(P[:, 1:] - centre[0], axis=2) - radius[0]
    assert gap.min() > 0.005  # no joint inside the sphere at any step, and about its hit radius off it
    assert np.allclose(np.linalg.norm(np.diff(P, axis=1), axis=2), 0.05, atol=1e-9)
    assert P[-1, -1, 1] < -0.05  # it hangs round the sphere, not through it
    # a joint nearer a sphere at rest than its hit radius keeps the room it has: the rest is still the rest
    near = H.Chain(joints=J, stiffness=1.0, unit=1.0, hit=0.05)
    assert H.hit_radii(near, np.array([[0.1, -0.03, 0.0]]), np.array([0.01]))[1] == pytest.approx(0.02)
    rots, = H.simulate([near], _still(60), _still(60)[:, None], np.array([[0.1, -0.03, 0.0]]), np.array([0.01]))
    assert np.abs(H.chain_points(J, _still(60), rots) - J).max() < 1e-9


def test_spring_follows_a_turning_head():
    J = np.array([[0, 0, 0], [0, -0.05, 0], [0, -0.1, 0.0]])
    steps = 240
    head = _still(steps)
    from anatomy.grow import rig as R

    for k in range(steps):
        head[k, :3, :3] = R.rotation([0, 0, 1], 40.0 * min(k / 30, 1.0))
    chain = H.Chain(joints=J, stiffness=1.0, unit=1.0)
    rots, = H.simulate([chain], head, np.zeros((steps, 0, 4, 4)), np.zeros((0, 3)), np.zeros(0))
    P = H.chain_points(J, head, rots)
    rigid = J @ head[-1, :3, :3].T
    lag = np.linalg.norm(P[30] - J @ head[30, :3, :3].T, axis=1).max()
    assert lag > 1e-3 and np.abs(P[-1] - rigid).max() < 1e-3  # it lags while the head turns, then comes to rest with it


def test_spheres_lie_inside_the_skin_near_the_hair(body):
    c, _, posed = body
    V = posed.vertices
    solid = H.head_solid(V, c.faces, c.regions)
    heads = {n: posed.heads[c.bones.index(n)] for n in H.SPHERE_JOINTS}
    tails = {n: posed.tails[c.bones.index(n)] for n in H.SPHERE_JOINTS}
    head_ids = np.intersect1d(c.regions["head"], c.regions["skin"])
    hair = V[head_ids] + np.array([0.0, 0.0, -0.01])  # hair over the head
    targets = H.sphere_targets(V, c.regions, heads, hair)
    assert len(targets) and not np.isin(targets, np.union1d(c.regions["ear_l"], c.regions["ear_r"])).any()
    found = H.spheres(solid, V, targets, heads, tails)
    assert 1 <= len(found) <= H.MAX_SPHERES and {s["joint"] for s in found} <= set(H.SPHERE_JOINTS)
    centres = np.array([s["centre"] for s in found])
    radii = np.array([s["radius"] for s in found])
    assert (radii >= H.SPHERE_MIN_M).all() and (solid.signed(centres) <= -(radii + H.SPHERE_MARGIN_M) + 1e-3).all()
    assert H.sphere_coverage(V, targets, found) > 0.5
    assert H.spheres(solid, V, np.zeros(0, np.int64), heads, tails) == []
    # the body a chain may swing into: the upper back under hair hanging behind the neck, with spheres on the back's joints
    named = set(H.SPHERE_JOINTS) | set(H.BODY_SPHERE_JOINTS)
    heads = {n: posed.heads[c.bones.index(n)] for n in named}
    tails = {n: posed.tails[c.bones.index(n)] for n in named}
    nape = posed.heads[c.bones.index("neck01")]
    hanging = nape + np.array([[0.0, -0.02 * k, -0.06] for k in range(5)])  # a chain hanging behind the nape
    below = H.swing_targets(V, c.regions, heads, hanging)
    torso = np.intersect1d(c.regions["torso"], c.regions["skin"])
    assert len(below) > 20 and np.isin(below, torso).all() and (V[below, 2] < nape[2]).mean() > 0.8  # the back, not the chest
    back = H.spheres(solid, V, below, heads, tails, H.BODY_SPHERE_JOINTS, H.MAX_BODY_SPHERES)
    assert 1 <= len(back) <= H.MAX_BODY_SPHERES and {s["joint"] for s in back} <= set(H.BODY_SPHERE_JOINTS)
    assert H.sphere_coverage(V, below, back) > 0.5 and H.swing_targets(V, c.regions, heads, np.zeros((0, 3))).size == 0


def test_op_fits_the_hair_and_writes_a_wearable(tmp_path, body):
    from anatomy.grow.cli import run
    from anatomy.ops.grow_hair import SCHEMA

    c, fit, posed = body
    src = hair_inputs(tmp_path / "in", body)
    out = tmp_path / "out"
    result = run("grow_hair", src, out, {}, quiet=True)
    report = json.loads((out / "hair.metrics.json").read_text())
    gates = {g["id"]: g for g in report["gates"]}
    metrics = {m["id"]: m["value"] for m in report["metrics"]}
    assert {"inside", "registration", "hangingChained", "noShards", "armsClear", "hairlineSmooth", "hairlineNoPatches", "hairlineSoft", "faceClear", "skeleton", "scalpOut", "scalpCovered"} <= set(gates) and "sculptOverlap" not in gates
    assert gates["inside"]["ok"] and gates["registration"]["ok"] and gates["skeleton"]["ok"]
    assert gates["scalpOut"]["ok"] and gates["scalpCovered"]["ok"]
    assert all(isinstance(m["value"], (int, float)) or m["value"] is None for m in report["metrics"])  # numbers only
    assert gates["hangingChained"]["ok"] and gates["noShards"]["ok"] and metrics["shardTriangles"] == 0
    assert metrics["insideBefore"] > 0 and metrics["insideAfter"] == 0 and metrics["cards"] == 7 and metrics["chains"] == 1 + metrics["chainsMade"]
    assert metrics["cardsOnChains"] == 1 and metrics["spheres"] >= 1 and 1.0 < metrics["scale"] < 1.6
    assert result["cards"] == 7 and result["chains"] == metrics["chains"] and (out / "look.png").stat().st_size > 1000
    assert G.problems(out / "hair.cards.glb") == []
    wear = H.read_wearable(out / "hair.cards.glb")
    doc = json.loads((out / "hair.rig.json").read_text())
    assert doc["schema"] == SCHEMA and wear.names[:4] == ["head", "hair_0_0", "hair_0_1", "hair_0_2"] and len(wear.names) == 1 + sum(len(r["joints"]) for r in doc["chains"])
    assert [r["parent"] for r in doc["chains"][0]["joints"]] == ["head", "hair_0_0", "hair_0_1"]
    assert np.allclose(wear.bind[0], doc["head"]["bind"], atol=1e-6)
    from anatomy.grow import rig as R

    head = R.joints(c.bones, c.parents, posed.matrices).bind[c.bones.index("head")]
    assert np.allclose(wear.bind[0], head, atol=1e-6)
    assert np.allclose(wear.bind[1:, :3, 3], [j["head"] for r in doc["chains"] for j in r["joints"]], atol=1e-6)
    solid = H.head_solid(posed.vertices, c.faces, c.regions)
    nb = doc["body"]["vertices"]
    assert nb > 1000 and doc["body"]["triangles"] > 1000  # the body: the cards' envelope, the first vertices of the mesh hair
    assert solid.signed(wear.vertices[nb:]).min() >= 0.5 * H.CLEARANCE_M and solid.signed(wear.vertices[:nb]).min() >= 0
    assert gates["bodyOut"]["ok"] and gates["bodyClosed"]["ok"] and metrics["bodyTriangles"] == doc["body"]["triangles"]
    assert metrics["wisps"] == (len(wear.faces) - doc["body"]["triangles"] - metrics.get("surfaceTriangles", 0)) // len(M.ring_faces(M.WISP_RINGS))
    assert metrics["bodyOpenEdges"] == 0 and metrics["massInSkin"] == 0 and metrics["bodyHandles"] >= 0  # a loop of hair round a neck or an arm is a handle: measured, not forbidden
    on_chain = (wear.joint_ids > 0) & (wear.weights > 0)
    assert on_chain.any(axis=1).sum() > 0 and np.allclose(wear.weights.sum(axis=1), 1, atol=1e-6)
    assert wear.hair.colors is not None and wear.hair.surface.base is not None and wear.scalp is not None
    assert len(doc["scalp"]["source"]) == len(wear.scalp.vertices) and metrics["footprint"] > 100
    assert metrics["capsDropped"] == 2 * (metrics["cards"] + metrics["locksAdded"] + metrics["underLocks"]) * (8 - 2)
    assert "overlapDrawn_front" not in metrics and "shapeCoverAfter" not in metrics  # nothing is shaped toward the sculpt's hair
    assert doc["chains"][0]["unit"] == pytest.approx(metrics["scale"], rel=1e-3) and doc["spheres"]
    assert metrics["fineSkin"] == 0
    # with the fine skin (the surface the rig draws, here 2 mm off the base), the hair is seated against it
    fine_in = hair_inputs(tmp_path / "fine-in", body)
    fine = fine_npz(c, posed.vertices, 0.002)
    np.savez(fine_in / "skin.fine.npz", **fine)
    run("grow_hair", fine_in, tmp_path / "fine-out", {}, quiet=True)
    fine_report = json.loads((tmp_path / "fine-out" / "hair.metrics.json").read_text())
    assert all(g["ok"] for g in fine_report["gates"]) and {m["id"]: m["value"] for m in fine_report["metrics"]}["fineSkin"] == 1
    from anatomy.grow import relief

    sk = c.regions["skin"]
    with np.load(fine_in / "skin.fine.npz") as data:
        drawn_skin = H.head_solid(posed.vertices, c.faces, c.regions, relief.fine_from_npz(data, sk, posed.vertices[sk]))
    fine_wear = H.read_wearable(tmp_path / "fine-out" / "hair.cards.glb")
    fine_nb = json.loads((tmp_path / "fine-out" / "hair.rig.json").read_text())["body"]["vertices"]
    assert drawn_skin.signed(fine_wear.vertices[fine_nb:]).min() >= 0.5 * H.CLEARANCE_M and drawn_skin.signed(fine_wear.vertices[:fine_nb]).min() >= 0
    # without the sculpt's hair the body is still the cards' envelope; a param or a head.glb without its head is refused in words
    bare = hair_inputs(tmp_path / "bare", body, sculpt=False)
    run("grow_hair", bare, tmp_path / "bare-out", {}, quiet=True)
    bare_report = json.loads((tmp_path / "bare-out" / "hair.metrics.json").read_text())
    assert all(g["ok"] for g in bare_report["gates"])  # no sculpt's hair: the hairline is the hair model's own
    bare_metrics = {m["id"]: m["value"] for m in bare_report["metrics"]}
    assert bare_metrics["footprint"] > 30 and 0 < bare_metrics["footShare"] < 100 and "rootsGrow" in {g["id"] for g in bare_report["gates"]}
    assert bare_metrics["rootsOutside"] <= 0.25 * bare_metrics["cards"]  # the cards root where the footprint is, which only their roots and cover made
    assert H.read_wearable(tmp_path / "bare-out" / "hair.cards.glb").scalp is not None
    assert json.loads((tmp_path / "bare-out" / "hair.rig.json").read_text())["body"] is not None  # the body is the cards', not the sculpt's
    with pytest.raises(ValueError, match="no params"):
        run("grow_hair", bare, tmp_path / "x", {"scale": 2}, quiet=True)
    meshio.write_glb(bare / "head.glb", [meshio.Part("head", *proxy())])
    with pytest.raises(ValueError, match="head_proxy"):
        run("grow_hair", bare, tmp_path / "y", {}, quiet=True)


# ---------------------------------------------------------------------------------------------------------------- the body


def _sphere(radius: float, centre=(0.0, 0.0, 0.0), subdivisions: int = 4) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices) + np.asarray(centre), np.asarray(m.faces, np.int64)


def _cylinder(radius, along: bool, rows: int = 120, cols: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """An open cylinder about y (0.2 m long), grooved: along it (12 grooves round) or round it (every 15 mm)."""
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    y = np.linspace(-0.1, 0.1, rows)
    A, Y = np.meshgrid(a, y)
    r = radius + 0.002 * (np.cos(12 * A) if along else np.cos(2 * np.pi * Y / 0.015))
    V = np.stack([r * np.cos(A), Y, r * np.sin(A)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols), indexing="ij")
    p, q = i * cols + j, i * cols + (j + 1) % cols
    F = np.concatenate([np.stack([p, p + cols, q], -1).reshape(-1, 3), np.stack([q, p + cols, q + cols], -1).reshape(-1, 3)])
    return V, F


def test_grooves_follow_the_relief_not_the_form():
    for along in (True, False):
        V, F = _cylinder(0.05, along)
        line, sure = H.grooves(V, F)
        mid = np.abs(V[:, 1]) < 0.06
        axis = np.abs(line[mid, 1])  # |cos| to the cylinder's axis
        if along:
            assert np.median(axis) > 0.95 and np.median(sure[mid]) > 0.5  # grooves along the cylinder: strands along it
        else:
            assert np.median(axis) < 0.1 and np.median(sure[mid]) > 0.5  # grooves round it: strands round it, whatever its form


def test_crown_is_where_the_meridians_meet_and_uv_follow_the_strands():
    centre = np.zeros(3)
    V, F = _sphere(0.1)
    pole = np.array([np.cos(np.radians(60)) * np.sin(np.radians(30)), np.sin(np.radians(60)), np.cos(np.radians(60)) * np.cos(np.radians(30))])
    theta, phi, down = H.meridians(V, centre, pole)
    far = theta > np.radians(15)
    found = H.crown(V[far], down[far], np.ones(int(far.sum())), centre)
    assert np.degrees(np.arccos(np.clip(found @ pole, -1, 1))) <= H.POLE_STEP_DEG
    direction = H.strands(V, F, down, np.zeros(len(V)), down)  # no grooves: the meridians
    assert np.einsum("ij,ij->i", direction[far], down[far]).min() > 0.95
    source, F2, uv = H.body_uv(V, F, direction, centre, pole)
    assert np.isfinite(uv).all() and len(source) > len(V) and np.allclose(V[source][F2], V[F])  # cut behind, the same triangles
    import igl

    g = (igl.grad(V[source], F2) @ uv[:, 1]).reshape(3, -1).T  # v's gradient on each triangle
    t = direction[F].mean(axis=1)
    c = np.einsum("ij,ij->i", g, t) / np.maximum(np.linalg.norm(g, axis=1) * np.linalg.norm(t, axis=1), 1e-12)
    away = theta[F].min(axis=1) > np.radians(20)
    assert np.quantile(c[away], 0.1) > 0.9  # v runs along the strands
    assert 0.8 < np.ptp(uv[:, 0]) / (2 * np.pi * 0.1 / H.TILE_U_M) < 1.2  # u round the crown, the streaks one width


def test_hidden_is_skin_the_hair_overhangs():
    P, N = np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]])
    over = _sphere(0.03, (0.0, 0.036, 0.0), 3)  # hair standing 6 mm off the skin over it
    aside = _sphere(0.03, (0.2, 0.0, 0.0), 3)
    assert H.hidden(P, N, over)[0] >= H.HIDE_SHARE and H.hidden(P, N, aside)[0] == 0.0


def test_hairline_fades_inside_where_hair_grows_never_onto_bare_skin(body):
    c, _, posed = body
    V = posed.vertices
    skin_f = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    room = carrier.scalp_room()
    covered = room[V[room, 1] > V[room, 1].max() - 0.07]
    reach = signed_to(*closed_cap(c, V, covered, 0.004))
    foot, _ = H.footprint(V, skin_f, room, reach(V), H.FOOT_M)
    line_f = skin_f[np.isin(skin_f, room).any(axis=1)]
    line = H.Hairline(V, line_f, foot, foot & (reach(V) > 0), reach, H.FOOT_M)
    bare = np.setdiff1d(room, covered)
    far = bare[line.signed(V[bare]) < -H.FADE_OUT_M]
    assert len(far) > 20 and (line.coverage(V[far]) == 0).all()  # outside the hair's line: no stubble
    deep = covered[line.signed(V[covered]) > H.FADE_IN_M + H.HAIRLINE_WAVER_M]
    assert len(deep) > 50 and (line.coverage(V[deep]) == 1).all()
    s = line.signed(line.points)
    assert (s[line.inside] >= 0).all() and (s[~line.inside] <= 0).all()
    # a hole the footprint closed is hair though the sculpt's is not there
    hole = covered[np.argmax(V[covered, 1])]
    holed = H.Hairline(V, line_f, foot, np.isin(np.arange(len(V)), hole),
                       lambda P: np.where(np.linalg.norm(P - V[hole], axis=1) < 0.006, 1.0, reach(P)), H.FOOT_M)
    assert holed.signed(V[hole][None])[0] > 0 and line.coverage(V[hole][None])[0] == 1


def test_scalp_bounds_go_round_the_ears_and_stop_at_the_sideburns_and_the_nape(body):
    c, _, posed = body
    V = posed.vertices
    bounds = H.ScalpBounds(V, c.regions)
    ear = V[c.regions["ear_l"]]
    top, bottom, front = ear[:, 1].max(), ear[:, 1].min(), ear[:, 2].max()
    centre = ear.mean(axis=0)
    allowed, ahead = bounds(np.array([
        ear[0],                                                       # on the ear
        [centre[0], top + 0.02, centre[2]],                           # above it
        [centre[0], bottom - 0.005, front + 0.02],                    # in front of it, low: the cheek
        [centre[0], top - 0.1 * (top - bottom), front + 0.02],        # in front of it, high: the sideburn
        [0.0, bottom - 0.03, centre[2] - 0.06],                       # the back of the neck, low
        [0.0, bottom, centre[2] - 0.06]]))                            # the nape, at the ear's lowest point
    assert list(allowed) == [False, True, False, True, False, True] and list(ahead[2:4]) == [True, True] and not ahead[5]


def test_card_normals_follow_the_body_under_them_their_own_where_they_hang_past_it(tmp_path):
    d = _drawn(tmp_path)
    V = d.vertices * 1.3
    around = _sphere(0.12, V.mean(axis=0))
    skin = _sphere(0.10, V.mean(axis=0) + [0.0, 0.03, 0.0])  # a skin whose normals differ from the body's
    near = np.abs(H.Solid(*around).signed(V)) < H.NORMAL_NEAR_M
    far = np.abs(H.Solid(*around).signed(V)) > 2 * H.NORMAL_NEAR_M
    n = H.card_normals(V, d.faces, H.Solid(*skin), out=1.0, around=around)
    assert near.any() and far.any()
    assert np.allclose(n[near], H.smooth_normals(around, V)[near], atol=1e-6)  # on the body: its normal
    from anatomy.grow import rig as R

    up = H.Solid(*skin).nearest(V)[1]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    own = R.vertex_normals(V, d.faces)
    side = np.clip(np.einsum("ij,ij->i", own, up) / H.NORMAL_SIDE, -1.0, 1.0)[:, None]  # turned over by how far it lies against the outward one
    own = own * side + up * (1.0 - np.abs(side))
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    assert np.allclose(n[far], own[far], atol=1e-6)  # hanging past it: their own, on the outer side


class NoHairline:
    """A hairline where hair grows nowhere (no floor over the scalp): the body is the cards' alone."""
    points = np.zeros((0, 3))
    inside = np.zeros(0, bool)

    def coverage(self, P, waver=True):
        return np.zeros(len(P))

    def signed(self, P):
        return np.full(len(P), -1.0)


def _bar(x: float, z: float, width: float = 0.015, thick: float = 0.004, y0: float = -0.06, y1: float = 0.06):
    """A lock standing over a sphere of 9 cm: a box `width` wide, `thick` thick, from y0 to y1, at (x, z)."""
    import trimesh

    box = trimesh.creation.box(bounds=[[x - width / 2, y0, z - thick / 2], [x + width / 2, y1, z + thick / 2]])
    return np.asarray(box.vertices), np.asarray(box.faces, np.int64)


def _mass(bars, matte=None, face=None, skin=None):
    skin = skin or H.Solid(*_sphere(0.09))
    V = np.concatenate([b[0] for b in bars])
    F = np.concatenate([b[1] + sum(len(x[0]) for x in bars[:i]) for i, b in enumerate(bars)])
    head = H.Head(_sphere(0.09)[0])
    return skin, (V, F), M.build((V, F), skin, skin, NoHairline(), head, face, matte)


def test_mass_merges_locks_beside_each_other_off_the_skin_and_closed_leaves_wide_gaps_and_crumbs():
    bars = [_bar(-0.012, 0.13), _bar(0.012, 0.13), _bar(0.3, 0.13, 0.002, 0.002, -0.001, 0.001)]
    skin, _, (BV, BF, info) = _mass(bars)
    assert info["open"] == 0 and info["handles"] == 0 and info["pieces"] == 1 and len(BF) > 500  # one closed surface; the speck is a crumb
    mass = H.Solid(BV, BF)
    assert mass.signed(np.array([[0.0, 0.0, 0.13]]))[0] < -0.003  # the gap between the two locks is closed
    assert mass.signed(np.array([[0.3, 0.0, 0.13]]))[0] > 0.004  # the crumb is not in it
    assert skin.signed(BV).min() >= 0.9 * M.SWING_CLEAR_M  # off the skin (hair standing off it swings)
    assert len(BF) <= 1.2 * M.MESH_TRIANGLES
    wide = [_bar(-0.012, 0.13), _bar(0.012 + 0.07, 0.13)]  # two locks more than twice the closing apart
    _, _, (WV, WF, winfo) = _mass(wide)
    assert winfo["pieces"] == 2 and H.Solid(WV, WF).signed(np.array([[0.05, 0.0, 0.13]]))[0] > 0.004  # the gap wider than twice the closing stays open


def test_mass_leaves_the_space_in_front_of_the_face_empty_without_a_picture():
    bars = [_bar(-0.012, 0.13), _bar(0.012, 0.13)]
    _, _, (BV, BF, _) = _mass(bars, face=H.Face(_face_grid(0.1)))
    _, _, (BV0, BF0, _) = _mass(bars)
    assert len(BF) == 0 or H.Solid(BV, BF).signed(np.array([[0.0, 0.0, 0.13]]))[0] > 0 > H.Solid(BV0, BF0).signed(np.array([[0.0, 0.0, 0.13]]))[0]


def _matte(half_width: float, scale: float = 4000.0, size: int = 1000):
    """A picture whose hair is the band |x| < half_width over every row (the front camera: x right, 4 px a millimetre)."""
    mask = np.zeros((size, size), bool)
    mask[:, int(size / 2 - half_width * scale):int(size / 2 + half_width * scale)] = True
    return HP.Matte(mask, HP.Camera(scale, size / 2, size / 2))


def test_mass_follows_the_pictures_hair_cut_where_it_shows_none_filled_where_it_does():
    bars = [_bar(-0.012, 0.13), _bar(0.012, 0.13), _bar(0.07, 0.13)]
    _, _, (BV, BF, info) = _mass(bars, _matte(0.035))
    assert BV[:, 0].max() < 0.035 + M.OUT_TOL_M + 2 * M.VOXEL_M  # the lock outside the picture's hair is cut
    _, _, (WV, WF, winfo) = _mass(bars[:2], _matte(0.05))
    assert winfo["filled"] > 0 and WV[:, 0].max() > 0.035  # the picture shows hair where the cards leave none: filled from their depth
    assert info["open"] == 0 and winfo["open"] == 0


def test_the_matte_is_the_hair_not_the_background_the_skin_or_the_eyes(tmp_path):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (400, 400), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.ellipse([100, 100, 300, 399], fill=(225, 175, 150))          # the face
    d.pieslice([85, 50, 315, 300], 180, 360, fill=(40, 30, 28))     # hair over the top, down the sides
    d.rectangle([85, 175, 115, 300], fill=(40, 30, 28))
    d.rectangle([285, 175, 315, 300], fill=(40, 30, 28))
    d.ellipse([150, 200, 175, 215], fill=(30, 20, 20))              # an eye
    d.ellipse([225, 200, 250, 215], fill=(30, 20, 20))
    img.save(tmp_path / "pic.png")
    pic = HP.read(tmp_path / "pic.png")
    m = HP.matte(pic)
    assert m[100, 200] and m[250, 100] and not m[250, 200] and not m[20, 20] and not m[207, 162] and not m[207, 237]  # hair; skin; background; eyes
    cam = HP.from_face(HP.Picture(pic.rgb, np.array([[160.0, 207.0], [240.0, 207.0]]), np.array([200.0, 287.0])),
                       np.array([[-0.03, 0.0, 0.0], [0.03, 0.0, 0.0]]), np.array([0.0, -0.06, 0.0]))
    assert cam.scale == pytest.approx(80 / 0.06, rel=1e-3) and cam.project(np.array([0.0, 0.0, 0.0]))[0] == pytest.approx(200.0)
    matte = HP.Matte(m, cam)
    assert matte.signed(cam.ground(np.array([[200.0, 100.0], [200.0, 250.0]]))).tolist()[0] < 0 < matte.signed(cam.ground(np.array([[200.0, 250.0]])))[0]
    assert HP.iou(m, m) == 1.0 and HP.iou(m, ~m) == 0.0


def test_the_cameras_outline_fit_finds_a_placed_silhouette():
    pts = np.stack(np.meshgrid(np.linspace(-0.08, 0.08, 40), np.linspace(0.0, 0.2, 60), [0.0]), -1).reshape(-1, 3)
    truth = HP.Camera(3000.0, 520.0, 700.0)
    mask = HP.splat(pts, truth, (1000, 1000), 3)
    found = HP.from_outline(mask, pts)
    assert found.scale == pytest.approx(truth.scale, rel=0.03) and HP.iou(HP.splat(pts, found, (1000, 1000), 3), mask) > 0.9


def test_wisps_are_rooted_inside_the_mass_run_with_the_flow_out_past_its_edge_and_are_closed_tubes():
    skin = H.Solid(*_sphere(0.09))
    bars = [_bar(x, 0.13, 0.02, 0.02, -0.25, 0.0) for x in (-0.03, 0.0, 0.03)]
    _, (V, F), (BV, BF, _) = _mass(bars)
    flow = np.tile([0.0, -1.0, 0.0], (len(BV), 1))
    out = M.wisps((BV, BF), flow, skin, skin, ear_y=10.0)  # ear_y high: every sideways face counts as below the ears
    assert out["count"] > 0 and len(out["faces"]) == out["count"] * len(M.ring_faces(M.WISP_RINGS))
    mass = H.Solid(BV, BF)
    P = out["vertices"].reshape(out["count"], M.WISP_RINGS, 4, 3).mean(axis=2)
    assert (mass.signed(P[:, 0]) < 0).all()                       # rooted inside it
    assert (P[:, -1, 1] < P[:, 0, 1] - 0.8 * M.WISP_MIN_M).all()   # running down with the flow, WISP_MIN_M or more
    assert skin.signed(out["vertices"]).min() >= M.WISP_CLEAR_M
    e = np.sort(np.concatenate([out["faces"][:, [0, 1]], out["faces"][:, [1, 2]], out["faces"][:, [2, 0]]]), axis=1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()  # every edge between two triangles
    for w in range(out["count"]):                                  # each tube wound outward
        n = len(M.ring_faces(M.WISP_RINGS))
        f = out["faces"][w * n:(w + 1) * n]
        a, b, c = (out["vertices"][f[:, i]] - out["vertices"][f].reshape(-1, 3).mean(axis=0) for i in range(3))
        assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0
    nothing = M.wisps((BV, BF), flow, skin, skin, ear_y=-10.0)    # ears above everything: only the lower edge may root them
    assert nothing["count"] <= out["count"]


def test_the_mass_skinning_is_smooth_and_the_scalp_rides_the_head(tmp_path, body):
    from anatomy.grow.cli import run

    src = hair_inputs(tmp_path / "in", body)
    out = tmp_path / "out"
    run("grow_hair", src, out, {}, quiet=True)
    wear = H.read_wearable(out / "hair.cards.glb")
    nb = json.loads((out / "hair.rig.json").read_text())["body"]["vertices"]
    share = (wear.weights * (wear.joint_ids > 0)).sum(axis=1)[:nb]       # the share of a mass vertex on the chains
    f = wear.faces[wear.faces.max(axis=1) < nb]
    jump = np.abs(share[f[:, 0]] - share[f[:, 1]])
    assert jump.max() < 0.5 and np.quantile(jump, 0.99) < 0.2          # smooth across every edge: it bends like cloth, never tears
    solid = H.head_solid(body[2].vertices, body[0].faces, body[0].regions)
    head_skin = body[2].vertices[np.intersect1d(body[0].regions["head"], body[0].regions["skin"])]
    near = H.Head(head_skin).height(wear.vertices[:nb]) < H.HEAD_RIDE_M
    assert near.any() and (share[near] < 1e-6).all()                    # within HEAD_RIDE_M of the head's skin: the head's alone


def test_head_share_rides_on_the_scalp_and_follows_fully_free_of_it():
    V, F = _sphere(0.09)
    head = H.Head(V[V[:, 1] >= -0.05], V[V[:, 1] < -0.05])
    top = V[np.argmax(V[:, 1])]
    up = np.array([0.0, 1.0, 0.0])
    share = head.share(np.stack([top + h * up for h in (0.001, H.HEAD_RIDE_M, 0.5 * (H.HEAD_RIDE_M + H.HEAD_FREE_M) + 0.002, H.HEAD_FREE_M + 0.004, 0.2)]))
    assert share[0] == 0 and share[1] < 0.02 and 0.35 < share[2] < 0.65 and share[3] == 1 and share[4] == 1
    assert (np.diff(share) >= 0).all()
    low = V[V[:, 1] < -0.05][0]
    body = H.Solid(V, F)
    probe = np.array([low * 1.05, low * 0.9, top * 1.5, top * 1.02])  # 4.5 mm over the rest of the skin, inside it, far off, and over the head
    assert H.over_the_body(probe, body, head).tolist() == [True, True, False, False]
    assert head.near_rest(probe, H.NECK_NEAR_M).tolist() == [True, True, False, False]
    ids = np.array([[0, 1, 2, 0], [0, 1, 2, 0], [0, 0, 0, 0], [3, 1, 2, 0]])
    w = np.array([[0.2, 0.5, 0.3, 0.0], [0.2, 0.5, 0.3, 0.0], [1.0, 0.0, 0.0, 0.0], [0.5, 0.3, 0.2, 0.0]])
    i2, w2 = H.limit_chains(ids, w, np.array([1.0, 0.5, 0.2, 0.0]))
    assert np.allclose(w2.sum(axis=1), 1)
    chain = (w2 * (i2 > 0)).sum(axis=1)
    assert chain[0] == pytest.approx(0.8) and chain[1] == pytest.approx(0.5) and chain[2] == 0 and chain[3] == 0
    assert np.allclose(w2[1, 1:3] / w2[1, 1:3].sum(), [0.5 / 0.8, 0.3 / 0.8])  # the chains share it as drawn


def _hanging_hair(xs, chain_of: dict[int, int], z: float = 0.14, rings: int = 12, bottom: float = -0.2, top: float = 0.05):
    """Straight locks hanging from `top` to `bottom` at (x, z) over a sphere of 9 cm, in the character frame (HairDeck's file is the
    same hair turned: x, z, -y), one chain of five joints at x = 0 (card k on chain `chain_of[k]`)."""
    V, F, UV, card, chain = [], [], [], [], []
    for k, x in enumerate(xs):
        y = np.linspace(top, bottom, rings)
        for p in np.stack([np.full(rings, x), y, np.full(rings, z)], 1):
            V += [p + [0.0075, 0, 0], p + [0, 0, 0.002], p - [0.0075, 0, 0], p - [0, 0, 0.002]]
        F.append(_ring_faces(rings) + 4 * rings * k)
        UV.append(np.zeros((4 * rings, 2)))
        card += [k] * (4 * rings)
        chain += [chain_of.get(k, -1)] * (4 * rings)
    n = len(V)
    J = np.stack([np.zeros(5), np.linspace(top, bottom, 5), np.full(5, z)], 1)
    return H.Drawn(vertices=np.array(V), faces=np.concatenate(F), uv=np.concatenate(UV), card=np.array(card),
                   ring=np.arange(n) // 4, ring_card=np.repeat(np.arange(len(xs)), rings), chain=np.array(chain),
                   seg=np.zeros(n, np.int64), seg2=np.zeros(n, np.int64), alpha=np.ones(n), weight=np.where(np.array(chain) >= 0, 0.5, 0.0),
                   chains=[J], stiffness=np.array([0.4]), width=W, anchor=O, atlas=None), J


def test_every_hanging_lock_gets_a_chain_the_nearest_or_its_own():
    V0, F0 = _sphere(0.09)
    head = H.Head(V0)
    d, J = _hanging_hair([0.0, 0.02, 0.3], {0: 0})
    ident = lambda P: np.asarray(P)  # noqa: E731  the file's frame is the placed one here
    out, chains, info = H.give_chains(d, d.vertices, [J], head, ident)
    assert info["hanging"] == 3 and info["needed"] == 2 and info["bound"] == 1 and info["made"] == 1
    assert (out.chain[d.card == 0] == 0).all() and (out.chain[d.card == 1] == 0).all()  # card 1 follows the chain 20 mm from it
    assert (out.chain[d.card == 2] == 1).all() and len(chains) == 2 and len(out.chains) == 2 and len(out.stiffness) == 2
    own = chains[1]
    assert np.allclose(own[0], H.ring_centres(d.vertices, d.ring)[d.ring_card == 2][0])  # from the card's root
    assert abs(np.linalg.norm(np.diff(own, axis=0), axis=1)[:-1].mean() - H.JOINT_M) < 0.004 and np.allclose(own[:, 0], 0.3)
    assert np.allclose(out.weight[(d.card == 1) | (d.card == 2)], 1.0)
    assert out.seg[d.card == 2].min() == 0 and out.seg[d.card == 2].max() == len(own) - 2 and (out.seg2 >= 0).all()
    followed = H.follow_head(out, d.vertices, head)  # all of it free of the head: it follows fully ...
    ids, w = H.weights(followed)
    free = head.height(d.vertices) >= H.HEAD_FREE_M
    assert free.mean() > 0.9 and (w[free & (d.card == 2)][:, 0] < 1e-9).all() and np.allclose(w.sum(axis=1), 1)
    bun, _ = _hanging_hair([0.0], {}, z=0.14, bottom=0.03, top=0.05)  # a card whose tip is not under its root hangs from nothing
    assert len(H.hanging_cards(bun, bun.vertices, head)) == 0
    # a hanging card with no chain at all (HairDeck drew none): it gets its own
    d2, _ = _hanging_hair([0.0], {})
    none, made, info2 = H.give_chains(replace_chains(d2), d2.vertices, [], head, ident)
    assert info2["made"] == 1 and len(made) == 1 and (none.chain == 0).all() and none.stiffness[0] == pytest.approx(H.STIFFNESS_NEW)


def replace_chains(d):
    from dataclasses import replace

    return replace(d, chains=[], stiffness=np.zeros(0))


def test_locks_are_added_between_hanging_locks_too_far_apart_and_keep_their_neighbours_cross_sections():
    head = H.Head(_sphere(0.09)[0])
    d, J = _hanging_hair([0.0, 0.07, 0.40], {})  # two 70 mm apart (two locks between), one on the far side of the head's axis
    ident = lambda P: np.asarray(P)  # noqa: E731
    out, placed, info = H.add_locks(d, d.vertices, head, ident)
    assert info["added"] == 2 and info["pairs"] == 1  # the third is out of the neighbours' reach round the head
    assert out.card.max() == 4 and len(out.vertices) == len(d.vertices) + 2 * 48 == len(placed)
    assert out.ring.max() + 1 == len(out.ring_card) and (out.ring_card[out.ring] == out.card).all() and out.faces.max() < len(out.vertices)
    new = out.card >= 3
    assert (out.chain[new] == -1).all() and np.allclose(out.uv[new][:48], d.uv[d.card == 0])
    c = H.ring_centres(placed, out.ring)
    assert np.allclose(c[out.ring_card == 3][:, 0], 0.07 / 3, atol=1e-9) and np.allclose(c[out.ring_card == 4][:, 0], 2 * 0.07 / 3, atol=1e-9)
    off = (placed[new][:48].reshape(-1, 4, 3) - c[out.ring_card == 3][:, None])
    assert np.allclose(off, d.vertices[d.card == 0].reshape(-1, 4, 3) - H.ring_centres(d.vertices, d.ring)[d.ring_card == 0][:, None])
    d3, _ = _hanging_hair([0.0, 0.025], {})
    assert H.add_locks(d3, d3.vertices, head, ident)[2]["added"] == 0  # 25 mm apart: close enough


def test_no_ring_is_narrower_than_the_least_so_no_triangle_is_a_shard():
    d, _ = _hanging_hair([0.0], {})
    V = d.vertices.copy().reshape(-1, 4, 3)
    V[-1] = V[-1].mean(axis=0)  # HairDeck's tip ring drawn down to nothing
    V[-2, 1] = V[-2, 3] = V[-2].mean(axis=0)  # and one with no thickness
    out = H.min_size(V.reshape(-1, 3), d).reshape(-1, 4, 3)
    assert np.linalg.norm(out[:, 0] - out[:, 2], axis=1).min() >= H.MIN_WIDTH_M - 1e-12
    assert np.linalg.norm(out[:, 1] - out[:, 3], axis=1).min() >= H.MIN_THICK_M - 1e-12
    assert np.allclose(out.mean(axis=1), V.mean(axis=1))  # each ring keeps its centre
    assert np.allclose(out[:-2], V[:-2])  # the others are left alone
    uv = H.card_uv(out.reshape(-1, 3), d)
    a, b, c = (uv[d.faces[:, i]] for i in range(3))
    assert (0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 1e-9).all()  # every triangle has texture area


def test_long_hair_behind_the_head_gets_a_wider_under_layer_nearer_the_skin():
    head = H.Head(_sphere(0.09)[0])
    d, _ = _hanging_hair([0.0, 0.03], {}, z=-0.14)  # hanging behind the head's middle
    ident = lambda P: np.asarray(P)  # noqa: E731
    toward = lambda P: np.tile([0.0, 0.0, 1.0], (len(P), 1))  # the skin lies toward +z from here  # noqa: E731
    out, placed, under, n = H.under_layer(d, d.vertices, head, toward, ident)
    assert n == 2 and under.sum() == 2 and not under[:2].any() and under[2:].all()
    c0, c1 = H.ring_centres(d.vertices, d.ring), H.ring_centres(placed, out.ring)
    assert np.allclose(c1[out.ring_card == 2] - c0[d.ring_card == 0], [0.0, 0.0, H.UNDER_DEPTH_M], atol=1e-9)
    width = lambda V: np.linalg.norm(V.reshape(-1, 4, 3)[:, 0] - V.reshape(-1, 4, 3)[:, 2], axis=1)  # noqa: E731
    assert np.allclose(width(placed[len(d.vertices):])[:12], H.UNDER_WIDEN * width(d.vertices)[:12])
    assert (out.chain[out.card >= 2] == -1).all()
    wide = np.where(under[out.ring_card], H.UNDER_WIDE_M, H.CARD_WIDE_M)
    flat = H.flatten(placed, out, wide=wide).reshape(-1, 4, 3)
    assert np.linalg.norm(flat[:, 0] - flat[:, 2], axis=1)[out.ring_card == 2].max() == pytest.approx(min(H.UNDER_WIDE_M, H.UNDER_WIDEN * 2 * 0.0075))  # the under layer keeps its width
    assert np.linalg.norm(flat[:, 0] - flat[:, 2], axis=1)[out.ring_card == 0].max() <= H.CARD_WIDE_M + 1e-9
    front, _ = _hanging_hair([0.0], {}, z=0.14)  # in front: one too, wider outward only (never nearer the body's middle than the lock)
    f_out, f_placed, _, f_n = H.under_layer(front, front.vertices, head, toward, ident)
    assert f_n == 1
    sgn = np.sign(front.vertices[0, 0])
    assert sgn == 0 or (sgn * f_placed[len(front.vertices):, 0]).min() >= (sgn * front.vertices[:, 0]).min() - 1e-9


def _plane(size: float = 0.16, step: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """A flat patch of skin in the xy plane facing +z, `size` across, triangulated every `step`."""
    n = int(size / step) + 1
    x, y = np.meshgrid(np.linspace(-size / 2, size / 2, n), np.linspace(-size / 2, size / 2, n))
    V = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return V, np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])


def _hairline_of(bare) -> "H.Hairline":
    """A hairline on a flat patch where hair grows everywhere `bare(P)` is False."""
    V, F = _plane()
    zero = np.zeros(len(V), bool)
    return H.Hairline(V, F, zero, zero, lambda P: np.where(bare(np.asarray(P)), np.inf, -1.0), 0.0)


def test_hairline_closes_slits_and_patches_narrower_than_a_parting_and_leaves_a_parting():
    narrow = _hairline_of(lambda P: np.abs(P[:, 0]) < 0.004)  # a slit 8 mm wide, hair on both sides
    wide = _hairline_of(lambda P: np.abs(P[:, 0]) < 0.02)  # 40 mm: a parting
    hole = _hairline_of(lambda P: np.hypot(P[:, 0], P[:, 1]) < 0.005)  # a patch 10 mm across
    centre = lambda hl: np.abs(hl.points[:, 0]) < 0.001  # noqa: E731
    assert narrow.inside[centre(narrow)].all() and narrow.closed[centre(narrow)].any()  # closed: the layer covers it
    assert not wide.inside[centre(wide)].any()  # a parting stays bare
    assert hole.inside[np.hypot(hole.points[:, 0], hole.points[:, 1]) < 0.002].all()
    assert narrow.signed(np.array([[0.0, 0.0, 0.0]]))[0] > 0.003  # and it reads as inside the hair, well away from the outline


def test_hairline_measures_tell_a_line_from_flames_a_hole_from_a_parting_and_a_soft_edge_from_a_hard_one():
    from types import SimpleNamespace

    V, _ = _plane(0.16, 0.001)
    def lined(inside):
        return SimpleNamespace(points=V, inside=inside)
    straight = lined(V[:, 1] < 0.0)
    flames = lined(V[:, 1] < 0.004 * np.abs(((V[:, 0] / 0.006) % 2.0) - 1.0) - 0.002)  # a saw of 6 mm teeth, 4 mm deep
    plain, saw = H.hairline_measures(straight, None), H.hairline_measures(flames, None)
    assert plain["ragged"] < 1.15 and saw["ragged"] > 1.2 and plain["patches"] == 0 and plain["outline"] > 100
    island = lined((V[:, 1] < 0.06) & (np.hypot(V[:, 0], V[:, 1]) > 0.02))  # hair below a line, with a bare patch 40 mm across in it
    held = H.hairline_measures(island, None)
    assert held["patches"] == 1 and held["largestMm2"] == pytest.approx(np.pi * 20 ** 2, rel=0.2)
    near = H.Solid(*_plane(0.5, 0.01))  # a body lying on the skin at the outline
    far = H.Solid(V0 := np.array([[-1.0, -1.0, 0.05], [1.0, -1.0, 0.05], [0.0, 1.0, 0.05], [0.0, 0.0, 1.0]]), np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]))
    assert H.hairline_measures(straight, near)["hard"] > 0.9 and H.hairline_measures(straight, far)["hard"] == 0.0


def test_union_is_inside_where_any_is_and_its_surface_the_nearest_ones():
    a, b = H.Solid(*_sphere(0.05)), H.Solid(*_sphere(0.05, (0.2, 0.0, 0.0)))
    both = H.Union([a, b])
    P = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.07]])
    assert np.allclose(both.signed(P), np.minimum(a.signed(P), b.signed(P)))
    assert (both.signed(P[:2]) < 0).all() and both.signed(P[2:3])[0] > 0.04
    on, normal = both.nearest(P[3:])
    assert np.allclose(on, [[0.0, 0.0, 0.05]], atol=2e-3) and normal[0, 2] > 0.9  # the first sphere's surface, not the second's
    only = H.Union([a, b], [None, lambda Q: Q[:, 0] < 0.1])  # the second counts only for points on its own side of x = 0.1
    assert only.signed(np.array([[0.2, 0.0, 0.0]]))[0] > 0 and only.signed(np.array([[0.2, 0.0, 0.0]])[:0]).shape == (0,)


def test_hair_is_carried_out_of_an_arm_along_its_side_and_keeps_its_curve():
    d, _ = _hanging_hair([0.0], {}, z=0.0)  # a lock straight down through where an arm hangs
    arm = H.Union([H.Solid(*_sphere(0.05))])
    for side in (1.0, -1.0):
        P, info = H.seat_arms(d.vertices, d.ring, d.ring_card, arm, np.array([side]))
        assert arm.signed(P).min() >= H.CLEARANCE_M - 1e-6 and info["insideBefore"] > 0 and info["insideAfter"] == 0
        moved = P - d.vertices
        assert np.all(side * moved[:, 2] >= -1e-9) and np.allclose(moved[:, :2], 0.0, atol=1e-9)  # out along z, its own side only
        c = H.ring_centres(P, d.ring)
        assert (np.diff(c[:, 1]) < 0).all()  # still running down
        assert np.abs(moved[d.vertices[:, 1] < -0.15]).max() < 0.3 * np.abs(moved).max()  # the move fades out along the card, far from the arm
    near = H.arm_sides(d.vertices, d, arm, 0.0)
    assert near.shape == (1,) and abs(near[0]) == 1.0


def test_cards_take_the_side_their_neighbours_fall_on():
    xs = list(np.arange(7) * 0.02) + list(1.0 + np.arange(7) * 0.02)
    front, _ = _hanging_hair(xs, {}, z=0.0)
    V = front.vertices.reshape(-1, 4, 3).copy()
    V[: 7 * 12, :, 2] += 0.08  # the first seven hang in front of the arm's middle, the others behind it
    V[7 * 12:, :, 2] -= 0.08
    arm = H.Union([H.Solid(*_sphere(0.05))])
    side = H.arm_sides(V.reshape(-1, 3), front, arm, 0.0)
    assert (side[:7] == 1).all() and (side[7:] == -1).all()
    V[3 * 12:4 * 12, :, 2] = -0.08  # one lock among the front ones drawn behind: its neighbours' vote takes it to the front
    assert H.arm_sides(V.reshape(-1, 3), front, arm, 0.0)[3] == 1


def test_a_grid_is_a_solid_signed_inside_and_out_with_its_surface_along_the_gradient():
    size = 0.003
    x = np.stack(np.meshgrid(*[np.arange(40) * size - 0.06] * 3, indexing="ij"), -1)
    grid = H.Grid(np.array([-0.06] * 3), size, np.linalg.norm(x, axis=-1) - 0.04)  # a ball of 4 cm
    P = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.2]])
    assert np.allclose(grid.signed(P), [-0.04, -0.01, 0.01, 0.16], atol=2e-3)  # inside, inside, outside, and far outside the grid by the distance
    on, n = grid.nearest(P[1:3])
    assert np.allclose(np.linalg.norm(on, axis=1), 0.04, atol=3e-3) and np.allclose(n, [[1.0, 0, 0], [0, 1.0, 0]], atol=0.05)
    assert H.Union([grid], [lambda Q: Q[:, 0] > 0.1]).signed(P[:1])[0] == np.inf  # masked out where it does not count


def test_the_body_is_swept_over_the_clips_poses(body):
    from anatomy.grow import rig as R

    c, _, posed = body
    joints = R.joints(c.bones, c.parents, posed.matrices)
    sweep = H.swept_bodies(posed.vertices, c, joints)
    assert sweep["keys"] > 40 and sweep["armDeg"] >= sweep["armFloorDeg"] >= 8.0
    shoulder, elbow = posed.heads[c.bones.index("upperarm01.L")], posed.heads[c.bones.index("lowerarm01.L")]
    out = shoulder + 0.5 * (elbow - shoulder)  # the middle of the bind's upper arm, out level: no clip holds it there
    hanging = shoulder + np.array([0.0, -0.5 * np.linalg.norm(elbow - shoulder), 0.0])  # and where a hanging arm's middle lies
    shares = [sh for sh, _ in sweep["sweeps"]]
    assert shares == list(H.SWEEP_SHARES)
    chest, head_frame = sweep["sweeps"][-1][1], sweep["sweeps"][0][1]
    assert chest.signed(out[None])[0] > 0.01 and chest.signed(hanging[None])[0] < -0.01  # the arm left that space and took this one
    trunk = posed.vertices[c.regions["skin"]]
    trunk = trunk[(np.abs(trunk[:, 0]) < 0.1) & (trunk[:, 1] > 1.15) & (trunk[:, 1] < 1.35)]  # the chest and the upper back
    assert len(trunk) > 100 and chest.signed(trunk).max() < 0.01 + 3 * H.GRID_VOXEL_M  # the trunk's own skin is inside the sweep, a voxel fatter
    neck = posed.heads[c.bones.index("neck01")]
    assert head_frame.signed(neck[None])[0] < 0  # and the neck is inside the head's view of the body
    from anatomy.grow import rig as R2

    assert abs(H.follow_share(joints, np.array([joints.bind[joints.index("head")][1, 3] + 0.1]))[0]) < 1e-9  # above the head's height: its frame
    assert H.follow_share(joints, np.array([joints.bind[joints.index("clavicle.L")][1, 3] - 0.1]))[0] == 1.0  # under the clavicles: the chest's


def _face_grid(z: float = 0.1) -> np.ndarray:
    """A flat face 8 cm square at depth z facing +z, a vertex every 4 mm."""
    x, y = np.meshgrid(np.linspace(-0.04, 0.04, 21), np.linspace(-0.04, 0.04, 21))
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], 1)


def test_the_face_is_where_something_in_front_of_it_or_just_behind_its_surface_would_cover_it():
    face = H.Face(_face_grid())
    P = np.array([[0.0, 0.0, 0.15], [0.0, 0.0, 0.08], [0.0, 0.0, 0.05], [0.1, 0.0, 0.15], [0.0, 0.0, 0.3]])
    assert face.covers(P).tolist() == [True, True, False, False, True]  # in front, just inside (seating brings it out), deep inside, beside it
    assert face.in_front(P, 0.08).tolist() == [True, False, False, False, False]  # and within a depth in front
    cover = H.face_cover(face, (np.array([[-0.05, -0.05, 0.12], [0.05, -0.05, 0.12], [0.0, 0.05, 0.12]]), np.array([[0, 1, 2]])))
    assert 0.3 < cover < 0.7  # a triangle hanging over the face's middle covers about half of it
    assert H.face_cover(face, (np.array([[0.1, 0.0, 0.12], [0.2, 0.0, 0.12], [0.15, 0.1, 0.12]]), np.array([[0, 1, 2]]))) == 0.0


def test_locks_between_hanging_locks_never_go_over_the_face():
    head = H.Head(_sphere(0.09)[0])
    ident = lambda P: np.asarray(P)  # noqa: E731
    d, _ = _hanging_hair([0.0, 0.07], {}, z=0.14)  # two locks 70 mm apart in front of the head: two locks would go between
    clear = H.add_locks(d, d.vertices, head, ident, None, None)[2]["added"]
    over = H.add_locks(d, d.vertices, head, ident, None, H.Face(_face_grid(0.1) + [0.035, 0.0, 0.0]))[2]["added"]  # a face behind them
    assert clear >= 2 and over == 0


def test_gloss_is_measured_from_the_portraits_highlight():
    from anatomy.grow import hair_look as L

    rng = np.random.default_rng(3)
    base = np.tile([0.05, 0.045, 0.04], (2000, 1)) * rng.uniform(0.8, 1.2, (2000, 1))
    glossy = base.copy()
    glossy[:100] = [0.35, 0.34, 0.33]  # a bright, narrow highlight on black hair
    matte = np.tile([0.30, 0.12, 0.06], (2000, 1)) * rng.uniform(0.7, 1.3, (2000, 1))  # auburn, its light spread wide and dim
    g, m = L.gloss(glossy), L.gloss(matte)
    assert g["peak"] > m["peak"] and g["wide"] < m["wide"]
    assert g["specular"] > m["specular"] and g["roughness"] < m["roughness"]
    assert L.GLOSS_SPECULAR[0] <= m["specular"] <= g["specular"] <= L.GLOSS_SPECULAR[1]
    assert L.gloss(None) == {"peak": None, "wide": None, "roughness": L.HAIR_ROUGHNESS, "specular": L.HAIR_SPECULAR}


def test_as_drawn_sets_the_saturation_and_luminance_the_studio_draws_back():
    from anatomy.grow import hair_look as L

    lit = np.array([[0.3, 0.17, 0.12], [0.15, 0.09, 0.07]])
    out = L.as_drawn(lit)
    y = lambda c: meshio.srgb_to_linear(c) @ [0.2126, 0.7152, 0.0722]
    chroma = lambda c: np.ptp(meshio.srgb_to_linear(c), axis=1) / y(c)
    assert np.allclose(y(out), L.DRAWN_GAIN * y(lit), rtol=1e-6)  # the luminance by the gain
    assert np.allclose(chroma(out), L.DRAWN_SATURATION * chroma(lit), rtol=1e-6)  # the colour's distance from grey by the saturation


def test_card_tangents_agree_along_a_ring_and_a_card_and_are_normal_to_the_normals():
    rings, n = 6, 6
    path = np.stack([np.linspace(0, 0.1, rings), np.zeros(rings), np.zeros(rings)], 1)  # a ribbon along +x, 2 cm across (z), 4 mm thick
    V = np.concatenate([path[:, None] + [[0, 0, -0.01], [0, 0.002, 0], [0, 0, 0.01], [0, -0.002, 0]] for _ in range(1)]).reshape(-1, 3)
    N = np.tile([0.0, 1.0, 0.3], (len(V), 1))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    base = np.tile([1.0, 0.0, 0.0, 1.0], (len(V), 1))  # relief's, a different way: the rows are replaced
    out = H.card_tangents(V, N, 0, base)
    assert np.allclose(np.einsum("ij,ij->i", out[:, :3], N), 0, atol=1e-9) and np.allclose(np.linalg.norm(out[:, :3], axis=1), 1)
    assert (out[:, 2] > 0.9).all() and (out[:, 3] == 1).all()  # +u across the card (vertex 0 to 2), the handedness kept
    # a normal along the across: the card's own length, crossed with the normal, stands in
    N2 = np.tile([0.0, 0.0, 1.0], (len(V), 1))
    out2 = H.card_tangents(V, N2, 0, base)
    assert np.allclose(np.einsum("ij,ij->i", out2[:, :3], N2), 0, atol=1e-9) and np.allclose(np.linalg.norm(out2[:, :3], axis=1), 1)
    keep = H.card_tangents(V, N, 4, base)
    assert np.allclose(keep[:4], base[:4])  # the rows before `first` (the body's) are relief's own


def test_card_normals_do_not_turn_over_at_a_right_angle_to_the_outward_one(tmp_path):
    d = _drawn(tmp_path)
    skin = (np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]) * 0.1, np.array([[0, 1, 2]]))
    solid = H.Solid(*skin)
    V = np.array([[0.0, 0.0, 0.1]] * 6) + np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.01, 0.01, 0], [0.02, 0, 0], [0, 0.02, 0]])
    f = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [2, 3, 5]])
    n = H.card_normals(V, f, solid, out=0.0)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    assert (np.einsum("ij,ij->i", n[e[:, 0]], n[e[:, 1]]) > 0.9).all()  # a flat patch lying across the outward normal: one normal, not two opposite


def test_the_silhouette_is_the_cards_closed_and_the_cover_is_the_made_hair_over_it():
    def ribbon(x0, x1, z=0.0):
        v = np.array([[x0, 0.0, z], [x1, 0.0, z], [x1, 0.3, z], [x0, 0.3, z]])
        return v, np.array([[0, 1, 2], [0, 2, 3]])

    a, fa = ribbon(0.0, 0.02)
    b, fb = ribbon(0.024, 0.044)  # a 4 mm slit apart: closed by the silhouette
    raw = (np.concatenate([a, b]), np.concatenate([fa, fb + 4]))
    # the made hair: one sheet over both and the slit, facing the viewer on +z (counter-clockwise from +z)
    mv = np.array([[-0.003, -0.003, 0.01], [0.047, -0.003, 0.01], [0.047, 0.303, 0.01], [-0.003, 0.303, 0.01]])  # a pixel over each edge
    full = H.silhouette_cover(raw, (mv, np.array([[0, 1, 2], [0, 2, 3]])), "front")
    assert full["cover"] > 0.97 and full["proud"] < 0.3 and full["area"] == pytest.approx(0.044 * (0.3 - H.SILHOUETTE_TIPS_M), rel=0.15)
    back = H.silhouette_cover(raw, (mv, np.array([[0, 1, 2], [0, 2, 3]])), "back")
    assert back["cover"] == 0.0  # one sided: its face looks the other way
    half = H.silhouette_cover(raw, (mv * [0.5, 1, 1], np.array([[0, 1, 2], [0, 2, 3]])), "front")
    assert 0.4 < half["cover"] < 0.7  # half of it
    short = np.array([[-0.003, 0.075, 0.01], [0.047, 0.075, 0.01], [0.047, 0.303, 0.01], [-0.003, 0.303, 0.01]])  # without the lowest SILHOUETTE_TIPS_M
    assert H.silhouette_cover(raw, (short, np.array([[0, 1, 2], [0, 2, 3]])), "front")["cover"] > 0.97


def test_hair_below_the_cards_roots_is_told_from_hair_between_them():
    skin = np.array([[x, y, 0.1] for x in np.linspace(-0.05, 0.05, 11) for y in np.linspace(0.0, 0.1, 11)])
    roots = np.array([[x, 0.08, 0.1] for x in np.linspace(-0.04, 0.04, 5)])
    below = H.below_roots(skin, roots, np.arange(len(skin)))
    y = skin[:, 1]
    assert below[y < 0.08 - H.ROOT_BELOW_M - 1e-9].sum() > 0 and not below[y >= 0.08 - H.ROOT_BELOW_M + 1e-9].any()  # lower than the roots by more than the margin
    assert not below[(y < 0.08 - H.ROOT_SEEK_M - 0.01)].any()  # no root near enough: not judged
    assert not H.below_roots(skin, np.zeros((0, 3)), np.arange(len(skin))).any()


def test_the_carried_hair_has_one_run_and_one_matrix_for_the_motion_and_the_fit(body):
    from anatomy.grow import clips as C, rig as R

    c, _, posed = body
    joints = R.joints(c.bones, c.parents, posed.matrices)
    top, low = C.follow_run(joints)
    assert top == pytest.approx(joints.bind[joints.index("head")][1, 3]) and low < top
    mid = 0.5 * (top + low)
    assert H.follow_share(joints, np.array([mid]))[0] == pytest.approx(0.5)  # the smooth step the motion's `follow` is
    head, chest = np.eye(4), np.eye(4)
    head[:3, 3], chest[:3, 3] = [0.1, 0, 0], [0.0, 0.2, 0]
    assert np.allclose(C.carried_matrix(head, chest, 0.0), head) and np.allclose(C.carried_matrix(head, chest, 1.0), chest)
    assert np.allclose(C.carried_matrix(head, chest, np.array([0.25]))[0][:3, 3], [0.075, 0.05, 0])


def test_a_vertex_the_pushes_leave_inside_is_drawn_back_along_its_card():
    solid = H.Solid(*_sphere(0.05, np.zeros(3)))
    # one card of three rings of four, straight out along +x: the last ring's first vertex lies inside the sphere
    rings = np.array([[0.06, 0, 0], [0.07, 0, 0], [0.03, 0.0, 0.0]])
    P = np.concatenate([np.stack([r + [0, dy, 0] for dy in (0.0, 0.002, 0.004, 0.006)]) for r in rings])
    ring, ring_card = np.repeat(np.arange(3), 4), np.zeros(3, int)
    out, moved = H._pull_back(solid, P, ring, ring_card, H.CLEARANCE_M)
    assert moved[8:].any() and not moved[:8].any()
    assert (solid.signed(out[8:]) >= H.CLEARANCE_M - 1e-6).all() or (solid.signed(out[8:])[moved[8:]] >= H.CLEARANCE_M - 1e-6).all()
    assert (out[8:][moved[8:], 0] > P[8:][moved[8:], 0]).all()  # drawn toward the ring before it (larger x), not away across anything


def test_the_soft_cut_keeps_four_joints_and_no_jump_where_two_swap_places():
    a = np.array([[0.4, 0.25, 0.15, 0.1, 0.1]])  # joints 3 and 4 tie for the fourth place and the fifth
    b = np.array([[0.4, 0.25, 0.15, 0.09, 0.11]])  # the next vertex over: they have swapped
    ca, cb = H.soft_cut(a, 4), H.soft_cut(b, 4)
    assert (ca > 0).sum() <= 4 and (cb > 0).sum() <= 4 and np.allclose(ca.sum(), 1) and np.allclose(cb.sum(), 1)
    assert np.abs(ca - cb).max() < 0.05  # a hard cut would differ by more
    hard = lambda w: (np.where(w >= np.sort(w)[:, ::-1][:, 3:4], w, 0) / np.where(w >= np.sort(w)[:, ::-1][:, 3:4], w, 0).sum())
    assert np.abs(hard(a) - hard(b)).max() > np.abs(ca - cb).max() + 0.02
    assert np.allclose(H.soft_cut(a[:, :4], 4), a[:, :4])  # fewer joints than the cut: unchanged


def test_the_silhouette_counts_what_shows_past_the_skin_and_finds_holes_in_the_mass():
    sq = lambda x0, x1, y0, y1, z: (np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]), np.array([[0, 1, 2], [0, 2, 3]]))
    a, fa = sq(0.0, 0.1, 0.0, 0.3, 0.0)
    raw = (a, fa)  # a sheet of hair 10 cm wide
    made_v = np.concatenate([sq(0.0, 0.04, 0.0, 0.3, 0.01)[0], sq(0.06, 0.1, 0.0, 0.3, 0.01)[0]])  # two bands with a 2 cm see-through slit between
    made_f = np.concatenate([sq(0, 0, 0, 0, 0)[1], sq(0, 0, 0, 0, 0)[1] + 4])
    out = H.silhouette_cover(raw, (made_v, made_f), "front")
    assert out["holes"] == 1 and 3.0 < out["largestCm2"] < 100.0 and 0.7 < out["cover"] < 0.9
    # a skin sheet in front of the hair hides it: nothing of the hair shows there, and that is a hole
    skin = sq(-0.01, 0.11, 0.0, 0.3, 0.05)
    hidden = H.silhouette_cover(raw, (made_v, made_f), "front", skin)
    assert hidden["cover"] == 0.0 or hidden["holes"] == 0  # the raw hair behind the skin is not in the silhouette either


def test_the_strand_atlas_has_strands_with_alpha_thinning_to_wisps_and_opaque_blocks():
    from anatomy.grow import hair_look as L

    base, normal, mean = L.strand_atlas()
    R, C, k = L.ATLAS_ROWS, L.ATLAS_COLS, L.ATLAS_PATTERNS
    alpha = base[..., 3] / 255.0
    assert base.shape == (R, (k + 2) * C, 4) and normal.shape == (R, (k + 2) * C, 3) and 0.2 < mean < 1.0
    for b in range(k):
        block = alpha[:, b * C:(b + 1) * C]
        root, tip = block[int(0.97 * R):], block[:int(0.08 * R)]  # the last rows are the root, the first the tip
        assert root[:, L.ATLAS_GUTTER:C - L.ATLAS_GUTTER].min() > 0.9  # solid at the root
        assert 0.02 < tip.mean() < 0.5 * root.mean()  # wisps at the tip: some strands, far fewer
        assert block[:, :L.ATLAS_GUTTER].max() == 0 and block[:, C - L.ATLAS_GUTTER:].max() == 0  # clear gutters: a mipmap never reads the next pattern
        mid = block[int(0.45 * R):int(0.55 * R), L.ATLAS_GUTTER:C - L.ATLAS_GUTTER]
        assert 0.6 < mid.mean() < 1.0 and (mid < 0.5).any()  # dense, with see-through between strands
        edge, middle = block[int(0.4 * R):int(0.7 * R), L.ATLAS_GUTTER:L.ATLAS_GUTTER + 8].mean(), block[int(0.4 * R):int(0.7 * R), C // 2 - 4:C // 2 + 4].mean()
        assert edge < middle  # finer and shorter along the long edges
    assert (alpha[:, k * C:] == 1).all()  # the under layer's block and the body's: opaque
    assert not np.allclose(alpha[:, :C], alpha[:, C:2 * C])  # the patterns differ


def test_strand_uv_lays_each_card_along_its_pattern_root_to_tip_and_the_body_into_its_block(tmp_path):
    from anatomy.grow import hair_look as L

    d = _drawn(tmp_path)
    opaque = np.zeros(int(d.card.max()) + 1, bool)
    opaque[1] = True
    uv = H.strand_uv(d.vertices, d, opaque)
    blocks = L.ATLAS_PATTERNS + 2
    block = np.floor(uv[:, 0] * blocks).astype(int)
    assert (block[d.card == 1] == L.ATLAS_PATTERNS).all() and (block[d.card != 1] < L.ATLAS_PATTERNS).all()  # the opaque block for the under layer's card
    for c in np.unique(d.card):
        v = uv[d.card == c, 1].reshape(-1, 4)[:, 0]
        assert v[0] == pytest.approx(0.0) and v[-1] == pytest.approx(1.0, abs=1e-6) and (np.diff(v) >= 0).all()  # root 0, tip 1, whatever its length
    f = d.faces[~H.inner_caps(d)]
    a, b = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    assert (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-9).all()  # no triangle without UV area
    raw = np.random.default_rng(0).uniform(-50, 50, (200, 2))
    body = H.body_strand_uv(raw)
    assert (np.floor(body[:, 0] * blocks) == blocks - 1).all() and (body[:, 1] > 0).all() and (body[:, 1] < 1).all()  # inside the body's block, never off it
    cov = L.atlas_cover(uv, d.faces)
    assert cov.shape == (len(d.faces),) and (cov >= 0).all() and (cov <= 1).all()


def test_a_masked_surface_is_written_and_read_back_with_its_cutoff(tmp_path):
    from anatomy.grow import rig_glb as G2

    s = G2.Surface(base=np.full((4, 4, 4), 200, np.uint8), mask=True, cutoff=0.4, repeat=False)
    mat = G2._surface_material(G2._Builder(), "hair", s, [], [])
    assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == pytest.approx(0.4)
    plain = G2._surface_material(G2._Builder(), "x", G2.Surface(), [], [])
    assert "alphaMode" not in plain
