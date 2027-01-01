"""The procedural skin maps: the colour table, the regions' colours, padded charts, determinism, and the op's files."""

import json
from pathlib import Path

import numpy as np
import pytest

from anatomy.plan import skin_texture as st

NAMES = ["skin", "breast", "areola", "lips", "palm"]
RINGS, SEGS, SIZE = 12, 16, 128


def defaults() -> dict:
    path = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human" / "dials" / "skin.json"
    return {r["id"]: r["default"] for r in json.loads(path.read_text())["records"]}


def capsule():
    """A capsule (mm) of RINGS x SEGS quads, two UDIM tiles (the upper half 1001, the lower 1002), charts inset from the tile
    edge, and made-up regions: a breast with an areola on tile 1001, lips and a palm on tile 1002."""
    lat = np.linspace(0.02, np.pi - 0.02, RINGS + 1)
    lon = np.arange(SEGS) / SEGS * 2 * np.pi
    pos = np.array([[60 * np.sin(a) * np.cos(b), 200 * np.cos(a), 60 * np.sin(a) * np.sin(b)] for a in lat for b in lon])
    nrm = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    faces, uv, tiles = [], [], []
    for r in range(RINGS):
        for s in range(SEGS):
            a, b, c, d = r * SEGS + s, r * SEGS + (s + 1) % SEGS, (r + 1) * SEGS + s, (r + 1) * SEGS + (s + 1) % SEGS
            for tri, corners in (((a, b, d), ((s, r), (s + 1, r), (s + 1, r + 1))), ((a, d, c), ((s, r), (s + 1, r + 1), (s, r + 1)))):
                faces.append(tri)
                base = RINGS // 2 if r >= RINGS // 2 else 0
                row = [(0.1 + 0.8 * x / SEGS + (r >= RINGS // 2), 0.1 + 0.8 * (y - base) / (RINGS // 2)) for x, y in corners]
                uv.append(row)
                tiles.append(1001 + (r >= RINGS // 2))
    labels = np.zeros(len(pos), np.int16)
    for r in range(RINGS + 1):
        for s in range(SEGS):
            v = r * SEGS + s
            if 1 <= r <= 5 and s < 8:
                labels[v] = 1
            if 3 <= r <= 5 and 2 <= s <= 5:
                labels[v] = 2
            if 7 <= r <= 8 and s < 8:
                labels[v] = 3
            if 10 <= r <= 11 and s < 8:
                labels[v] = 4
    return pos, nrm, np.array(faces), np.array(uv, np.float64), np.array(tiles), labels


def make(size=SIZE, seed=0, **dial):
    pos, nrm, faces, uv, tiles, labels = capsule()
    return st.SkinTexture(pos, nrm, faces, uv, tiles, labels, NAMES, {**defaults(), **dial}, size, seed)


def luminance(rgb):
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


@pytest.fixture(scope="module")
def made():
    skin = make()
    tiles = {t: skin.tile(t) for t in skin.tile_ids()}
    sums = sum(t.region_sum for t in tiles.values())
    counts = sum(t.region_count for t in tiles.values())
    means = {NAMES[i]: sums[i] / counts[i] for i in range(len(NAMES)) if counts[i]}
    return skin, tiles, means


def test_colour_table_darkens_with_melanin():
    table = st.colour_table()
    assert table.shape == (st.TABLE, st.TABLE, 3)
    assert np.isfinite(table).all()
    lum = table @ np.array([0.2126, 0.7152, 0.0722])
    assert (np.diff(lum, axis=0) <= 1e-6).all()
    assert (np.diff(table[:, :, 1], axis=1) <= 1e-6).all()  # more blood absorbs green


def test_every_dial_is_read():
    ids = set(defaults())
    assert ids == set(st.SKIN_DIALS)


def test_maps_exist_at_the_size_for_every_tile(made):
    skin, tiles, _ = made
    assert sorted(tiles) == [1001, 1002]
    for t in tiles.values():
        assert t.albedo.shape == (SIZE, SIZE, 3) and t.albedo.dtype == np.uint8
        assert t.normal.shape == (SIZE, SIZE, 3) and t.normal.dtype == np.uint8
        assert t.roughness.shape == (SIZE, SIZE) and t.subsurface.shape == (SIZE, SIZE, 3)
        assert t.displacement.shape == (SIZE, SIZE) and t.displacement.dtype == np.uint16
        assert t.texel_mm > 0
        # the normal points out of the surface and unit length stays near 1 (z is the largest component)
        assert (t.normal[..., 2] >= 128).all()


def test_regions_have_their_colours(made):
    _, _, means = made
    assert luminance(means["areola"]) < luminance(means["breast"])
    assert luminance(means["palm"]) > luminance(means["breast"])
    red = lambda c: c[0] / max(c[1], 1.0)  # noqa: E731
    assert red(means["lips"]) > red(means["breast"])


def test_charts_are_padded(made):
    _, tiles, _ = made
    t = tiles[1001]
    row = SIZE // 2
    outside = int(0.1 * SIZE) - 4  # a few texels outside the chart's left edge
    assert t.albedo[row, outside].sum() > 150
    assert t.albedo[row, outside - 2].sum() > 150
    assert not np.array_equal(t.normal[row, outside], [0, 0, 0])


def test_same_seed_same_bytes_other_seed_differs():
    a, b = make().tile(1001), make().tile(1001)
    assert a.albedo.tobytes() == b.albedo.tobytes()
    assert a.displacement.tobytes() == b.displacement.tobytes()
    assert make(skin_seed=7).tile(1001).albedo.tobytes() != a.albedo.tobytes()


def test_melanin_darkens_the_albedo():
    pale, dark = make(melanin=0.05).tile(1001), make(melanin=0.9).tile(1001)
    assert pale.albedo.mean() > dark.albedo.mean() + 20


def test_missing_or_bad_dials_are_refused():
    values = defaults()
    del values["veins"]
    with pytest.raises(ValueError):
        st.skin_dials(values)
    with pytest.raises(ValueError):
        st.skin_dials({**defaults(), "undertone": "green"})


def test_rasterize_covers_a_triangle():
    ids = st.rasterize(np.array([[[1.0, 1.0], [9.0, 1.0], [1.0, 9.0]]]), 12)
    assert ids[2, 2] == 0 and ids[10, 10] == -1
    src = st.nearest_chart(ids, 2)
    assert src[0, 0] >= 0 and src[11, 11] == -1


def test_the_op_writes_every_map(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pygltflib")
    from PIL import Image

    from anatomy.job import Job
    from anatomy.ops import plan_texture
    from test_gltf_rig import rigged_glb

    pos, nrm, faces, uv, tiles, labels = capsule()
    joints = np.zeros((len(pos), 8), np.int64)
    weights = np.zeros((len(pos), 8))
    weights[:, 0] = 1
    rigged_glb(tmp_path / "body.glb", pos / 1000.0, faces, ["root"], [-1], np.array([[0.0, 0, 0]]), joints, weights)
    np.savez(tmp_path / "canonical.npz", uv=uv, tiles=tiles)
    np.savez(tmp_path / "regions.npz", labels=labels, names=np.array(NAMES))
    job = Job(id="t", op=plan_texture.OP, params={"size": 2048}, inputs=["body.glb", "canonical.npz", "regions.npz"], folder=tmp_path)
    with pytest.raises(ValueError):
        plan_texture.run(Job(id="t", op=plan_texture.OP, params={"size": 100}, inputs=job.inputs, folder=tmp_path))
    result = plan_texture.run(job)
    assert result["tiles"] == [1001, 1002] and result["size"] == 2048
    for tile in (1001, 1002):
        for name in ("albedo", "normal", "roughness", "subsurface", "displacement"):
            assert Image.open(tmp_path / f"{name}_{tile}.png").size == (2048, 2048)
    assert Image.open(tmp_path / "displacement_1001.png").mode.startswith("I")
    assert Image.open(tmp_path / "preview.png").size == (1024, 512)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["schema"] == "aistudio.plan-texture/1" and "areola" in report["regionAlbedo"]


def test_corner_uvs_accepts_split_and_tile_grouped_body_glb(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pygltflib")
    from anatomy import gltf_rig
    from anatomy.ops import plan_texture
    from anatomy.plan.body_glb import write_body_glb

    pos, _, faces, uv, tiles, _ = capsule()
    # Interleave tiles so write_body_glb reorders faces by tile AND splits vertices at UV seams.
    tiles = np.where(np.arange(len(faces)) % 2 == 0, 1001, 1002)
    uv = uv.copy()
    uv[:, :, 0] = (uv[:, :, 0] % 1.0) + (tiles - 1001)[:, None]
    write_body_glb(tmp_path / "body.glb", pos, faces, uv, tiles, ["root"], [-1],
                   np.eye(4)[None], np.ones((len(pos), 1)), np.zeros((len(pos), 1), np.int64), {})
    rig = gltf_rig.read_rig(tmp_path / "body.glb")
    got_uv, got_tiles = plan_texture.corner_uvs(rig, {"faces": faces, "uv": uv, "tiles": tiles})
    assert np.allclose(got_uv, rig.uvs[rig.faces])
    assert list(got_tiles[:len(faces) // 2]) == [1001] * (len(faces) // 2)
