"""The body's skin maps, made from its regions and the `skin` dials with no picture (docs/design.md §6 step 11; the maths is
`anatomy/plan/skin_texture.py`).

Inputs: `body.glb` (the skinned species mesh, metres, Y-up), `canonical.npz` (`uv` (F, 3, 2) per corner with the UDIM tile offset
in u, optional `tiles` (F,)) and `regions.npz` (`labels` int16 per body vertex, `names` the region vocabulary).
Params: `plan` (default human), `dials` (resolved with anatomy.plan.resolve; the `skin` group is read), `size` (2048, 4096 or
8192, default 4096), `seed` (int, default 0).

Outputs per tile (1001…): `albedo_<tile>.png` (8-bit sRGB), `normal_<tile>.png` (8-bit tangent space, +Y up), `roughness_<tile>.png`
(8-bit gray), `subsurface_<tile>.png` (8-bit RGB: scatter colour × weight), `displacement_<tile>.png` (16-bit gray, 32768 the
surface, `displacementScaleMm` per unit of 32767), `preview.png` (the albedo tiles side by side, 512 px each) and `report.json`
(`aistudio.plan-texture/1`: tiles, size, seconds, the skin dials used, the mean sRGB albedo per region present, the
displacement scale). Result {tiles, size, seconds}.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from anatomy import gltf_rig
from anatomy.job import Job
from anatomy.plan import skin_texture

OP = "plan_texture"
BODY, CANONICAL, REGIONS = "body.glb", "canonical.npz", "regions.npz"
SIZES = (2048, 4096, 8192)
PREVIEW = 512
FIRST_TILE = 1001


def _glb_faces_and_order(faces: np.ndarray, uv: np.ndarray, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The faces and face order `body_glb.write_body_glb` writes: vertices split where corners' UVs differ, faces grouped by UDIM tile."""
    corner_v = faces.reshape(-1)
    q = np.round(uv.reshape(-1, 2) * (1 << 20)).astype(np.int64)
    _, _, inverse = np.unique(np.stack([corner_v, q[:, 0], q[:, 1]], 1), axis=0, return_index=True, return_inverse=True)
    out_faces = inverse.reshape(-1, 3)
    present = sorted(set(tiles.tolist()))
    order = np.concatenate([np.where(tiles == t)[0] for t in present]) if present else np.arange(len(faces), dtype=np.int64)
    return out_faces[order], order


def corner_uvs(rig: gltf_rig.Rig, canonical: dict[str, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Per corner UDIM UVs (F, 3, 2) and the tile per face (F,): from canonical.npz when given, else the body's TEXCOORD_0."""
    faces = rig.faces
    if canonical is not None:
        if "uv" not in canonical:
            raise ValueError("canonical.npz has no uv.")
        uv = np.asarray(canonical["uv"], np.float64)
        if uv.shape != (len(faces), 3, 2):
            raise ValueError(f"canonical.npz uv is {uv.shape}, the body has {len(faces)} faces: they must be the same mesh.")
        if "tiles" in canonical:
            tiles = np.asarray(canonical["tiles"], np.int64).reshape(-1)
            if len(tiles) != len(faces):
                raise ValueError(f"canonical.npz tiles has {len(tiles)} entries for {len(faces)} faces.")
        else:
            tiles = np.floor(uv[..., 0].mean(axis=1)).astype(np.int64) + FIRST_TILE
        if "faces" in canonical:
            can_faces = np.asarray(canonical["faces"], np.int64)
            if not np.array_equal(can_faces, faces):
                glb_faces, order = _glb_faces_and_order(can_faces, uv, tiles)
                if not np.array_equal(glb_faces, faces):
                    raise ValueError("canonical.npz's faces are not body.glb's: they must be the same mesh.")
                uv = uv[order]
                tiles = tiles[order]
        return uv, tiles
    if rig.uvs is None:
        raise ValueError("body.glb has no UVs and no canonical.npz was given: the tiles cannot be found.")
    uv = rig.uvs[faces]
    return uv, np.floor(uv[..., 0].mean(axis=1)).astype(np.int64) + FIRST_TILE

def _save(path, array: np.ndarray, mode: str | None = None) -> None:
    from PIL import Image

    Image.fromarray(array, mode).save(path, format="PNG", compress_level=3)


def _shrunk(albedo: np.ndarray) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(albedo).resize((PREVIEW, PREVIEW), Image.Resampling.BOX))


def run(job: Job) -> dict[str, Any]:
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    params = job.params or {}
    size = params.get("size", 4096)
    if isinstance(size, bool) or size not in SIZES:
        raise ValueError(f"size must be one of {', '.join(map(str, SIZES))}.")
    seed = params.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    for name in (BODY, CANONICAL, REGIONS):
        if name not in job.inputs:
            raise ValueError(f"The texture stage needs {name}.")
    started = time.monotonic()
    plan = load_plan(str(params.get("plan", "human")))
    resolved = resolve(plan, params.get("dials") or {}, seed)
    dials = skin_texture.skin_dials(resolved.dials)

    rig = gltf_rig.read_rig(job.input(BODY))
    with np.load(job.input(CANONICAL), allow_pickle=False) as data:
        uv, tiles = corner_uvs(rig, {k: np.asarray(data[k]) for k in data.files if k in ("uv", "tiles", "faces")})
    with np.load(job.input(REGIONS), allow_pickle=False) as data:
        labels, names = np.asarray(data["labels"]), [str(n) for n in data["names"]]
    normals = rig.normals
    if normals is None:
        tri = rig.positions[rig.faces]
        face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = np.zeros_like(rig.positions)
        for k in range(3):
            np.add.at(normals, rig.faces[:, k], face_n)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    skin = skin_texture.SkinTexture(rig.positions * 1000.0, normals, rig.faces, uv, tiles, labels, names, dials, size, seed)
    ids = skin.tile_ids()
    sums, counts, previews = np.zeros((len(names), 3)), np.zeros(len(names), np.int64), []
    job.progress("texture", 0, len(ids))
    for n, tile in enumerate(ids):
        made = skin.tile(tile, lambda f, n=n: job.progress("texture", n + f, len(ids)))
        _save(job.output(f"albedo_{tile}.png"), made.albedo)
        _save(job.output(f"normal_{tile}.png"), made.normal)
        _save(job.output(f"roughness_{tile}.png"), made.roughness)
        _save(job.output(f"subsurface_{tile}.png"), made.subsurface)
        _save(job.output(f"displacement_{tile}.png"), made.displacement)
        previews.append(_shrunk(made.albedo))
        sums += made.region_sum
        counts += made.region_count
    _save(job.output("preview.png"), np.concatenate(previews, axis=1))
    seconds = round(time.monotonic() - started, 2)
    report = {
        "schema": "aistudio.plan-texture/1",
        "tiles": ids,
        "size": size,
        "seconds": seconds,
        "dials": dials,
        "regionAlbedo": {names[i]: [round(float(x), 2) for x in sums[i] / counts[i]] for i in range(len(names)) if counts[i]},
        "displacementScaleMm": skin_texture.DISPLACEMENT_MM,
    }
    job.output("report.json").write_text(json.dumps(report, indent=1))
    job.progress("texture", len(ids), len(ids))
    return {"tiles": ids, "size": size, "seconds": seconds}
