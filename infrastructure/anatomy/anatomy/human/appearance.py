"""The look of a finished skin: the UV atlas, the chromophore and micro maps, and what Cycles reads, as one bake. `optics` is the Monte Carlo table the
colours come from (`skin_optics.build_lut`), made once per version of its code.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

from anatomy.human import chromophores as C, microgeometry as M, skin_optics as O, uv as U

UNIT16 = 65535.0
RADIUS_MM_MAX = 16.0
DISPLACEMENT_MM_MAX = 0.5  # the maps hold -0.5..0.5 mm of relief


def person_of(dials: Mapping[str, Any]) -> C.Person:
    """The person's skin from the `look.` dials; each is a measured reference by default (`chromophores.Person`)."""
    base = C.Person()
    return C.Person(melanin=float(dials.get("melanin", base.melanin)), blood=float(dials.get("blood", base.blood)), so2=float(dials.get("so2", base.so2)),
                    thickness=float(dials.get("thickness", base.thickness)), veins=float(dials.get("veins", base.veins)), redness=float(dials.get("redness", base.redness)))


# tissues that are not skin at the table's ratios: lips and areolae are the table with their own chromophores; a globe is not skin at all
LIPS = {"melanin": 0.85, "blood": 3.6, "thickness": 0.6}     # vermilion: thin epidermis over dense capillaries (calibration to its reddening, a* about 25)
MUCOSA = {"melanin": 0.6, "blood": 2.4, "thickness": 0.6}    # conjunctiva and the lids' margins (calibration: a pink wet membrane)
AREOLA = {"melanin": 2.4, "blood": 1.7}                       # calibration


def bake(V: np.ndarray, F: np.ndarray, lut: O.LUT, person: C.Person, *, tile_px: int = 2048, seed: int = 0, marks: Mapping[str, np.ndarray] | None = None, step: Callable[[str, float, float], None] = lambda name, done, total: None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Every map as 16-bit integers per tile (`albedo_<t>`, `radius_<t>`, `roughness_<t>`, `sebum_<t>`, `displacement_<t>`), with `uv` (f, 3, 2) and `tile` (f,). `marks` says per vertex which tissue this is."""
    step("the UV atlas", 0, 5)
    atlas, regions, landmarks = U.build_atlas(V, F, tile_px=tile_px)
    step("the texels", 1, 5)
    texels = U.rasterize(atlas, tile_px)
    step("the chromophores", 2, 5)
    vertex = C.vertex_values(V, F, regions, person)
    chromo = C.bake(texels, atlas, V, F, regions, landmarks, vertex, person, seed=seed)
    step("the micro relief", 3, 5)
    micro = M.bake(texels, atlas, V, F, regions, scale=float(tile_px), seed=seed)
    step("the colours", 4, 5)
    arrays: dict[str, np.ndarray] = {"uv": atlas.uv.astype(np.float32), "tile": atlas.face_tile.astype(np.int16)}
    ok = texels.face >= 0
    tissue = {name: texels.attribute(np.asarray(values, np.float32)[:, None], F)[..., 0] for name, values in (marks or {}).items()}
    zero = np.zeros(ok.shape, np.float32)
    lips, areola, mucosa = tissue.get("lips", zero), tissue.get("areola", zero), tissue.get("mucosa", zero)
    chromo["melanin"] = chromo["melanin"] * (1.0 + (LIPS["melanin"] - 1.0) * lips) * (1.0 + (AREOLA["melanin"] - 1.0) * areola) * (1.0 + (MUCOSA["melanin"] - 1.0) * mucosa)
    chromo["blood"] = np.clip(chromo["blood"] * (1.0 + (LIPS["blood"] - 1.0) * lips) * (1.0 + (AREOLA["blood"] - 1.0) * areola) * (1.0 + (MUCOSA["blood"] - 1.0) * mucosa), 0.002, 0.06)
    chromo["thickness"] = np.clip(chromo["thickness"] * (1.0 + (LIPS["thickness"] - 1.0) * lips) * (1.0 + (MUCOSA["thickness"] - 1.0) * mucosa), 0.03, 0.15)
    for t in range(texels.face.shape[0]):
        where = np.nonzero(ok[t])
        albedo = np.zeros(ok.shape[1:] + (3,), np.float32)
        radius = np.ones(ok.shape[1:] + (3,), np.float32)
        if len(where[0]):
            a = lut.lookup(chromo["melanin"][t][where], chromo["blood"][t][where], chromo["so2"][t][where], chromo["thickness"][t][where], field_name="albedo_rgb")
            spread = lut.lookup(chromo["melanin"][t][where], chromo["blood"][t][where], chromo["so2"][t][where], chromo["thickness"][t][where], field_name="spread")
            a = a * C.vein_transmission(chromo["vein"][t][where], spread)
            base, rad = O.to_cycles(a, spread, O.CYCLES)
            albedo[where], radius[where] = base, rad
        arrays[f"albedo_{t}"] = np.round(np.clip(albedo, 0.0, 1.0) * UNIT16).astype(np.uint16)
        arrays[f"radius_{t}"] = np.round(np.clip(radius / RADIUS_MM_MAX, 0.0, 1.0) * UNIT16).astype(np.uint16)
        # the lips are smoother and wetter than skin
        rough = micro["roughness"][t] * (1.0 - 0.3 * lips[t]) * (1.0 - 0.5 * mucosa[t])
        coat = micro["sebum"][t] + 0.25 * lips[t] + 0.5 * mucosa[t]
        arrays[f"roughness_{t}"] = np.round(np.clip(rough, 0.0, 1.0) * UNIT16).astype(np.uint16)
        arrays[f"sebum_{t}"] = np.round(np.clip(coat, 0.0, 1.0) * UNIT16).astype(np.uint16)
        height = micro["displacement"][t] + C.VEIN_RISE_MM * chromo["vein"][t]
        arrays[f"displacement_{t}"] = np.round((np.clip(height / DISPLACEMENT_MM_MAX, -1.0, 1.0) * 0.5 + 0.5) * UNIT16).astype(np.uint16)
    # bilinear reads at a chart's edge reach past it: every map carries on outward from its nearest texel, so a seam has no dark line
    _fill_past_charts(arrays, ok)
    numbers = {"tiles": float(texels.face.shape[0]), "charts": float(atlas.face_chart.max() + 1), "tile_px": float(tile_px), "texels_per_mm": float(np.median(micro["texels_per_mm"][ok])),
               "calibrated_share": float(chromo["calibrated"][ok].mean())}
    return arrays, numbers


def _fill_past_charts(arrays: dict[str, np.ndarray], ok: np.ndarray) -> None:
    from scipy.ndimage import distance_transform_edt

    for t in range(ok.shape[0]):
        if not ok[t].any():
            continue
        nearest = distance_transform_edt(~ok[t], return_distances=False, return_indices=True)
        for kind in ("albedo", "radius", "roughness", "sebum", "displacement"):
            arrays[f"{kind}_{t}"] = arrays[f"{kind}_{t}"][nearest[0], nearest[1]]


def files_of(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The maps as Blender's `render_human` reads them: float32 (h, w) or (h, w, 3), in their own units."""
    out: dict[str, np.ndarray] = {}
    for name, a in arrays.items():
        kind = name.rsplit("_", 1)[0]
        if kind == "albedo" or kind == "roughness" or kind == "sebum":
            out[name] = a.astype(np.float32) / UNIT16
        elif kind == "radius":
            out[name] = a.astype(np.float32) / UNIT16 * RADIUS_MM_MAX
        elif kind == "displacement":
            out[name] = (a.astype(np.float32) / UNIT16 - 0.5) * 2.0 * DISPLACEMENT_MM_MAX
    return out
