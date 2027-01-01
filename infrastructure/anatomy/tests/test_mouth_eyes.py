"""The eyes and the mouth's insides (anatomy/plan/mouth_eyes.py) on a synthetic head in a temporary folder: a skull frame with
its orbit and hyoid landmarks, the human plan's tooth volumes stood on an arch, eyelids over the plan's globe at the lids'
gap with an open fissure, and a closed skin round it all. The eyes sit at the plan's place in their sockets, clear of the
lids; the 32 crowns, gums and tongue sit inside the skin, the tongue behind the lower incisors; a skin the teeth poke through
is measured as penetration."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pygltflib")
pytest.importorskip("igl")
pytest.importorskip("trimesh")

from anatomy.gltf_rig import load_gltf  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.math.chamfer import signed_distance  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.plan import export  # noqa: E402
from anatomy.plan import mouth_eyes as ME  # noqa: E402

O = np.array([0.0, 1500.0, 0.0])  # the skull frame's origin (mm); its axes are the world's (+X left, +Y up, +Z anterior)
OCCLUSAL_Y = -20.0
LID_GAP = 0.75


def _frame():
    M = np.eye(4)
    M[:3, 3] = O
    return M.tolist()


def _skeleton():
    marks = {"skull.orbit_center": O + [33.0, 45.0, 75.0], "skull.ectoconchion": O + [46.0, 42.0, 66.0],
             "hyoid.body_center": O + [0.0, -70.0, 40.0]}
    return {"plan": "human", "sex": "F", "seed": 0, "dials": {"sex": "F"},
            "bones": {"skull": {"frame": _frame()}, "mandible": {"frame": _frame()}},
            "landmarks": {k: [float(x) for x in v] for k, v in marks.items()}}


def _mesh(name, V, F):
    return {"name": f"volume:{name}", "vertices_mm": V, "faces": F, "layer": "volume"}


def _teeth(res):
    out = []
    for jaw, letter in ME.JAWS:
        sign = 1.0 if jaw == "upper" else -1.0
        scale, back = (1.0, 0.0) if jaw == "upper" else (0.92, 2.5)
        for k in range(1, 9):
            code = f"{letter}{k}"
            md, bl = ME._tooth_size(res, code, "md"), ME._tooth_size(res, code, "bl")
            h, rl = float(res[f"tooth_{code}.crown_h"]), float(res[f"tooth_{code}.root_l"])
            t = 0.12 + (k - 1) * 0.2
            for side, sx in (("L", 1.0), ("R", -1.0)):
                tip = O + [sx * 25.0 * scale * np.sin(t), OCCLUSAL_Y, 62.0 - back + 33.0 * scale * np.cos(t)]
                centre = tip + np.array([0.0, sign * (h + rl) / 2, 0.0])
                V, F, _ = ME._ellipsoid(centre, np.eye(3), (md / 2, (h + rl) / 2, bl / 2), rows=12, cols=17)
                out.append(_mesh(f"tooth_{code}_{side}", V, F))
    return out


def _lids(g):
    rx, ry = g["radii"][:2]
    x = np.linspace(-0.98 * rx, 0.98 * rx, 60)
    half = 0.85 * rx
    up_m = np.maximum(0.0, 5.0 * (1.0 - (x / half) ** 2))
    lo_m = -np.maximum(0.0, 4.0 * (1.0 - (x / half) ** 2))
    out = []
    for name, y0, y1 in ((f"eyelid_{g['side']}", up_m, np.full_like(x, 0.9 * ry)),
                         (f"eyelid_lower_{g['side']}", np.full_like(x, -0.9 * ry), lo_m)):
        s = np.linspace(0.0, 1.0, 16)[:, None]
        X = np.broadcast_to(x[None], (16, len(x)))
        Y = y0[None] + (y1 - y0)[None] * s
        layers = [ME._on_eye(g, X, Y, LID_GAP + d)[0] for d in (0.0, 1.0)]
        V = np.concatenate([ME._world(g, q).reshape(-1, 3) for q in layers])
        P, F, _ = ME._grid(ME._world(g, layers[0]), np.zeros((16, len(x), 2)))
        out.append(_mesh(name, V, np.concatenate([F, F + len(P)])))
    return out


def _skin(path, radii):
    V, F, _ = ME._ellipsoid(O + [0.0, -10.0, 40.0], np.eye(3), radii, rows=48, cols=97)
    save_glb(path, V * ME.SCALE, ME._orient(V, F))


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mouth_eyes")
    sk = _skeleton()
    plan, res = ME.resolved(sk)
    skull = ME.Skull(sk)
    globes = {s: ME.globe(plan, res, skull, s) for s in ("L", "R")}
    meshes = _teeth(res) + _lids(globes["L"]) + _lids(globes["R"])
    export.write_glb(tmp / "layers.glb", meshes)
    (tmp / "skeleton.json").write_text(json.dumps(sk))
    _skin(tmp / "body.glb", (75.0, 110.0, 80.0))
    job = Job(id="t", op="face_rig", params={}, inputs=[], folder=tmp)
    result = ME.write(job, tmp / "layers.glb", tmp / "skeleton.json", tmp / "body.glb")
    parts = {m["name"]: m for m in export.read_glb_meshes(tmp / "eyes.glb") + export.read_glb_meshes(tmp / "mouth.glb")}
    return {"tmp": tmp, "sk": sk, "plan": plan, "res": res, "globes": globes, "result": result, "parts": parts,
            "layers": {m["name"].split(":", 1)[1]: m for m in meshes}, "job": job}


def _mm(part):
    return np.asarray(part["vertices_m"], np.float64) / ME.SCALE


def test_eyes_sit_in_their_sockets_clear_of_the_lids(head):
    from scipy.spatial import cKDTree

    plan, res, parts = head["plan"], head["res"], head["parts"]
    assert head["result"]["eyeParts"] == 10
    assert head["result"]["lidClearanceMm"] > 0.5
    for side in ("L", "R"):
        g = head["globes"][side]
        for kind in ("sclera", "cornea", "iris", "tear_line", "caruncle"):
            assert f"{kind}_{side}" in parts
        # the plan's place: 1.5 mm superior and lateral of the orbit centre, the apex `apex_ahead_mm` ahead of the rim
        oc = ME.Skull(head["sk"]).point("skull.orbit_center", side)
        rim = ME.Skull(head["sk"]).point("skull.ectoconchion", side)
        lat = np.array([1.0 if side == "L" else -1.0, 0.0, 0.0])
        assert (g["c"] - oc) @ lat == pytest.approx(ME._shape(plan, res, "eye", "offset_lateral"))
        assert g["c"][1] - oc[1] == pytest.approx(ME._shape(plan, res, "eye", "offset_superior"))
        assert g["c"][2] + g["apex_mm"] - rim[2] == pytest.approx(ME._shape(plan, res, "eye", "apex_ahead_mm"))
        cornea = _mm(parts[f"cornea_{side}"])
        assert cornea[:, 2].max() == pytest.approx(g["c"][2] + g["apex_mm"], abs=0.05)
        # the globe's surfaces on the globe, the iris inside it, nothing of the eye inside or against a lid
        assert np.abs(ME.eye_distance(g, _mm(parts[f"sclera_{side}"]))).max() < 0.05
        assert ME.eye_distance(g, _mm(parts[f"iris_{side}"])).max() < 0.0
        tear = ME.eye_distance(g, _mm(parts[f"tear_line_{side}"]))
        assert tear.min() > 0.0 and tear.max() < LID_GAP
        lids = np.concatenate([head["layers"][f"{n}_{side}"]["vertices_mm"] for n in ("eyelid", "eyelid_lower")])
        tree = cKDTree(lids)
        for kind in ("sclera", "cornea", "iris"):
            d, _ = tree.query(_mm(parts[f"{kind}_{side}"]))
            assert d.min() > 0.5, kind
        assert ME.eye_distance(g, lids).min() > 0.5
    # the right eye mirrors the left across the skull's midline
    assert head["globes"]["R"]["c"][0] - O[0] == pytest.approx(-(head["globes"]["L"]["c"][0] - O[0]))


def test_eye_materials_uvs_and_cornea_ior(head):
    gltf, _ = load_gltf(head["tmp"] / "eyes.glb")
    names = {m.name for m in gltf.materials}
    assert names == {"sclera", "cornea", "iris", "tear"}
    cornea = next(m for m in gltf.materials if m.name == "cornea")
    assert cornea.extensions["KHR_materials_ior"]["ior"] == pytest.approx(1.376)
    assert all(p.attributes.TEXCOORD_0 is not None for mesh in gltf.meshes for p in mesh.primitives)


def test_mouth_sits_inside_the_closed_skin(head):
    parts, result = head["parts"], head["result"]
    assert result["teeth"] == 32
    assert result["mouthParts"] == 35
    assert result["penetrationMm"] == 0.0
    for jaw, letter in ME.JAWS:
        assert f"gum_{jaw}" in parts
        for k in range(1, 9):
            for side in ("L", "R"):
                assert f"tooth_{letter}{k}_{side}" in parts
    body = ME._body(head["tmp"] / "body.glb")
    mouth = [n for n in parts if n.startswith(("tooth_", "gum_")) or n == "tongue"]
    P = np.concatenate([_mm(parts[n]) for n in mouth])
    assert signed_distance(P, *body).max() < 0.0
    gltf, _ = load_gltf(head["tmp"] / "mouth.glb")
    assert {m.name for m in gltf.materials} == {"teeth", "gums", "tongue"}
    # each crown on its volume's site: its occlusal tip where the volume's is
    for n in ("tooth_U1_L", "tooth_L6_R"):
        crown = _mm(parts[n])
        tip_y = crown[:, 1].min() if n[6] == "U" else crown[:, 1].max()
        assert tip_y == pytest.approx(O[1] + OCCLUSAL_Y, abs=1.0)  # a molar's fissures lie below its cusps


def test_tongue_rests_behind_the_lower_incisors(head):
    parts = head["parts"]
    tongue = _mm(parts["tongue"])
    incisors = np.concatenate([_mm(parts["tooth_L1_L"]), _mm(parts["tooth_L1_R"])])
    assert tongue[:, 2].max() < incisors[:, 2].mean()
    assert tongue[:, 1].max() < O[1] + 10.0  # below the palate's level: resting on the floor of the mouth


def test_skin_the_teeth_poke_through_is_penetration(head, tmp_path):
    _skin(tmp_path / "body.glb", (75.0, 110.0, 40.0))  # the front of the face at z = 80 mm: the incisors stand out
    job = Job(id="p", op="face_rig", params={}, inputs=[], folder=tmp_path)
    result = ME.write(job, head["tmp"] / "layers.glb", head["sk"], tmp_path / "body.glb")
    assert result["penetrationMm"] > 5.0
