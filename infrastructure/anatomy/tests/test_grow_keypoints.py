"""The views' points as the skeleton reads them (anatomy/grow/keypoints.py): joints triangulated across ten views with known
cameras (sides by geometry, an outlier view dropped), the body's rules that turn down a detector's impossible joints, and the head
ring's front view (the camera the graft places, the picture's alignment, the face's points read from it and set on the sculpt's)."""

import json
from pathlib import Path

import numpy as np
import pytest

from anatomy.gpu import camera as cam
from anatomy.grow.keypoints import robust_point, triangulate
from anatomy.grow.landmarks import screen
from anatomy.grow.paint_views import ViewSpec, character_camera

RIG = [("front", 0, 0), ("left", 90, 20), ("back", 180, 0), ("right", 270, 0), ("frontLeft", 45, 0), ("backLeft", 135, 0),
       ("backRight", 225, 0), ("frontRight", 315, 0), ("frontLeftHigh", 45, 20), ("frontRightHigh", 315, 20)]
JOINTS = {"shoulder": (0.17, 1.33, 0.0), "elbow": (0.45, 1.33, -0.01), "wrist": (0.7, 1.33, 0.0), "hip": (0.09, 0.85, 0.02),
          "knee": (0.1, 0.47, 0.03), "ankle": (0.1, 0.08, -0.01)}


def _transform() -> list:
    m = np.eye(4)
    m[:3, :3] = 1.6 * np.eye(3)
    m[:3, 3] = [0.0, 0.8, 0.1]
    return m.tolist()


def _keypoints(tmp_path, swap_back: bool = True, outlier: str | None = None):
    facts = {"transform": _transform(), "bounds": {"min": [-0.8, 0.0, -0.15], "max": [0.8, 1.6, 0.2]}}
    views = []
    for name, az, el in RIG:
        row = {"id": name, "file": f"{name}.png", "azimuthDeg": az, "elevationDeg": el, "fovDeg": 20,
               "distance": 3.1192, "width": 1024, "height": 1024}
        camera = character_camera(ViewSpec(name, row["file"], az, el, 20.0, 3.1192, 1024, 1024), np.asarray(facts["transform"]), 1024, 1024)
        body = []
        for part, p in JOINTS.items():
            for side, sign in (("left", 1.0), ("right", -1.0)):
                q = cam.project(camera, np.array([[sign * p[0], p[1], p[2]]]))[0][0]
                label = side
                if swap_back and 90 < az < 270:  # the detector's labels flip in the back views
                    label = "right" if side == "left" else "left"
                if outlier == name and part == "knee" and side == "left":
                    q = q + np.array([60.0, -40.0])
                body.append({"name": f"{label}_{part}", "x": float(q[0]), "y": float(q[1]), "score": 0.95})
        views.append({"camera": row, "image": {"width": 1024, "height": 1024}, "person": {"body": body}})
    path = tmp_path / "keypoints.json"
    path.write_text(json.dumps({"views": views}))
    return path, facts


def test_triangulates_every_joint_on_its_side(tmp_path):
    path, facts = _keypoints(tmp_path, outlier="frontLeft")
    got = triangulate(path, facts)
    for part, p in JOINTS.items():
        for side, sign in (("L", 1.0), ("R", -1.0)):
            name = f"{part}_{side}"
            assert name in got, name
            assert np.linalg.norm(np.asarray(got[name]["p"]) - np.array([sign * p[0], p[1], p[2]])) < 0.002, name
    assert got["knee_L"]["views"] < got["knee_L"]["of"]  # the outlier view was dropped
    assert got["knee_R"]["views"] == got["knee_R"]["of"]


def test_robust_point_needs_two_directions():
    O = np.array([[0.0, 0.0, 5.0], [0.0, 0.1, 5.0]])
    D = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    assert robust_point(O, D, np.ones(2)) is None
    O = np.array([[0.0, 0.0, 5.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    D = -O / 5.0
    p, keep, rms = robust_point(O, D, np.ones(3))
    assert np.linalg.norm(p) < 1e-9 and keep.all() and rms < 1e-9


def test_screen_turns_down_impossible_joints():
    height = 1.6
    seen = {f"{k}_{s}": np.array([(1.0 if s == "L" else -1.0) * v[0], v[1], v[2]]) for k, v in JOINTS.items() for s in "LR"}
    kept, why = screen(seen, height, crotch=0.8)
    assert set(kept) == set(seen) and not why
    bad = dict(seen)
    bad["ankle_L"] = bad["ankle_L"] + np.array([0.0, 0.25, 0.0])  # a detector's ankle on a long leg's shin
    bad["hip_R"] = bad["hip_R"] + np.array([0.0, 0.12, 0.0])  # the pelvis's crest
    kept, why = screen(bad, height, crotch=0.8)
    assert "ankle_L" in why and "ankle_R" in why  # both sides from one source
    assert "hip_R" in why and "hip_L" in why
    assert "elbow_L" in kept and "wrist_R" in kept
    lone = {k: v for k, v in seen.items() if k != "wrist_R"}
    kept, why = screen(lone, height, crotch=0.8)
    assert "wrist_L" in why and "wrist_L" not in kept


def test_hair_by_colour_keeps_the_hair_and_drops_the_brows(monkeypatch):
    """The carrier as a mold, coloured as the pictures would show it: skin everywhere, the scalp dark hair, two small dark
    brows on the face. Hair is the scalp; the brows are too small a piece to be hair."""
    from anatomy.grow import carrier, keypoints
    from anatomy.grow.fitting import skin_mesh

    c = carrier.load()
    posed = carrier.pose(carrier.default_fit(1.6, "t"))
    V, F = skin_mesh(posed.vertices)
    local = np.full(len(posed.vertices), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    scalp = local[c.regions["scalp"]]
    scalp = scalp[scalp >= 0]
    eye = posed.vertices[c.regions["eye_l"]].mean(axis=0)
    brow = np.where(np.linalg.norm(V - (eye + np.array([0.0, 0.018, 0.005])), axis=1) < 0.006)[0]
    skin_rgb, hair_rgb = np.array([0.85, 0.7, 0.62]), np.array([0.15, 0.12, 0.1])

    def colours(cache, aligned, mold, pick, head_above):
        out = np.tile(skin_rgb, (len(pick), 1))
        dark = np.isin(pick, np.union1d(scalp, brow))
        out[dark] = hair_rgb
        return out, np.ones(len(pick))

    monkeypatch.setattr(keypoints, "vertex_colours", colours)
    neck = float(posed.heads[c.bones.index("neck02")][1])
    levels = {"neck": neck, "knee": 0.45, "bust": 1.15, "crotch": 0.75, "trunkHalf": 0.2}
    got = keypoints.hair_by_colour({}, {}, (V, F), levels, None)
    hair = got["vertices"]
    # the scalp's main piece is hair (the carrier's scalp region also has a few islands by the ears, smaller than a piece of
    # hair may be)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    mask = np.zeros(len(V), bool)
    mask[scalp] = True
    i, j = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    k = mask[i] & mask[j]
    _, label = connected_components(coo_matrix((np.ones(int(k.sum())), (i[k], j[k])), shape=(len(V), len(V))), directed=False)
    main = scalp[label[scalp] == np.bincount(label[scalp]).argmax()]
    assert len(main) > 0.8 * len(scalp) and hair[main].mean() > 0.98
    assert not hair[brow].any()
    assert got["skinLab"][0] > 60 and got["hairLab"][0] < 25


def _scalp_case(monkeypatch, skin_lab, scalp_lab):
    """The carrier as a mold whose pictures show skin of `skin_lab` everywhere and the scalp in `scalp_lab` (CIELAB)."""
    from skimage.color import lab2rgb

    from anatomy.grow import carrier, keypoints
    from anatomy.grow.fitting import skin_mesh

    c = carrier.load()
    posed = carrier.pose(carrier.default_fit(1.6, "t"))
    V, F = skin_mesh(posed.vertices)
    local = np.full(len(posed.vertices), -1)
    local[c.regions["skin"]] = np.arange(len(c.regions["skin"]))
    scalp = local[c.regions["scalp"]]
    scalp = scalp[scalp >= 0]
    skin_rgb, scalp_rgb = (lab2rgb(np.array([[x]], np.float64))[0, 0] for x in (skin_lab, scalp_lab))

    def colours(cache, aligned, mold, pick, head_above):
        out = np.tile(skin_rgb, (len(pick), 1))
        out[np.isin(pick, scalp)] = scalp_rgb
        return out, np.ones(len(pick))

    monkeypatch.setattr(keypoints, "vertex_colours", colours)
    neck = float(posed.heads[c.bones.index("neck02")][1])
    levels = {"neck": neck, "knee": 0.45, "bust": 1.15, "crotch": 0.75, "trunkHalf": 0.2}
    return keypoints.hair_by_colour({}, {}, (V, F), levels, None), scalp


def test_a_bald_head_with_a_highlight_has_no_hair(monkeypatch):
    """A green goblin's scalp drawn lighter (the same hue, only brighter: a highlight) is skin: no hair, the head is bald."""
    got, scalp = _scalp_case(monkeypatch, (37.0, -9.0, 16.0), (68.0, -12.0, 20.0))
    assert got["bald"] and not got["vertices"].any() and not got["faces"].any()


def test_black_hair_on_skin_is_hair(monkeypatch):
    got, scalp = _scalp_case(monkeypatch, (75.0, 10.0, 15.0), (12.0, 1.0, 2.0))
    assert not got["bald"] and got["vertices"][scalp].mean() > 0.8


def test_pale_blond_hair_on_pale_skin_is_hair(monkeypatch):
    """Blond on pale skin is as light as the skin: only its hue (more yellow, less red) tells it."""
    got, scalp = _scalp_case(monkeypatch, (82.0, 9.0, 14.0), (80.0, 2.0, 32.0))
    assert not got["bald"] and got["vertices"][scalp].mean() > 0.8


def test_off_skin_keeps_light_and_shade_on_the_skin_hue():
    from anatomy.grow.keypoints import off_skin

    skin = np.array([60.0, 12.0, 18.0])
    hue, dark = off_skin(np.array([[85.0, 18.0, 27.0], [35.0, 6.0, 9.0], [60.0, -10.0, 18.0], [20.0, 1.0, 1.0]]), skin)
    assert hue[0] < 1e-6 and hue[1] < 1e-6  # brighter and darker along the skin's hue
    assert hue[2] > 10.0  # another hue
    assert dark[0] == 0.0 and dark[3] == pytest.approx(40.0)


# ---- the head ring's front view -------------------------------------------------------------------------------------------

def _rotation(rx: float, ry: float) -> np.ndarray:
    a, b = np.radians(rx), np.radians(ry)
    rx_ = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry_ = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return ry_ @ rx_


def _similarity(scale: float, rotation: np.ndarray, shift) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = scale * rotation
    m[:3, 3] = shift
    return m


class _Head:
    """A synthetic head ring: a lumpy sphere in the head sculpt's own frame (the frame its pictures were drawn in), the graft that
    sets it on the body's sculpt (a turned, scaled, shifted similarity), the mold's transform on top, the mold in the character frame,
    and the head ring's front picture (the sphere's silhouette through the generator's camera, with a face's points on it)."""

    SIZE = 1024
    ROW = {"id": "front", "file": "front.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20, "distance": 3.1192049980163574,
           "width": 1024, "height": 1024}

    def __init__(self, tmp_path):
        import trimesh

        from anatomy.grow import paint_views as pv

        sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.3)
        self.Vs = np.asarray(sphere.vertices) + np.array([0.04, 0.08, 0.0])
        self.Vs[:, 2] *= 1.0 + 0.4 * np.clip(self.Vs[:, 1], 0, None)  # a brow and a nose: more depth higher up
        self.Fs = np.asarray(sphere.faces, np.int64)
        self.T2 = _similarity(0.23, _rotation(3.0, -4.0), [0.012, 0.381, 0.04])
        self.M = _similarity(1.7, np.eye(3), [0.0, 0.85, 0.14])
        self.to_character = self.M @ self.T2
        self.Vm = self.Vs @ self.to_character[:3, :3].T + self.to_character[:3, 3]
        self.spec = ViewSpec("front", "front.png", 0, 0, 20.0, self.ROW["distance"], 1024, 1024)
        self.own = character_camera(self.spec, np.eye(4), self.SIZE, self.SIZE)  # the generator's own camera, in the sculpt's frame
        self.facts = {"transform": self.M.tolist()}
        self.graft = {"schema": "aistudio.grow.graft/1", "head": {"matrix": self.T2.tolist()},
                      "neck": {"axis": [0.0, 0.04], "y": 0.30}}  # the neck under the sphere (body frame)
        mask = pv.silhouette(self.Vs, self.Fs, self.own)
        from PIL import Image

        rgba = np.zeros((self.SIZE, self.SIZE, 4), np.uint8)
        rgba[..., :3] = 200
        rgba[..., 3] = np.where(mask, 255, 0)
        self.picture = tmp_path / "head_front.png"
        Image.fromarray(rgba).save(self.picture)
        self.scene = self._scene(self.Vm, self.Fs)
        # the surface points a face's features are at, in the sculpt's frame (what the picture's pixels are the projections of)
        self.features = {"eye_a": (-0.09, 0.2), "eye_b": (0.10, 0.2), "mouth": (0.01, 0.0), "chin": (0.0, -0.12), "nose_tip": (0.0, 0.1)}
        self.sculpt_points = {k: self._front(self._scene(self.Vs, self.Fs), x, y) for k, (x, y) in self.features.items()}

    @staticmethod
    def _scene(V, F):
        import open3d as o3d

        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        return scene

    def _front(self, scene, x: float, y: float) -> np.ndarray:
        import open3d as o3d

        ray = np.array([[x, y, 2.0, 0.0, 0.0, -1.0]], np.float32)
        t = float(scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()[0])
        return np.array([x, y, 2.0 - t])

    def person(self, lift_px: float = 0.0) -> dict:
        """The picture's detected face: every feature at the projection of its sculpt point through the generator's own camera, the
        picture's face `lift_px` pixels above where the sculpt has it."""
        def px(p):
            q = cam.project(self.own, np.asarray(p, np.float64)[None])[0][0]
            return float(q[0]), float(q[1]) - lift_px

        eyes = {"left": px(self.sculpt_points["eye_b"]), "right": px(self.sculpt_points["eye_a"])}  # the image's right is the subject's left
        chin = px(self.sculpt_points["chin"])
        nose = px(self.sculpt_points["nose_tip"])
        mouth = px(self.sculpt_points["mouth"])
        marks = [{"name": "jaw_8", "x": chin[0], "y": chin[1], "score": 0.97}, {"name": "nose_3", "x": nose[0], "y": nose[1], "score": 0.97}]
        return {"face": {"landmarks": marks, "eyes": {"left": list(eyes["left"]), "right": list(eyes["right"])},
                         "mouth": {"center": list(mouth)}}}

    def keypoints(self, tmp_path, lift_px: float = 0.0, views=None) -> Path:
        data = {"views": views or [], "head": {"camera": self.ROW, "image": {"width": self.SIZE, "height": self.SIZE},
                                               "person": self.person(lift_px), "file": self.picture.name}}
        path = tmp_path / "keypoints.json"
        path.write_text(json.dumps(data))
        return path


@pytest.fixture(scope="module")
def head_ring(tmp_path_factory):
    return _Head(tmp_path_factory.mktemp("head"))


def test_the_head_camera_is_the_generators_own_carried_by_the_graft_and_the_mold(head_ring):
    """A point of the head sculpt projects through the head camera (placed in the character frame by the mold's transform times the
    graft's head matrix) where it projects through the generator's own camera in the sculpt's frame."""
    from anatomy.grow import keypoints

    A = keypoints.head_matrix(head_ring.facts, head_ring.graft)
    assert np.allclose(A, head_ring.M @ head_ring.T2)
    camera = character_camera(head_ring.spec, A, head_ring.SIZE, head_ring.SIZE)
    for p in head_ring.sculpt_points.values():
        mine = cam.project(head_ring.own, p[None])[0][0]
        theirs = cam.project(camera, (A @ np.append(p, 1.0))[:3][None])[0][0]
        assert np.linalg.norm(mine - theirs) < 1e-6
    with pytest.raises(ValueError):
        keypoints.head_matrix(head_ring.facts, {"schema": "something/1", "head": {"matrix": head_ring.T2.tolist()}})


def test_a_point_seen_in_the_head_picture_lands_where_it_is_on_the_mold(head_ring, tmp_path):
    from anatomy.grow import keypoints

    path = head_ring.keypoints(tmp_path)
    data = json.loads(path.read_text())
    head = keypoints.head_view(data, head_ring.facts, head_ring.graft, head_ring.picture, (head_ring.Vm, head_ring.Fs))
    assert head["id"] == "head_front" and head["iou"]["after"] > 0.98 and head["iou"]["before"] > 0.97
    assert head["fit"]["width"] == 1024 and abs(head["fit"]["scale"] - 1.0) < 0.01 and np.hypot(*head["fit"]["shiftPx"]) < 2.0
    points, counts, widths = keypoints.cast(path, head_ring.facts, head_ring.scene, {}, head=head)
    expected = {"eye_L": head_ring.sculpt_points["eye_b"], "eye_R": head_ring.sculpt_points["eye_a"], "mouth": head_ring.sculpt_points["mouth"],
                "nose_tip": head_ring.sculpt_points["nose_tip"], "chin": head_ring.sculpt_points["chin"]}
    for name, sculpt_point in expected.items():
        mold_point = (head_ring.to_character @ np.append(sculpt_point, 1.0))[:3]
        assert np.linalg.norm(points[name] - mold_point) < 0.002, name  # 2 mm: the picture is 1024 px across a 0.43 m view


def test_the_face_record_names_the_head_picture_and_keeps_its_shape(head_ring, tmp_path):
    from anatomy.grow import keypoints

    path = head_ring.keypoints(tmp_path)
    data = json.loads(path.read_text())
    head = keypoints.head_view(data, head_ring.facts, head_ring.graft, head_ring.picture, (head_ring.Vm, head_ring.Fs))
    face = keypoints.face_targets(path, head_ring.facts, head_ring.scene, {}, None, 0.0, head=head)
    assert set(face) == {"view", "file", "camera", "alignment", "pixels", "points"}
    assert face["view"] == "head_front" and face["file"] == head_ring.picture.name
    assert set(face["camera"]) >= {"toWorld", "fovX", "width", "height"} and face["camera"]["width"] == 1024
    assert set(face["alignment"]) == {"dx", "dy", "scale"}
    assert set(face["pixels"]) == {"jaw_8", "nose_3"} and set(face["points"]) == {"jaw_8", "nose_3"}
    chin = (head_ring.to_character @ np.append(head_ring.sculpt_points["chin"], 1.0))[:3]
    assert np.linalg.norm(np.asarray(face["points"]["jaw_8"]) - chin) < 0.002


def test_with_a_head_entry_the_faces_points_come_from_the_head_picture_alone(head_ring, tmp_path):
    """The body views' faces are another drawing: with a head view present they are not read; without one they are, as before."""
    from anatomy.grow import keypoints

    row = {"id": "front", "file": "view00.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20, "distance": 3.1192, "width": 1024, "height": 1024}
    body = character_camera(ViewSpec("front", "view00.png", 0, 0, 20.0, 3.1192, 1024, 1024), head_ring.M, 1024, 1024)
    elsewhere = (head_ring.to_character @ np.append(head_ring.sculpt_points["eye_a"], 1.0))[:3]  # the body view's "mouth" is on an eye
    at = cam.project(body, elsewhere[None])[0][0]
    far = {"face": {"mouth": {"center": [float(at[0]), float(at[1])]}}}
    path = head_ring.keypoints(tmp_path, views=[{"camera": row, "image": {"width": 1024, "height": 1024}, "person": far}])
    data = json.loads(path.read_text())
    head = keypoints.head_view(data, head_ring.facts, head_ring.graft, head_ring.picture, (head_ring.Vm, head_ring.Fs))
    from_head = keypoints.cast(path, head_ring.facts, head_ring.scene, {}, head=head)[0]
    from_views = keypoints.cast(path, head_ring.facts, head_ring.scene, {})[0]
    expected = (head_ring.to_character @ np.append(head_ring.sculpt_points["mouth"], 1.0))[:3]
    assert np.linalg.norm(from_head["mouth"] - expected) < 0.002  # the head picture's mouth
    assert "chin" in from_head and "chin" not in from_views  # only the head picture has a chin
    assert "mouth" in from_views and np.linalg.norm(from_views["mouth"] - expected) > 0.05  # the body view's mouth is elsewhere
    assert keypoints.head_view({"views": []}, head_ring.facts, head_ring.graft, None, (head_ring.Vm, head_ring.Fs)) is None  # no entry: nothing


def test_the_unchanged_path_reads_the_front_view_as_it_did(head_ring, tmp_path):
    """No head entry: the face record is the front view's (its id, its picture's name, its own camera), as before."""
    from anatomy.grow import keypoints

    row = {"id": "front", "file": "view00.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20, "distance": 3.1192, "width": 1024, "height": 1024}
    body = character_camera(ViewSpec("front", "view00.png", 0, 0, 20.0, 3.1192, 1024, 1024), head_ring.M, 1024, 1024)

    def seen(key: str) -> list[float]:  # where the body view's camera sees a feature of the mold
        q = cam.project(body, (head_ring.to_character @ np.append(head_ring.sculpt_points[key], 1.0))[:3][None])[0][0]
        return [float(q[0]), float(q[1])]

    chin, nose = seen("chin"), seen("nose_tip")
    person = {"face": {"landmarks": [{"name": "jaw_8", "x": chin[0], "y": chin[1], "score": 0.9}, {"name": "nose_3", "x": nose[0], "y": nose[1], "score": 0.2}],
                       "eyes": {"left": seen("eye_b"), "right": seen("eye_a")}}}
    path = tmp_path / "keypoints.json"
    path.write_text(json.dumps({"views": [{"camera": row, "image": {"width": 1024, "height": 1024}, "person": person}]}))
    face = keypoints.face_targets(path, head_ring.facts, head_ring.scene, {}, None, 0.0)
    assert face["view"] == "front" and face["file"] == "view00.png" and set(face["pixels"]) == {"jaw_8"}  # the 0.2 score is below MIN_SCORE
    assert face["alignment"] == {"dx": 0.0, "dy": 0.0, "scale": 1.0}
    camera = character_camera(ViewSpec("front", "view00.png", 0, 0, 20.0, 3.1192, 1024, 1024), np.asarray(head_ring.facts["transform"]), 1024, 1024)
    assert np.allclose(face["camera"]["toWorld"], camera["toWorld"]) and face["camera"]["fovX"] == camera["fovX"]
    points = keypoints.cast(path, head_ring.facts, head_ring.scene, {})[0]
    assert set(points) == {"eye_L", "eye_R", "chin"}  # the front view's own points
    chin_on_mold = (head_ring.to_character @ np.append(head_ring.sculpt_points["chin"], 1.0))[:3]
    assert np.linalg.norm(points["chin"] - chin_on_mold) < 0.003 and np.linalg.norm(np.asarray(face["points"]["jaw_8"]) - chin_on_mold) < 0.003


def test_the_head_view_refuses_what_it_cannot_place(head_ring, tmp_path):
    from anatomy.grow import keypoints

    data = json.loads(head_ring.keypoints(tmp_path).read_text())
    mold = (head_ring.Vm, head_ring.Fs)
    with pytest.raises(ValueError, match="front picture"):
        keypoints.head_view(data, head_ring.facts, head_ring.graft, None, mold)
    with pytest.raises(ValueError, match="graft.json"):
        keypoints.head_view(data, head_ring.facts, None, head_ring.picture, mold)
    with pytest.raises(ValueError, match="neck"):
        keypoints.head_view(data, head_ring.facts, {**head_ring.graft, "neck": {}}, head_ring.picture, mold)
    with pytest.raises(ValueError, match="1024"):
        keypoints.head_view({**data, "head": {**data["head"], "image": {"width": 2048, "height": 2048}}}, head_ring.facts, head_ring.graft,
                            head_ring.picture, mold)


def test_a_wrong_camera_chain_overlaps_far_less(head_ring, tmp_path):
    """The overlap gate's reason: the graft's head matrix left out (the camera in the body's frame) does not overlap the picture."""
    from anatomy.grow import keypoints

    data = json.loads(head_ring.keypoints(tmp_path).read_text())
    wrong = {**head_ring.graft, "head": {"matrix": np.eye(4).tolist()}}
    head = keypoints.head_view(data, head_ring.facts, wrong, head_ring.picture, (head_ring.Vm, head_ring.Fs))
    assert head["iou"]["after"] < 0.5


def test_the_pictures_face_is_set_on_the_sculpts_by_the_chin_and_the_mouth(head_ring, tmp_path):
    """A picture whose face is drawn 40 px above where the sculpt has it: the shift is the mean of the chin's and the mouth's
    offsets, the points cast afterwards are the sculpt's own, and a stretched face shows in the spread."""
    from anatomy.grow import keypoints

    lifted = head_ring.keypoints(tmp_path, lift_px=40.0)
    data = json.loads(lifted.read_text())
    head = keypoints.head_view(data, head_ring.facts, head_ring.graft, head_ring.picture, (head_ring.Vm, head_ring.Fs))
    anchors = {k: (head_ring.to_character @ np.append(head_ring.sculpt_points[k], 1.0))[:3] for k in keypoints.FACE_ANCHORS}
    shifted, info = keypoints.shift_face(head, anchors)
    assert info["shiftPx"] == pytest.approx(-40.0, abs=1.5) and info["spreadMm"] < 0.5
    assert info["shiftMm"] == pytest.approx(info["shiftPx"] * 0.42, rel=0.15)  # about 0.42 mm a pixel here
    assert shifted["fit"]["dy"] == pytest.approx(head["fit"]["dy"] + info["shiftPx"]) and shifted["fit"]["dx"] == head["fit"]["dx"]
    assert shifted["fit"]["shiftPx"][1] == pytest.approx(head["fit"]["shiftPx"][1] + info["shiftPx"]) and "face" in shifted
    before = keypoints.cast(lifted, head_ring.facts, head_ring.scene, {}, head=head)[0]
    after = keypoints.cast(lifted, head_ring.facts, head_ring.scene, {}, head=shifted)[0]
    for name, key in (("eye_L", "eye_b"), ("eye_R", "eye_a"), ("nose_tip", "nose_tip")):
        mold_point = (head_ring.to_character @ np.append(head_ring.sculpt_points[key], 1.0))[:3]
        assert np.linalg.norm(before[name] - mold_point) > 0.012  # 40 px is 17 mm: the picture's face is that far off the sculpt's
        assert np.linalg.norm(after[name] - mold_point) < 0.003, name
    face = keypoints.face_targets(lifted, head_ring.facts, head_ring.scene, {}, None, 0.0, head=shifted)
    assert face["alignment"]["dy"] == pytest.approx(shifted["fit"]["dy"])
    stretched = {**anchors, "chin": anchors["chin"] - np.array([0.0, 0.02, 0.0])}  # a sculpt whose chin is 20 mm lower than the picture's
    _, loose = keypoints.shift_face(head, stretched)
    assert loose["spreadMm"] > 15.0
    with pytest.raises(ValueError, match="chin"):
        keypoints.shift_face(head, {"mouth": anchors["mouth"]})


def test_source_distances_are_millimetres_over_the_common_points():
    from anatomy.grow.keypoints import source_distances

    got = source_distances({"eye_L": np.array([0.0, 0.0, 0.0]), "chin": np.array([0.0, 0.0, 0.0]), "only_head": np.zeros(3)},
                           {"eye_L": np.array([0.003, 0.004, 0.0]), "chin": np.array([0.0, 0.018, 0.0]), "only_body": np.zeros(3)})
    assert set(got) == {"eye_L", "chin"} and got["eye_L"] == pytest.approx(5.0) and got["chin"] == pytest.approx(18.0)
