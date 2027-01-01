import numpy as np
import pytest

from vision import pipeline, tta
from vision.device import Model

W, H = 120, 90
POINT = (30.0, 20.0)


@pytest.mark.parametrize("aug", tta.IDS)
def test_the_inverse_map_returns_a_point_to_its_place(aug):
    m, size = tta.augment_matrix(aug, W, H)
    moved = tta.apply(m, [POINT])
    assert np.all(moved >= 0) and moved[0, 0] < size[0] and moved[0, 1] < size[1]  # the canvas holds it
    pts = np.repeat(moved, 133, axis=0)
    back, _ = tta.restore(aug, m, pts, np.zeros(133))
    assert np.allclose(back, POINT, atol=1e-6)


def test_the_augmentations_turn_the_picture_about_its_centre():
    m, size = tta.augment_matrix("flip", W, H)
    assert size == (W, H) and np.allclose(tta.apply(m, [[0, 10], [W - 1, 10]]), [[W - 1, 10], [0, 10]])
    centre = [(W - 1) / 2, (H - 1) / 2]
    for aug in ("roll+10", "roll-10", "scale0.8", "scale1.25"):
        m, size = tta.augment_matrix(aug, W, H)
        assert np.allclose(tta.apply(m, [centre]), [[(size[0] - 1) / 2, (size[1] - 1) / 2]], atol=0.51)
    m, size = tta.augment_matrix("scale1.25", W, H)
    assert size[0] >= (W - 1) * 1.25 + 1 and size[1] >= (H - 1) * 1.25 + 1  # nothing is cut off
    up, _ = tta.augment_matrix("roll+10", W, H)
    right = tta.apply(up, [[centre[0] + 10, centre[1]]]) - tta.apply(up, [centre])
    assert right[0, 1] < 0  # +10 turns counter-clockwise on screen (y down): a point right of centre rises


def test_a_scale_keeps_the_box_size_about_its_moved_centre():
    m, _ = tta.augment_matrix("scale1.25", W, H)
    x, y, w, h = tta.augment_box("scale1.25", m, (10, 10, 40, 30))
    assert (w, h) == (40, 30)
    assert np.allclose([x + w / 2, y + h / 2], tta.apply(m, [[30, 25]])[0])
    m, _ = tta.augment_matrix("flip", W, H)
    assert np.allclose(tta.augment_box("flip", m, (10, 10, 40, 30)), (W - 1 - 50, 10, 40, 30))


def test_a_flipped_reading_swaps_left_and_right_back():
    assert len(tta.NAMES) == 133 and len(set(tta.NAMES)) == 133
    assert np.array_equal(tta.FLIP_INDEX[tta.FLIP_INDEX], np.arange(133))
    m, _ = tta.augment_matrix("flip", W, H)
    _, scores = tta.restore("flip", m, np.zeros((133, 2)), np.arange(133, dtype=float))
    name = {n: i for i, n in enumerate(tta.NAMES)}
    swapped = {"nose": "nose", "left_shoulder": "right_shoulder", "right_ankle": "left_ankle", "left_heel": "right_heel",
               "jaw_0": "jaw_16", "jaw_8": "jaw_8", "right_brow_0": "left_brow_4", "right_eye_0": "left_eye_3",
               "nose_4": "nose_8", "nose_6": "nose_6", "mouth_outer_0": "mouth_outer_6", "mouth_inner_7": "mouth_inner_5",
               "left_hand_wrist": "right_hand_wrist", "right_hand_little_4": "left_hand_little_4"}
    for mine, theirs in swapped.items():
        assert scores[name[mine]] == name[theirs], mine


@pytest.mark.parametrize("text, ids", [(None, []), ("", []), ("flip", ["flip"]), ("roll+10, scale0.8,flip,roll+10", ["roll+10", "scale0.8", "flip"]),
                                       ("roll 10,roll-10", ["roll+10", "roll-10"])])
def test_tta_parsing(text, ids):
    assert tta.parse_tta(text) == ids


@pytest.mark.parametrize("text", ["mirror", "flip,roll+20", "scale2"])
def test_a_bad_augmentation_is_refused(text):
    with pytest.raises(tta.BadTta, match="Unknown augmentation"):
        tta.parse_tta(text)


def centre_reader(calls):
    """Every point at the crop's centre: the box's centre in the picture it was given."""
    def run(b):
        calls.append(b.shape[0])
        x = np.zeros((b.shape[0], 133, 576), np.float32)
        y = np.zeros((b.shape[0], 133, 768), np.float32)
        x[:, :, 288], y[:, :, 384] = 0.9, 0.9
        return [x, y]
    return Model(run, [None, 3, 384, 288])


@pytest.fixture
def engine(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("pose.pt", "dw.onnx", "rtmw.onnx"):
        (d / n).write_bytes(b"x")
    pose = np.zeros((1, 300, 57), np.float32)
    pose[0, 0, :6] = [12.8, 12.8, 115.2, 115.2, 0.8, 0]
    pose[0, 0, 6:] = np.tile([64, 64, 0.9], 17)
    calls = []
    by_name = {"pose.pt": lambda: Model(lambda x: [pose], [1, 3, 128, 128]), "dw.onnx": lambda: centre_reader(calls),
               "rtmw.onnx": lambda: centre_reader(calls)}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    e = pipeline.Engine(tmp_path / "models", tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                        converter=lambda p, s, c: (p, {0: "person"}))
    e.submit({"id": "t", "label": "Test", "analyzers": [
        {"id": "people", "kind": "yolo-pose", "weights": "vision/pose.pt", "imgsz": 128, "conf": 0.25},
        {"id": "wholebody", "kind": "dwpose", "weights": "vision/dw.onnx", "on": "people", "conf": 0.3},
        {"id": "rtmw", "kind": "rtmw", "weights": "vision/rtmw.onnx", "conf": 0.3, "explicit": True}]}, wait=True)
    assert e.ready
    return e, calls


def test_every_person_gains_its_augmentations_in_original_coordinates(engine):
    e, calls = engine
    picture = np.zeros((100, 100, 3), np.uint8)
    calls.clear()
    r = e.analyze(picture, ["rtmw"], box=(10, 20, 50, 60), tta=list(tta.IDS))
    assert calls == [1] * 6  # the identity, then one batch per augmentation
    person = r["people"][0]
    assert [a["id"] for a in person["augmentations"]] == list(tta.IDS)
    for a in person["augmentations"]:
        assert [k["name"] for k in a["keypoints"]] == tta.NAMES
        assert all(abs(k["x"] - 35.0) <= 0.6 and abs(k["y"] - 50.0) <= 0.6 for k in a["keypoints"]), a["id"]
    detected = e.analyze(picture, ["wholebody"], tta=["flip"])["people"][0]
    assert [a["id"] for a in detected["augmentations"]] == ["flip"] and len(detected["augmentations"][0]["keypoints"]) == 133
    assert "augmentations" not in e.analyze(picture, ["wholebody"])["people"][0]
