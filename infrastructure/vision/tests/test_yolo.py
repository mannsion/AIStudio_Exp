import numpy as np
import pytest

from vision import yolo


def test_letterbox_and_inverse():
    rgb = np.full((100, 200, 3), 50, np.uint8)
    x, lb = yolo.letterbox(rgb, 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert lb.ratio == 3.2 and (lb.new_w, lb.new_h, lb.left, lb.top) == (640, 320, 0, 160)
    assert np.isclose(x[0, 0, 0, 0], 114 / 255) and np.isclose(x[0, 0, 320, 320], 50 / 255)
    px, py = lb.to_original(320, 320)
    assert (float(px), float(py)) == pytest.approx((100.0, 50.0))
    px, py = lb.to_original(-5, 9999)  # clipped to the picture
    assert (float(px), float(py)) == (0.0, 100.0)


def test_detect_filters_by_conf_and_sorts():
    rgb = np.zeros((100, 200, 3), np.uint8)
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [0, 160, 320, 480, 0.9, 0]
    out[0, 1] = [320, 160, 640, 480, 0.3, 2]
    out[0, 2] = [10, 170, 20, 180, 0.1, 5]  # below conf
    model = type("M", (), {"run": lambda self, x: [out]})()
    found = yolo.detect_objects(model, rgb, 640, 0.25, {0: "person", 2: "car"}, False, True)
    assert [o["label"] for o in found] == ["person", "car"]
    assert found[0]["box"] == pytest.approx((0.0, 0.0, 100.0, 100.0)) and found[0]["area"] is None


def test_the_same_thing_twice_is_kept_once():
    rgb = np.zeros((100, 200, 3), np.uint8)
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [0, 160, 320, 480, 0.68, 41]
    out[0, 1] = [2, 162, 320, 482, 0.45, 41]  # the same cup again, weaker: left out
    out[0, 2] = [2, 162, 320, 482, 0.40, 60]  # another class on the same box: kept
    out[0, 3] = [200, 160, 520, 480, 0.50, 41]  # a second cup beside it (IoU 0.23): kept
    model = type("M", (), {"run": lambda self, x: [out]})()
    found = yolo.detect_objects(model, rgb, 640, 0.25, {41: "cup", 60: "dining table"}, False, True)
    assert [(o["label"], o["score"]) for o in found] == [("cup", pytest.approx(0.68)), ("cup", pytest.approx(0.5)), ("dining table", pytest.approx(0.4))]


def test_wrong_layout_has_a_clear_error():
    model = type("M", (), {"run": lambda self, x: [np.zeros((1, 84, 8400), np.float32)]})()
    with pytest.raises(ValueError, match="end-to-end"):
        yolo.detect_objects(model, np.zeros((64, 64, 3), np.uint8), 128, 0.25, {}, False, True)


def test_seg_mask_on_a_synthetic_circle():
    size, p = 128, 32
    rgb = np.zeros((100, 100, 3), np.uint8)  # ratio 1.28, no padding
    protos = np.full((1, 32, p, p), 0, np.float32)
    yy, xx = np.mgrid[0:p, 0:p]
    protos[0, 0] = np.where((xx - 16) ** 2 + (yy - 16) ** 2 <= 8 ** 2, 10.0, -10.0)
    out = np.zeros((1, 300, 38), np.float32)
    out[0, 0, :6] = [30, 30, 98, 98, 0.8, 0]
    out[0, 0, 6] = 1.0
    model = type("M", (), {"run": lambda self, x: [out, protos]})()
    found = yolo.detect_objects(model, rgb, size, 0.25, {0: "person"}, True, True)
    assert len(found) == 1
    assert abs(found[0]["area"] - np.pi * 25 ** 2) < 0.1 * np.pi * 25 ** 2
    poly = np.array(found[0]["polygon"])
    assert 8 <= len(poly) <= 256
    assert abs(poly[:, 0].min() - 25) < 4 and abs(poly[:, 0].max() - 75) < 4
    none = yolo.detect_objects(model, rgb, size, 0.25, {0: "person"}, True, False)
    assert none[0]["polygon"] is None and none[0]["area"] > 0


def test_polygon_is_capped():
    mask = np.zeros((300, 300), np.uint8)
    mask[::2, :] = 1  # a comb: many corners
    mask[:, :10] = 1
    poly = yolo.largest_polygon(mask, 0, 0, limit=64)
    assert poly is None or len(poly) <= 64


def test_pose_points_map_through_the_letterbox():
    rgb = np.zeros((100, 200, 3), np.uint8)
    out = np.zeros((1, 300, 57), np.float32)
    out[0, 0, :6] = [0, 160, 640, 480, 0.9, 0]
    kp = np.zeros((17, 3), np.float32)
    kp[0] = [320, 320, 0.8]
    kp[1] = [160, 200, 2.0]  # a logit
    out[0, 0, 6:] = kp.reshape(-1)
    model = type("M", (), {"run": lambda self, x: [out]})()
    people = yolo.detect_people(model, rgb, 640, 0.25)
    assert len(people) == 1 and len(people[0]["points"]) == 17
    # one value outside 0-1 turns the whole column into logits through the sigmoid
    assert people[0]["points"][0][:2] == pytest.approx((100.0, 50.0))
    assert 0.5 < people[0]["points"][1][2] < 1.0


def test_rounding_helpers():
    assert yolo.r1(1.26) == 1.3 and yolo.r3(0.12345) == 0.123 and yolo.r1(float("nan")) == 0.0
