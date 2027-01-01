import numpy as np
import pytest

from vision import pipeline, raw
from vision.device import Model


def column(cx, cy, w, h, scores, extra=0):
    return np.asarray([cx, cy, w, h, *scores, *([0.0] * extra)], np.float32)


def test_corner_padding_and_boxes_back_in_picture_pixels():
    rgb = np.full((100, 200, 3), 50, np.uint8)  # padded to 200 x 200 at the bottom, resized to 640: scale 200/640
    x, scale = raw.corner_pad(rgb, 640)
    assert x.shape == (1, 3, 640, 640) and scale == pytest.approx(200 / 640)
    assert np.isclose(x[0, 0, 0, 0], 50 / 255) and x[0, 0, 639, 0] == 0.0
    out = np.zeros((1, 4 + 18, 3), np.float32)
    out[0, :, 0] = column(320, 160, 64, 64, [0.0] * 3 + [0.9] + [0.0] * 14)    # a breast at (100, 50)
    out[0, :, 1] = column(322, 162, 64, 64, [0.0] * 3 + [0.6] + [0.0] * 14)    # the same, weaker: suppressed
    out[0, :, 2] = column(100, 100, 32, 32, [0.0] * 2 + [0.1] + [0.0] * 15)    # below conf
    model = Model(lambda _: [out], [1, 3, 640, 640])
    found = raw.detect_raw(model, rgb, 640, 0.25, dict(enumerate(raw.NUDENET)), "corner", "body parts")
    assert [d["label"] for d in found] == ["FEMALE_BREAST_EXPOSED"]
    assert found[0]["box"] == pytest.approx((90.0, 40.0, 110.0, 60.0))


def test_letterboxed_hands_keep_their_side_and_ignore_extra_columns():
    rgb = np.zeros((128, 128, 3), np.uint8)
    out = np.zeros((1, 4 + 2 + 63, 2), np.float32)
    out[0, :, 0] = column(32, 32, 16, 16, [0.2, 0.8], extra=63)
    out[0, :, 1] = column(96, 96, 16, 16, [0.7, 0.1], extra=63)
    model = Model(lambda _: [out], [1, 3, 128, 128])
    found = raw.detect_raw(model, rgb, 128, 0.3, dict(raw.HAND_SIDES), "letterbox", "hands")
    assert [(d["label"], round(d["score"], 2)) for d in found] == [("right", 0.8), ("left", 0.7)]
    rows = raw.as_result(found)
    assert rows[0]["id"] == 1 and rows[0]["box"] == {"x": 24.0, "y": 24.0, "width": 16.0, "height": 16.0}


def test_a_wrong_layout_has_a_clear_error():
    model = Model(lambda _: [np.zeros((1, 300, 6), np.float32)], [1, 3, 64, 64])
    with pytest.raises(ValueError, match="raw"):
        raw.detect_raw(model, np.zeros((64, 64, 3), np.uint8), 64, 0.25, dict(enumerate(raw.NUDENET)), "corner", "body parts")


def test_parts_and_hands_run_only_when_asked(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("parts.onnx", "hands.pt"):
        (d / n).write_bytes(b"x")
    spec = {"id": "t", "label": "T", "analyzers": [
        {"id": "parts", "kind": "parts", "weights": "vision/parts.onnx", "imgsz": 64, "conf": 0.3, "explicit": True},
        {"id": "hands", "kind": "hands", "weights": "vision/hands.pt", "imgsz": 64, "conf": 0.3, "explicit": True}]}
    parts_out = np.zeros((1, 22, 1), np.float32)
    parts_out[0, :, 0] = column(32, 32, 8, 8, [0.0, 0.0, 0.9] + [0.0] * 15)
    hands_out = np.zeros((1, 6, 1), np.float32)
    hands_out[0, :, 0] = column(16, 16, 8, 8, [0.9, 0.0])
    def dynamic(out):
        # NudeNet's input has no fixed size: a 1 x 1 warm-up breaks its concat, so it must be warmed at the working size
        def run(x):
            assert x.shape[2:] == (64, 64), x.shape
            return [out]
        return Model(run, [1, 3, None, None])
    by_name = {"parts.onnx": dynamic(parts_out), "hands.onnx": Model(lambda _: [hands_out], [1, 3, 64, 64])}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    converter = lambda p, s, c: (p if p.suffix == ".onnx" else p.with_suffix(".onnx"), None)  # noqa: E731
    e = pipeline.Engine(tmp_path / "models", tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name], converter=converter)
    e.submit(spec, wait=True)
    assert e.status()["state"] == "ready"
    picture = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(pipeline.PipelineError):
        pipeline.validate({**spec, "analyzers": [{**spec["analyzers"][0], "imgsz": 50}]}, tmp_path / "models")
    plain = e.analyze(picture)
    assert "parts" not in plain and "handSides" not in plain
    asked = e.analyze(picture, ["parts", "hands"])
    assert [p["label"] for p in asked["parts"]] == ["BUTTOCKS_EXPOSED"]
    assert [(h["side"], h["label"]) for h in asked["handSides"]] == [("left", "left")]
