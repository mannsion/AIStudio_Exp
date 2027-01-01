import numpy as np
import pytest

from vision import face_id
from vision.device import Model


def scrfd_outputs(faces):
    """SCRFD's nine arrays for a 640 input; each face is (stride, cx cell, cy cell, score, half-size in strides, 5 landmark offsets in strides)."""
    out = {s: [np.full(((640 // s) ** 2 * 2, 1), 0.01, np.float32), np.zeros(((640 // s) ** 2 * 2, 4), np.float32),
               np.zeros(((640 // s) ** 2 * 2, 10), np.float32)] for s in face_id.STRIDES}
    for stride, cx, cy, score, half, kps in faces:
        i = (cy * (640 // stride) + cx) * 2
        out[stride][0][i] = score
        out[stride][1][i] = [half] * 4
        out[stride][2][i] = kps
    return [out[s][k] for k in range(3) for s in face_id.STRIDES]


KPS = [-0.5, -0.3, 0.5, -0.3, 0.0, 0.0, -0.4, 0.4, 0.4, 0.4]


def test_decode_reads_strides_boxes_and_landmarks_in_picture_pixels():
    # stride 32, cell (5, 5): centre (160, 160); half-size 1 stride = 32 px; the picture is 320 px, so scale 2
    boxes, scores, points = face_id.decode(scrfd_outputs([(32, 5, 5, 0.9, 1.0, KPS)]), 2.0, 0.5)
    assert boxes.tolist() == [[64.0, 64.0, 96.0, 96.0]] and scores.tolist() == pytest.approx([0.9])
    assert np.allclose(points[0, 0], [72.0, 75.2])
    assert np.allclose(points[0, 2], [80.0, 80.0])
    assert face_id.decode(scrfd_outputs([]), 1.0, 0.5)[1].size == 0


def test_decode_refuses_a_model_that_is_not_scrfd():
    with pytest.raises(ValueError, match="nine outputs"):
        face_id.decode([np.zeros((1, 1))], 1.0, 0.5)


def test_nms_keeps_the_better_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert face_id.nms(boxes, np.array([0.6, 0.9, 0.7], np.float32)) == [1, 2]
    assert face_id.nms(boxes[[0, 2]], np.array([0.6, 0.7], np.float32)) == [1, 0]


def test_similarity_recovers_a_known_transform():
    theta = np.deg2rad(20)
    r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    src = (face_id.TEMPLATE @ r.T) * 2.0 + [30.0, 40.0]
    m = face_id.similarity(src, face_id.TEMPLATE)
    mapped = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(mapped, face_id.TEMPLATE, atol=1e-6)
    assert np.isclose(np.hypot(m[0, 0], m[1, 0]), 0.5)
    assert face_id.similarity(np.zeros((5, 2)), face_id.TEMPLATE) is None


def test_align_puts_the_landmarks_on_the_template():
    rgb = np.zeros((200, 200, 3), np.uint8)
    src = face_id.TEMPLATE + [40.0, 30.0]  # same scale, shifted
    rgb[30 + 52 - 2:30 + 52 + 3, 40 + 38 - 2:40 + 38 + 3] = 255  # a dot on the left eye
    face = face_id.align(rgb, src)
    assert face.shape == (112, 112, 3) and face[52, 38].min() == 255 and face[10, 10].max() == 0


def test_input_normalisation():
    z = np.zeros((480, 320, 3), np.uint8)
    blob, scale = face_id.detector_input(z + 255)
    assert blob.shape == (1, 3, 640, 640) and scale == pytest.approx(640 / 480)
    assert blob[0, 0, 0, 0] == pytest.approx(127.5 / 128) and blob[0, 0, 639, 639] == pytest.approx(-127.5 / 128)  # picture, then padding
    assert face_id.recognizer_input(np.full((112, 112, 3), 255, np.uint8)).max() == pytest.approx(1.0)
    assert face_id.recognizer_input(z[:112, :112]).min() == pytest.approx(-1.0)


def test_unit_is_length_one_or_none():
    v = face_id.unit(np.array([3.0, 4.0]))
    assert v == pytest.approx([0.6, 0.8]) and face_id.unit(np.zeros(4)) is None


def test_run_face_id_orders_largest_first_and_embeds_unit_vectors():
    small = (32, 5, 5, 0.9, 0.5, KPS)
    big = (16, 20, 20, 0.8, 4.0, KPS)
    low = (8, 30, 30, 0.2, 1.0, KPS)
    detector = Model(lambda x: scrfd_outputs([small, big, low]), [1, 3, None, None])
    seen = []

    def embed(x):
        assert x.shape == (1, 3, 112, 112)
        seen.append(1)
        return [np.arange(1, 513, dtype=np.float32)[None] * len(seen)]
    faces = face_id.run_face_id(detector, Model(embed, [1, 3, 112, 112]), np.full((640, 640, 3), 90, np.uint8), 0.5)
    assert [f["score"] for f in faces] == [0.8, 0.9]  # the 0.2 one is under conf; larger box first
    assert faces[0]["box"]["width"] > faces[1]["box"]["width"]
    assert len(faces[0]["landmarks"]) == 5 and len(faces[0]["embedding"]) == 512
    assert np.linalg.norm(faces[0]["embedding"]) == pytest.approx(1.0, abs=1e-4)
    none = Model(lambda x: scrfd_outputs([]), [1, 3, None, None])
    assert face_id.run_face_id(none, Model(embed, []), np.zeros((64, 64, 3), np.uint8), 0.5) == []
