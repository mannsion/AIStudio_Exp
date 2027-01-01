import numpy as np

from vision import dwpose


def test_crop_matrix_centres_the_person_and_inverts():
    m = dwpose.crop_matrix((100, 100, 50, 100))
    cx, cy = m @ np.array([125.0, 150.0, 1.0])
    assert (round(cx, 6), round(cy, 6)) == (144.0, 192.0)
    back = dwpose.invert_points(m, np.array([[144.0, 192.0], [0.0, 0.0]]))
    assert np.allclose(back[0], [125, 150])
    assert np.isclose(m[0, 0], 288 / 93.75)  # 125 tall * 0.75 wide, aspect fixed


def test_simcc_peak_decode():
    x = np.zeros((1, 133, 576), np.float32)
    y = np.zeros((1, 133, 768), np.float32)
    x[0, 0, 200], y[0, 0, 300] = 0.9, 0.7
    pts, score = dwpose.decode_simcc(x, y)
    assert tuple(pts[0, 0]) == (100.0, 150.0) and np.isclose(score[0, 0], 0.7)


def test_run_dwpose_maps_back_to_the_picture():
    def run(batch):
        n = batch.shape[0]
        assert batch.shape == (n, 3, 384, 288)
        x = np.zeros((n, 133, 576), np.float32)
        y = np.zeros((n, 133, 768), np.float32)
        x[:, :, 288], y[:, :, 384] = 0.9, 0.9  # crop centre (144, 192)
        return [x, y]

    model = type("M", (), {"run": staticmethod(run)})()
    out = dwpose.run_dwpose(model, np.zeros((400, 400, 3), np.uint8), [(100, 100, 50, 100)], 0.3)
    assert len(out) == 1
    assert out[0]["face"]["eyes"]["left"] == [125.0, 150.0]
    assert len(out[0]["face"]["landmarks"]) == 68 and len(out[0]["hands"]) == 2 and len(out[0]["feet"]) == 6
    assert dwpose.run_dwpose(model, np.zeros((10, 10, 3), np.uint8), [], 0.3) == []


def _points(face_scores=0.9):
    pts = np.zeros((133, 2), np.float64)
    pts[:, 0] = np.arange(133)
    pts[:, 1] = 5.0
    scores = np.full(133, 0.9)
    scores[23:91] = face_scores
    pts[23 + 48] = [0, 0]
    pts[23 + 54] = [10, 0]
    pts[23 + 62] = [5, -1]
    pts[23 + 66] = [5, 1]
    return pts, scores


def test_face_eyes_mouth_and_names():
    pts, scores = _points()
    scores[23 + 36:23 + 42] = 0.1  # the subject's right eye is unsure
    face = dwpose.split_wholebody(pts, scores, 0.3)["face"]
    assert face["landmarks"][3]["name"] == "jaw_3" and face["landmarks"][68 - 1]["name"] == "mouth_inner_7"
    assert face["landmarks"][44]["name"] == "left_eye_2"
    assert face["eyes"]["right"] is None and face["eyes"]["left"] is not None
    assert face["mouth"]["open"] == 0.2
    assert face["mouth"]["right"] == [0.0, 0.0] and face["mouth"]["left"] == [10.0, 0.0]


def test_low_face_and_hand_are_left_out():
    pts, scores = _points(face_scores=0.1)
    scores[91:112] = 0.1  # left hand
    out = dwpose.split_wholebody(pts, scores, 0.3)
    assert out["face"] is None
    assert [h["side"] for h in out["hands"]] == ["right"]
    assert out["hands"][0]["points"][0]["name"] == "wrist" and out["hands"][0]["points"][4]["name"] == "thumb_4"
    assert [k["name"] for k in out["feet"]][:3] == ["left_big_toe", "left_small_toe", "left_heel"]


def test_no_mouth_when_its_points_are_unsure():
    pts, scores = _points()
    scores[23 + 48:23 + 68] = 0.1
    scores[23:23 + 48] = 0.9
    assert dwpose.split_wholebody(pts, scores, 0.3)["face"]["mouth"] is None
