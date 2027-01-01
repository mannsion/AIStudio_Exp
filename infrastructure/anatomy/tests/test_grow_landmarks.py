"""The landmark rules on bodies the middle carrier does not cover (anatomy/grow/landmarks.py)."""

import numpy as np
import pytest

from anatomy.grow import carrier, fitting
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.landmarks import measure


def _sagging(sag: float):
    """The default carrier in a T pose at 1.7 m with its arms sagging in a curve: every point beyond the shoulder joints drops
    by `sag` at the wrist (a parabola along the arm), as a drawn arm droops and bends at the elbow. Returns the mold and the
    arm joints moved the same way (what the pictures would triangulate)."""
    fit = carrier.default_fit(1.7, "t")
    posed = carrier.pose(fit)
    c = carrier.load()
    head = lambda name: posed.heads[c.bones.index(name)].copy()  # noqa: E731
    V, F = skin_mesh(posed.vertices)
    V = V.copy()
    joints = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder, wrist = head(f"upperarm01.{side}"), head(f"wrist.{side}")
        reach = abs(wrist[0] - shoulder[0])

        def drop(points: np.ndarray) -> np.ndarray:
            out = np.atleast_2d(points).copy()
            along = np.clip((sign * out[:, 0] - sign * shoulder[0]) / reach, 0.0, None)
            out[:, 1] -= sag * along ** 2
            return out

        mine = sign * V[:, 0] > sign * shoulder[0]
        V[mine] = drop(V[mine])
        for joint, bone in (("shoulder", "upperarm01"), ("elbow", "lowerarm01"), ("wrist", "wrist")):
            joints[f"{joint}_{side}"] = drop(head(f"{bone}.{side}"))[0]
    return V, F, joints, posed, c


def test_a_sagging_arm_is_followed_to_its_armpit_along_the_pictures_joints():
    V, F, joints, posed, c = _sagging(0.09)
    body = measure(V, F, joints)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = posed.heads[c.bones.index(f"upperarm01.{side}")]
        armpit = body.points[f"armpit_{side}"]
        # the armpit lies under the shoulder joint, never out on the upper arm where the straight axis is left
        assert sign * armpit[0] < sign * shoulder[0] + 0.02, (side, armpit, shoulder)
        assert armpit[1] < shoulder[1]


def test_a_straight_arm_gives_the_same_armpit_with_and_without_the_pictures_joints():
    V, F, joints, _, _ = _sagging(0.0)
    with_joints, without = measure(V, F, joints), measure(V, F, None)
    for side in ("L", "R"):
        assert np.linalg.norm(with_joints.points[f"armpit_{side}"] - without.points[f"armpit_{side}"]) < 0.012


def test_the_chin_follows_the_height_the_front_view_shows_it_at():
    """Pictures first: with no picture the chin is the profile's largest step that has a face above it; given the height the
    front view shows the chin at, it is the step nearest that height, or that height itself where the jaw has no step (a
    heavy jaw running into a thick neck), and the neck is then looked for below it."""
    V, F, _, _, _ = _sagging(0.0)
    plain = measure(V, F, None)
    chin = float(plain.points["chin"][1])
    assert plain.source["chin"] == "geometry"
    assert plain.points["nose_tip"][1] - chin > 0.13 * (plain.top - chin)  # a face above it
    agreed = measure(V, F, None, chin_seen=chin + 0.003)
    assert agreed.source["chin"] == "pictures" and abs(agreed.points["chin"][1] - chin) < 0.006
    lower = measure(V, F, None, chin_seen=chin - 0.04)  # the picture puts it where the profile has no step, far from the jaw's own
    assert lower.source["chin"] == "pictures" and abs(lower.points["chin"][1] - (chin - 0.04)) < 0.012
    assert lower.points["neck_raw"][1] < lower.points["chin"][1]
    assert lower.sizes["face_height"] > plain.sizes["face_height"]
    # between the two: the picture is off by more than a step's tolerance but the jaw's own underside is not far, and stays the chin
    # (a head sculpted on its own and grafted on is not the body view's head to the centimetre)
    off = measure(V, F, None, chin_seen=chin - 0.02)
    assert off.source["chin"] == "geometry" and abs(off.points["chin"][1] - chin) < 0.012
    assert abs(off.levels["chin_picture_off"] - (chin - 0.02 - off.points["chin"][1])) < 1e-9
    assert abs(off.sizes["face_height"] - plain.sizes["face_height"]) < 0.012


def _stylised_head():
    """The default carrier's mold with a stylised head: the face from the nasion down to the chin pressed to 0.6 of its height
    (the neck below it drawn out by as much, so every vertex keeps its neighbours), and the brow brought forward in a smooth
    swell that stands 6 mm in front of the nose tip. Returns the mold, the map of a height on the plain head to its height on
    this one, and the plain head's measurements."""
    V, F, _, _, _ = _sagging(0.0)
    plain = measure(V, F, None)
    neck, chin, nasion = (float(plain.points[k][1]) for k in ("neck_raw", "chin", "nasion"))
    chin_to = nasion - 0.6 * (nasion - chin)

    def height(y):
        return np.interp(y, [neck, chin, nasion, plain.top + 1.0], [neck, chin_to, nasion, plain.top + 1.0])

    W = V.copy()
    head = W[:, 1] > neck
    W[head, 1] = height(W[head, 1])
    nose = plain.points["nose_tip"]
    # the swell: a cosine bell 5 cm tall and 8 cm wide centred 15 mm over the nasion, on the front of the head only
    dy, dx = (W[:, 1] - (nasion + 0.015)) / 0.025, W[:, 0] / 0.04
    front = W[:, 2] > float(np.median(W[head, 2]))
    bell = np.where((np.abs(dy) < 1.0) & (np.abs(dx) < 1.0) & front, 0.25 * (1.0 + np.cos(np.pi * dy)) * (1.0 + np.cos(np.pi * dx)), 0.0)
    brow = float(W[bell > 0.5, 2].max())
    W[:, 2] += bell * (float(nose[2]) + 0.006 - brow) / float(bell.max())
    return W, F, height, plain


def test_the_nose_is_found_between_the_mouth_and_the_eyes_the_front_view_shows():
    """Pictures first, as for the chin. A stylised head's round brow stands farther forward than its small nose: by the
    profile alone the brow is taken for the nose tip, the nasion lands on the forehead and the face is measured far too tall
    (the head is then sized and placed wrong). Given the heights the front view shows the mouth and the eyes at, the nose
    tip is the profile's most forward point between them and the nasion stays by the eye line; a head whose profile and
    pictures agree is measured as before."""
    V, F, height, plain = _stylised_head()
    eyes = 0.5 * float(plain.points["eye_L"][1] + plain.points["eye_R"][1])
    seen = {k: float(height(plain.points[k][1])) for k in ("mouth", "nose_tip")} | {"eyes": float(height(eyes))}
    chin = float(height(plain.points["chin"][1]))
    alone = measure(V, F, None, chin_seen=chin)
    assert alone.points["nose_tip"][1] > seen["eyes"] + 0.005  # the brow, by the profile alone
    told = measure(V, F, None, chin_seen=chin, face_seen=seen)
    assert told.source["nose_tip"] == "pictures" and abs(told.points["nose_tip"][1] - seen["nose_tip"]) < 0.006
    assert seen["mouth"] < told.points["mouth"][1] + 0.012 and told.points["mouth"][1] < told.points["nose_tip"][1]
    assert told.source["nasion"] == "pictures"
    assert told.points["nose_tip"][1] < told.points["nasion"][1] <= seen["eyes"] + 0.08 * (told.top - told.points["chin"][1]) + 1e-9
    assert told.sizes["face_height"] < 0.8 * alone.sizes["face_height"]
    # only the nose tip seen: the most forward point near it
    near = measure(V, F, None, chin_seen=chin, face_seen={"nose_tip": seen["nose_tip"]})
    assert near.source["nose_tip"] == "pictures" and abs(near.points["nose_tip"][1] - seen["nose_tip"]) < 0.006
    # a head whose profile's nose already lies between its mouth and its eyes keeps it
    P, G, _, _, _ = _sagging(0.0)
    same = measure(P, G, None, face_seen={"mouth": float(plain.points["mouth"][1]), "eyes": eyes, "nose_tip": float(plain.points["nose_tip"][1])})
    for name in ("nose_tip", "nasion", "mouth", "chin"):
        assert np.allclose(same.points[name], plain.points[name]), name
    assert same.sizes["face_height"] == plain.sizes["face_height"]


# ------------------------------------------------------------------------------------------------- where the joints sit


def _tube(front: float, back: float, half_width: float, y0: float, y1: float, n: int = 48):
    """A closed tube along y (outward wound) whose section runs from -back to +front in z and +-half_width in x."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    mid, half = 0.5 * (front - back), 0.5 * (front + back)
    ring = np.stack([half_width * np.cos(t), np.zeros(n), mid + half * np.sin(t)], axis=1)
    V = np.concatenate([ring + [0.0, y0, 0.0], ring + [0.0, y1, 0.0], [[0.0, y0, mid], [0.0, y1, mid]]])
    F = []
    for k in range(n):
        a, b = k, (k + 1) % n
        F += [[a, b, n + b], [a, n + b, n + a], [2 * n, b, a], [2 * n + 1, n + a, n + b]]
    F = np.array(F)
    from anatomy.grow.sections import Slicer

    if Slicer(V, F).horizontal(0.5 * (y0 + y1))[0].area < 0:
        F = F[:, ::-1]
    return V, F


def test_a_knee_and_an_elbow_sit_behind_their_sections_middle_by_their_anatomy():
    """Side to side at the middle of the section across the limb, front to back BEHIND of its half depth behind the middle,
    wherever the point started in the section."""
    from anatomy.grow.landmarks import BEHIND, seat, seat_offset
    from anatomy.grow.sections import Slicer

    V, F = _tube(front=0.07, back=0.03, half_width=0.04, y0=0.0, y1=0.4)  # depth 0.10 m, middle at z = 0.02
    sl = Slicer(V, F)
    for joint in ("knee", "elbow"):
        got = seat(sl, np.array([0.015, 0.2, 0.05]), np.array([0.0, 1.0, 0.0]), BEHIND[joint])
        assert got == pytest.approx([0.0, 0.2, 0.02 - BEHIND[joint] * 0.05], abs=1e-3), joint
        assert seat_offset(sl, got, np.array([0.0, 1.0, 0.0]), BEHIND[joint])["share"] < 0.02
        off = seat_offset(sl, np.array([0.0, 0.2, 0.02]), np.array([0.0, 1.0, 0.0]), BEHIND[joint])
        assert off["frontMm"] == pytest.approx(BEHIND[joint] * 50.0, abs=1.0)  # the section's middle is in front of the joint's place


def _carrier_mold(shin: float = 1.0):
    """The default carrier at 1.7 m in a T pose as a mold; with `shin` < 1 the lower leg from 6 to 13 % of the height is
    thinned toward its axis (most at 9.5 %), so its least section is up the shin, as on a long thin alien leg."""
    fit = carrier.default_fit(1.7, "t")
    posed = carrier.pose(fit)
    V, F = skin_mesh(posed.vertices)
    V = V.copy()
    if shin < 1.0:
        top = float(V[:, 1].max())
        for sign in (1.0, -1.0):
            leg = (sign * V[:, 0] > 0.02) & (V[:, 1] > 0.06 * top) & (V[:, 1] < 0.13 * top)
            ax = V[leg][:, [0, 2]].mean(axis=0)
            k = 1.0 - (1.0 - shin) * np.clip(1.0 - np.abs(V[leg, 1] / top - 0.095) / 0.035, 0.0, 1.0)
            V[np.where(leg)[0][:, None], [0, 2]] = ax + (V[leg][:, [0, 2]] - ax) * k[:, None]
    return V, F, posed


def test_the_ankle_is_found_at_the_foots_crease_not_up_a_narrow_shin():
    """The old ankle was the least section 2 to 12 % up: a lower leg narrowest well above the foot took the ankle up the shin
    (an alien's 147 mm). The crease (the leg's front turning into the instep) stays where the foot is."""
    from anatomy.grow.landmarks import joints

    c = carrier.load()
    V, F, posed = _carrier_mold()
    body = measure(V, F)
    truth = {j: posed.heads[c.bones.index(b)] for j, b in fitting.joint_bones(carrier.DEFAULT_PHENOTYPE).items()}
    # the carrier measured by its own rules places its own ankle where it is
    got = joints(body, body, truth)
    for s in ("L", "R"):
        assert abs(got[f"ankle_{s}"][1] - truth[f"ankle_{s}"][1]) < 1e-6
        assert np.linalg.norm(got[f"ankle_{s}"][[0, 2]] - truth[f"ankle_{s}"][[0, 2]]) < 0.012  # the column's middle
    Vt, Ft, _ = _carrier_mold(shin=0.55)
    thin = measure(Vt, Ft)
    for s in ("L", "R"):
        window = (thin.curves[f"leg_{s}"]["y"] > 0.02 * thin.top) & (thin.curves[f"leg_{s}"]["y"] < 0.12 * thin.top)
        least = thin.curves[f"leg_{s}"]["y"][window][np.argmin(thin.curves[f"leg_{s}"]["area"][window])]
        assert least > body.points[f"ankle_raw_{s}"][1] + 0.03  # the old rule's ankle would be up the shin
        assert abs(thin.levels[f"ankle_crease_{s}"] - body.levels[f"ankle_crease_{s}"]) < 0.006


def test_a_turned_out_foot_finds_the_same_crease():
    from anatomy.grow.landmarks import ankle_crease

    ys = np.arange(0.005, 0.2, 0.005)
    front = np.where(ys > 0.08, 0.06, 0.06 + 1.6 * (0.08 - ys))  # the instep comes forward 1.6 mm a millimetre under 80 mm
    area = np.where(ys > 0.08, 0.002 + 0.01 * (ys - 0.08), 0.004)
    curve = {"y": ys, "area": area, "hi": np.stack([np.zeros_like(ys), front], axis=1)}
    straight = ankle_crease(curve, 1.7, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.25]))[0]
    assert straight == pytest.approx(0.08, abs=0.005)
    turned = {**curve, "hi": np.stack([np.zeros_like(ys), 0.06 + (front - 0.06) * np.cos(np.radians(30))], axis=1)}
    out = ankle_crease(turned, 1.7, np.array([0.0, 0.0, 0.0]), 0.25 * np.array([np.sin(np.radians(30)), 0.0, np.cos(np.radians(30))]))[0]
    assert out == pytest.approx(straight, abs=0.002)
    flat = {**curve, "hi": np.stack([np.zeros_like(ys), np.full_like(ys, 0.06)], axis=1)}  # no instep: the least section
    window = (ys > 0.02 * 1.7) & (ys < 0.12 * 1.7)
    assert ankle_crease(flat, 1.7, np.zeros(3), np.array([0.0, 0.0, 0.25]))[0] == pytest.approx(ys[window][np.argmin(area[window])])


def test_symmetric_puts_both_wrists_and_elbows_at_one_place_along_their_arms():
    """A picture's wrist read 2 cm farther out on one arm of a mold whose arms are alike: with `symmetric` both sides take the
    mean place along their own arms; without it each keeps its own."""
    from anatomy.grow.landmarks import arm_station, joints
    from anatomy.grow.sections import Slicer

    c = carrier.load()
    V, F, posed = _carrier_mold()
    body = measure(V, F)
    truth = {j: posed.heads[c.bones.index(b)] for j, b in fitting.joint_bones(carrier.DEFAULT_PHENOTYPE).items()}
    d = body.curves["arm_L"]["axis"]
    pictures = {"wrist_L": truth["wrist_L"] + 0.02 * d, "wrist_R": truth["wrist_R"]}
    mirror = np.array([-1.0, 1.0, 1.0])
    sl = Slicer(V, F)
    even = joints(body, body, truth, pictures, slicer=sl, symmetric=True)
    uneven = joints(body, body, truth, pictures, slicer=sl, symmetric=False)
    assert np.linalg.norm(uneven["wrist_L"] - mirror * uneven["wrist_R"]) > 0.015
    for j in ("wrist", "elbow", "knee"):
        assert np.linalg.norm(even[f"{j}_L"] - mirror * even[f"{j}_R"]) < 0.004, j
    # each wrist stays on its own arm's sections
    for s in ("L", "R"):
        assert abs(arm_station(body, s, even[f"wrist_{s}"]) - arm_station(body, s, truth[f"wrist_{s}"]) - 0.01) < 0.004


def _foot_column(lift: float, n: int = 40) -> np.ndarray:
    """A foot's column of a 1.7 m body as points: a sole from the toe tip (z 0.18, on the floor) back to the heel (z -0.035), its
    heel end `lift` off the floor, the heel's back rising 4 cm above the pad, and the shin over it, a little ahead of the heel."""
    zs = np.linspace(-0.035, 0.18, n)
    sole = np.stack([np.full(n, 0.1), lift * (0.18 - zs) / 0.215, zs], axis=1)
    back = np.stack([np.full(n, 0.1), lift + np.linspace(0.0, 0.04, n), np.full(n, -0.035)], axis=1)
    shin = np.stack([np.full(n, 0.1), lift + np.linspace(0.05, 0.25, n), np.full(n, -0.02)], axis=1)
    return np.concatenate([sole, back, shin])


def test_a_foot_is_measured_along_its_sole_whether_its_heel_is_down_or_raised():
    """A figure drawn floating stands on the balls of its feet. The heel is still found (its back, with how far its pad is off
    the floor) and the foot keeps its length; taking the heel from under the forefoot's height measured two thirds of it."""
    from anatomy.grow.landmarks import foot_ends

    top = 1.7
    heel, tip, length, lift = foot_ends(_foot_column(0.0), top)
    assert heel[2] == pytest.approx(-0.035) and tip[2] == pytest.approx(0.18)
    assert lift == pytest.approx(0.0, abs=1e-9)
    assert length == pytest.approx(0.215, rel=1e-6)
    raised_heel, raised_tip, raised_length, raised_lift = foot_ends(_foot_column(0.065), top)
    assert raised_heel[2] == pytest.approx(-0.035) and raised_tip[2] == pytest.approx(0.18)
    assert 0.055 < raised_lift <= 0.065  # the pad's lowest point: its front edge, a little under the heel's own bottom on a sloped sole
    assert raised_length == pytest.approx(float(np.hypot(0.215, 0.065)), rel=0.01)
    # the old rule: only what lies under 3.5 % of the height, whose rearmost point is forefoot
    low = _foot_column(0.065)
    low = low[low[:, 1] < 0.035 * top]
    assert float(low[:, 2].max() - low[:, 2].min()) < 0.9 * raised_length  # (two thirds on the body it was found on, whose heel rises steeply)
    # no foot under the column: nothing is measured
    assert foot_ends(np.zeros((0, 3)), top)[0] is None
