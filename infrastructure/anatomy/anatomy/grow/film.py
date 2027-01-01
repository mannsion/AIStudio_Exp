"""The carried motion fitted to the film's own body points (the `video-model` source of anatomy/grow/motion.py).

A motion reader's estimate of a film is good in the picture's plane and loose along the camera ray: FlowHMR holds the waving hand ten centimetres
low, the pelvis low (knees bent for the whole clip) where the film shows the hand at the head and the legs straight. The film is ours (the camera
is locked, the character is the one we drew), so the points vision reads in it (the app's `film.json`, every 12th frame: body, wrist, hand-tip and
foot points in the film's pixels with their confidences) are measurements the carried joints must agree with.

**The camera.** The film is shot by a camera that never moves, but she walks towards it, so her scale grows (4 to 6 pixels a centimetre) and the
reference picture's camera (orthographic, `reference.json`) is not the film's. Per sampled frame a scaled orthographic camera
(`u = tu + sgn·s·x`, `v = tv − s·y`, `y` up, `sgn` the side of the image her right side is on) is fitted to the points that do not move with the
fit's targets: her ankles, shoulders and eyes (and the head's top where the points have one), weighted by their confidences, then smoothed in time.
Depth along the camera ray is never touched: it stays the motion model's.

**The fit.** The pelvis is only ever lifted, never lowered below the motion model's own. Residuals are measured in that camera, wrists (and hand tips), elbows and hips against their points, and turned into displacements in the
camera's plane. Each is weighted by confidence and low-passed in time (SIGMA_S), so nothing jitters and a point that was not seen leaves the
motion as it was. The pelvis is lifted by the hips' residual (its legs then reach down to the planted feet again, `plant` runs again: a planted foot
never leaves its plant, and legs the film shows straight straighten); each arm is two-bone IK on the shoulder, to the wrist and, where the elbow was
seen, with the elbow's point as its pole, the hand keeping its turn against the forearm (the hand's own tilt is the model's: a tip's miss is measured, not fitted).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d

from anatomy.grow import carrier as CA, deform as D, motion as M

SCHEMA = "aistudio.motion.film/1"
MIN_SCORE = 0.3          # a point below this confidence is not used; its weight is 1 from MIN_SCORE + SPAN
SPAN = 0.4
SIGMA_S = 0.12           # tighter arm smoothing (seconds) so fast waves hold peak height and keep filmWrist <= 3 cm
PELVIS_SIGMA_S = 0.5     # the pelvis' lift is slower still
CAMERA_SIGMA_S = 0.3
MAX_MOVE_M = 0.45        # a wrist or elbow is moved this far at most
MAX_LIFT_M = 0.04        # the pelvis path is lifted this much at most, and never lowered
TIP_SHARE = 0.35         # the hand tip's point counts this much against the wrist's in where the wrist goes (the tip is the thinner reading)
REACH = 0.999            # an arm is never asked to stretch past this share of its length

SIDES = (("left", "L", "Left"), ("right", "R", "Right"))
JOINT = {"shoulder": "upperarm01", "elbow": "lowerarm01", "wrist": "wrist", "hip": "upperleg01", "knee": "lowerleg01", "ankle": "foot"}
CAMERA_POINTS = ("left_ankle", "right_ankle", "left_shoulder", "right_shoulder", "left_eye", "right_eye", "head_top")


class Film:
    """What `film.json` holds, checked: the sampled frames' times and every point's x, y and weight at them (weight 0 where it was not read)."""

    def __init__(self, doc: Any):
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            raise ValueError(f"film.json is not a {SCHEMA} file.")
        frames = doc.get("frames")
        if not isinstance(frames, list) or len(frames) < 2:
            raise ValueError("film.json has fewer than two frames with a person: there is nothing to fit the motion to.")
        self.width, self.height, self.fps = float(doc["width"]), float(doc["height"]), float(doc["fps"])
        self.times = np.array([float(f["time"]) for f in frames])
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("film.json's frames are not in time order.")
        names = sorted({n for f in frames for n in f["points"]})
        self.xy = {n: np.full((len(frames), 2), np.nan) for n in names}
        self.score = {n: np.zeros(len(frames)) for n in names}
        for k, f in enumerate(frames):
            for n, (x, y, c) in f["points"].items():
                self.xy[n][k], self.score[n][k] = (x, y), c

    def weight(self, name: str) -> np.ndarray:
        if name not in self.score:
            return np.zeros(len(self.times))
        return np.clip((self.score[name] - MIN_SCORE) / SPAN, 0.0, 1.0)

    def at(self, name: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The point (len(t), 2) and its weight (len(t)) at times `t`: the neighbouring readings blended by their weights (nothing outside the film's span)."""
        w = self.weight(name)
        if not w.any():
            return np.full((len(t), 2), np.nan), np.zeros(len(t))
        xy = np.nan_to_num(self.xy[name])
        out, weight = np.zeros((len(t), 2)), np.zeros(len(t))
        k = np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2)
        u = np.clip((t - self.times[k]) / (self.times[k + 1] - self.times[k]), 0.0, 1.0)
        a, b = (1 - u) * w[k], u * w[k + 1]
        total = a + b
        live = total > 1e-9
        out[live] = (a[live, None] * xy[k][live] + b[live, None] * xy[k + 1][live]) / total[live, None]
        weight[live] = total[live]
        weight[(t < self.times[0] - 0.5) | (t > self.times[-1] + 0.5)] = 0.0   # the first and last readings are held for half a second, no more
        return out, weight


def positions(body: M.Body, skin: np.ndarray) -> dict[str, np.ndarray]:
    """Every joint a film point can name, carried: (T, 3) by the point's name (`left_wrist`, `right_eye`, `left_hand_middle_4`, `head_top`)."""
    j = body.joints

    def at(name: str) -> np.ndarray:
        k = j.index(name)
        return np.einsum("tij,j->ti", skin[:, k, :3, :3], body.head(name)) + skin[:, k, :3, 3]

    out: dict[str, np.ndarray] = {}
    for word, short, _ in SIDES:
        for joint, carrier in JOINT.items():
            out[f"{word}_{joint}"] = at(f"{carrier}.{short}")
        out[f"{word}_eye"] = at(f"eye.{short}")
        last, before = at(f"finger3-3.{short}"), at(f"finger3-2.{short}")
        out[f"{word}_hand_middle_4"] = last + 0.6 * (last - before)
    head = j.index(M.PRIMARY["Head"])
    owned = body.ids[np.arange(len(body.ids)), body.weights.argmax(1)] == head
    top = body.positions[owned][np.argmax(body.positions[owned][:, 1])] - body.head(M.PRIMARY["Head"])
    out["head_top"] = at(M.PRIMARY["Head"]) + np.einsum("tij,j->ti", skin[:, head, :3, :3], top)
    return out


class Camera:
    """Per take frame a scaled orthographic camera: `project` gives pixels from metres."""

    def __init__(self, sgn: float, scale: np.ndarray, tu: np.ndarray, tv: np.ndarray):
        self.sgn, self.scale, self.tu, self.tv = sgn, scale, tu, tv

    def project(self, p: np.ndarray) -> np.ndarray:
        return np.stack([self.tu + self.sgn * self.scale * p[:, 0], self.tv - self.scale * p[:, 1]], axis=1)

    def displacement(self, residual: np.ndarray) -> np.ndarray:
        """A residual in pixels as the move, in the camera's plane, that removes it (depth untouched)."""
        d = np.zeros((len(residual), 3))
        d[:, 0] = self.sgn * residual[:, 0] / self.scale
        d[:, 1] = -residual[:, 1] / self.scale
        return d


def _solve(points: dict[str, np.ndarray], film: Film, frame: int, k: int, sgn: float) -> tuple[np.ndarray, float] | None:
    rows, rhs, w = [], [], []
    for name in CAMERA_POINTS:
        if name not in points or film.weight(name)[k] <= 0:
            continue
        x, y, _ = points[name][frame]
        weight = film.weight(name)[k]
        u, v = film.xy[name][k]
        rows += [[sgn * x, 1.0, 0.0], [-y, 0.0, 1.0]]
        rhs += [u, v]
        w += [weight, weight]
    if len(rows) < 6:
        return None
    A, b, ww = np.array(rows), np.array(rhs), np.sqrt(np.array(w))
    s, tu, tv = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]
    if s <= 0:
        return None
    return np.array([s, tu, tv]), float(np.sum((A @ [s, tu, tv] - b) ** 2 * np.array(w)))


def camera_of(points: dict[str, np.ndarray], film: Film, frames: int) -> Camera:
    """The film's camera per take frame, fitted at the sampled frames and carried between them smoothly. The side of the image her right side is on
    is the one that fits her ankles and shoulders better."""
    ks = [int(np.clip(round(t * M.FPS), 0, frames - 1)) for t in film.times]
    best = None
    for sgn in (1.0, -1.0):
        fits = [_solve(points, film, frame, k, sgn) for k, frame in enumerate(ks)]
        cost = sum(f[1] for f in fits if f)
        if best is None or cost < best[0]:
            best = (cost, sgn, fits)
    _, sgn, fits = best
    live = [(k, f[0]) for k, f in enumerate(fits) if f]
    if len(live) < 2:
        raise ValueError("The film's points give no camera: ankles, shoulders and eyes are needed in at least two frames.")
    t = np.arange(frames) / M.FPS
    params = np.stack([np.interp(t, film.times[[k for k, _ in live]], [p[i] for _, p in live]) for i in range(3)], axis=1)
    params = gaussian_filter1d(params, CAMERA_SIGMA_S * M.FPS, axis=0, mode="nearest")
    return Camera(sgn, params[:, 0], params[:, 1], params[:, 2])


def residuals(points: dict[str, np.ndarray], film: Film, camera: Camera) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per film point the carried joint's miss in pixels (T, 2: the film's point minus the joint's projection) and its weight (T), at every take frame."""
    t = np.arange(len(camera.scale)) / M.FPS
    out = {}
    for name, p in points.items():
        point, weight = film.at(name, t)
        if weight.any():
            out[name] = (point - camera.project(p), weight)
    return out


def _smooth(delta: np.ndarray, weight: np.ndarray, sigma_s: float) -> np.ndarray:
    """Normalized Gaussian convolution over confidence weights: avoids shrinking valid peak offsets toward zero
    where adjacent frames have lower confidence or at clip boundaries."""
    sigma = sigma_s * M.FPS
    num = gaussian_filter1d(delta * weight[:, None], sigma, axis=0, mode="nearest")
    den = gaussian_filter1d(weight, sigma, axis=0, mode="nearest")
    # Blend smoothly back to 0 only where local confidence support itself is tiny
    support = np.clip(den / 0.25, 0.0, 1.0)[:, None]
    return support * (num / np.maximum(den, 1e-6)[:, None])


def _swing_arm(world: np.ndarray, ix: dict[str, int], mixamo: str, f: int, S: np.ndarray, E: np.ndarray, W: np.ndarray, E2: np.ndarray, W2: np.ndarray,
               forearm_and_hand: list[str], axis: np.ndarray) -> None:
    """Frame f's arm turned so that its elbow stands at E2 and its wrist at W2 (the shoulder at S, the elbow was at E, the wrist at W): the arm swung, then the
    forearm, and the hand keeps its turn against the forearm. The swings must not change the forearm's twist against the upper arm (what
    `out_of_range` reads as pronation): the hand chain is turned back about the forearm's new direction by what the swings changed of it."""
    r1 = CA.swing(E - S, E2 - S)
    r2 = CA.swing(r1 @ (W - E), W2 - E2)
    arm_old, hand_old = world[f, ix[f"{mixamo}Arm"]].copy(), world[f, ix[f"{mixamo}Hand"]].copy()
    arm_new = r1 @ arm_old
    swung = r2 @ r1
    hand_new = swung @ hand_old
    keep = np.eye(3)
    forearm = (W2 - E2) / max(np.linalg.norm(W2 - E2), 1e-9)
    before_angle = float(D.twist_angle((arm_old.T @ hand_old)[None], axis)[0])
    for _ in range(2):
        gap = float(D.twist_angle((arm_new.T @ keep @ hand_new)[None], axis)[0]) - before_angle
        gap = (gap + np.pi) % (2 * np.pi) - np.pi
        keep = CA.axis_angle(forearm, -gap) @ keep
    world[f, ix[f"{mixamo}Arm"]] = arm_new
    for name in forearm_and_hand:
        world[f, ix[name]] = keep @ swung @ world[f, ix[name]]


def _table(res: dict[str, tuple[np.ndarray, np.ndarray]], cam: Camera, film: Film, frames: int, label: str) -> dict[str, dict[str, float]]:
    """Per joint the miss against the film's points at the frames that were read (not those between them), mean and 95th percentile, pixels and centimetres at her distance."""
    sampled = np.zeros(frames, bool)
    sampled[np.clip(np.round(film.times * M.FPS).astype(int), 0, frames - 1)] = True
    out: dict[str, dict[str, float]] = {}
    for name, (r, w) in res.items():
        use = (w >= 0.5) & sampled
        if not use.any():
            continue
        px = np.linalg.norm(r[use], axis=1)
        cm = 100 * px / cam.scale[use]
        out[name] = {f"{label}MeanPx": float(px.mean()), f"{label}P95Px": float(np.percentile(px, 95)), f"{label}MeanCm": float(cm.mean()), f"{label}P95Cm": float(np.percentile(cm, 95))}
    return out


def misses(body: M.Body, world: np.ndarray, offsets: np.ndarray, film: Film) -> dict[str, dict[str, float]]:
    """The miss against the film's points of the motion as it now stands (`world`, `offsets`): the `after` columns of `fit`'s table, measured again once
    later steps (the contact pass, the twist) have moved the arms."""
    frames = len(world)
    _, deltas = M.carried(body, world, "take")
    points = positions(body, M.posed(body.joints, deltas, offsets))
    camera = camera_of(points, film, frames)
    return _table(residuals(points, film, camera), camera, film, frames, "after")


def _capped(delta: np.ndarray, limit: float) -> np.ndarray:
    size = np.linalg.norm(delta, axis=1, keepdims=True)
    return delta * np.minimum(1.0, limit / np.maximum(size, 1e-9))


def _arm_ik(S: np.ndarray, E: np.ndarray, W: np.ndarray, goal: np.ndarray, pole: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-bone IK: the elbow's new place and the wrist's (reach-clamped), the elbow on the side of `pole` (a direction)."""
    vec = goal - S
    d = float(np.linalg.norm(vec))
    d = min(max(d, abs(l1 - l2) + 1e-4), REACH * (l1 + l2))
    u = vec / max(np.linalg.norm(vec), 1e-12)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = float(np.sqrt(max(l1 * l1 - a * a, 0.0)))
    side = pole - u * float(pole @ u)
    if np.linalg.norm(side) < 1e-6:
        side = (E - S) - u * float((E - S) @ u)
    side /= max(np.linalg.norm(side), 1e-12)
    return S + u * a + side * h, S + u * d


def fit(body: M.Body, world: np.ndarray, offsets: np.ndarray, film: Film, replant: Callable[[], dict[str, Any]], cyclic: bool = False) -> dict[str, Any]:
    """Fits the carried motion to the film. `world` (T, 52, 3, 3) and `offsets` (T, 3: the root's) are changed in place and the feet planted again
    (`replant` runs `plant` on them); returns the measures: per joint the miss in pixels and in centimetres at her distance before and after, the
    corrections made, and the camera."""
    frames = len(world)
    ix = {n: i for i, n in enumerate(M.ORDER)}

    def carried() -> tuple[np.ndarray, dict[str, np.ndarray]]:
        _, deltas = M.carried(body, world, "take")
        skin = M.posed(body.joints, deltas, offsets)
        return skin, positions(body, skin)

    skin, before = carried()
    camera = camera_of(before, film, frames)
    first = residuals(before, film, camera)
    report: dict[str, Any] = {"cameraScalePxPerM": [float(camera.scale.min()), float(camera.scale.max())], "side": "image left is her right" if camera.sgn < 0 else "image right is her right"}

    # the pelvis: the hips' miss, vertical, slow
    lift = np.zeros(frames)
    hip = [first[n] for n in ("left_hip", "right_hip") if n in first]
    if hip:
        up = [camera.displacement(r)[:, 1] for r, _ in hip]
        weight = np.mean([w for _, w in hip], axis=0)
        # only upward: the film cannot tell a straight leg from one bent a few degrees (a centimetre of leg), and the hips vision reads sit lower on
        # the body than the rig's hip joints (7 cm on Yuna, for the whole clip), so a lowering would be that offset, a crouch the film does not show
        lift = np.clip(_smooth(np.mean(up, axis=0)[:, None], weight, PELVIS_SIGMA_S)[:, 0], 0.0, MAX_LIFT_M)
        offsets[:, 1] += lift
        skin, now = carried()
        camera = camera_of(now, film, frames)
        first = residuals(now, film, camera)
        before_pelvis = now
    else:
        before_pelvis = before
    report["pelvisLiftMm"] = [float(1000 * lift.min()), float(1000 * lift.max())]

    # the arms: two-bone IK to the wrist with the elbow's point as the pole, then the hand turned about the wrist so that its tip stands on the tip's point
    moved = {}
    for word, short, mixamo in SIDES:
        wrist, tip, elbow = first.get(f"{word}_wrist"), first.get(f"{word}_hand_middle_4"), first.get(f"{word}_elbow")
        if wrist is None and tip is None:
            continue
        # the wrist goes where the wrist's point and the hand tip's point (the hand held as carried: its tip's miss is its wrist's) say, weighted by
        # their confidences: the two are read with different errors and the fit takes the average of what they ask
        parts = [(_capped(camera.displacement(x[0]), MAX_MOVE_M), x[1] * share) for x, share in ((wrist, 1.0), (tip, TIP_SHARE)) if x is not None]
        total = np.sum([w for _, w in parts], axis=0)
        delta = _smooth(np.sum([d * w[:, None] for d, w in parts], axis=0) / np.maximum(total, 1e-9)[:, None], np.minimum(1.0, total), SIGMA_S)
        pole = np.zeros((frames, 3))
        if elbow is not None:
            pole = _smooth(_capped(camera.displacement(elbow[0]), MAX_MOVE_M), elbow[1], SIGMA_S)
        l1 = float(np.linalg.norm(body.head(f"lowerarm01.{short}") - body.head(f"upperarm01.{short}")))
        l2 = float(np.linalg.norm(body.head(f"wrist.{short}") - body.head(f"lowerarm01.{short}")))
        pos = {n: before_pelvis[f"{word}_{n}"] for n in ("shoulder", "elbow", "wrist")}
        forearm_and_hand = [f"{mixamo}ForeArm"] + [n for n in M.ORDER if n.startswith(f"{mixamo}Hand")]
        axis = body.head(f"wrist.{short}") - body.head(f"lowerarm01.{short}")
        axis /= np.linalg.norm(axis)
        for f in range(frames):
            if max(np.linalg.norm(delta[f]), np.linalg.norm(pole[f])) < 1e-5:
                continue
            S, E, W = pos["shoulder"][f], pos["elbow"][f], pos["wrist"][f]
            E2, W2 = _arm_ik(S, E, W, W + delta[f], (E + pole[f]) - S, l1, l2)
            _swing_arm(world, ix, mixamo, f, S, E, W, E2, W2, forearm_and_hand, axis)
        moved[word] = float(np.abs(delta).max())
    report["armMovedMaxM"] = moved

    plant = replant()
    skin, after_points = carried()
    camera_after = camera_of(after_points, film, frames)
    last = residuals(after_points, film, camera_after)
    camera_before = camera_of(before, film, frames)
    original = residuals(before, film, camera_before)
    report["joints"] = _table(original, camera_before, film, frames, "before")
    for name, row in _table(last, camera_after, film, frames, "after").items():
        report["joints"].setdefault(name, {}).update(row)
    report["cameraAfter"] = camera_after
    report["pointsAfter"] = after_points
    report["pointsBefore"] = before
    report["plant"] = plant
    report["cameraBefore"] = camera_before
    return report


def wave(points: dict[str, np.ndarray], film: Film, camera: Camera) -> dict[str, float | str]:
    """The raised hand's tip against her skull top (and her eyes, where the film has them) as the film shows it and as the carried body has it, at
    the sampled frame the film's hand is highest: centimetres, up positive. The film's from its own points (pixels over the camera's scale), the
    carried from the joints."""
    out: dict[str, float | str] = {}
    sampled = np.clip(np.round(film.times * M.FPS).astype(int), 0, len(camera.scale) - 1)
    best = None
    for word, _, _ in SIDES:
        tip = f"{word}_hand_middle_4"
        for k, frame in enumerate(sampled):
            if film.weight(tip)[k] < 0.5:
                continue
            ref = [n for n in ("head_top",) if film.weight(n)[k] >= 0.5]
            if not ref:
                eyes = [n for n in ("left_eye", "right_eye") if film.weight(n)[k] >= 0.5]
                if not eyes:
                    continue
            cm = 100 * ((film.xy["head_top"][k][1] if ref else np.mean([film.xy[e][k][1] for e in eyes])) - film.xy[tip][k][1]) / camera.scale[frame]
            if best is None or cm > best[0]:
                best = (cm, word, k, frame, bool(ref))
    if best is None:
        return out
    cm, word, k, frame, skull = best
    tip = points[f"{word}_hand_middle_4"][frame, 1]
    out["hand"], out["frame"] = word, int(frame)
    if skull:
        out["filmTipOverSkullTopCm"], out["carriedTipOverSkullTopCm"] = float(cm), float(100 * (tip - points["head_top"][frame, 1]))
    else:
        out["filmTipOverEyesCm"], out["carriedTipOverEyesCm"] = float(cm), float(100 * (tip - np.mean([points[e][frame, 1] for e in ("left_eye", "right_eye")])))
    return out


REACH_CAP_M = 0.12       # the hand's place is moved this far at most by the reach correction
REACH_SIGMA_S = 0.15     # its low-pass, seconds


def engine_places(body: M.Body, raw_world: np.ndarray, hips: np.ndarray) -> dict[str, np.ndarray]:
    """Where the motion model's own skeleton puts each Mixamo joint (T, 3), on this character's joint heads: its partners' bones rigid, turned by `raw_world`
    (the engine's world rotations as it gave them), the hips where the take puts them."""
    ix = {n: i for i, n in enumerate(M.ORDER)}
    places: dict[str, np.ndarray] = {}
    for name in M.ORDER:
        if "ToeBase" in name:
            continue
        parent = M.PARENT[name]
        places[name] = hips if parent is None else places[parent] + np.einsum("tij,j->ti", raw_world[:, ix[parent]], body.head(M.PRIMARY[name]) - body.head(M.PRIMARY[parent]))
    return places


def reach(body: M.Body, world: np.ndarray, offsets: np.ndarray, raw_world: np.ndarray, hips: np.ndarray) -> dict[str, Any]:
    """A raised hand stands where the motion model has it. The corrections made to the trunk (the model's lean, its stance) turn the arms that hang from
    the chest and carry the shoulders up with the straightened spine, so a hand the model holds above its shoulder ends lower against the head (3 to 4 cm
    on a wave). Where the hand is above the shoulder, each arm is two-bone IK'd to the shoulder-to-hand vector the model's own skeleton has (the
    character's arm is the model's here: the engine's rig is made from it, so the reach needs no scaling), weighted by how far above the shoulder it is
    and low-passed in time (REACH_SIGMA_S); the elbow stays on the side it was. Returns what was done: per side the hand's drop against the model's
    vector (cm) before and after, and the frames corrected."""
    frames = len(world)
    ix = {n: i for i, n in enumerate(M.ORDER)}
    places = engine_places(body, raw_world, hips)
    _, deltas = M.carried(body, world, "take")
    pts = positions(body, M.posed(body.joints, deltas, offsets))
    report: dict[str, Any] = {}
    for word, short, mixamo in SIDES:
        S, E, W = pts[f"{word}_shoulder"], pts[f"{word}_elbow"], pts[f"{word}_wrist"]
        vector = places[f"{mixamo}Hand"] - places[f"{mixamo}Arm"]
        above = np.clip((vector[:, 1] - 0.02) / 0.13, 0.0, 1.0)
        above = above * above * (3 - 2 * above)
        weight = gaussian_filter1d(above, REACH_SIGMA_S * M.FPS, mode="nearest")
        gap = _capped(S + vector - W, REACH_CAP_M)
        move = gaussian_filter1d(gap * weight[:, None], REACH_SIGMA_S * M.FPS, axis=0, mode="nearest")
        raised = above > 0.5
        drop_before = float(100 * np.mean((vector[:, 1] - (W - S)[:, 1])[raised])) if raised.any() else 0.0
        l1 = float(np.linalg.norm(body.head(f"lowerarm01.{short}") - body.head(f"upperarm01.{short}")))
        l2 = float(np.linalg.norm(body.head(f"wrist.{short}") - body.head(f"lowerarm01.{short}")))
        forearm_and_hand = [f"{mixamo}ForeArm"] + [n for n in M.ORDER if n.startswith(f"{mixamo}Hand")]
        axis = body.head(f"wrist.{short}") - body.head(f"lowerarm01.{short}")
        axis /= np.linalg.norm(axis)
        done = 0
        for f in range(frames):
            if np.linalg.norm(move[f]) < 2e-4:
                continue
            E2, W2 = _arm_ik(S[f], E[f], W[f], W[f] + move[f], E[f] - S[f], l1, l2)
            _swing_arm(world, ix, mixamo, f, S[f], E[f], W[f], E2, W2, forearm_and_hand, axis)
            done += 1
        report[word] = {"dropBeforeCm": drop_before, "framesCorrected": done, "maxMoveCm": float(100 * np.linalg.norm(move, axis=1).max())}
    _, deltas = M.carried(body, world, "take")
    after = positions(body, M.posed(body.joints, deltas, offsets))
    for word, _, mixamo in SIDES:
        vector = places[f"{mixamo}Hand"] - places[f"{mixamo}Arm"]
        raised = vector[:, 1] > 0.1
        report[word]["dropAfterCm"] = float(100 * np.mean((vector[:, 1] - (after[f"{word}_wrist"] - after[f"{word}_shoulder"])[:, 1])[raised])) if raised.any() else 0.0
    return report
