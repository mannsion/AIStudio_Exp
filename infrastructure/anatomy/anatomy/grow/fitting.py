"""The skeleton fit (`docs/grow.md`, Landmarks and skeleton): the carrier moved onto the mold's joints.

1. Calibration: the carrier posed like the mold (its arm directions, hand axes and palms) at the mold's height and measured by
   the same rules (`landmarks.measure`), so the rules' offsets from the true joints are known (`landmarks.joints`).
2. Chains: each run of bones between two landmarks turns as one (the shortest turn of the chain's rest span onto the landmarks'
   span, after the pose's own rotation) and takes one length scale, so every chain's end lands on its landmark whatever the
   proportions: each spine bone (to the next vertebra's joint), neck (to the skull's joint), each hip, thigh, shin, foot, clavicle, upper arm,
   forearm. With `symmetric` left and right share the mean length (a sculpt is never exactly even) and each chain's end lands
   that far off its own landmark (reported as `sharedOffsets`); without it each side keeps its own.
3. The head placed by its face: the neck's chain is re-aimed so the carrier's nose tip, mouth and eyes (their mean) land on
   the mold's (`faceShift` in the report), when the face was measured (the nose over the chin within FACE_LAYOUT of the head's
   height; bangs over the face put the profile's nose elsewhere).
4. Scales measured as ratios to the calibration carrier: the hand (wrist to fingertip, the palm's width), the foot (heel to toe
   tip, its width), the head (chin to nasion, held within 0.9 to 1.05 of the head's height: the skull's under the hair when the
   pictures showed the hairline, else chin to top), the neck's girth; each limb bone's girth from the mold's section across its middle
   against the posed carrier's (clamped to GIRTH). Then each foot is stood flat on the floor (`stand`): the ball's height and the
   foot's girth so its heel and its forefoot both reach y = 0, the toes' girth so they do (`soles` in the report).
5. The body's shape (`fit_shape`): the carrier's build (SHAPE: gender, muscle, weight, proportions, cup size, firmness, age;
   never below the adult age) by bounded least squares on the distance both ways between the posed carrier and the mold where a
   sculpt is reliable (`Gap`), every trial re-solving the chains (2) and carrying the ratios and girths (4) over at their world
   sizes (`reshape`, `shape_sizes`); between its rounds the trunk's width and depth per spine bone (`carrier.depth_axes`) step
   onto the mold by the median of their skin's distances. The op runs it from a female and a male start and keeps the closer
   (`balanced`: each region counted once).
6. The head keeps its own build (`headPhenotype`: the carrier's middle with gender 0 or 1): the body's build is fitted, the
   head, its bones and the neck's upper part are posed from the head's (`carrier.rest_skeleton(phenotype, head)`).

The result is a fit.json value (`carrier.pose` reads it) and the report the op writes as metrics.
"""

from __future__ import annotations

import numpy as np

from anatomy.grow import carrier
from anatomy.grow.landmarks import Body, measure
from anatomy.grow.sections import Slicer

GIRTH = (0.55, 1.7)
SOLE_GIRTH = (0.4, 2.5)  # the foot's girth that stands its sole on the floor is looked for in this range
HEEL = 0.3  # the heel: the back of the foot's length (for its contact with the floor)
FOREFOOT = 0.5  # the forefoot: the front of the foot's length (the toes with it, where its contact is measured)
BALL_RANGE = (0.3, 3.0)  # the ball's height that stands the foot flat is looked for between these shares of the rule's
BALL_STEPS = 16  # bisection steps on it (the range over 2^16: well under a tenth of a millimetre)
TRUNK_GIRTH = (0.35, 2.0)  # the trunk's width and depth: a drawn trunk can be far slimmer or rounder than the carrier's
FACE_LAYOUT = (0.12, 0.35)  # the nose tip's height over the chin as a share of the head's: outside it the face was not measured
# (hair over it), and the head is not placed by it
CHAINS_TRUNK = ((("spine05",), "spine04"), (("spine04",), "spine03"), (("spine03",), "spine02"), (("spine02",), "spine01"),
                (("spine01",), "neck"),
                (("neck01", "neck02", "neck03"), "skull"))
CHAINS_SIDE = ((("pelvis",), "hip"), (("upperleg01", "upperleg02"), "knee"), (("lowerleg01", "lowerleg02"), "ankle"),
               (("foot",), "ball"), (("clavicle", "shoulder01"), "shoulder"), (("upperarm01", "upperarm02"), "elbow"),
               (("lowerarm01", "lowerarm02"), "wrist"))
TRUNK_BONES = ("spine05", "spine04", "spine03", "spine02")  # the trunk's girths fitted to the mold with the body's shape (not spine01:
# the shoulder girdle's skin is shared with the arms, and scaling it across folds the back when the arms come down)
GIRTH_BONES = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "upperleg01", "upperleg02", "lowerleg01", "lowerleg02")


def _head_entry(phenotype: dict[str, float], head: dict[str, float] | None) -> dict:
    """fit.json's `headPhenotype` when the head's build differs from the body's (else nothing: the fit poses as before)."""
    if head is None:
        return {}
    body = {**carrier.DEFAULT_PHENOTYPE, **phenotype}
    head = {**carrier.DEFAULT_PHENOTYPE, **head}
    return {} if all(abs(float(body[k]) - float(head[k])) < 1e-9 for k in carrier.PHENOTYPES) else {"headPhenotype": dict(head)}


def joint_bones(phenotype: dict[str, float]) -> dict[str, str]:
    """The bone whose head is each joint (the ball of the foot is the foot's primary child)."""
    rest = carrier.rest_skeleton(phenotype)
    c = carrier.load()
    out = {"pelvis": "root", "neck": "neck01", "skull": "head", **{b: b for b in ("spine04", "spine03", "spine02", "spine01")}}
    for s in ("L", "R"):
        out.update({f"hip_{s}": f"upperleg01.{s}", f"knee_{s}": f"lowerleg01.{s}", f"ankle_{s}": f"foot.{s}",
                    f"ball_{s}": c.bones[int(rest["primary"][c.bones.index(f"foot.{s}")])],
                    f"shoulder_{s}": f"upperarm01.{s}", f"elbow_{s}": f"lowerarm01.{s}", f"wrist_{s}": f"wrist.{s}"})
    return out


def _turn(m: Body, phenotype: dict[str, float]) -> dict[str, np.ndarray]:
    return carrier.pose_rotations(phenotype, arms={s: m.frames[f"arm_{s}"]["direction"] for s in ("L", "R")},
                                  palms={s: m.frames[f"hand_{s}"]["palm"] for s in ("L", "R")},
                                  hands={s: m.frames[f"hand_{s}"]["long"] for s in ("L", "R")})


def skin_mesh(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The carrier's outer surface (the skin piece) of posed vertices V, renumbered."""
    c = carrier.load()
    skin = c.regions["skin"]
    keep = np.isin(c.faces, skin).all(axis=1)
    remap = np.full(len(V), -1, np.int64)
    remap[skin] = np.arange(len(skin))
    return V[skin], remap[c.faces[keep]]


def calibrate(m: Body, phenotype: dict[str, float], height: float,
              head: dict[str, float] | None = None) -> tuple[dict, Body, dict[str, np.ndarray]]:
    """The carrier posed like the mold at its height (with `head`, the head's own build), its rule measurements and its true
    joints (world)."""
    rest = carrier.rest_skeleton(phenotype, head)
    scale = height / float(np.ptp(rest["vertices"][carrier.load().regions["skin"], 1]))
    fit = {"schema": carrier.SCHEMA, "carrier": carrier.NAME, "pose": "fitted", "phenotype": dict(phenotype),
           **_head_entry(phenotype, head),
           "bones": carrier.bones_entry(_turn(m, phenotype)), "scale": scale, "translation": [0.0, 0.0, 0.0]}
    fit = carrier.place(fit)
    posed = carrier.pose(fit)
    V, F = skin_mesh(posed.vertices)
    c = measure(V, F)
    cc = carrier.load()
    for side, region in (("L", "eyeball_l"), ("R", "eyeball_r")):  # the carrier's eye: the front of its eyeball (the cornea)
        ev = posed.vertices[cc.regions[region]]
        c.points[f"eye_{side}"] = ev[int(np.argmax(ev[:, 2]))]
        c.source[f"eye_{side}"] = "carrier"
    names = cc.bones
    truth = {j: posed.heads[names.index(b)] for j, b in joint_bones(phenotype).items()}
    return fit, c, truth


class _Skeleton:
    """Forward kinematics over explicit world rotations (a bone without one takes its parent's), lengths and girths."""

    def __init__(self, phenotype: dict[str, float], turn: dict[str, np.ndarray], head: dict[str, float] | None = None):
        self.c = carrier.load()
        self.rest = carrier.rest_skeleton(phenotype, head)
        self.index = {b: i for i, b in enumerate(self.c.bones)}
        B = len(self.c.bones)
        self.explicit: dict[int, np.ndarray] = {self.index[k]: np.asarray(v, np.float64) for k, v in turn.items()}
        self.length = np.ones(B)
        self.girth = np.ones(B)
        self.depth = np.full(B, np.nan)  # a depth of its own (`carrier.depth_axes`); NaN: the girth's
        self.front = carrier.depth_axes(self.rest["axes"])
        self.paths: dict[int, list[int]] = {}

    def _path(self, j: int) -> list[int]:
        """The bones from the root down to j."""
        if j not in self.paths:
            path, k = [], j
            while k >= 0:
                path.append(k)
                k = int(self.c.parents[k])
            self.paths[j] = path[::-1]
        return self.paths[j]

    def _scaled(self, j: int, v: np.ndarray) -> np.ndarray:
        """Bone j's rest-frame scale A_j applied to v."""
        a, g = self.rest["axes"][j], self.girth[j]
        out = g * v + (self.length[j] - g) * a * (a @ v)
        if not np.isnan(self.depth[j]):
            d = self.front[j]
            out = out + (self.depth[j] - g) * d * (d @ v)
        return out

    def rotation_of(self, j: int) -> np.ndarray:
        R = np.eye(3)
        for k in self._path(j):
            R = self.explicit.get(k, R)
        return R

    def head_of(self, j: int) -> np.ndarray:
        """Bone j's head (rest units, before the fit's scale), along its ancestors only."""
        rh = self.rest["heads"]
        path = self._path(j)
        H = rh[path[0]].copy()
        R = np.eye(3)
        for p, k in zip(path, path[1:]):
            R = self.explicit.get(p, R)
            H = H + R @ self._scaled(p, rh[k] - rh[p])
        return H

    def rotations(self) -> np.ndarray:
        D = np.zeros((len(self.c.bones), 3, 3))
        for j, p in enumerate(self.c.parents):
            D[j] = self.explicit.get(j, D[p] if p >= 0 else np.eye(3))
        return D

    def chain(self, bones: list[str], target: np.ndarray) -> float:
        """Turns the chain as one onto `target` (the head of the bone after its last) and returns its length scale."""
        ids = [self.index[b] for b in bones]
        primary = self.rest["primary"]
        for a, b in zip(ids, ids[1:]):
            if primary[a] != b:
                raise RuntimeError(f"{self.c.bones[a]} does not lead to {self.c.bones[b]}.")
        end = int(primary[ids[-1]])
        D = {i: self.rotation_of(i) for i in ids}
        rh = self.rest["heads"]
        span = sum(D[i] @ (rh[n] - rh[i]) for i, n in zip(ids, ids[1:] + [end]))
        head = self.head_of(ids[0])
        want = target - head
        turn = carrier.swing(span, want)
        scale = float(np.linalg.norm(want) / np.linalg.norm(span))
        for i in ids:
            self.explicit[i] = turn @ D[i]
            self.length[i] = scale
        return scale

    def end_of(self, bones: list[str]) -> str:
        return self.c.bones[int(self.rest["primary"][self.index[bones[-1]]])]

    def set_scale(self, root: str, length: float, girth: float, *, subtree: bool = True) -> None:
        r = self.index[root]
        for j in range(len(self.c.bones)):
            k = j
            while k >= 0 and k != r:
                k = self.c.parents[k] if subtree else -1
            if k == r:
                self.length[j] = length
                self.girth[j] = girth


def _section_radius(slicer: Slicer, origin: np.ndarray, normal: np.ndarray) -> float | None:
    loops = [l for l in slicer.cut(origin, normal) if l.area > 1e-7]
    if not loops:
        return None
    best = min(loops, key=lambda l: float(np.linalg.norm(l.centroid - origin)))
    if np.linalg.norm(best.centroid - origin) > 2.5 * np.sqrt(best.area / np.pi) + 0.01:
        return None
    return float(np.sqrt(best.area / np.pi))


def _chained(m: Body, joints: dict[str, np.ndarray], phenotype: dict[str, float], height: float, symmetric: bool,
             trunk: dict[str, tuple[float, float]] | None = None, head: dict[str, float] | None = None):
    """The carrier of a phenotype at the mold's height with every chain turned and scaled onto its landmark (the trunk's girths,
    `trunk`: width and depth per bone, set first: they carry the shoulders and hips out or in before the chains reach for them)."""
    rest = carrier.rest_skeleton(phenotype, head)
    cc = carrier.load()
    scale = height / float(np.ptp(rest["vertices"][cc.regions["skin"], 1]))
    sk = _Skeleton(phenotype, _turn(m, phenotype), head)
    for name, (width, depth) in (trunk or {}).items():
        sk.girth[sk.index[name]] = width
        sk.depth[sk.index[name]] = depth
    translation = joints["pelvis"] - scale * rest["heads"][sk.index["root"]]
    target = {k: (v - translation) / scale for k, v in joints.items()}
    lengths: dict[str, float] = {}
    for bones, joint in CHAINS_TRUNK:
        lengths["/".join(bones)] = sk.chain(list(bones), target[joint])
        if bones[0] == "spine05":  # the root (the pelvis's centre, where the spine starts) turns with the spine
            sk.explicit[sk.index["root"]] = sk.explicit[sk.index["spine05"]]
    shared: dict[str, tuple[float, float]] = {}
    offsets: dict[str, float] = {}
    for bones, joint in CHAINS_SIDE:
        got = {}
        for s in ("L", "R"):
            names = [f"{b}.{s}" for b in bones]
            got[s] = sk.chain(names, target[f"{joint}_{s}"])
        shared[joint] = (got["L"], got["R"])
        if symmetric:  # both sides take the mean length; each chain's end lands that far off its own landmark
            mean = 0.5 * (got["L"] + got["R"])
            for s in ("L", "R"):
                span = float(np.linalg.norm(target[f"{joint}_{s}"] - sk.head_of(sk.index[f"{bones[0]}.{s}"]))) * scale
                offsets[f"{joint}_{s}"] = abs(got[s] - mean) / max(got[s], 1e-9) * span
                for b in bones:
                    sk.length[sk.index[f"{b}.{s}"]] = mean
        for s in ("L", "R"):
            lengths[f"{'/'.join(bones)}.{s}"] = float(sk.length[sk.index[f"{bones[0]}.{s}"]])
    return sk, scale, translation, target, lengths, shared, offsets


def _apply_ratios(sk: _Skeleton, ratios: dict[str, float]) -> None:
    """Hands, feet, head and neck scaled by their ratios to the carrier."""
    cc = carrier.load()
    for s in ("L", "R"):
        sk.set_scale(f"wrist.{s}", ratios[f"hand_length_{s}"], ratios[f"hand_width_{s}"])
        foot = f"foot.{s}"
        sk.girth[sk.index[foot]] = ratios[f"foot_width_{s}"]
        for j, name in enumerate(cc.bones):
            if name.startswith("toe") and name.endswith("." + s):
                sk.length[j] = ratios[f"foot_length_{s}"]
                sk.girth[j] = ratios[f"foot_width_{s}"]
    sk.set_scale("head", ratios["head"], ratios["head"])
    for name in ("neck01", "neck02", "neck03"):
        sk.girth[sk.index[name]] = float(np.clip(ratios["neck"], *GIRTH))


def _fit_value(sk: _Skeleton, phenotype: dict[str, float], scale: float, translation: np.ndarray,
               head: dict[str, float] | None = None) -> dict:
    cc = carrier.load()
    D = sk.rotations()
    turn = {b: D[i] for i, b in enumerate(cc.bones)}
    return {"schema": carrier.SCHEMA, "carrier": carrier.NAME, "pose": "fitted", "phenotype": dict(phenotype),
            **_head_entry(phenotype, head),
            "bones": carrier.bones_entry(turn, {b: float(sk.length[i]) for i, b in enumerate(cc.bones)},
                                         {b: float(sk.girth[i]) for i, b in enumerate(cc.bones)},
                                         {b: float(sk.depth[i]) for i, b in enumerate(cc.bones) if not np.isnan(sk.depth[i])}),
            "scale": float(scale), "translation": [float(x) for x in translation]}


def _aim_head(sk: _Skeleton, target: dict[str, np.ndarray], shift: np.ndarray, scale: float) -> None:
    """The neck's chain re-aimed so the skull's joint moves by `shift` (world); the head keeps its turn."""
    head = sk.index["head"]
    keep = sk.rotations()[head]
    sk.chain(["neck01", "neck02", "neck03"], target["skull"] + shift / scale)
    sk.explicit[head] = keep


def contacts(V: np.ndarray, side: str) -> dict[str, float]:
    """A posed carrier's foot against the floor (y = 0), metres: the lowest point of its heel (the back HEEL of the foot's
    length) and of its forefoot (the front FOREFOOT, the toes with it), and of the whole foot."""
    c = carrier.load()
    foot = V[c.regions[f"foot_{side.lower()}"]]
    z0, z1 = float(foot[:, 2].min()), float(foot[:, 2].max())
    heel = foot[foot[:, 2] <= z0 + HEEL * (z1 - z0)]
    fore = foot[foot[:, 2] >= z1 - FOREFOOT * (z1 - z0)]
    return {"heel": float(heel[:, 1].min()), "forefoot": float(fore[:, 1].min()), "sole": float(foot[:, 1].min())}


def _lowest_zero(a: np.ndarray, b: np.ndarray, start: float) -> float:
    """The scale g (within SOLE_GIRTH) where the lowest of the heights a + b (g - start) is 0, or the nearer end of the range."""
    def low(g: float) -> float:
        return float(np.min(a + b * (g - start)))

    lo, hi = SOLE_GIRTH
    if (low(lo) > 0.0) == (low(hi) > 0.0):
        return lo if abs(low(lo)) < abs(low(hi)) else hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if (low(mid) > 0.0) == (low(lo) > 0.0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def stand(sk: _Skeleton, fit_value, target: dict[str, np.ndarray], scale: float, translation: np.ndarray) -> dict:
    """Each foot stood flat on the floor (the mold's floor: y = 0) under its ankle: the ball's height and the foot's girth so the
    lowest of its heel (the back HEEL of the foot) and of its forefoot (the front FOREFOOT, under the ball) both reach the floor,
    then the toes' girth so the lowest toe does. The ankle is the anatomy's (`landmarks.joints`), the ball's place along and
    across the foot the rule's; its height is what the carrier's own foot, scaled to stand under this ankle, gives it (the
    mold's forefoot is the sculpt's weakest part: an orc's toes come apart in pieces). For a ball height the foot's chain is
    turned onto it and every vertex's height is affine in the girth (two poses), the girth that puts the heel on the floor is
    solved exactly and the forefoot's height then measured; that rises with the ball, so the ball's height is bisected (within
    BALL_RANGE of the rule's, under the ankle). The toes ride on the foot, their heights affine in their own girth. A foot no ball
    height stands (its forefoot never reaches the floor or always goes through) keeps the rule's ball and the girth that puts its
    lowest point on the floor. The carrier's foot is then as thick under the ankle as the mold's; its width follows the girth (the
    toes keep theirs only as far as the floor lets them). Returns per side the girth the measured width gave, the foot's and
    the toes' girths kept, the ball (world, metres) and its rule's height, and the contacts after (`contacts`)."""
    c = carrier.load()
    sides = ("L", "R")
    toes = {s: [sk.index[b] for b in c.bones if b.startswith("toe") and b.endswith("." + s)] for s in sides}
    width = {s: float(sk.girth[sk.index[f"foot.{s}"]]) for s in sides}
    toe0 = {s: float(sk.girth[toes[s][0]]) for s in sides}
    own = {s: np.setdiff1d(c.regions[f"foot_{s.lower()}"], c.regions[f"toes_{s.lower()}"]) for s in sides}
    whole = {s: c.regions[f"foot_{s.lower()}"] for s in sides}
    digits = {s: c.regions[f"toes_{s.lower()}"] for s in sides}
    ball0 = {s: np.asarray(target[f"ball_{s}"], np.float64).copy() for s in sides}  # rest units, as the chains take them
    rule = {s: float(ball0[s][1] * scale + translation[1]) for s in sides}  # world heights (metres) from here on
    ankle = {s: float(np.asarray(target[f"ankle_{s}"])[1] * scale + translation[1]) for s in sides}
    step = 0.25

    def girths(df: float, dt: float, foot: dict | None = None, toe: dict | None = None) -> None:
        for s in sides:
            sk.girth[sk.index[f"foot.{s}"]] = (foot or width)[s] + df
            sk.girth[toes[s]] = (toe or toe0)[s] + dt

    def chain(h: dict[str, float]) -> None:
        for s in sides:
            sk.chain([f"foot.{s}"], np.array([ball0[s][0], (h[s] - translation[1]) / scale, ball0[s][2]]))

    def evaluate(h: dict[str, float]) -> dict[str, tuple[float, float]]:
        """Per side, for these ball heights (world): the girth that stands the heel and the forefoot's lowest point then."""
        chain(h)
        girths(0.0, 0.0)
        P0 = carrier.pose(fit_value()).vertices
        girths(step, 0.0)
        y1 = carrier.pose(fit_value()).vertices[:, 1]
        out = {}
        for s in sides:
            b = (y1 - P0[:, 1]) / step
            z = P0[whole[s], 2]
            z0, z1 = float(z.min()), float(z.max())
            zo = P0[own[s], 2]
            heel = own[s][zo <= z0 + HEEL * (z1 - z0)]
            fore = own[s][zo >= z1 - FOREFOOT * (z1 - z0)]
            g = _lowest_zero(P0[heel, 1], b[heel], width[s])
            out[s] = (g, float(np.min(P0[fore, 1] + b[fore] * (g - width[s]))))
        return out

    lo = {s: BALL_RANGE[0] * rule[s] for s in sides}
    hi = {s: min(BALL_RANGE[1] * rule[s], ankle[s] - 0.1 * (ankle[s] - rule[s])) for s in sides}
    at_lo, at_hi = evaluate(lo), evaluate(hi)
    stood = {s: at_lo[s][1] <= 0.0 <= at_hi[s][1] for s in sides}
    for _ in range(BALL_STEPS):
        mid = {s: 0.5 * (lo[s] + hi[s]) for s in sides}
        got = evaluate(mid)
        for s in sides:
            if got[s][1] > 0.0:
                hi[s] = mid[s]
            else:
                lo[s] = mid[s]
    h = {s: 0.5 * (lo[s] + hi[s]) if stood[s] else rule[s] for s in sides}
    chain(h)
    # the foot's girth: the heel and the forefoot on the floor (where the ball was bisected), else the whole foot's lowest point
    got = evaluate(h)
    chain(h)
    girths(0.0, 0.0)
    P0 = carrier.pose(fit_value()).vertices
    girths(step, 0.0)
    y1 = carrier.pose(fit_value()).vertices[:, 1]
    foot = {s: got[s][0] if stood[s] else _lowest_zero(P0[own[s], 1], (y1 - P0[:, 1])[own[s]] / step, width[s]) for s in sides}
    girths(0.0, 0.0, foot)
    y0 = carrier.pose(fit_value()).vertices[:, 1]
    girths(0.0, step, foot)
    yt = carrier.pose(fit_value()).vertices[:, 1]
    toe = {s: _lowest_zero(y0[digits[s]], (yt - y0)[digits[s]] / step, toe0[s]) for s in sides}
    girths(0.0, 0.0, foot, toe)
    V = carrier.pose(fit_value()).vertices
    out: dict[str, dict] = {}
    for s in sides:
        out[s] = {"widthGirth": width[s], "girth": foot[s], "toesGirth": toe[s], "stood": bool(stood[s]),
                  "ball": [float(ball0[s][0] * scale + translation[0]), h[s], float(ball0[s][2] * scale + translation[2])],
                  "ruleBallY": rule[s], **contacts(V, s)}
    return out


def solve(m: Body, joints: dict[str, np.ndarray], c: Body, truth: dict[str, np.ndarray], phenotype: dict[str, float],
          height: float, mold: tuple[np.ndarray, np.ndarray], *, symmetric: bool = True,
          trunk: dict[str, tuple[float, float]] | None = None, head: dict[str, float] | None = None,
          hold_head: dict | None = None, log=print) -> tuple[dict, dict]:
    """The fit (a fit.json value) that puts the carrier's joints on `joints`, and a report of what was measured. `trunk`: the
    trunk bones' width and depth scales (`fit_shape`'s; 1 when left out); `head`: the head's own build (`c` and `truth` measured
    with it); `hold_head` ({"ratio", "faceShift", "rotation"}: another solve's head scale carried by `held_head`, its face shift
    and the head bone's world rotation): the head placed exactly as that solve placed it, not measured again."""
    trunk = {b: tuple(float(v) for v in (trunk or {}).get(b, (1.0, 1.0))) for b in TRUNK_BONES}
    sk, scale, translation, target, lengths, shared, offsets = _chained(m, joints, phenotype, height, symmetric, trunk, head)
    # hands, feet, head and neck: ratios to the calibration carrier (same global scale)
    ratios: dict[str, float] = {}
    for s in ("L", "R"):
        ratios[f"hand_length_{s}"] = float(np.linalg.norm(m.points[f"fingertip_{s}"] - joints[f"wrist_{s}"])
                                           / np.linalg.norm(c.points[f"fingertip_{s}"] - truth[f"wrist_{s}"]))
        ratios[f"hand_width_{s}"] = m.sizes[f"hand_width_{s}"] / c.sizes[f"hand_width_{s}"]
        ratios[f"foot_length_{s}"] = m.sizes[f"foot_length_{s}"] / c.sizes[f"foot_length_{s}"]
        ratios[f"foot_width_{s}"] = m.sizes[f"foot_width_{s}"] / c.sizes[f"foot_width_{s}"]
    for key in ("hand_length", "hand_width", "foot_length", "foot_width"):
        a, b = ratios[f"{key}_L"], ratios[f"{key}_R"]
        if symmetric:
            ratios[f"{key}_L"] = ratios[f"{key}_R"] = 0.5 * (a + b)
    ratios["face_height"] = m.sizes["face_height"] / c.sizes["face_height"]
    ratios["head_height"] = m.sizes["head_height"] / c.sizes["head_height"]
    ratios["neck"] = m.sizes["neck"] / c.sizes["neck"]
    # the head's top: the skull under the hair when the pictures showed the hairline (`skull_height`), else the mold's top
    top = ratios["head_height"]
    if "skull_height" in m.sizes:
        top = ratios["skull_height"] = m.sizes["skull_height"] / c.sizes["head_height"]
    ratios["head"] = float(np.clip(ratios["face_height"], 0.9 * top, 1.05 * top)) if hold_head is None else float(hold_head["ratio"])
    _apply_ratios(sk, ratios)

    def fit_value() -> dict:
        return _fit_value(sk, phenotype, scale, translation, head)

    # the head placed by its face: the neck's chain re-aimed so the carrier's nose tip, mouth and eyes (their mean) land on the
    # mold's, depth and height (a skull scaled for its hair sits its face off the mold's otherwise)
    posed = carrier.pose(fit_value())
    feats = carrier.features()
    names = [n for n in ("nose_tip", "mouth", "eye_L", "eye_R") if n in m.points]
    face_shift = np.zeros(3)
    measured = "chin" in m.points and "nose_tip" in m.points and FACE_LAYOUT[0] <= (
        (m.points["nose_tip"][1] - m.points["chin"][1]) / max(m.sizes["head_height"], 1e-6)) <= FACE_LAYOUT[1]
    if hold_head is not None:
        face_shift = np.asarray(hold_head["faceShift"], np.float64)
        if np.linalg.norm(face_shift) > 1e-4:
            _aim_head(sk, target, face_shift, scale)
            offsets["skull"] = float(np.linalg.norm(face_shift))
        sk.explicit[sk.index["head"]] = np.asarray(hold_head["rotation"], np.float64)
        posed = carrier.pose(fit_value())
    elif "nose_tip" in names and "mouth" in names and measured:
        mine = np.mean([posed.vertices[feats[n]].mean(axis=0) for n in names], axis=0)
        want = np.mean([m.points[n] for n in names], axis=0)
        face_shift = np.array([0.0, want[1] - mine[1], want[2] - mine[2]])
        if np.linalg.norm(face_shift) > 1e-4:
            _aim_head(sk, target, face_shift, scale)
            offsets["skull"] = float(np.linalg.norm(face_shift))
            posed = carrier.pose(fit_value())
    # limb girths: the mold's section across each bone's middle against the posed carrier's
    PV, PF = skin_mesh(posed.vertices)
    prior = Slicer(PV, PF)
    target_mesh = Slicer(*mold)
    girths: dict[str, float] = {}
    for b in GIRTH_BONES:
        for s in ("L", "R"):
            name = f"{b}.{s}"
            i = sk.index[name]
            h, t = posed.heads[i], posed.tails[i]
            mid, axis = 0.5 * (h + t), (t - h) / np.linalg.norm(t - h)
            rm, rp = _section_radius(target_mesh, mid, axis), _section_radius(prior, mid, axis)
            girths[name] = float(np.clip(rm / rp, *GIRTH)) if rm and rp else 1.0
        a, bb = girths[f"{b}.L"], girths[f"{b}.R"]
        if symmetric:
            girths[f"{b}.L"] = girths[f"{b}.R"] = 0.5 * (a + bb)
    for name, g in girths.items():
        sk.girth[sk.index[name]] = g
    soles = stand(sk, fit_value, target, scale, translation)
    girths.update({b: w for b, (w, _) in trunk.items()})
    fit = fit_value()
    report = {"lengths": lengths, "pairs": {k: [float(a), float(b)] for k, (a, b) in shared.items()}, "ratios": ratios,
              "girths": girths, "depths": {b: d for b, (_, d) in trunk.items()}, "scale": float(scale), "sharedOffsets": offsets, "faceShift": [float(x) for x in face_shift],
              "faceMeasured": bool(measured), "soles": soles}
    log("chains: " + ", ".join(f"{k} {v:.3f}" for k, v in lengths.items()))
    log("ratios: " + ", ".join(f"{k} {v:.3f}" for k, v in ratios.items()))
    log("girths: " + ", ".join(f"{k} {v:.3f}" for k, v in girths.items()))
    return fit, report


# ---------------------------------------------------------------------------------------------------------------- body shape

SHAPE = ("gender", "muscle", "weight", "proportions", "cupsize", "firmness", "age")  # the build the fit solves (height is the
# scale's, the ethnic mix stays the carrier's middle)
SHAPE_PRIOR = 0.0005  # metres of residual per unit a parameter lies from the carrier's middle body: only a tie-breaker where the mold
# says nothing (a man's cup size)
SHAPE_HUBER = 0.004  # metres at 1.62 m: a distance past this counts linearly (a sculpt's lumps, a hand's wrong correspondence)
SHAPE_ROUNDS = 3  # correspondences, normal agreement and robust weights frozen per round
SHAPE_EVALS = 10  # least squares' own evaluations a round (each also takes one per parameter for its slope)
SHAPE_STEP = 0.02  # the finite-difference step on a parameter (0 to 1)
TRUNK_STEPS = 2  # girth steps on the trunk before each round of the build
SHAPE_MOVED = 0.01  # a round that moves no parameter farther than this ends the fit
GIRTH_SAMPLES = 20  # samples a trunk bone's width or depth needs to move
GIRTH_OWN = 0.6  # the share of a vertex's weight a trunk bone must carry for the vertex to measure its width or depth
FACING = 0.7  # a skin normal this close to the side (x) or the front (z) counts toward the width or the depth
SHAPE_REGIONS = ("trunk", "chest", "neck", "arms", "legs")
NORMALS_AGREE = 0.5  # the cosine past which a point-to-plane distance is used (else the point-to-point one)
_SIZES: dict[tuple, dict[str, float]] = {}
_SIZE_OF = {**{f"{k}_{s}": k.split("_")[0] for k in ("hand_length", "hand_width", "foot_length", "foot_width") for s in "LR"},
            "head": "head", "neck": "neck"}


def shape_sizes(phenotype: dict[str, float], height: float, head: dict[str, float] | None = None) -> dict[str, float]:
    """World sizes (metres, the carrier at the mold's height) of what the fit scales by measured ratios: the hands', feet's and
    head's spread (RMS distance from their centre), the neck's radius and each girth bone's radius about its axis. A ratio
    measured against one phenotype carries to another by these, so a hand stays the mold's size whatever the build."""
    key = (tuple(round(float(phenotype.get(k, carrier.DEFAULT_PHENOTYPE[k])), 6) for k in carrier.PHENOTYPES), round(float(height), 9),
           None if head is None else tuple(round(float(head.get(k, carrier.DEFAULT_PHENOTYPE[k])), 6) for k in carrier.PHENOTYPES))
    if key in _SIZES:
        return _SIZES[key]
    rest = carrier.rest_skeleton(phenotype, head)
    c = carrier.load()
    V = rest["vertices"]
    scale = height / float(np.ptp(V[c.regions["skin"], 1]))

    def spread(ids: np.ndarray) -> float:
        x = V[ids]
        return float(np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1).mean()))

    out = {"hand": 0.5 * (spread(c.regions["hand_l"]) + spread(c.regions["hand_r"])) * scale,
           "foot": 0.5 * (spread(c.regions["foot_l"]) + spread(c.regions["foot_r"])) * scale,
           "head": spread(c.regions["head"]) * scale}
    neck = V[c.regions["neck"]][:, [0, 2]]
    out["neck"] = float(np.sqrt(((neck - neck.mean(axis=0)) ** 2).sum(axis=1).mean())) * scale
    owner = np.argmax(c.weights, axis=1)
    skin = np.zeros(len(V), bool)
    skin[c.regions["skin"]] = True
    front = carrier.depth_axes(rest["axes"])
    for name in [f"{b}.{s}" for b in GIRTH_BONES for s in ("L", "R")] + list(TRUNK_BONES):
        j = c.bones.index(name)
        d = V[(owner == j) & skin] - rest["heads"][j]
        a = rest["axes"][j]
        radial = d - np.outer(d @ a, a)
        if name in TRUNK_BONES:  # the trunk's width and depth apart
            for key, axis in (("width", np.cross(a, front[j])), ("depth", front[j])):
                out[f"{name}.{key}"] = float(np.sqrt(((radial @ axis) ** 2).mean())) * scale
        else:
            out[name] = float(np.sqrt((radial ** 2).sum(axis=1).mean())) * scale
    if len(_SIZES) > 32:
        _SIZES.pop(next(iter(_SIZES)))
    _SIZES[key] = out
    return out


def held_head(ratio: float, was: tuple[dict[str, float], dict[str, float] | None], now: tuple[dict[str, float], dict[str, float] | None],
              height: float) -> float:
    """The head's scale on another body that keeps the head the world size `ratio` gave it on `was` ((phenotype, head build))."""
    return ratio * shape_sizes(was[0], height, was[1])["head"] / shape_sizes(now[0], height, now[1])["head"]


def reshape(m: Body, joints: dict[str, np.ndarray], phenotype: dict[str, float], height: float, held: dict, *,
            symmetric: bool = True, head: dict[str, float] | None = None) -> dict:
    """The fit of another phenotype on the same joints, cheaply: the chains solved again, the measured ratios and girths (`held`:
    a `solve` report's `ratios`, `girths` and `faceShift`, the trunk's `trunk` {"<bone>.width" | "<bone>.depth": scale}, with
    `sizes` = `shape_sizes` of the phenotype they were measured against) carried over so the hands, feet, head, neck, trunk and
    limbs keep their measured world sizes."""
    now = shape_sizes(phenotype, height, head)
    was = held["sizes"]
    trunk = {b: tuple(float(np.clip(held.get("trunk", {}).get(f"{b}.{k}", 1.0) * was[f"{b}.{k}"] / now[f"{b}.{k}"], *TRUNK_GIRTH))
                      for k in ("width", "depth")) for b in TRUNK_BONES}
    sk, scale, translation, target, *_ = _chained(m, joints, phenotype, height, symmetric, trunk, head)
    _apply_ratios(sk, {k: v * was[_SIZE_OF[k]] / now[_SIZE_OF[k]] for k, v in held["ratios"].items() if k in _SIZE_OF})
    shift = np.asarray(held["faceShift"], np.float64)
    if np.linalg.norm(shift) > 1e-4:
        _aim_head(sk, target, shift, scale)
    for name, g in held["girths"].items():
        if name not in TRUNK_BONES:
            sk.girth[sk.index[name]] = float(np.clip(g * was[name] / now[name], *GIRTH))
    return _fit_value(sk, phenotype, scale, translation, head)


class Gap:
    """How far a posed carrier lies from the mold, both ways, over the regions where a sculpt is reliable (the trunk, chest, neck,
    arms and legs; not the head, hands, feet, armpits or crotch, nor any mold face the pictures call hair): each probe vertex of
    the carrier to its closest mold point and each sampled mold point to its closest carrier vertex, point to plane where the
    normals agree, point to point where they do not."""

    def __init__(self, mold: tuple[np.ndarray, np.ndarray], hair: np.ndarray | None, height: float, samples: int = 3000):
        import open3d as o3d

        V, F = np.asarray(mold[0], np.float64), np.asarray(mold[1], np.int64)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        area = 0.5 * np.linalg.norm(fn, axis=1)
        self.mold_normals = fn / np.maximum(2.0 * area, 1e-20)[:, None]
        self.hair = np.zeros(len(F), bool) if hair is None or len(hair) != len(F) else np.asarray(hair, bool)
        rng = np.random.default_rng(0)
        weight = np.where(self.hair, 0.0, area)
        pick = rng.choice(len(F), size=samples, p=weight / weight.sum())
        r1, r2 = np.sqrt(rng.random(samples)), rng.random(samples)
        tri = V[F[pick]]
        self.points = (1 - r1)[:, None] * tri[:, 0] + (r1 * (1 - r2))[:, None] * tri[:, 1] + (r1 * r2)[:, None] * tri[:, 2]
        self.point_normals = self.mold_normals[pick]
        c = carrier.load()
        self.skin = c.regions["skin"]
        self.faces = c.faces[np.isin(c.faces, self.skin).all(axis=1)].astype(np.int64)
        r = c.regions
        drop = np.concatenate([r["armpit_l"], r["armpit_r"], r["crotch"]])
        chest = np.union1d(r["breast_l"], r["breast_r"])
        groups = {"trunk": np.setdiff1d(r["torso"], chest), "chest": chest, "neck": r["neck"],
                  "arms": np.union1d(r["arm_l"], r["arm_r"]), "legs": np.union1d(r["leg_l"], r["leg_r"])}
        self.label = np.full(len(c.weights), -1, np.int64)
        for k, name in enumerate(SHAPE_REGIONS):
            self.label[np.setdiff1d(groups[name], drop)] = k
        reliable = np.where(self.label >= 0)[0]
        self.probe = reliable[np.linspace(0, len(reliable) - 1, min(samples, len(reliable))).astype(np.int64)]
        self.huber = SHAPE_HUBER * height / 1.62
        self.weights = c.weights
        self.index = {b: i for i, b in enumerate(c.bones)}

    def _normals(self, V: np.ndarray) -> np.ndarray:
        f = self.faces
        fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        n = np.zeros_like(V)
        for k in range(3):
            np.add.at(n, f[:, k], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def _answer(self, V: np.ndarray) -> dict:
        import open3d as o3d
        from scipy.spatial import cKDTree

        n = self._normals(V)
        p = V[self.probe]
        got = self.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
        q = got["points"].numpy().astype(np.float64)
        prim = got["primitive_ids"].numpy().astype(np.int64)
        nq = self.mold_normals[prim]
        dist, k = cKDTree(V[self.skin]).query(self.points)
        vid = self.skin[k]
        nv = n[vid]
        return {"c_plane": np.einsum("ij,ij->i", p - q, nq), "c_point": np.linalg.norm(p - q, axis=1),
                "c_agree": np.einsum("ij,ij->i", n[self.probe], nq) > NORMALS_AGREE, "c_keep": ~self.hair[prim],
                "c_label": self.label[self.probe],
                "m_plane": np.einsum("ij,ij->i", self.points - V[vid], nv), "m_point": dist,
                "m_agree": np.einsum("ij,ij->i", self.point_normals, nv) > NORMALS_AGREE, "m_keep": self.label[vid] >= 0,
                "m_label": self.label[vid], "m_vertex": vid, "c_normal": n[self.probe], "m_normal": nv}

    @staticmethod
    def _distances(a: dict, flags: dict) -> tuple[np.ndarray, np.ndarray]:
        dc = np.where(flags["c_agree"], a["c_plane"], a["c_point"])
        dm = np.where(flags["m_agree"], a["m_plane"], a["m_point"])
        return dc, dm

    def freeze(self, V: np.ndarray) -> dict:
        """One round's flags (which samples count, which normals agree) and robust weights, from the body at its start."""
        a = self._answer(V)
        dc, dm = self._distances(a, a)
        flags = {k: a[k] for k in ("c_agree", "c_keep", "m_agree", "m_keep")}
        for side, d in (("c", dc), ("m", dm)):
            keep = flags[f"{side}_keep"]
            w = np.sqrt(np.minimum(1.0, self.huber / np.maximum(np.abs(d), 1e-12)))
            flags[f"{side}_weight"] = np.where(keep, w, 0.0) / np.sqrt(max(int(keep.sum()), 1))
        return flags

    def residuals(self, V: np.ndarray, flags: dict) -> np.ndarray:
        dc, dm = self._distances(self._answer(V), flags)
        return np.concatenate([flags["c_weight"] * dc, flags["m_weight"] * dm])

    def girth_offsets(self, V: np.ndarray, bones: tuple[str, ...]) -> dict[str, float]:
        """Per bone, how far (metres, the median both ways) the trunk's skin it carries lies outside the mold (negative: inside)
        at its sides (`<bone>.width`: the skin facing left or right) and at its front and back (`<bone>.depth`), over the trunk
        below the chest, from the skin the bone carries mostly (GIRTH_OWN of its weight, so the step moves it in full); 0 where
        fewer than GIRTH_SAMPLES samples say."""
        a = self._answer(V)
        out = {}
        for b in bones:
            j = self.index[b]
            cm = (self.weights[self.probe, j] >= GIRTH_OWN) & (a["c_label"] == 0) & a["c_keep"] & a["c_agree"]
            mm = (self.weights[a["m_vertex"], j] >= GIRTH_OWN) & (a["m_label"] == 0) & a["m_agree"]
            d = np.concatenate([a["c_plane"][cm], -a["m_plane"][mm]])
            n = np.concatenate([a["c_normal"][cm], a["m_normal"][mm]])
            for key, axis in (("width", 0), ("depth", 2)):
                facing = np.abs(n[:, axis]) > FACING
                out[f"{b}.{key}"] = float(np.median(d[facing])) if facing.sum() >= GIRTH_SAMPLES else 0.0
        return out

    def measure(self, V: np.ndarray) -> dict:
        """The distances (mm) both ways: `mean` (the mean of the two directions' means), `p95` (over both), per region and
        `balanced` (the mean of the regions' means)."""
        a = self._answer(V)
        dc, dm = (np.abs(d) for d in self._distances(a, a))
        dc, lc = dc[a["c_keep"]], a["c_label"][a["c_keep"]]
        dm, lm = dm[a["m_keep"]], a["m_label"][a["m_keep"]]
        both, label = np.concatenate([dc, dm]), np.concatenate([lc, lm])
        out = {"mean": 500.0 * (float(dc.mean()) + float(dm.mean())), "p95": 1000.0 * float(np.percentile(both, 95)),
               "regions": {name: 1000.0 * float(both[label == k].mean()) for k, name in enumerate(SHAPE_REGIONS)
                           if (label == k).any()},
               "samples": int(len(both))}
        out["balanced"] = float(np.mean(list(out["regions"].values())))  # each region once (the chest and neck are small)
        return out


def fit_shape(m: Body, joints: dict[str, np.ndarray], report: dict, start: dict[str, float], height: float, gap: Gap, *,
              symmetric: bool = True, free: tuple[str, ...] = SHAPE, head: dict[str, float] | None = None, log=print) -> dict:
    """The carrier's build fitted to the mold: the parameters `free` (of SHAPE; each 0 to 1, the age never below the carrier's
    adult age) solved by least squares on `gap`'s distances (finite-difference slopes, bounded), every evaluation re-solving the
    bone chains onto the joints and carrying the measured ratios and girths of `report` (`solve`'s, measured at `start`) over.
    The trunk's width and depth (TRUNK_BONES, within TRUNK_GIRTH) step onto the mold before the first round and after each.
    `head` (the head's own build, held fixed) poses the head whatever the body becomes. Rounds refresh the correspondences
    and robust weights until nothing moves. Returns the phenotype, the trunk's `girths`
    {bone: (width, depth)} for `solve`, its `gap.measure` and the work done."""
    from scipy.optimize import least_squares

    names = [k for k in SHAPE if k in free]
    lo = np.array([carrier.ADULT_AGE if k == "age" else 0.0 for k in names])
    hi = np.ones(len(names))
    held = {"ratios": report["ratios"], "girths": report["girths"], "faceShift": report["faceShift"],
            "sizes": shape_sizes(start, height, head)}
    count = {"evaluations": 0}

    def body(x: np.ndarray) -> dict[str, float]:
        return {**start, **{k: float(v) for k, v in zip(names, np.clip(x, lo, hi))}}

    def vertices(x: np.ndarray) -> np.ndarray:
        count["evaluations"] += 1
        return carrier.pose(reshape(m, joints, body(x), height, held, symmetric=symmetric, head=head)).vertices

    held["trunk"] = {f"{b}.{k}": float(report.get(key, {}).get(b, 1.0)) for b in TRUNK_BONES
                     for k, key in (("width", "girths"), ("depth", "depths"))}
    was = held["sizes"]

    def trunk(x: np.ndarray) -> dict[str, float]:
        now = shape_sizes(body(x), height, head)
        return {k: float(np.clip(v * was[k] / now[k], *TRUNK_GIRTH)) for k, v in held["trunk"].items()}

    def girth_steps(x: np.ndarray) -> float:
        """The trunk's width and depth: each moved by the median of its skin's distances (a Gauss-Newton step on one radius)."""
        moved = 0.0
        for _ in range(TRUNK_STEPS):
            before = trunk(x)
            for k, d in gap.girth_offsets(vertices(x), TRUNK_BONES).items():
                held["trunk"][k] -= d / was[k]
            after = trunk(x)  # clamped to GIRTH, and held there
            now = shape_sizes(body(x), height, head)
            held["trunk"].update({k: after[k] * now[k] / was[k] for k in after})
            moved = max(moved, max(abs(after[k] - before[k]) for k in after))
        return moved

    x = np.clip(np.array([float(start[k]) for k in names]), lo, hi)
    middle = np.clip(np.array([carrier.DEFAULT_PHENOTYPE[k] for k in names]), lo, hi)
    girth_steps(x)
    rounds = 0
    for rounds in range(1, SHAPE_ROUNDS + 1):
        if not names:
            break
        flags = gap.freeze(vertices(x))

        def residual(y: np.ndarray) -> np.ndarray:
            return np.concatenate([gap.residuals(vertices(y), flags), SHAPE_PRIOR * (y - middle)])

        got = least_squares(residual, x, bounds=(lo, hi), method="trf", diff_step=SHAPE_STEP, x_scale=1.0, max_nfev=SHAPE_EVALS)
        moved = float(np.max(np.abs(got.x - x)))
        x = np.clip(got.x, lo, hi)
        girth_moved = girth_steps(x)
        log(f"body shape round {rounds}: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(names, x)) + "; trunk width, depth "
            + ", ".join(f"{v:.2f}" for v in trunk(x).values()) + f" (moved {moved:.3f}, girths {girth_moved:.3f})")
        if moved < SHAPE_MOVED and girth_moved < SHAPE_MOVED:
            break
    phenotype = body(x)
    measured = gap.measure(vertices(x))
    got = trunk(x)
    return {"phenotype": phenotype, "girths": {b: (got[f"{b}.width"], got[f"{b}.depth"]) for b in TRUNK_BONES}, "gap": measured, "rounds": rounds, "evaluations": count["evaluations"]}


def inside_share(mold: tuple[np.ndarray, np.ndarray], posed: carrier.Posed, samples: int = 9) -> tuple[float, list[str]]:
    """The share of points along the main bones (not fingers, toes, metacarpals or eyes) inside the mold, and the bones with a
    point outside."""
    import open3d as o3d

    c = carrier.load()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mold[0].astype(np.float32)), o3d.core.Tensor(mold[1].astype(np.uint32)))
    pts, owner = [], []
    for i, b in enumerate(c.bones):
        if b.startswith(("finger", "toe", "metacarpal", "eye")):
            continue
        for t in np.linspace(0.0, 1.0, samples):
            pts.append(posed.heads[i] + t * (posed.tails[i] - posed.heads[i]))
            owner.append(b)
    occ = scene.compute_occupancy(o3d.core.Tensor(np.asarray(pts, np.float32)), nsamples=3).numpy() > 0.5
    out = sorted({owner[k] for k in np.where(~occ)[0]})
    return float(occ.mean()), out
