"""The rig's test clips (docs/grow.md, Rig): rotations on the joints and the root joint's translation, 30 frames a second, each loop
ending on its first frame.

- `rest`: the bind pose held (one second).
- `a-pose`: the arms lowered to 45° from hanging (from whatever angle the fit stood in), shared between the clavicle (CLAVICLE),
  the shoulder (SHOULDER) and the upper arm so the shoulder keeps its shape; held one second.
- `idle` (IDLE_S): standing at ease. Breathing in the chest, the shoulders and the belly, three breaths of uneven length and depth;
  the weight shifting from foot to foot (the pelvis carried over the loaded foot and listing to the free side, the trunk
  answering, each leg reaching its own planted ankle by two-joint IK so the free knee gives); the head following the eyes about
  (IDLE_LOOKS: the eyes jump to each place, the head follows over HEAD_LAG_S, the eyes keep the gaze, and the lids follow it
  through the eyeLook shapes); blinks at uneven times (IDLE_BLINKS_S); the fingers easing. Everything turns over the clip's
  length at whole-number multiples of it, nothing at its own length's halves alone, so the clip shows no repeat inside it.
- `walk`: one gait cycle in place, scaled to the body's own leg (`_Gait`: step STRIDES × leg, cadence CADENCE_HZ at LEG_REF_M
  scaled by √(LEG_REF_M / leg), the dynamic similarity of walking bodies, so a short leg takes shorter, quicker steps); the floor
  passes under the character at the walk's speed (the clip's extras `groundSpeed`, m/s, the floor moving toward -z). Each foot:
  heel strike (toes up HEEL_STRIKE_DEG), the foot turning down about the heel to flat (FLAT), flat (its ankle still against the
  floor), heel off (HEEL_OFF) turning about the ball with the toes flat on the floor, toe off (STANCE), the foot set down at
  every stance frame so its lowest point is on the floor (a heel or a ball rolls on its pad); then a swing whose ankle goes
  forward on a Hermite curve from the toe off to the next heel strike and up to SWING_PEAK_LEG × leg early (the knee folding),
  down to the least height that keeps the sole TOE_CLEAR_LEG × leg over the floor in mid-swing, then to the heel strike, the
  foot level again by SWING_LEVEL. A bind foot standing tilted is levelled first (`_feet`). The pelvis rises and falls (its height the most the stance legs allow with their knees at the loading
  bend KNEE_LOAD_DEG, smoothed), lists to the swing side (LIST_DEG), turns with the forward leg (PELVIS_YAW_DEG) and sways over
  the stance foot (SWAY_LEG × leg); the chest turns against it (CHEST_YAW_DEG); the head is held level over it; the arms swing
  opposite the legs from relaxed shoulders, the elbows giving more as the arm comes forward; the hands hang relaxed and swing a
  little at the wrist.
- `face`: every face shape in turn, rising and falling over FACE_EACH_S, the eyes turned by EYE_DEG with their eyeLook shapes.
- `head-turn`: standing as in the idle, the head turned left and right through HEAD_YAW_DEG and nodded down HEAD_DOWN_DEG and
  back up (HEAD_UP_DEG past level) at a natural pace, the eyes leading each move, so the neck and the hair show their motion.
- Hands: in every clip but `rest` and `a-pose` a relaxed hand (`_Body.hand`): the fingers curled a little, more toward the little
  finger (CURL_DEG), drawn in from the bind's splay (SPLAY_KEEP), the thumb resting (THUMB_DEG), the wrist neutral; the forearm
  turned so the palm faces the thigh (TWIST_DEG, shared along the arm by TWIST_SHARE).
- Arms in idle, walk and head-turn: the lowest of ARMS (degrees from hanging) from the first that clears the body in a front view
  (`arm_floor`, with the skin given; from the first of ARMS when the judge also judges skin gone into the body, `contact`), the
  widest of SWINGS and the most bent of the elbows that turn no triangle over where it can be seen and put no skin into the body
  past a press, with the file's four weights, twist and correctives (`folds`, given by the op); the walk's step shortens (STRIDES) while the hips fold, the
  head-turn's range (HEAD_RANGES) while the neck does. The arms, the step and the range chosen are reported.
- Floor: the bind's lowest sole point (the skin's, given; else the frame's y = 0). The studio's floor is the bind's lowest point,
  so the clips keep the soles on that level and lift nothing.
- Each clip measures itself (`build`'s second return; LABELS names them, CHECKS the limits only a real fault fails).
- Hair (`hair`, when the character has the hair model's chains), carried, with nothing integrated: every chain joint has a place it is
  carried to at every key, by the head's motion and the chest's (the spine joint that is the clavicles' parent) in the shares its height
  at the bind pose gives (all head above the head joint, all chest from the clavicles' height down, a smoothstep between, the root the
  head's always; so at rest every joint is where it was built, and hair on the head turns with it, hair on the shoulders and back stays
  with the back); the place is followed through a critically damped lag (HAIR_LAG_S at the tip, none at the root; the keys run twice
  round and the second kept, so the clip loops); each chain is made from its root with its links' own lengths; and the cards' vertices
  are put out of the posed skin: the card vertices deeper under it than HAIR_DEEP_M are brought out along the skin's normal by the
  displacements of the chain's points (a vertex moves as the two ends of its link do), solved together a chain at a time, HAIR_SWEEPS
  sweeps, then shared with the neighbouring chains (HAIR_NEIGHBOUR_SHARE), then HAIR_LAST_SWEEPS more. Each link's rotation is the
  smallest one taking its bind direction, as the rotation it is carried by turns it, to its new direction (no twist added to the
  carrier's), baked as a delta like any other joint's, so any glTF viewer plays the hair.

A pose is a world-axis delta per joint (anatomy/grow/rig.py) and an offset of the root joint (world, metres); here each clip
states the accumulated world rotation G of the joints it moves (the rest inherit their parent's) and `deltas` turns those into
per-joint deltas D_j = G_parent^T G_j. A root offset moves every joint alike: a skinning matrix's translation gains it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from anatomy.grow.rig import Joints, lbs, pose, rotation

FPS = 30
GRAVITY = 9.81  # m/s², for the walk's dynamic similarity
CLAVICLE, SHOULDER = 0.1, 0.1  # shares of an arm's lowering taken by the clavicle and the shoulder joint
APOSE_DEG = 45.0
# idle, walk and head-turn arms from hanging, the first tried first: a relaxed arm hangs about 8° out (it clears the hip); each
# step out is what a four-weight armpit may need (it folds below 30 to 40° on today's carrier weights)
ARMS = (8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
ARM_CLEAR_M = 0.0    # a hanging arm may touch the body's front-view outline at its height and depth, never pass inside it
ARM_BAND_M = 0.02    # the outline's bands in height and depth
TWIST_DEG = 70.0     # the arm turned in from the bind's palms-forward toward palms facing the thighs (neutral is about 90°)
TWIST_SHARE = (0.0, 0.5, 0.5)  # of TWIST_DEG: the upper arm (a turned humerus folds the armpit), the forearm at the elbow, its lower segment
IDLE_S = 12.0  # three breaths, one weight shift each way, five looks and five blinks: nothing repeats inside it
IDLE_SHIFT_LEG = 0.025   # the pelvis carried over the loaded foot, × leg length (about 2 cm on a 0.9 m leg)
IDLE_LIST_DEG = 2.5      # the pelvis dropping to the free leg's side
BREATH_DEG = 1.4         # the chest's rise at a mean breath
SHRUG_DEG = 1.0          # the clavicles' rise at a mean breath
IDLE_ELBOWS = (12.0, 6.0)
# the idle's gaze: (time s, yaw ° to the character's left, pitch ° down); the eyes jump there, the head follows HEAD_SHARE of it
IDLE_LOOKS = ((0.0, 0.0, 0.0), (1.7, 14.0, -3.0), (3.3, 5.0, 9.0), (5.3, -17.0, 2.0), (7.6, -5.0, -3.0), (9.4, 10.0, 5.0),
              (10.9, 0.0, 0.0))
IDLE_BLINKS_S = (0.9, 3.3, 5.32, 8.4, 8.75, 11.1)  # uneven; two fall on gaze shifts, one is a double blink
BLINK_S = 0.24        # closing over its first 40 %, opening slower
SACCADE_S = 0.09      # an eye's jump to a new place
HEAD_LAG_S = 0.35     # the head's time constant following the gaze
HEAD_SHARE = 0.7      # of a look taken by the head; the eyes take the rest
NECK_SHARE = (0.2, 0.25, 0.25, 0.3)  # a head turn shared by neck01, neck02, neck03 and the head
EYE_DEG = 18.0        # the eye's turn at a look shape's full weight
# walk
LEG_REF_M = 0.92      # the leg (hip to ankle) gait.py's walk TARGETS are measured on
CADENCE_HZ = 1.85     # steps a second at LEG_REF_M (TARGETS walk cadence 1.6 to 2.1)
STRIDES = (0.75, 0.68, 0.6, 0.52, 0.44, 0.36)  # step length as a share of leg length, the first tried first (a real step ~0.75)
STANCE = 0.60         # of the cycle a foot is on the floor (10 % double support each side)
FLAT = 0.08           # heel strike to foot flat
HEEL_OFF = 0.34       # the heel rises: the foot turns about the ball until toe off
MID_STANCE = 0.24     # the ankle passes under the hip
HEEL_STRIKE_DEG = 16.0  # toes up at heel strike, at the first stride (shorter strides in proportion)
TOE_OFF_DEG = 55.0      # heel up at toe off, at the first stride (the foot near 55° to the floor as it leaves it)
SWING_LEVEL = 0.32      # of the swing, where the foot is level again
SWING_PITCH_DEG = 4.0   # its toes up there
SWING_BACK = 0.2        # of the floor's speed, the ankle still moving back as the toes leave the floor
TOE_CLEAR_LEG = 0.025   # the swing sole's least height over the floor in mid-swing, × leg (2.2 cm on a 0.9 m leg)
CLEAR_FROM, CLEAR_TO = 0.4, 0.75  # mid-swing, of the swing: before it the toes leave the floor, after it the heel reaches for it
SWING_PEAK_LEG = 0.12   # the swing ankle's highest, over its standing height, × leg (gait.py TARGETS swingPeakOverLeg <= 0.16)
SWING_KEYS = (0.0, 0.22, 0.55, 1.0)  # of the swing: toe off, the ankle's highest, mid-swing's lowest, heel strike
KNEE_LOAD_DEG = 15.0    # the stance knee's bend in loading response, the pelvis height is set by
KNEE_MIN_DEG = 3.0      # never straighter than this
PELVIS_SMOOTH = 0.04    # of the cycle, the pelvis height's smoothing
LIST_DEG = 3.5          # the pelvis dropping to the swing side
PELVIS_YAW_DEG = 4.0    # the pelvis turning with the forward leg
CHEST_YAW_DEG = 4.0     # the chest turning against it
HEAD_STEADY = 0.6       # of the chest's turn the head takes back
LEAN_DEG = 1.5          # the trunk's lean forward
SWAY_LEG = 0.022        # the pelvis over the stance foot, × leg
NARROW = 0.9            # the feet's track against the bind's
ARM_LAG = 0.05          # of the cycle, the arm's swing after the opposite leg
ARM_BACK_DEG = 3.0      # an arm swings about a mean a little behind hanging
SWINGS = (16.0, 12.0, 8.0)        # walk arm swing, degrees each way
WALK_ELBOWS = (16.0, 8.0, 0.0)    # walk elbow bend at the back of the swing; it gives up to half the swing more coming forward
FACE_EACH_S = 0.5
# head-turn: each move (seconds) and its target (yaw, pitch down) as shares of the ranges
# a relaxed turn and nod down: hair lying on the back rides the head rigidly (its chains alone swing), so a head tipped back
# drives it through the upper back (Mara: 58 hair vertices over 5 mm deep looking up 25°, 21 at 12°, none level), and a turn
# past about 45° through the shoulders
HEAD_YAW_DEG, HEAD_DOWN_DEG, HEAD_UP_DEG = 45.0, 35.0, 0.0
HEAD_MOVES = ((0.4, 0.0, 0.0), (1.1, 1.0, 0.0), (0.4, 1.0, 0.0), (1.9, -1.0, 0.0), (0.4, -1.0, 0.0), (1.1, 0.0, 0.0),
              (0.3, 0.0, 0.0), (0.9, 0.0, 1.0), (0.4, 0.0, 1.0), (1.3, 0.0, -1.0), (0.4, 0.0, -1.0), (0.9, 0.0, 0.0), (0.3, 0.0, 0.0))
HEAD_RANGES = (1.0, 0.75, 0.5)  # the head-turn's range, the first tried first
EYE_LEAD_S = 0.12  # the eyes start a head move this much before the head
# hands: relaxed curl per finger (index, middle, ring, little), degrees at MCP, PIP, DIP
CURL_DEG = ((12.0, 22.0, 10.0), (16.0, 28.0, 13.0), (20.0, 32.0, 16.0), (26.0, 36.0, 20.0))
THUMB_DEG = (8.0, 10.0, 14.0)  # the thumb's three joints toward the palm
SPLAY_KEEP = 0.5               # of the bind's spread between the fingers kept
FINGER_RANGE_DEG = {1: 90.0, 2: 110.0, 3: 90.0}  # the most a finger joint (MCP, PIP, DIP) bends; the thumb's 60
THUMB_RANGE_DEG = 60.0
NAMES = ("rest", "a-pose", "idle", "walk", "face", "head-turn")
LEG_JOINTS = ("pelvis", "upperleg", "lowerleg", "foot", "toe", "spine05", "spine04")  # a fold they hold shortens the step
HAIR_CHEST_UP_M = 0.05    # the chest's frame entirely from this far above the clavicles' height down (the shoulders: they do not swing with the head)
HAIR_LAG_S = 0.12          # the follow-through of a chain's tip (a critically damped lag, none at the root, growing with the length)
HAIR_MIDDLE_M = 0.02       # a joint this near the body's middle at the bind pose has no side it must keep to
HAIR_PAIR_WEIGHT = 0.25    # a card vertex follows two chains when each has at least this weight
HAIR_REACH_M = 0.28        # skin this near the cards' vertices (plus all upper-body/arm skin) is what the hair is kept out of
HAIR_DEEP_M = 0.002        # a card vertex deeper under the skin than this is put out ...
HAIR_LIFT_M = 0.003        # ... to this far outside it, by moving the end of the link that carries it (the file's check is 5 mm)
HAIR_PUSH_MAX_M = 0.06     # the most a joint is moved in one sweep
HAIR_KEEP_M = 0.010        # a vertex nearer the skin than this outside it is held where it is while the deep ones come out
HAIR_WATCH_M = 0.12        # the vertices looked at again after the first look: those within this of the skin (catches swinging arms)
HAIR_LSQ_DAMP = 1e-3       # damping of the least squares that takes the vertices out (against moving anything more than it takes)
HAIR_PINCH_DOT = -0.2      # skin whose normal turns this far from the one nearest the vertex at the bind pose is across the body from it
HAIR_STEP_SHARES = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03)  # the shares of a sweep's step tried, longest first
HAIR_SWEEPS = 6            # sweeps over the chains, then the neighbours share, then ...
HAIR_LAST_SWEEPS = 5       # ... these (also run after final share_out so sharing never pulls hair back inside the body)
HAIR_NEIGHBOUR_SHARE = 0.5  # the share of a joint's displacement taken from the same joints of the chains whose cards touch it
HAIR_NEIGHBOUR_PASSES = 2
HAIR_FINAL_SHARES = 2     # more shares of the displacements before the final collision lock sweeps
HAIR_PUSHED_M = 0.0005     # a joint moved more than this by the body counts as pushed
HAIR_EDGE_MIN_M = 0.002    # a card edge shorter than this as built (the tips' narrowed ends) is not measured for stretch
HAIR_LOOKED = 24           # keys of a clip the cards are looked at for stretch
CONTACT_M = 0.003  # a sole point this near the floor touches it
FOREFOOT_M = 0.04  # the ball's pad: sole points this far behind the toes' first joints
LEVEL_DEG = 20.0   # the most a bind foot is turned to stand level
X, Y, Z = np.eye(3)

# the measures (`build`'s second return): label and unit
LABELS = {
    "floorMm": ("Floor: the bind's lowest sole point against y = 0", "mm"),
    "armFloorDeg": ("Arms: the lowest angle from hanging that clears the body (front view)", "°"),
    "idleArmDeg": ("Idle: arms from hanging", "°"), "idleElbowDeg": ("Idle: elbow bend", "°"),
    "idleAnkleMissMm": ("Idle: ankle's largest miss of its place", "mm"),
    "idleMotionMm": ("Idle: the farthest a point moves", "mm"),
    "idleHeadDeg": ("Idle: the head's largest turn", "°"),
    "idleFootDriftMm": ("Idle: a sole point on the floor's largest drift", "mm"),
    "idleSeam": ("Idle: the loop's seam, its jolt against the clip's largest", "×"),
    "walkArmDeg": ("Walk: arms from hanging", "°"), "walkSwingDeg": ("Walk: arm swing each way", "°"),
    "walkElbowDeg": ("Walk: elbow bend", "°"), "walkStride": ("Walk: step, share of leg length", "×"),
    "walkLegM": ("Walk: leg length, hip to ankle", "m"),
    "walkCadence": ("Walk: cadence", "steps/s"), "walkSpeed": ("Walk: speed (the floor's)", "m/s"),
    "walkCadenceLeg": ("Walk: cadence × √(leg / g)", ""), "walkSpeedLeg": ("Walk: speed / √(g × leg)", ""),
    "walkStanceLiftMm": ("Walk: stance foot's highest rise off the floor", "mm"),
    "walkSinkMm": ("Walk: a sole point's deepest under the floor", "mm"),
    "walkSlipMm": ("Walk: a sole point's largest slide on the floor in a frame", "mm"),
    "walkAirFrames": ("Walk: frames with both feet off the floor", ""),
    "walkToeClearMm": ("Walk: swing sole's least height in mid-swing", "mm"),
    "walkClearanceMm": ("Walk: swing ankle's rise at mid-swing", "mm"),
    "walkSwingPeakLeg": ("Walk: swing ankle's highest rise, share of leg length", "×"),
    "walkKneeMaxDeg": ("Walk: knee's largest bend", "°"),
    "walkPelvisRiseMm": ("Walk: pelvis's rise and fall", "mm"),
    "walkSwayMm": ("Walk: pelvis's sway side to side", "mm"),
    "walkHandTravelMm": ("Walk: a hand's travel forward and back", "mm"),
    "walkHeadTiltDeg": ("Walk: the head's largest tilt from level", "°"),
    "walkAnkleMissMm": ("Walk: ankle's largest miss of its path", "mm"),
    "walkSeam": ("Walk: the loop's seam, its jolt against the clip's largest", "×"),
    "headTurnRange": ("Head turn: share of the range kept", "×"),
    "headTurnSeam": ("Head turn: the loop's seam, its jolt against the clip's largest", "×"),
    "fingerCurlDeg": ("Hands: the fingers' mean bend at rest in the clips", "°"),
    "fingerOutOfRange": ("Hands: finger joints bent outside their range", ""),
}
# what only a real fault fails, measured on the five bodies (anime, realistic, goblin, orc, alien): (measure, comparison, limit, why)
CHECKS = (
    ("walkStanceLiftMm", "<=", 2.0, "A planted foot stays down: its lowest sole point never leaves the floor while it stands."),
    ("walkSinkMm", "<=", 4.0, "No sole point goes through the floor (a heel or a ball rolling over its pad dips 1 to 3 mm)."),
    ("walkSlipMm", "<=", 4.0, "A sole point on the floor moves with the floor (the ball's pad rolls 1 to 3 mm a frame; a foot left "
                              "behind slides the walk's own speed, 35 to 50 mm a frame)."),
    ("walkAirFrames", "<=", 0, "A walk always has a foot down."),
    ("walkToeClearMm", ">=", 5.0, "The swing foot clears the floor."),
    ("walkCadenceLeg", ">=", 0.48, "gait.py TARGETS walk cadence 1.6 to 2.1 steps/s on its 0.92 m leg, made dimensionless."),
    ("walkCadenceLeg", "<=", 0.66, "gait.py TARGETS walk cadence 1.6 to 2.1 steps/s on its 0.92 m leg, made dimensionless."),
    ("walkKneeMaxDeg", "<=", 65.0, "gait.py TARGETS walk kneeMaxFlexion."),
    ("walkSwingPeakLeg", "<=", 0.16, "gait.py TARGETS walk swingPeakOverLeg."),
    ("walkAnkleMissMm", "<=", 1.0, "Every leg reaches its ankle's path."),
    ("walkSeam", "<=", 1.5, "The loop's last frame runs into its first like any other two."),
    ("idleSeam", "<=", 1.5, "The loop's last frame runs into its first like any other two."),
    ("headTurnSeam", "<=", 1.5, "The loop's last frame runs into its first like any other two."),
    ("idleMotionMm", ">=", 40.0, "The idle is alive (the frozen one moved 18 to 39 mm)."),
    ("idleFootDriftMm", "<=", 1.0, "The idle's feet stay planted."),
    ("idleAnkleMissMm", "<=", 1.0, "Every leg reaches its planted ankle."),
    ("fingerOutOfRange", "<=", 0, "No finger joint bends past its range."),
)


def check(comparison: str, limit: float, value: float) -> bool:
    """Whether a measure passes a CHECKS row."""
    return value <= limit if comparison == "<=" else value >= limit


@dataclass(frozen=True)
class Clip:
    name: str
    times: np.ndarray   # (K,) seconds from 0, the last key repeating the first
    deltas: np.ndarray  # (K, B, 3, 3) world-axis deltas per joint
    morphs: np.ndarray  # (K, A) shape weights
    offsets: np.ndarray = field(default=None)  # (K, 3) the root joint's world offset, metres (None: none)
    extras: dict = field(default_factory=dict)  # what a viewer reads beside the channels (the walk's `groundSpeed`, m/s)

    def root(self) -> np.ndarray:
        """The root offsets (K, 3), zeros when the clip has none."""
        return np.zeros((len(self.times), 3)) if self.offsets is None else self.offsets


def _swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation turning direction a onto direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(a @ b)
    v = np.cross(a, b)
    if c > 1 - 1e-12:
        return np.eye(3)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def deltas(j: Joints, accumulated: list[dict[int, np.ndarray]]) -> np.ndarray:
    """Per frame, the joints' world-axis deltas from the accumulated rotations given for some joints (others inherit)."""
    out = np.broadcast_to(np.eye(3), (len(accumulated), len(j.names), 3, 3)).copy()
    for k, given in enumerate(accumulated):
        g = np.zeros((len(j.names), 3, 3))
        for b, p in enumerate(j.parents):
            parent = g[p] if p >= 0 else np.eye(3)
            g[b] = given.get(b, parent)
            out[k, b] = parent.T @ g[b]
    return out


def posed(j: Joints, clip: Clip) -> np.ndarray:
    """Skinning matrices (K, B, 4, 4) of a clip, its root offsets included."""
    skin = pose(j, clip.deltas)
    skin[..., :3, 3] += clip.root()[:, None, :]
    return skin


def _ease(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _hermite(p0, p1, v0, v1, s):
    """A cubic Hermite curve at s in [0, 1] (v0, v1 already scaled to the span)."""
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * v0 + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * v1


def _pchip(xs, ys, x: float) -> float:
    """A monotone cubic (Fritsch-Carlson) through (xs, ys), flat at both ends, at x."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros(len(xs))
    for k in range(1, len(xs) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    k = int(np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2))
    t = (x - xs[k]) / h[k]
    return float(_hermite(ys[k], ys[k + 1], m[k] * h[k], m[k + 1] * h[k], t))


def _smooth_loop(x: np.ndarray, sigma: float) -> np.ndarray:
    """A looping series smoothed by a Gaussian of `sigma` samples."""
    if sigma <= 0:
        return x
    n = len(x)
    k = np.arange(n)
    d = np.minimum(k, n - k)
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return np.real(np.fft.ifft(np.fft.fft(x) * np.fft.fft(w / w.sum())))


def _lag(target: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """A looping series followed by a critically damped second-order lag of time constant tau, run to its steady loop."""
    x, v = float(target[0]), 0.0
    out = np.zeros(len(target))
    w = 1.0 / tau
    for _ in range(3):
        for k, t in enumerate(target):
            a = w * w * (t - x) - 2 * w * v
            v += a * dt
            x += v * dt
            out[k] = x
    return out


class _Body:
    """Joint lookups and the bind geometry the clips read."""

    def __init__(self, j: Joints):
        self.j = j
        self.heads = j.bind[:, :3, 3]
        self.names = set(j.names)
        self._hand: dict[str, dict] = {}

    def i(self, name: str) -> int:
        return self.j.index(name)

    def has(self, name: str) -> bool:
        return name in self.names

    def head(self, name: str) -> np.ndarray:
        return self.heads[self.i(name)]

    def arm_deg(self, side: str) -> float:
        """The upper arm's angle from hanging straight down at the bind pose."""
        d = self.head(f"lowerarm01.{side}") - self.head(f"upperarm01.{side}")
        return float(np.degrees(np.arccos(np.clip(-d[1] / np.linalg.norm(d), -1, 1))))

    def leg_lengths(self, side: str) -> tuple[float, float]:
        return (float(np.linalg.norm(self.head(f"lowerleg01.{side}") - self.head(f"upperleg01.{side}"))),
                float(np.linalg.norm(self.head(f"foot.{side}") - self.head(f"lowerleg01.{side}"))))

    def leg_length(self) -> float:
        return float(np.mean([sum(self.leg_lengths(s)) for s in "LR"]))

    def inherited(self, g: dict[int, np.ndarray], name: str) -> np.ndarray:
        """A joint's accumulated rotation: its own when given, else its nearest given ancestor's."""
        b = self.i(name)
        while b >= 0:
            if b in g:
                return g[b]
            b = int(self.j.parents[b])
        return np.eye(3)

    def posed_point(self, g: dict[int, np.ndarray], name: str, offset: np.ndarray | None = None) -> np.ndarray:
        """Where a joint's head goes under accumulated rotations and a root offset (forward kinematics over the heads)."""
        chain = []
        b = self.i(name)
        while b >= 0:
            chain.append(b)
            b = int(self.j.parents[b])
        chain.reverse()
        acc = np.eye(3)
        pos = self.heads[chain[0]].copy() + (0.0 if offset is None else offset)
        for a, b in zip(chain[:-1], chain[1:]):
            acc = g.get(a, acc)
            pos = pos + acc @ (self.heads[b] - self.heads[a])
        return pos

    def arm(self, g: dict[int, np.ndarray], side: str, lower_deg: float, swing_deg: float = 0.0, elbow_deg: float = 0.0,
            twist: float = 0.0, shrug_deg: float = 0.0, wrist_deg: float = 0.0) -> None:
        """Lowers an arm by `lower_deg` about the front axis (shared clavicle, shoulder, upper arm; the clavicles raised by
        `shrug_deg`), swings it forward by `swing_deg` about the side axis, bends the elbow forward by `elbow_deg`, turns the arm in
        by `twist` × TWIST_DEG along it (TWIST_SHARE) and bends the wrist toward the palm by `wrist_deg`; all on the chest's turn."""
        s = -1.0 if side == "L" else 1.0
        base = self.inherited(g, "spine01")
        g[self.i(f"clavicle.{side}")] = base @ rotation(Z, s * (CLAVICLE * lower_deg - shrug_deg))
        g[self.i(f"shoulder01.{side}")] = base @ rotation(Z, s * ((CLAVICLE + SHOULDER) * lower_deg - shrug_deg))
        upper_axis = self.head(f"lowerarm01.{side}") - self.head(f"upperarm01.{side}")
        fore_axis = self.head(f"wrist.{side}") - self.head(f"lowerarm01.{side}")
        turn = -s * twist * TWIST_DEG  # about the arm's own direction: the palm from forward toward the body
        tu, t1, t2 = (turn * share for share in TWIST_SHARE)
        upper = base @ rotation(X, -swing_deg) @ rotation(Z, s * lower_deg) @ rotation(upper_axis, tu)
        g[self.i(f"upperarm01.{side}")] = upper
        fore = upper @ rotation(Y, s * elbow_deg) @ rotation(fore_axis, t1)
        g[self.i(f"lowerarm01.{side}")] = fore
        if self.has(f"lowerarm02.{side}"):
            fore = fore @ rotation(fore_axis, t2)
            g[self.i(f"lowerarm02.{side}")] = fore
        h = self.hand_frame(side)
        g[self.i(f"wrist.{side}")] = fore @ rotation(h["flex"], wrist_deg)

    def hand_frame(self, side: str) -> dict:
        """The bind hand's palm normal (out of the palm) and its fingers' flexion axes, from the joints."""
        if side in self._hand:
            return self._hand[side]
        s = 1.0 if side == "L" else -1.0
        wrist = self.head(f"wrist.{side}")
        mid = self.head(f"finger3-1.{side}") - wrist
        across = self.head(f"finger2-1.{side}") - self.head(f"finger5-1.{side}")
        palm = s * np.cross(mid, across)
        palm /= np.linalg.norm(palm)
        fingers = {}
        for f in range(1, 6):
            chain = [f"finger{f}-{k}.{side}" for k in (1, 2, 3) if self.has(f"finger{f}-{k}.{side}")]
            if len(chain) < 2:
                continue
            d = self.head(chain[-1]) - self.head(chain[0])
            d /= np.linalg.norm(d)
            flex = np.cross(d, palm)  # turning the finger about it brings its tip toward the palm
            fingers[f] = {"chain": chain, "dir": d, "flex": flex / np.linalg.norm(flex)}
        out = {"palm": palm, "fingers": fingers, "flex": fingers[3]["flex"] if 3 in fingers else np.cross(mid, palm)}
        self._hand[side] = out
        return out

    def hand(self, g: dict[int, np.ndarray], side: str, curl: float = 1.0) -> None:
        """A relaxed hand on the wrist's turn: each finger curled by CURL_DEG × `curl`, drawn in toward the middle finger to
        SPLAY_KEEP of its bind spread, the thumb resting (THUMB_DEG × `curl`)."""
        h = self.hand_frame(side)
        wrist = self.inherited(g, f"wrist.{side}")
        middle = h["fingers"].get(3, {}).get("dir")
        for f, finger in h["fingers"].items():
            if f == 1:
                angles = [curl * a for a in THUMB_DEG]
                spread = np.eye(3)
            else:
                angles = [curl * a for a in CURL_DEG[f - 2]]
                d = finger["dir"] - (finger["dir"] @ h["palm"]) * h["palm"]
                m = middle - (middle @ h["palm"]) * h["palm"]
                spread = _swing(d, (1 - SPLAY_KEEP) * m / np.linalg.norm(m) + SPLAY_KEEP * d / np.linalg.norm(d))
            acc = wrist
            for k, name in enumerate(finger["chain"]):
                acc = acc @ (spread if k == 0 else np.eye(3)) @ rotation(finger["flex"], angles[k])
                g[self.i(name)] = acc

    def leg(self, g: dict[int, np.ndarray], side: str, ankle: np.ndarray, foot: np.ndarray, offset: np.ndarray | None = None) -> float:
        """Two-joint IK of a leg (knee forward) putting the ankle at `ankle`, as near as the leg reaches; the foot's world rotation
        `foot`. Returns how far the ankle stayed from its target (metres)."""
        hip0, knee0, ankle0 = (self.head(f"{b}.{side}") for b in ("upperleg01", "lowerleg01", "foot"))
        u1, u2 = knee0 - hip0, ankle0 - knee0
        l1, l2 = float(np.linalg.norm(u1)), float(np.linalg.norm(u2))
        hip = self.posed_point(g, f"upperleg01.{side}", offset)
        d = ankle - hip
        dist = float(np.linalg.norm(d))
        reach = min(max(dist, abs(l1 - l2) + 1e-6), (l1 + l2) * (1 - 1e-7))
        dn = d / max(dist, 1e-12)
        pole = Z - (Z @ dn) * dn
        pole /= np.linalg.norm(pole)
        cos_a = np.clip((l1 * l1 + reach * reach - l2 * l2) / (2 * l1 * reach), -1, 1)
        knee = hip + l1 * (cos_a * dn + np.sqrt(1 - cos_a * cos_a) * pole)
        end = hip + reach * dn
        thigh = _swing(u1, knee - hip)
        shin = _swing(u2, end - knee)
        g[self.i(f"upperleg01.{side}")] = thigh
        g[self.i(f"lowerleg01.{side}")] = shin
        g[self.i(f"foot.{side}")] = foot
        return float(np.linalg.norm(end - ankle))

    def reach(self, side: str, knee_deg: float) -> float:
        """Hip to ankle with the knee bent by knee_deg."""
        l1, l2 = self.leg_lengths(side)
        return float(np.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * np.cos(np.radians(knee_deg))))

    def look(self, g: dict[int, np.ndarray], yaw: float, pitch: float, roll: float = 0.0) -> None:
        """The head turned to `yaw` (° to the character's left), `pitch` (° down) and `roll`, shared down the neck (NECK_SHARE)
        on the chest's turn; a joint the body lacks gives its share to the next."""
        base = self.inherited(g, "neck01")
        done = 0.0
        for name, share in zip(("neck01", "neck02", "neck03", "head"), NECK_SHARE):
            done += share
            if self.has(name):
                g[self.i(name)] = base @ rotation(Y, done * yaw) @ rotation(X, done * pitch) @ rotation(Z, done * roll)

    def eyes(self, g: dict[int, np.ndarray], yaw: float, pitch: float) -> None:
        """Both eyes turned in the head by yaw (° to the character's left) and pitch (° down)."""
        head = self.inherited(g, "head")
        for side in "LR":
            if self.has(f"eye.{side}"):
                g[self.i(f"eye.{side}")] = head @ rotation(Y, yaw) @ rotation(X, pitch)


@dataclass
class _Foot:
    """A foot standing level on the floor: the bind foot turned about its ankle by `level` (its sole's heel and ball on one
    height) and set down so its lowest point is on the floor; its ankle, the heel's and the ball's pivots there, its toe joints,
    and the points the clips measure it by (the bind's sole points with their skinning; `shape`: the same points levelled)."""
    side: str
    ankle: np.ndarray
    heel: np.ndarray   # the heel's lowest point, on the floor
    ball: np.ndarray   # the toes' first joints' middle: the foot turns about it at heel off with the toes flat
    toes: list[int]
    points: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    level: np.ndarray  # the foot's world rotation standing level
    shape: np.ndarray
    pitch: float       # the levelling turn, ° heel down (+: the bind's ball stood higher than its heel)


def _feet(b: _Body, skin: tuple | None) -> tuple[dict[str, _Foot], float]:
    """Each foot's geometry and the floor (y): the skin's foot vertices when given (those held at least half by the foot and its
    toes; the floor the lowest of them, where the studio's floor is), else points at the heel, the ball and the toes' ends on
    y = 0. A bind sole standing tilted (a heel sunk, toes in the air) is levelled: turned about the ankle until the lowest heel
    point (behind the ankle) and the lowest ball point (within FOREFOOT_M behind the ball) are on one height, at most LEVEL_DEG."""
    j = b.j
    feet = {}
    held = {side: [k for k, n in enumerate(j.names) if n == f"foot.{side}" or (n.startswith("toe") and n.endswith(f".{side}"))]
            for side in "LR"}
    floor = 0.0
    if skin is not None:
        v, ids, w = skin
        rows = {side: np.where((w * np.isin(ids, held[side])).sum(axis=1) >= 0.5)[0] for side in "LR"}
        floor = float(min(v[rows[side], 1].min() for side in "LR"))
    for side in "LR":
        ankle = b.head(f"foot.{side}")
        toes = [b.i(n) for n in j.names if n.startswith("toe") and n.endswith(f"-1.{side}")]
        ball = np.mean([b.heads[t] for t in toes], axis=0) if toes else ankle + np.array([0.0, -0.6, 1.6]) * (ankle[1] - floor)
        if skin is not None:
            pts, pid, pw = v[rows[side]], ids[rows[side]], w[rows[side]]
            back = pts[pts[:, 2] < ankle[2]]
            fore = pts[(pts[:, 2] > ball[2] - FOREFOOT_M) & (pts[:, 2] < ball[2] + 0.01)]
            hl = back[np.argmin(back[:, 1])] if len(back) else pts[np.argmin(pts[:, 1])]
            bl = fore[np.argmin(fore[:, 1])] if len(fore) else ball
            pitch = float(np.clip(np.degrees(np.arctan2(bl[1] - hl[1], max(bl[2] - hl[2], 1e-3))), -LEVEL_DEG, LEVEL_DEG))
        else:
            tips = [k for k, n in enumerate(j.names) if n.startswith("toe") and n.endswith(f"-3.{side}")]
            heel = np.array([ankle[0], floor, ankle[2] - 0.45 * (ball[2] - ankle[2])])
            pts = np.array([heel, [ball[0], floor, ball[2]]] + [[b.heads[t][0], floor, b.heads[t][2]] for t in tips])
            pid = np.zeros((len(pts), 4), np.int64)
            pid[:, 0] = [b.i(f"foot.{side}")] * 2 + tips
            pw = np.zeros((len(pts), 4))
            pw[:, 0] = 1.0
            hl, pitch = heel, 0.0
        level = rotation(X, pitch)
        turned = (pts - ankle) @ level.T + ankle
        heel_l = (hl - ankle) @ level.T + ankle
        down = floor - min(float(heel_l[1]), float(turned[:, 1].min()))
        lift = np.array([0.0, down, 0.0])
        feet[side] = _Foot(side, ankle + lift, np.array([heel_l[0], floor, heel_l[2]]), (ball - ankle) @ level.T + ankle + lift,
                           toes, pts, pid, pw, level, turned + lift, pitch)
    return feet, floor


def arm_floor(b: _Body, skin: tuple | None) -> float:
    """The lowest arm angle from hanging (of ARMS) at which each hanging arm (upper arm and forearm; a hand may rest on the
    thigh), turned rigidly about its shoulder, keeps its inside ARM_CLEAR_M outside the body's outline (the widest body point at its height and depth, ARM_BAND_M bands): a front view's
    gap between arm and flank. Without the skin, the first of ARMS."""
    if skin is None:
        return ARMS[0]
    v, ids, w = skin
    j = b.j
    arm_joints = {side: [k for k, n in enumerate(j.names) if n.endswith(f".{side}") and n.startswith(
        ("upperarm", "lowerarm", "wrist", "finger", "metacarpal"))] for side in "LR"}
    every = arm_joints["L"] + arm_joints["R"] + [k for k, n in enumerate(j.names) if n.startswith(("clavicle", "shoulder"))]
    body = (w * np.isin(ids, every)).sum(axis=1) < 0.1
    worst = ARMS[0]
    for side in "LR":
        s = 1.0 if side == "L" else -1.0
        limb = [k for k in arm_joints[side] if j.names[k].startswith(("upperarm", "lowerarm"))]  # a hand may rest on the thigh
        arm = (w * np.isin(ids, limb)).sum(axis=1) >= 0.5
        pivot = b.head(f"upperarm01.{side}")
        reach = 0.5 * float(np.linalg.norm(b.head(f"lowerarm01.{side}") - pivot))
        mine = body & (s * v[:, 0] > 0)
        yb = np.floor(v[mine, 1] / ARM_BAND_M).astype(int)
        zb = np.floor(v[mine, 2] / ARM_BAND_M).astype(int)
        width: dict[tuple[int, int], float] = {}
        for a, c, x in zip(yb, zb, s * v[mine, 0]):
            width[(a, c)] = max(width.get((a, c), -1.0), x)
        found = ARMS[-1]
        for angle in ARMS:
            r = rotation(Z, -s * (b.arm_deg(side) - angle))
            p = (v[arm] - pivot) @ r.T + pivot
            p = p[np.linalg.norm(p - pivot, axis=1) > reach]  # from half the upper arm down: the armpit always meets the chest
            keys = zip(np.floor(p[:, 1] / ARM_BAND_M).astype(int), np.floor(p[:, 2] / ARM_BAND_M).astype(int))
            if all(s * x >= width.get(key, -1.0) + ARM_CLEAR_M for key, x in zip(keys, p[:, 0])):
                found = angle
                break
        worst = max(worst, found)
    return worst


def _times(count: int) -> np.ndarray:
    return np.arange(count + 1) / FPS


def _held(j: Joints, name: str, given: dict[int, np.ndarray], morphs: int) -> Clip:
    times = _times(FPS)
    return Clip(name, times, deltas(j, [given] * len(times)), np.zeros((len(times), morphs)), np.zeros((len(times), 3)))


def _blink(t: float, starts) -> float:
    w = 0.0
    for start in starts:
        u = (t - start) / BLINK_S
        if 0 <= u <= 0.4:
            w = max(w, float(np.sin(0.5 * np.pi * u / 0.4)))
        elif 0.4 < u <= 1:
            w = max(w, float(np.cos(0.5 * np.pi * (u - 0.4) / 0.6)))
    return w


def _look_shapes(weights: np.ndarray, k: int, shape: dict[str, int], yaw: float, pitch: float) -> None:
    """The eyeLook shapes that go with an eye turn in the head (the lids following it): yaw to the character's left, pitch down."""
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        out, inn = max(sign * yaw, 0.0) / EYE_DEG, max(-sign * yaw, 0.0) / EYE_DEG
        for name, value in ((f"eyeLookDown{side}", max(pitch, 0) / EYE_DEG), (f"eyeLookUp{side}", max(-pitch, 0) / EYE_DEG),
                            (f"eyeLookOut{side}", out), (f"eyeLookIn{side}", inn)):
            if name in shape:
                weights[k, shape[name]] = min(value, 1.0)


def _stand(b: _Body, feet: dict[str, _Foot], frames: list[dict], offsets: np.ndarray, knee_min: float) -> float:
    """Each frame's pelvis height (offsets[:, 1]) the most both legs reach their bind ankles with the knees bent at least
    knee_min, smoothed and held there; then the legs by IK. Returns the ankles' largest miss (metres)."""
    _pelvis_height(b, frames, offsets, [{s: feet[s].ankle for s in "LR"}] * len(frames), [dict.fromkeys("LR", knee_min)] * len(frames),
                   [dict.fromkeys("LR", knee_min)] * len(frames), 2.0)
    miss = 0.0
    for g, off in zip(frames, offsets):
        for side in "LR":
            miss = max(miss, b.leg(g, side, feet[side].ankle, feet[side].level, off))
            for t in feet[side].toes:
                g[t] = feet[side].level
    return miss


def _pelvis_height(b: _Body, frames, offsets, ankles, wanted, hard, sigma: float) -> None:
    """Sets offsets[:, 1]: per frame the highest pelvis at which each leg in `wanted` reaches its ankle with its knee bent by the
    wanted angle, smoothed over `sigma` frames, then never above what any leg in `hard` reaches with its knee at the hard angle."""
    n = len(frames)
    want = np.full(n, np.inf)
    cap = np.full(n, np.inf)
    for k in range(n):
        off = offsets[k].copy()
        off[1] = 0.0
        for side in "LR":
            hip = b.posed_point(frames[k], f"upperleg01.{side}", off)
            a = ankles[k][side]
            flat = (a[0] - hip[0]) ** 2 + (a[2] - hip[2]) ** 2
            for table, out in ((wanted, want), (hard, cap)):
                if side in table[k]:
                    r = b.reach(side, table[k][side])
                    out[k] = min(out[k], a[1] + np.sqrt(max(r * r - flat, 0.0)) - hip[1])
    have = np.isfinite(want)  # a frame with no leg loading (one in late stance, the other swinging): between its neighbours
    k = np.arange(n)
    want = np.interp(k, k[have], want[have], period=n) if have.any() else cap.copy()
    y = _smooth_loop(want, sigma)
    for _ in range(4):
        y = _smooth_loop(np.minimum(y, cap), sigma)
    offsets[:, 1] = np.minimum(y, cap)


def _idle(j: Joints, b: _Body, feet: dict[str, _Foot], shape: dict[str, int], A: int, relaxed: float, elbow: float) -> tuple[Clip, float]:
    n = int(round(IDLE_S * FPS))
    times = _times(n)
    leg = b.leg_length()
    w0 = 2 * np.pi / IDLE_S
    t = times[:n]
    weight = np.sin(w0 * t + 0.4) + 0.35 * np.sin(2 * w0 * t + 1.9)
    weight /= np.abs(weight).max()  # +1: on the left foot
    breath_phase = 3 * w0 * t + 0.5 * np.sin(w0 * t + 0.3)
    breath = (1 + 0.3 * np.sin(w0 * t + 1.1)) * 0.5 * (1 - np.cos(breath_phase))
    # the gaze: the eyes jump to each look, the head follows
    gaze = np.zeros((n, 2))
    for (start, yaw, pitch), (_, yaw0, pitch0) in zip(IDLE_LOOKS, (IDLE_LOOKS[-1],) + IDLE_LOOKS[:-1]):
        u = _ease((t - start) / SACCADE_S)[:, None]
        gaze = np.where((t >= start)[:, None], (1 - u) * np.array([yaw0, pitch0]) + u * np.array([yaw, pitch]), gaze)
    head = np.stack([_lag(HEAD_SHARE * gaze[:, a], 1 / FPS, HEAD_LAG_S) for a in range(2)], axis=1)
    roll = 1.5 * np.sin(w0 * t + 2.6) + 0.8 * np.sin(3 * w0 * t + 0.2)
    offsets = np.zeros((n, 3))
    offsets[:, 0] = IDLE_SHIFT_LEG * leg * weight
    frames = []
    weights = np.zeros((len(times), A))
    for k in range(n):
        g: dict[int, np.ndarray] = {}
        lst = IDLE_LIST_DEG * weight[k]
        g[b.i("root")] = rotation(Z, lst) @ rotation(Y, 2.0 * np.sin(w0 * t[k] + 2.2))
        g[b.i("spine05")] = rotation(Z, 0.6 * lst) @ rotation(X, 0.3 * BREATH_DEG * breath[k])
        g[b.i("spine04")] = rotation(Z, 0.2 * lst) @ rotation(X, 0.2 * BREATH_DEG * breath[k])
        g[b.i("spine03")] = rotation(Z, -0.15 * lst) @ rotation(X, -0.4 * BREATH_DEG * breath[k])
        g[b.i("spine02")] = rotation(Z, -0.25 * lst) @ rotation(X, -0.8 * BREATH_DEG * breath[k])
        g[b.i("spine01")] = rotation(Z, -0.3 * lst) @ rotation(X, -BREATH_DEG * breath[k])
        b.look(g, head[k, 0], head[k, 1], roll[k])
        eye = gaze[k] - head[k]
        b.eyes(g, eye[0], eye[1])
        _look_shapes(weights, k, shape, eye[0], eye[1])
        for side, phase in (("L", 0.0), ("R", 2.1)):
            sway = 1.2 * np.sin(w0 * t[k] + phase + 0.6) + 0.6 * breath[k]
            b.arm(g, side, b.arm_deg(side) - relaxed, sway - ARM_BACK_DEG, elbow, 1.0, SHRUG_DEG * breath[k],
                  3.0 * np.sin(2 * w0 * t[k] + phase))
            b.hand(g, side, 1.0 + 0.15 * np.sin(2 * w0 * t[k] + phase + 1.3) + 0.08 * np.sin(5 * w0 * t[k] + phase))
        frames.append(g)
        for name in ("eyeBlinkLeft", "eyeBlinkRight"):
            if name in shape:
                weights[k, shape[name]] = _blink(float(t[k]), IDLE_BLINKS_S)
    miss = _stand(b, feet, frames, offsets, KNEE_MIN_DEG)
    frames.append(frames[0])
    weights[-1] = weights[0]
    offsets = np.concatenate([offsets, offsets[:1]])
    return Clip("idle", times, deltas(j, frames), weights, offsets), miss


@dataclass
class _Gait:
    """The walk's numbers for a body: its leg, the step, the cadence (steps/s), the cycle's frames and the floor's speed."""
    leg: float
    step: float
    cadence: float
    frames: int
    speed: float
    share: float  # the step against the first stride's: the foot's turns scale with it

    @staticmethod
    def of(leg: float, step_share: float) -> "_Gait":
        cadence = CADENCE_HZ * np.sqrt(LEG_REF_M / leg)
        frames = max(int(round(2.0 / cadence * FPS)), 8)
        period = frames / FPS
        step = step_share * leg
        return _Gait(leg, step, 2.0 / period, frames, 2.0 * step / period, step_share / STRIDES[0])


def _foot_at(f: _Foot, gait: _Gait, phi: float, track: float) -> tuple[np.ndarray, float, bool]:
    """A foot's ankle, its pitch (° toes up) and whether its toes lie flat, at cycle phase phi (0: its heel strike) in stance;
    the floor carried back at the walk's speed, the ankle under the hip at MID_STANCE."""
    period = gait.frames / FPS
    shift = np.array([track, 0.0, gait.speed * period * (MID_STANCE - phi)])
    hs, to = HEEL_STRIKE_DEG * gait.share, TOE_OFF_DEG * gait.share
    if phi < FLAT:
        p = hs * (1 - _ease(phi / FLAT))
        pivot, flat = f.heel, False
    elif phi < HEEL_OFF:
        return f.ankle + shift, 0.0, False
    else:
        p = -to * _ease((phi - HEEL_OFF) / (STANCE - HEEL_OFF))
        pivot, flat = f.ball, True
    ankle = pivot + shift + rotation(X, -p) @ (f.ankle - pivot)
    # a heel or a ball is round, not a point: the foot is set down so its lowest point (the toes lying flat at heel off) is on
    # the floor, never through it nor over it
    toe = f.shape[:, 2] > f.ball[2]
    moved = (f.shape - f.ankle) @ rotation(X, -p).T + ankle
    if flat:
        moved[toe] = f.shape[toe] + (pivot + shift - f.ball)
    ankle[1] += f.ankle[1] - (f.ankle[1] - f.shape[:, 1].min()) - moved[:, 1].min()
    return ankle, float(p), flat


def _sole(f: _Foot, skin: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return lbs(f.points, f.ids, f.weights, skin) + offset


def _walk(j: Joints, b: _Body, feet: dict[str, _Foot], floor: float, A: int, relaxed: float, swing_deg: float, elbow: float,
          step_share: float) -> tuple[Clip, dict[str, float]]:
    leg = b.leg_length()
    gait = _Gait.of(leg, step_share)
    n = gait.frames
    period = n / FPS
    times = _times(n)
    phases = np.arange(n) / n
    plan = {}  # per side, per frame: ankle target, pitch, toes flat, toe bend, stance
    for side, lead in (("L", 0.0), ("R", 0.5)):
        f = feet[side]
        track = f.ankle[0] * (NARROW - 1.0)
        start, p0, _ = _foot_at(f, gait, STANCE - 1e-9, track)       # toe off
        end, p1, _ = _foot_at(f, gait, 0.0, track)                   # heel strike
        span = (1 - STANCE) * period
        v0 = np.array([0.0, 0.0, -SWING_BACK * gait.speed * span])    # the toes leave the floor as the shank swings forward
        v1 = np.array([0.0, 0.0, -gait.speed * span])                 # the heel comes down moving with the floor
        rows = []
        for phi in (phases + lead) % 1.0:
            if phi < STANCE:
                a, p, flat = _foot_at(f, gait, phi, track)
                rows.append((a, p, flat, 0.0, True, 0.0))
            else:
                s = (phi - STANCE) / (1 - STANCE)
                a = _hermite(start, end, v0, v1, s)
                a[1] = start[1]  # its height is set below
                # the ankle dorsiflexes fast after toe off (the foot level by about 40 % of the swing), then the toes rise for the heel
                u = min(s / SWING_LEVEL, 1.0)
                p = (p0 + (SWING_PITCH_DEG - p0) * (1 - (1 - u) ** 2)) if s < SWING_LEVEL else \
                    (SWING_PITCH_DEG + (p1 - SWING_PITCH_DEG) * _ease((s - SWING_LEVEL) / (1 - SWING_LEVEL)))
                bend = p0 * (1 - _ease(s / 0.3))  # the toes, flat at toe off, ease back into line with the foot
                rows.append((a, p, False, bend, False, s))
        plan[side] = rows
    # the swing's height: up to SWING_PEAK_LEG × leg early (the knee folding), down to the least that keeps the sole TOE_CLEAR_LEG
    # × leg over the floor in mid-swing, then down to the heel strike; a monotone spline through those, flat at both ends
    clear = TOE_CLEAR_LEG * leg
    for side in "LR":
        f = feet[side]
        rows = plan[side]
        swing = [k for k, r in enumerate(rows) if not r[4]]
        y0 = _foot_at(f, gait, STANCE - 1e-9, f.ankle[0] * (NARROW - 1.0))[0][1]
        y1 = _foot_at(f, gait, 0.0, f.ankle[0] * (NARROW - 1.0))[0][1]
        peak = max(f.ankle[1] + SWING_PEAK_LEG * leg, y0)
        mid = f.ankle[1] + clear
        for _ in range(4):
            low = np.inf
            for k in swing:
                a, p, flat, bend, stance, sw = rows[k]
                if not CLEAR_FROM <= sw <= CLEAR_TO:
                    continue
                y = _pchip(SWING_KEYS, (y0, peak, mid, y1), sw)
                local = f.shape - f.ankle
                toe = f.shape[:, 2] > f.ball[2]  # the toes turn about the ball by their bend
                local[toe] = (f.ball - f.ankle) + (f.shape[toe] - f.ball) @ rotation(X, bend).T
                low = min(low, float((local @ rotation(X, -p).T)[:, 1].min()) + y - floor)
            if not np.isfinite(low):
                break
            mid += clear - low
        plan[side] = [(np.array([a[0], _pchip(SWING_KEYS, (y0, peak, mid, y1), sw), a[2]]) if not stance else a, p, flat, bend, stance,
                       sw) for a, p, flat, bend, stance, sw in rows]
    # the trunk
    frames, offsets = [], np.zeros((n, 3))
    offsets[:, 0] = SWAY_LEG * leg * np.sin(2 * np.pi * (phases - 0.05))
    for k, phi in enumerate(phases):
        g: dict[int, np.ndarray] = {}
        yaw = -PELVIS_YAW_DEG * np.cos(2 * np.pi * phi)
        lst = LIST_DEG * np.sin(2 * np.pi * phi)
        tilt = 1.0 * np.cos(4 * np.pi * phi)
        g[b.i("root")] = rotation(Y, yaw) @ rotation(Z, lst) @ rotation(X, tilt)
        chest = CHEST_YAW_DEG * np.cos(2 * np.pi * phi)
        g[b.i("spine05")] = rotation(Y, 0.6 * yaw) @ rotation(Z, 0.6 * lst) @ rotation(X, 0.3 * LEAN_DEG)
        g[b.i("spine04")] = rotation(Y, 0.2 * yaw) @ rotation(Z, 0.2 * lst) @ rotation(X, 0.6 * LEAN_DEG)
        g[b.i("spine03")] = rotation(Y, 0.3 * chest) @ rotation(Z, -0.1 * lst) @ rotation(X, LEAN_DEG)
        g[b.i("spine02")] = rotation(Y, 0.7 * chest) @ rotation(X, LEAN_DEG)
        g[b.i("spine01")] = rotation(Y, chest) @ rotation(X, LEAN_DEG)
        frames.append(g)
    wanted, hard, ankles = [], [], []
    for k, phi in enumerate(phases):
        want, cap = {}, {}
        for side, lead in (("L", 0.0), ("R", 0.5)):
            q = (phi + lead) % 1.0
            cap[side] = KNEE_MIN_DEG
            if q < HEEL_OFF:
                want[side] = KNEE_MIN_DEG + (KNEE_LOAD_DEG - KNEE_MIN_DEG) * np.sin(np.pi * min(q / HEEL_OFF, 1.0))
        wanted.append(want)
        hard.append(cap)
        ankles.append({s: plan[s][k][0] for s in "LR"})
    _pelvis_height(b, frames, offsets, ankles, wanted, hard, PELVIS_SMOOTH * n)
    miss = 0.0
    for k, phi in enumerate(phases):
        g = frames[k]
        b.look(g, -HEAD_STEADY * CHEST_YAW_DEG * np.cos(2 * np.pi * phi), 0.0)  # the head steadier than the chest, leaning with it
        for side in "LR":
            a, p, flat, bend, stance, s = plan[side][k]
            foot = rotation(X, -p) @ feet[side].level
            miss = max(miss, b.leg(g, side, a, foot, offsets[k]))
            toe = feet[side].level if flat else foot @ rotation(X, bend)
            for t in feet[side].toes:
                g[t] = toe
        swing = swing_deg * -np.cos(2 * np.pi * (phi - ARM_LAG))
        for side, sign in (("L", 1.0), ("R", -1.0)):
            arm_swing = sign * swing - ARM_BACK_DEG
            give = elbow + (0.5 * max(arm_swing, 0.0) if elbow else 0.0)
            b.arm(g, side, b.arm_deg(side) - relaxed, arm_swing, give, 1.0, 0.0, 4.0 * np.sin(2 * np.pi * (phi - ARM_LAG - 0.1)) * sign)
            b.hand(g, side, 1.0 + 0.1 * sign * np.cos(2 * np.pi * (phi - ARM_LAG)))
    frames.append(frames[0])
    offsets = np.concatenate([offsets, offsets[:1]])
    clip = Clip("walk", times, deltas(j, frames), np.zeros((len(times), A)), offsets, {"groundSpeed": float(gait.speed)})
    return clip, {"gait": gait, "plan": plan, "miss": miss}


def _seam(points: np.ndarray) -> float:
    """A loop's seam (points (K, P, 3), the last key the first again): the jolt (second difference) across it against the
    largest anywhere else in the clip; 1 or less is a seam no frame can tell from the others."""
    loop = points[:-1]
    acc = np.linalg.norm(np.roll(loop, -1, axis=0) - 2 * loop + np.roll(loop, 1, axis=0), axis=2).max(axis=1)
    inner = float(acc[1:-1].max()) if len(acc) > 2 else 0.0  # the keys either side of the seam both feel a jump there
    return float(max(acc[0], acc[-1]) / max(inner, 1e-6))


def _heads(j: Joints, clip: Clip, skin: np.ndarray | None = None) -> np.ndarray:
    """Every joint's head per key (K, B, 3)."""
    s = posed(j, clip) if skin is None else skin
    return np.einsum("kbij,bj->kbi", s[..., :3, :3], j.bind[:, :3, 3]) + s[..., :3, 3]


def _walk_measures(j: Joints, b: _Body, feet: dict[str, _Foot], floor: float, clip: Clip, info: dict) -> dict[str, float]:
    gait, plan = info["gait"], info["plan"]
    n = gait.frames
    skin = posed(j, clip)
    heads = _heads(j, clip, skin)
    soles = {s: np.stack([_sole(feet[s], skin[k], 0.0) for k in range(n + 1)]) for s in "LR"}
    floor_step = np.array([0.0, 0.0, -gait.speed / FPS])
    lift = sink = slip = 0.0
    toe_clear, ankle_clear, peak, air = np.inf, np.inf, 0.0, 0
    for side in "LR":
        y = soles[side][..., 1] - floor
        ankle = heads[:, b.i(f"foot.{side}")]
        for k in range(n):
            stance = plan[side][k][4]
            s = plan[side][k][5]
            low = float(y[k].min())
            sink = max(sink, -low)
            if stance:
                lift = max(lift, low)
                nxt = (k + 1) % n
                if plan[side][nxt][4]:
                    on = (y[k] < CONTACT_M) & (y[nxt] < CONTACT_M)
                    if on.any():
                        moved = soles[side][nxt][on] - soles[side][k][on] - floor_step
                        slip = max(slip, float(np.linalg.norm(moved[:, [0, 2]], axis=1).max()))
            else:
                peak = max(peak, float(ankle[k, 1] - feet[side].ankle[1]))
                if CLEAR_FROM <= s <= CLEAR_TO:
                    toe_clear = min(toe_clear, low)
                if abs(s - 0.5) <= 0.1:
                    ankle_clear = min(ankle_clear, float(ankle[k, 1] - feet[side].ankle[1]))
    yl, yr = soles["L"][:n, :, 1].min(axis=1) - floor, soles["R"][:n, :, 1].min(axis=1) - floor
    air = int(((yl > CONTACT_M) & (yr > CONTACT_M)).sum())
    knee = 0.0
    for side in "LR":
        hip, kn, an = (heads[:, b.i(f"{x}.{side}")] for x in ("upperleg01", "lowerleg01", "foot"))
        u, v = hip - kn, an - kn
        cos = np.einsum("ki,ki->k", u, v) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
        knee = max(knee, float((180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))).max()))
    pelvis = heads[:, b.i("root")]
    hand = heads[:, b.i("wrist.L")]
    head_rot = skin[:, b.i("head"), :3, :3]
    up = head_rot[:, :, 1]
    tilt = float(np.degrees(np.arccos(np.clip(up[:, 1], -1, 1))).max())
    return {"walkLegM": gait.leg, "walkCadence": gait.cadence, "walkSpeed": gait.speed,
            "walkCadenceLeg": gait.cadence * np.sqrt(gait.leg / GRAVITY), "walkSpeedLeg": gait.speed / np.sqrt(GRAVITY * gait.leg),
            "walkStanceLiftMm": 1000 * lift, "walkSinkMm": 1000 * sink, "walkSlipMm": 1000 * slip, "walkAirFrames": float(air),
            "walkToeClearMm": 1000 * (0.0 if not np.isfinite(toe_clear) else toe_clear),
            "walkClearanceMm": 1000 * (0.0 if not np.isfinite(ankle_clear) else ankle_clear),
            "walkSwingPeakLeg": peak / gait.leg, "walkKneeMaxDeg": knee,
            "walkPelvisRiseMm": 1000 * float(np.ptp(pelvis[:, 1])), "walkSwayMm": 1000 * float(np.ptp(pelvis[:, 0])),
            "walkHandTravelMm": 1000 * float(np.ptp(hand[:, 2])), "walkHeadTiltDeg": tilt,
            "walkAnkleMissMm": 1000 * info["miss"], "walkSeam": _seam(heads)}


def _idle_measures(j: Joints, b: _Body, feet: dict[str, _Foot], floor: float, clip: Clip, skin_v: tuple | None) -> dict[str, float]:
    skin = posed(j, clip)
    heads = _heads(j, clip, skin)
    if skin_v is not None:
        v, ids, w = skin_v
        rows = np.arange(0, len(v), max(1, len(v) // 6000))
        pts = np.stack([lbs(v[rows], ids[rows], w[rows], s) for s in skin])
    else:
        pts = heads
    motion = float(np.linalg.norm(pts - pts[0], axis=2).max())
    drift = 0.0
    for side in "LR":
        soles = np.stack([_sole(feet[side], s, 0.0) for s in skin])
        on = soles[0][:, 1] - floor < CONTACT_M
        if on.any():
            drift = max(drift, float(np.linalg.norm(soles[:, on] - soles[0, on], axis=2).max()))
    head = skin[:, b.i("head"), :3, :3] @ Z
    turn = float(np.degrees(np.arccos(np.clip(head @ Z, -1, 1))).max())
    return {"idleMotionMm": 1000 * motion, "idleFootDriftMm": 1000 * drift, "idleHeadDeg": turn, "idleSeam": _seam(heads)}


def _fingers(j: Joints, clips: list[Clip]) -> dict[str, float]:
    """The fingers' bends in the clips that hold a relaxed hand: their mean bend and the joints outside their ranges."""
    bends, out = [], 0
    for clip in clips:
        for b, name in enumerate(j.names):
            if not name.startswith("finger"):
                continue
            d = clip.deltas[:, b]
            angle = np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            k = int(name.split("-")[1].split(".")[0])
            limit = THUMB_RANGE_DEG if name.startswith("finger1-") else FINGER_RANGE_DEG[k]
            out += int((angle > limit).any())
            if not name.startswith("finger1-") and k == 2:
                bends.append(float(angle.mean()))
    return {"fingerCurlDeg": float(np.mean(bends)) if bends else 0.0, "fingerOutOfRange": float(out)}


def _head_turn(j: Joints, b: _Body, feet: dict[str, _Foot], shape: dict[str, int], A: int, relaxed: float, elbow: float,
               scale: float) -> tuple[Clip, float]:
    total = sum(m[0] for m in HEAD_MOVES)
    n = int(round(total * FPS))
    times = _times(n)
    t = times[:n]
    keys = np.cumsum([0.0] + [m[0] for m in HEAD_MOVES])
    targets = [(0.0, 0.0)] + [(m[1], m[2]) for m in HEAD_MOVES]

    def head_at(time: np.ndarray) -> np.ndarray:
        out = np.zeros((len(time), 2))
        for a in range(len(HEAD_MOVES)):
            u = _ease((time - keys[a]) / HEAD_MOVES[a][0])[:, None]
            inside = ((time >= keys[a]) & (time < keys[a + 1]))[:, None]
            out = np.where(inside, (1 - u) * np.array(targets[a]) + u * np.array(targets[a + 1]), out)
        return out

    share = head_at(t)
    lead = head_at((t + EYE_LEAD_S) % total)
    to_deg = lambda s: np.stack([s[:, 0] * HEAD_YAW_DEG, np.where(s[:, 1] > 0, s[:, 1] * HEAD_DOWN_DEG, s[:, 1] * HEAD_UP_DEG)], axis=1)  # noqa: E731
    head = scale * to_deg(share)
    gaze = scale * to_deg(lead)
    frames, weights = [], np.zeros((len(times), A))
    offsets = np.zeros((n, 3))
    for k in range(n):
        g: dict[int, np.ndarray] = {}
        g[b.i("spine01")] = rotation(Y, 0.08 * head[k, 0])
        b.look(g, 0.92 * head[k, 0], head[k, 1])
        eye = np.clip(0.5 * (gaze[k] - head[k]), -20.0, 20.0)
        b.eyes(g, eye[0], eye[1])
        _look_shapes(weights, k, shape, eye[0], eye[1])
        for side in "LR":
            b.arm(g, side, b.arm_deg(side) - relaxed, -ARM_BACK_DEG, elbow, 1.0)
            b.hand(g, side)
        frames.append(g)
    miss = _stand(b, feet, frames, offsets, KNEE_MIN_DEG)
    frames.append(frames[0])
    offsets = np.concatenate([offsets, offsets[:1]])
    return Clip("head-turn", times, deltas(j, frames), weights, offsets), miss


def build(j: Joints, morph_names: list[str], folds: Callable[[np.ndarray], list[str]] | None = None,
          skin: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None, contact: bool = False) -> tuple[list[Clip], dict[str, float]]:
    """The clips and what they measure of themselves (LABELS; CHECKS the limits). `folds(deltas)` names the joints holding the
    triangles a clip's frames turn over where they can be seen (none: nothing); `skin` (the bind vertices, their four joints and
    weights) gives the feet and the floor, the arms' clearance and the idle's motion (without it, points on the joints).
    Idle takes the first arms (ARMS from the clearance, then the elbows) that fold nothing, walk backs its arms off while arm
    joints fold and shortens its step (STRIDES) while leg joints do, the head-turn narrows its range (HEAD_RANGES) while it folds;
    each keeps the last tried when nothing is left to try. `contact`: the judge also names the joints holding skin gone into
    the body past a press (the op's, on the skin as the file plays it), so the arms are tried from the first of ARMS, not from
    the front view's clearance (`arm_floor`, still measured): a straight arm turned rigidly about the shoulder reads a hand at
    the hip as through it, where the skinned arm rests against it."""
    b = _Body(j)
    A = len(morph_names)
    shape = {n: k for k, n in enumerate(morph_names)}
    feet, floor = _feet(b, skin)
    clips = [_held(j, "rest", {}, A)]

    pose_a: dict[int, np.ndarray] = {}
    for side in "LR":
        b.arm(pose_a, side, b.arm_deg(side) - APOSE_DEG)
    clips.append(_held(j, "a-pose", pose_a, A))

    lowest = arm_floor(b, skin)
    arms = ARMS if contact and folds is not None else (tuple(a for a in ARMS if a >= lowest) or ARMS[-1:])
    idle_steps = [(r, e) for r in arms for e in IDLE_ELBOWS]
    for relaxed, elbow in idle_steps:
        idle, miss = _idle(j, b, feet, shape, A, relaxed, elbow)
        if folds is None or not folds(idle.deltas):
            break
    clips.append(idle)
    idle_arm, idle_elbow = relaxed, elbow

    # walk: arms back off while arms fold, the step shortens while the hips fold
    arm_steps = [(r, s, e) for r in arms for s in SWINGS for e in WALK_ELBOWS]
    ai = si = 0
    while True:
        relaxed, swing, elbow = arm_steps[ai]
        walk, info = _walk(j, b, feet, floor, A, relaxed, swing, elbow, STRIDES[si])
        owners = folds(walk.deltas) if folds is not None else []
        if not owners:
            break
        legs = any(o == "root" or o.startswith(LEG_JOINTS) for o in owners)
        arms_fold = any(not (o == "root" or o.startswith(LEG_JOINTS)) for o in owners)
        if legs and si + 1 < len(STRIDES):
            si += 1  # the hips fold: a shorter step
        elif arms_fold and ai + 1 < len(arm_steps):
            ai += 1  # the shoulders fold: the arms further out, a smaller swing, straighter elbows
        else:
            break  # nothing left that answers the fold: the last tried is kept and the flips gate says so
    clips.append(walk)
    stride = STRIDES[si]

    # face
    each = int(round(FACE_EACH_S * FPS))
    times = _times(each * A)
    weights = np.zeros((len(times), A))
    frames = []
    looks = {"eyeLookUp": (X, -EYE_DEG, -EYE_DEG), "eyeLookDown": (X, EYE_DEG, EYE_DEG),
             "eyeLookIn": (Y, -EYE_DEG, EYE_DEG), "eyeLookOut": (Y, EYE_DEG, -EYE_DEG)}
    for k in range(len(times)):
        a, u = divmod(k, each)
        g = {}
        for side in "LR":
            b.hand(g, side)
        if a < A:
            w = float(np.sin(np.pi * u / (each - 1)) ** 2)  # 0 at both ends, 1 in the middle frame
            weights[k, a] = w
            name = morph_names[a]
            for prefix, (axis, left, right) in looks.items():
                if name.startswith(prefix):
                    side = "L" if name.endswith("Left") else "R"
                    g[b.i(f"eye.{side}")] = rotation(axis, w * (left if side == "L" else right))
        frames.append(g)
    clips.append(Clip("face", times, deltas(j, frames), weights, np.zeros((len(times), 3))))

    # head-turn: on the idle's arms; the range narrows while the neck folds
    for scale in HEAD_RANGES:
        turn, turn_miss = _head_turn(j, b, feet, shape, A, idle_arm, idle_elbow, scale)
        if folds is None or not folds(turn.deltas):
            break
    clips.append(turn)

    measures = {"floorMm": 1000 * floor, "armFloorDeg": float(lowest), "idleArmDeg": float(idle_arm), "idleElbowDeg": float(idle_elbow),
                "idleAnkleMissMm": 1000 * miss, "walkArmDeg": float(relaxed), "walkSwingDeg": float(swing),
                "walkElbowDeg": float(elbow), "walkStride": float(stride)}
    measures.update(_idle_measures(j, b, feet, floor, idle, skin))
    measures.update(_walk_measures(j, b, feet, floor, walk, info))
    measures["headTurnRange"] = float(scale)
    measures["headTurnSeam"] = _seam(_heads(j, turn))
    measures["idleAnkleMissMm"] = max(measures["idleAnkleMissMm"], 1000 * turn_miss)
    measures.update(_fingers(j, [idle, walk, turn]))
    return clips, measures


@dataclass(frozen=True)
class HairChains:
    """The hair's chains as the rig holds them: per chain its joints' indices in the rig (segment order, the first hanging from
    the head) and the hair.Chain (its joints at the bind pose). The spheres (their joints' indices, centres and radii at the bind
    pose) are the hair stage's, for the spring bones that were; `hair` no longer reads them."""
    joints: list[list[int]]
    chains: list
    sphere_joints: np.ndarray
    centres: np.ndarray
    radii: np.ndarray
    head: int


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(v.shape[:-1])
    return np.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], axis=-1).reshape(v.shape[:-1] + (3, 3))


def _swings(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """hair.swing for many pairs at once: the shortest rotations turning directions a (..., 3) onto directions b."""
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-20)
    c = (a * b).sum(axis=-1)
    k = _skew(np.cross(a, b))
    r = np.eye(3) + k + k @ k / np.maximum(1.0 + c, 1e-9)[..., None, None]
    back = c < -0.999999
    if back.any():
        ab = a[back]
        axis = np.cross(ab, np.where((np.abs(ab[:, 0]) < 0.9)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        r[back] = 2.0 * axis[:, :, None] * axis[:, None, :] - np.eye(3)
    return r


def _link_rotations(dirs: np.ndarray, rest: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Every link's world rotation from the bind pose: the shortest turn taking its bind direction, as its frame (`frames`, the
    rotation its place is carried by) turns it, onto its direction, taken on the frame, so no twist is added to the one the frame
    has: (..., C, N, 3, 3) from the directions `dirs` (..., C, N, 3)."""
    return _swings(np.einsum("...cnij,cnj->...cni", frames, rest), dirs) @ frames


def _carried_frames(p: "_Carried", skin_m: np.ndarray, head: int) -> np.ndarray:
    """The rotation every link is carried by at every key: the head's and the chest's in the shares of the link's joint (`follow`),
    made a rotation again (the nearest one): (K, C, N, 3, 3)."""
    w = p.follow[:, :p.length.shape[1]][None]
    blend = carried_matrix(skin_m[:, head][:, None, None], skin_m[:, p.chest][:, None, None], w)[..., :3, :3]
    u, _, vt = np.linalg.svd(blend)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    if flip.any():
        u[flip, :, -1] *= -1
        r = u @ vt
    return r


@dataclass
class _Carried:
    """What the carried hair holds over every clip: the chains padded to N links (C, N, ...), where each joint is carried (by the head
    or the chest), the cards by link, and the skin the hair must stay out of."""
    n: np.ndarray            # (C,) links a chain has
    joints: np.ndarray       # (C, N + 1, 3) the chains' points at the bind pose, the padding repeating the tip
    length: np.ndarray       # (C, N)
    rest: np.ndarray         # (C, N, 3) unit directions at the bind pose
    total: np.ndarray        # (C,) a chain's length
    chest: int               # the rig joint that carries the shoulder girdle
    follow: np.ndarray       # (C, N + 1) the share of a point carried by the chest: 0 above the head joint's height, 1 at the clavicles'
    lag: np.ndarray          # (C, N + 1) seconds of follow-through: 0 at the root, HAIR_LAG_S at the tip
    ids: np.ndarray          # (C, N) the rig joint of each link, -1 for the padding
    neighbours: np.ndarray   # (E, 2) chains whose cards touch
    side: np.ndarray         # (C, N + 1) which side of the body's middle a point rests on (-1, 0 near the middle, 1)
    cards: object            # sparse (candidate card vertices, rig joints): their skinning
    card_bind: np.ndarray    # (M, 3)
    card_link: np.ndarray    # (M,) the link (chain * N + link) that carries a candidate vertex, as its largest weight
    card_along: np.ndarray   # (M,) how far along that link the vertex lies, 0 to 1
    card_share: np.ndarray   # (M,) total weight on chain joints (true Jacobian scale for transition-zone vertices)
    skin: object             # sparse (skin vertices near the hair, rig joints)
    skin_bind: np.ndarray
    skin_normal: np.ndarray
    skin_home: np.ndarray    # (M,) the skin vertex nearest each candidate vertex at the bind pose (the side it rests on)
    skin_is_arm: np.ndarray  # (S,) True for arm/hand/shoulder skin vertices (moving limbs that must never be ignored via HAIR_PINCH_DOT)
    edges: np.ndarray        # (E, 2) card edges that can stretch, and their built lengths
    built: np.ndarray


def _neighbours(h: HairChains, cards) -> np.ndarray:
    """The pairs of chains whose cards touch: one card vertex follows joints of both (each with at least HAIR_PAIR_WEIGHT), or
    the two ends of one card edge follow joints of different chains."""
    ids, w = np.asarray(cards.joint_ids), np.asarray(cards.weights, np.float64)
    size = int(max(ids.max(), max(max(m) for m in h.joints if m))) + 1
    chain = np.full(size, -1, np.int64)
    for c, members in enumerate(h.joints):
        chain[members] = c
    of = np.where(chain[ids] >= 0, chain[ids], -1)  # (V, 4)
    a, b = [], []
    strong = (w >= HAIR_PAIR_WEIGHT) & (of >= 0)
    for i in range(ids.shape[1]):
        for k in range(i + 1, ids.shape[1]):
            both = strong[:, i] & strong[:, k]
            a.append(of[both, i])
            b.append(of[both, k])
    dominant = np.where(w.max(axis=1) > 0, np.take_along_axis(of, w.argmax(axis=1)[:, None], axis=1)[:, 0], -1)
    f = np.asarray(cards.faces, np.int64)
    for i, k in ((0, 1), (1, 2), (2, 0)):
        u, v = dominant[f[:, i]], dominant[f[:, k]]
        ok = (u >= 0) & (v >= 0)
        a.append(u[ok])
        b.append(v[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs = np.unique(np.stack([lo[lo != hi], hi[lo != hi]], axis=1), axis=0)
    return pairs.reshape(-1, 2)


def follow_run(j: Joints) -> tuple[float, float]:
    """The heights (bind pose) the carried hair's share runs between: all head at the head joint's and above (top), all chest at low
    (the clavicles') and below. One definition for the motion (`_prepare`) and the hair stage's fit
    (hair.follow_share)."""
    rest_y = lambda name: float(j.bind[j.index(name), 1, 3])
    return rest_y("head"), 0.5 * (rest_y("clavicle.L") + rest_y("clavicle.R")) + HAIR_CHEST_UP_M


def carried_matrix(head: np.ndarray, chest: np.ndarray, share: float | np.ndarray) -> np.ndarray:
    """The matrix that carries a point of the hair at `share` (0: head, 1: chest) of the chest's motion: the head's and the chest's
    skinning matrices (..., 4, 4) blended. A point carried by the shares of its height (`_carried_targets`) lies where this puts it;
    the hair stage sweeps the body in the frames of this matrix."""
    w = np.asarray(share, np.float64)[..., None, None]
    return (1.0 - w) * head + w * chest


def _prepare(j: Joints, h: HairChains, cards, skin: tuple | None) -> _Carried:
    """The carried hair's constants. A joint is carried by the head joint's motion and the chest's (the parent of the clavicles) in
    shares by its height at the bind pose: all head above the head joint, all chest from the clavicles' height down, smoothly between;
    the chains' roots are the head's always. Follow-through grows from none at the root to HAIR_LAG_S at the tip with the length."""
    from scipy.spatial import cKDTree
    import scipy.sparse as sp

    from anatomy.grow.rig import vertex_normals

    count = len(h.chains)
    n = np.array([len(m) for m in h.joints], np.int64)
    width = int(n.max()) if count else 0
    J = np.zeros((count, width + 1, 3))
    ids = np.full((count, width), -1, np.int64)
    for c, chain in enumerate(h.chains):
        pts = np.asarray(chain.joints, np.float64)
        J[c, :n[c] + 1] = pts
        J[c, n[c] + 1:] = pts[-1]
        ids[c, :n[c]] = h.joints[c]
    seg = np.diff(J, axis=1)
    length = np.linalg.norm(seg, axis=2)
    rest = np.where(length[..., None] > 0, seg / np.maximum(length, 1e-12)[..., None], [0.0, -1.0, 0.0])
    arc = np.concatenate([np.zeros((count, 1)), np.cumsum(length, axis=1)], axis=1)
    total = arc[:, -1].copy()
    top, low = follow_run(j)
    s = np.clip((top - J[..., 1]) / max(top - low, 1e-6), 0.0, 1.0)
    follow = s * s * (3.0 - 2.0 * s)
    follow[:, 0] = np.where(J[:, 0, 1] > low, 0.0, follow[:, 0])  # a root on the head rides it; one down at the shoulders (a lock hanging from nothing) the chest
    chest = int(j.parents[j.index("clavicle.L")])
    lag = HAIR_LAG_S * arc / np.maximum(total, 1e-12)[:, None]
    side = np.where(np.abs(J[..., 0]) < HAIR_MIDDLE_M, 0, np.sign(J[..., 0])).astype(np.int64)
    if cards is None or skin is None:
        none = np.zeros((0, 3))
        return _Carried(n, J, length, rest, total, chest, follow, lag, ids, np.zeros((0, 2), np.int64), side, None, none,
                        np.zeros(0, np.int64), np.zeros(0), np.zeros(0), None, none, none, np.zeros(0, np.int64), np.zeros(0, bool),
                        np.zeros((0, 2), np.int64), np.zeros(0))
    # the cards: include every vertex whose total weight on hair chain joints is at least 0.15 (assigning it to its dominant
    # chain link, so transition-zone hair near the neck and shoulders is never skipped by collision projection)
    cid, cw = np.asarray(cards.joint_ids), np.asarray(cards.weights, np.float64)
    link_of = np.full(int(max(cid.max(), ids.max())) + 1, -1, np.int64)
    for c in range(count):
        link_of[ids[c, :n[c]]] = c * width + np.arange(n[c])
    chain_links = link_of[cid]
    chain_w = np.where(chain_links >= 0, cw, 0.0)
    chain_sum = chain_w.sum(axis=1)
    best_slot = chain_w.argmax(axis=1)
    own = np.where(chain_sum >= 0.15, chain_links[np.arange(len(cid)), best_slot], -1)
    mine = np.flatnonzero(own >= 0)
    V = np.asarray(cards.vertices, np.float64)
    owner = own[mine]
    c_o, k_o = owner // width, owner % width
    along = np.clip(((V[mine] - J[c_o, k_o]) * rest[c_o, k_o]).sum(axis=1) / np.maximum(length[c_o, k_o], 1e-9), 0.0, 1.0)
    # Use the vertex's total weight on its OWN chain (not across other chains that may be head-rooted) for exact push scaling
    own_chain_w = np.where((chain_links[mine] >= 0) & ((chain_links[mine] // width) == c_o[:, None]), cw[mine], 0.0).sum(axis=1)
    share = np.maximum(own_chain_w, 0.15)
    B = len(j.names)
    card_w = sp.csr_matrix((cw[mine].reshape(-1), (np.repeat(np.arange(len(mine)), cid.shape[1]), cid[mine].reshape(-1))),
                           shape=(len(mine), B))
    # the skin the hair can reach: include everything within HAIR_REACH_M of the hair AT BIND PLUS all arm/hand/shoulder/upper-torso
    # skin so waving arms and raised hands (far from hair in T-pose) are always collision-checked during motions
    sv, sf, sids, sw = skin
    sv = np.asarray(sv, np.float64)
    sf = np.asarray(sf, np.int64)
    sids, sw = np.asarray(sids), np.asarray(sw, np.float64)
    normals = vertex_normals(sv, sf)
    arm_prefixes = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "shoulder", "clavicle")
    arm_joints = np.array([k for k, name in enumerate(j.names) if name.startswith(arm_prefixes)], np.int64)
    dom_joint = sids[np.arange(len(sids)), sw.argmax(axis=1)]
    is_arm_all = np.isin(dom_joint, arm_joints)
    near_mask = (cKDTree(V[mine]).query(sv)[0] <= HAIR_REACH_M) | is_arm_all
    near = np.flatnonzero(near_mask)
    skin_w = sp.csr_matrix((sw[near].reshape(-1), (np.repeat(np.arange(len(near)), sids.shape[1]), sids[near].reshape(-1))),
                           shape=(len(near), B))
    home = cKDTree(sv[near]).query(V[mine])[1]
    edges, built = _card_edges(cards)
    return _Carried(n, J, length, rest, total, chest, follow, lag, ids, _neighbours(h, cards), side, card_w, V[mine], owner,
                    along, share, skin_w, sv[near], normals[near], home, is_arm_all[near], edges, built)


def _carried_targets(p: _Carried, skin_m: np.ndarray, head: int) -> np.ndarray:
    """Where every joint of every chain is carried at every key: (K, C, N + 1, 3), the head's motion and the chest's in the shares
    `follow` says. At rest both are the identity and a joint is where it was built."""
    r = p.joints
    on_head = np.einsum("kij,cnj->kcni", skin_m[:, head, :3, :3], r) + skin_m[:, head, :3, 3][:, None, None]
    on_chest = np.einsum("kij,cnj->kcni", skin_m[:, p.chest, :3, :3], r) + skin_m[:, p.chest, :3, 3][:, None, None]
    return (1.0 - p.follow)[None, ..., None] * on_head + p.follow[None, ..., None] * on_chest


def _lagged(p: _Carried, q: np.ndarray, dt: float) -> np.ndarray:
    """The follow-through of every joint's carried place q (K, C, N + 1, 3): two equal exponential filters one after the other
    (a critically damped lag), each with half the joint's time constant, exact for the key step `dt`. The first key settled, the keys
    (but the last, which is the first again) run twice round and the second round kept: the clip loops, so its end is its start."""
    if np.all(q == q[:1]):
        return q
    pass_a = 1.0 - np.exp(-dt / np.maximum(0.5 * p.lag, 1e-9))
    pass_a = np.where(p.lag > 0, pass_a, 1.0)[..., None]
    first, second = q[0].copy(), q[0].copy()
    out = np.empty_like(q)
    for sweep in range(2):
        for k in range(len(q) - 1):  # the last key is the first again
            first += pass_a * (q[k] - first)
            second += pass_a * (first - second)
            if sweep == 1:
                out[k] = second
    out[-1] = out[0]
    return out


def _rebuild(p: _Carried, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The chains made from their targets (..., C, N + 1, 3) root outward with their links' own lengths: the root where it is
    carried, every joint on the way from the one before it to its target. Returns the points and the links' directions."""
    pts = np.empty_like(target)
    pts[..., 0, :] = target[..., 0, :]
    dirs = np.empty(target.shape[:-2] + (p.length.shape[1], 3))
    for k in range(p.length.shape[1]):
        v = target[..., k + 1, :] - pts[..., k, :]
        m = np.linalg.norm(v, axis=-1, keepdims=True)
        u = np.where(m > 1e-9, v / np.maximum(m, 1e-9), p.rest[:, k])
        dirs[..., k, :] = u
        pts[..., k + 1, :] = pts[..., k, :] + p.length[:, k, None] * u
    return pts, dirs


def _chain_matrices(p: _Carried, body: np.ndarray, pts: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """The rig's skinning matrices (B, 3, 4) for one key with the chains' joints set from `pts` and `rot`: bind to posed."""
    m = body[:, :3, :].copy()
    c, n = p.ids.shape
    live = p.ids >= 0
    pivot = p.joints[:, :n]
    m[p.ids[live], :, :3] = rot[live]
    m[p.ids[live], :, 3] = (pts[:, :n] - np.einsum("cnij,cnj->cni", rot, pivot))[live]
    return m


def _posed(weights, m: np.ndarray, bind: np.ndarray) -> np.ndarray:
    blended = np.asarray(weights @ m.reshape(len(m), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", blended[:, :, :3], bind) + blended[:, :, 3]


def _trouble(depth: np.ndarray) -> float:
    """How much under the skin the vertices are, past HAIR_DEEP_M: the sum of the squares of how deep."""
    return float(np.square(np.maximum(-depth - HAIR_DEEP_M, 0.0)).sum())


def _project(p: _Carried, target: np.ndarray, body: np.ndarray, frames: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """One key's chains made from the targets and put out of the posed skin. Every card vertex near the skin is looked at (the nearest
    vertex of the posed skin and its normal; if that is across the body from where the vertex lay at the bind pose, the bind pose's
    skin vertex), and those deeper under it than HAIR_DEEP_M are to come out to HAIR_LIFT_M outside. A vertex moves as its link's two
    ends do (the share by how far along the link it lies), so the displacements of the points of a chain that take the deep vertices
    out along their normals while the near ones stay out are solved at once (damped least squares, a chain at a time; the chain's root
    does not move); the chain is rebuilt from the displaced targets, root to tip, and looked at again: HAIR_SWEEPS times. The
    displacements are then shared with the neighbouring chains' joints (HAIR_NEIGHBOUR_SHARE, HAIR_NEIGHBOUR_PASSES times) and
    HAIR_LAST_SWEEPS more sweeps are made. Returns the points, the links' directions and rotations, the displacements, and how many
    vertices were still deeper than HAIR_DEEP_M."""
    from scipy.spatial import cKDTree

    c, n = p.length.shape
    width = n + 1
    body = body[:, :3, :]
    shift = np.zeros_like(target)
    skin_pos = _posed(p.skin, body, p.skin_bind)
    blended = np.asarray(p.skin @ body.reshape(len(body), 12)).reshape(-1, 3, 4)
    skin_normal = np.einsum("nij,nj->ni", blended[:, :, :3], p.skin_normal)
    skin_normal /= np.maximum(np.linalg.norm(skin_normal, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(skin_pos)

    def look(pts, dirs, rows=None):
        """Per watched card vertex its link's rotations, position, the skin vertex that is its floor and its depth under it."""
        rot = _link_rotations(dirs, p.rest, frames)
        m = _chain_matrices(p, body, pts, rot)
        at = _posed(p.cards if rows is None else p.cards[rows], m, p.card_bind if rows is None else p.card_bind[rows])
        near_d, near = tree.query(at, workers=-1)
        home = p.skin_home if rows is None else p.skin_home[rows]
        home_d = np.linalg.norm(at - skin_pos[home], axis=1)
        # Fall back to `home` when `near` is on the opposite side of the torso/neck/head,
        # but never ignore a colliding moving arm/hand/shoulder surface.
        across = ((skin_normal[near] * skin_normal[home]).sum(axis=1) < HAIR_PINCH_DOT) & (~p.skin_is_arm[near])
        use = np.where(across, home, near)
        return rot, use, ((at - skin_pos[use]) * skin_normal[use]).sum(axis=1)

    def solve(pts, dirs, watch, shift):
        """The displacements that take the watched vertices out of the skin; None where none is deep."""
        rot, use, depth = look(pts, dirs, watch)
        deep = depth < -HAIR_DEEP_M
        if not deep.any():
            return rot, 0, None
        act = np.flatnonzero(depth < HAIR_KEEP_M)  # the deep vertices and the ones near the skin, which must not go in
        link, f, sh = p.card_link[watch[act]], p.card_along[watch[act]], p.card_share[watch[act]]
        ch, k = link // n, link % n
        norm = skin_normal[use[act]]
        need = np.where(deep[act], -depth[act] + HAIR_LIFT_M, 0.0)
        w_row = np.where(deep[act], 3.0, 0.35)
        cols = np.stack([3 * k, 3 * k + 1, 3 * k + 2, 3 * (k + 1), 3 * (k + 1) + 1, 3 * (k + 1) + 2], axis=1)
        g = sh[:, None] * np.concatenate([(1.0 - f)[:, None] * norm, f[:, None] * norm], axis=1)
        lhs = np.zeros((c, 3 * width, 3 * width))
        rhs = np.zeros((c, 3 * width))
        np.add.at(lhs, (ch[:, None, None], cols[:, :, None], cols[:, None, :]), w_row[:, None, None] * g[:, :, None] * g[:, None, :])
        np.add.at(rhs, (ch[:, None], cols), (w_row * need)[:, None] * g)
        step = np.zeros((c, width, 3))
        for chain in np.unique(ch):
            a = lhs[chain] + HAIR_LSQ_DAMP * np.eye(3 * width)
            a[:3, :3] += 1e6 * np.eye(3)  # the root is the head's
            step[chain] = np.linalg.solve(a, rhs[chain]).reshape(width, 3)
        size = np.linalg.norm(step, axis=2, keepdims=True)
        return rot, int(deep.sum()), step * np.minimum(1.0, HAIR_PUSH_MAX_M / np.maximum(size, 1e-12))

    pts, dirs = _rebuild(p, target)
    rot, use, depth = look(pts, dirs)
    watch = np.flatnonzero(depth < HAIR_WATCH_M)  # the vertices that can come out deeper than that under a few small displacements
    def sweeps(count: int) -> None:
        nonlocal pts, dirs, rot
        for _ in range(count):
            rot, deeper, step = solve(pts, dirs, watch, shift)
            if step is None:
                return
            worst = _trouble(look(pts, dirs, watch)[2])
            for share in HAIR_STEP_SHARES:  # the longest step that leaves the vertices no worse off than they were
                trial_pts, trial_dirs = _rebuild(p, target + shift + share * step)
                if _trouble(look(trial_pts, trial_dirs, watch)[2]) < worst:
                    shift[...] += share * step
                    pts, dirs = trial_pts, trial_dirs
                    break
            else:
                return

    def share_out() -> None:
        nonlocal pts, dirs
        if len(p.neighbours):  # the displacements shared with the neighbouring chains (whether the sweeps ran out or stopped: a chain the
            for _ in range(HAIR_NEIGHBOUR_PASSES):  # body pushed 60 mm beside one it did not push stretched the cards between them 13 times)
                mean, seen = np.zeros_like(shift), np.zeros(c)
                for a, b in p.neighbours:
                    mean[a] += shift[b]
                    mean[b] += shift[a]
                    seen[a] += 1
                    seen[b] += 1
                have = seen > 0
                mean[have] /= seen[have][:, None, None]
                shift[have] = (1.0 - HAIR_NEIGHBOUR_SHARE) * shift[have] + HAIR_NEIGHBOUR_SHARE * mean[have]
            pts, dirs = _rebuild(p, target + shift)

    sweeps(HAIR_SWEEPS)
    share_out()
    sweeps(HAIR_LAST_SWEEPS)
    for _ in range(HAIR_FINAL_SHARES):
        share_out()
    # Final collision lock sweeps after smoothing so neighbour sharing never pulls hair back inside the body or arms
    sweeps(HAIR_LAST_SWEEPS)
    rot, use, depth = look(pts, dirs, watch)
    return pts, dirs, rot, shift, int((depth < -HAIR_DEEP_M).sum())


def _card_edges(cards) -> tuple[np.ndarray, np.ndarray]:
    """The card edges that can stretch (an end that follows more than one joint, or the two ends following different ones) at
    least HAIR_EDGE_MIN_M long as built, and their built lengths."""
    ids, w = np.asarray(cards.joint_ids), np.asarray(cards.weights, np.float64)
    f = np.asarray(cards.faces, np.int64)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    V = np.asarray(cards.vertices, np.float64)
    built = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    single = w.max(axis=1) > 0.999
    one = ids[np.arange(len(ids)), w.argmax(axis=1)]
    rigid = single[e[:, 0]] & single[e[:, 1]] & (one[e[:, 0]] == one[e[:, 1]])
    keep = ~rigid & (built >= HAIR_EDGE_MIN_M)
    return e[keep], built[keep]


def _stretch(j: Joints, clip: Clip, cards, edges: np.ndarray, built: np.ndarray) -> float:
    """The longest a card edge gets in a clip, as a multiple of its built length (HAIR_LOOKED keys, evenly spread)."""
    keys = np.unique(np.linspace(0, len(clip.times) - 1, min(len(clip.times), HAIR_LOOKED)).round().astype(int))
    skin_m = pose(j, clip.deltas[keys])
    skin_m[..., :3, 3] += clip.root()[keys][:, None, :]
    ids, w = np.asarray(cards.joint_ids), np.asarray(cards.weights, np.float64)
    worst = 1.0
    for m in skin_m:
        v = lbs(np.asarray(cards.vertices, np.float64), ids, w, m)
        worst = max(worst, float((np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1) / built).max()))
    return worst


def hair(clips: list[Clip], j: Joints, h: HairChains, cards=None, skin: tuple | None = None
         ) -> tuple[list[Clip], dict[str, dict[str, float]]]:
    """The clips with the hair chains' rotations baked in (module docstring, Hair), and per clip what the hair did: `tipMm` the
    farthest a chain's tip went from where riding the head alone would put it, `targetMm` the farthest any joint the body did not push
    lies from its carried, lagged place, `pushedShare` the share of joints (over the keys) the body pushed more than HAIR_PUSHED_M
    and `pushMm` the most, `riseMm` the most any joint is above its chain's root, `crossMm` the most any joint is across the body's
    middle from the side it was built on, `stretch` the longest a card edge got as a multiple of its built length, `deepLeft` the
    most card vertices still deeper under the skin than HAIR_DEEP_M at a key, `loopDeg` the largest turn of a chain joint between the
    last key and the first (the loop's seam). `cards` (the hair's G.SkinMesh) and `skin` (vertices, triangles, joint ids, weights: the
    skin the cards must stay out of) are needed to put the hair out of the body; without them it is carried and lagged only."""
    from anatomy.grow import hair as H

    if not h.chains:
        return clips, {}
    p = _prepare(j, h, cards, skin)
    out, measured = [], {}
    for clip in clips:
        K = len(clip.times)
        skin_m = posed(j, clip)  # (K, B, 4, 4), the root's offset in it
        q = _carried_targets(p, skin_m, h.head)
        lagged = _lagged(p, q, 1.0 / FPS)
        frames = _carried_frames(p, skin_m, h.head)
        still = bool(np.all(skin_m == skin_m[:1]))  # a clip that holds every joint: one key tells, the rest repeat
        at_rest = still and bool(np.allclose(skin_m[0], np.eye(4), atol=1e-12))  # the bind pose itself
        count = 1 if still else K
        c, n = p.length.shape
        rots, pts, shifts, left = np.empty((count, c, n, 3, 3)), np.empty((count, c, n + 1, 3)), np.zeros((count, c, n + 1, 3)), 0
        for k in range(count):
            if at_rest or p.cards is None:  # nothing to put out of anything: the chains as they are carried
                pts[k], dirs = _rebuild(p, lagged[k])
                rots[k] = _link_rotations(dirs, p.rest, frames[k])
            else:
                pts[k], dirs, rots[k], shifts[k], deeper = _project(p, lagged[k], skin_m[k], frames[k])
                left = max(left, deeper)
        if still:
            rots, pts, shifts = np.repeat(rots, K, axis=0), np.repeat(pts, K, axis=0), np.repeat(shifts, K, axis=0)
        deltas = clip.deltas.copy()
        g_head = skin_m[:, h.head, :3, :3]
        tip, loop = 0.0, 0.0
        for ch, (chain, ids) in enumerate(zip(h.chains, h.joints)):
            m = len(ids)
            r = rots[:, ch, :m]
            for k, joint in enumerate(ids):
                parent = g_head if k == 0 else r[:, k - 1]
                deltas[:, joint] = np.einsum("kji,kjl->kil", parent, r[:, k])
            cos = (np.einsum("kij,kij->k", r[-1], r[0]) - 1.0) / 2.0  # per joint: the turn between the last key and the first
            loop = max(loop, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max()))
            rigid = np.einsum("kij,j->ki", skin_m[:, h.head, :3, :3], np.asarray(chain.joints, np.float64)[-1]) + skin_m[:, h.head, :3, 3]
            tip = max(tip, 1000.0 * float(np.linalg.norm(pts[:, ch, m] - rigid, axis=1).max()))
        live = np.arange(n + 1)[None, :] <= p.n[:, None]  # (C, N + 1) the chains' own joints
        moved = np.linalg.norm(shifts, axis=3)
        pushed = (moved > HAIR_PUSHED_M) & live
        off = np.where(live & ~pushed, np.linalg.norm(pts - lagged[:K] if not still else pts - lagged[:1], axis=3), 0.0)
        rise = np.where(live, pts[..., 1] - pts[..., :1, 1], 0.0)
        chest = skin_m[:, p.chest]
        lateral = np.einsum("kji,kcnj->kcni", chest[:, :3, :3], pts - chest[:, None, None, :3, 3])[..., 0]  # x in the chest's own frame
        cross = np.where(live & (p.side != 0), -p.side[None] * lateral, 0.0)
        baked = Clip(clip.name, clip.times, deltas, clip.morphs, clip.offsets, clip.extras)
        out.append(baked)
        measured[clip.name] = {
            "tipMm": tip, "targetMm": 1000.0 * float(off.max()), "pushedShare": float(pushed.sum() / max(live.sum() * len(pushed), 1)),
            "pushMm": 1000.0 * float(moved.max()), "riseMm": 1000.0 * float(max(rise.max(), 0.0)),
            "crossMm": 1000.0 * float(max(cross.max(), 0.0)), "deepLeft": float(left), "loopDeg": loop,
            "stretch": _stretch(j, baked, cards, p.edges, p.built) if p.cards is not None and len(p.edges) else 1.0}
    return out, measured
