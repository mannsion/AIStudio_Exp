"""grow_motion: a motion model's motion carried onto the rigged character (anatomy/grow/motion.py, docs/grow.md, Rig), on the CPU.

Inputs (flat names): `character.glb` (the rig stage's), `curves.json` (the motion model's: each of the 52 Mixamo joints' local rotation
per frame and the hips' place; Kimodo's and FlowHMR's), optionally `rig.glb` (the engines' rig `grow_motion_rig` made: the motion must
have been made on this character's) and the hair: `hair.cards.glb` with `hair.rig.json` (both or neither, the ones the rig was made
with; without them the character has no hair to move).

Params: `words` (what the character does, plain text: names the clip), `source` (`words`: Kimodo, `video`: FlowHMR on a video, `video-model`: FlowHMR on the film MiniMax H3 made; said in the clip's
extras), `seconds` (the length asked for, which the clip's length is checked against), `loop` (the motion is one seamless cycle: its
last key repeats its first, and the seam is checked), `inPlace` (a loop that stays where it is: its feet are held round the cycle),
`name` (the clip's name when the words do not say it), `seed` (the one the motion model was run with: recorded in `motion.json` and the clip's extras, which
are the same for the same words, length, loop and seed: nothing here draws a random number or reads the clock into the clip).

1. The take: the engine's rotations down the Mixamo hierarchy (the rig's rest rotations are the identity, so a joint's world rotation
   is its turn from the bind pose); resampled to 30 frames a second.
2. The feet: planted on this character's own soles (motion.plant): the skin on the floor held where it touched, the lowest sole point
   on the bind's floor, by two-bone IK with the pelvis lowered where a leg would stretch.
3. The carry (motion.carried: deform.spread_twist): the engines' joints' rotations onto the carrier's, rotation by rotation, the joints with
   no partner sharing their neighbours' turn, the limbs' twist shared along their segments; the eyes and the face left at rest.
4. The clip: world-axis deltas and the root's offset like the rig's own clips, the correctives keyed from the joint angles (when the rig
   has them), the hair's spring bones simulated against the body by clips.hair (a motion that does not loop is run with a second of
   stillness before it and half a second after it, so the hair starts settled); the file is `character.glb` with the clip added.
5. The proof, measured and never judged: the file read back and checked as the rig's is (every key against the rig's own skinning), the
   feet's slide, the soles' height against the floor, the skin through the skin, the hair through the body, the joints in their ranges,
   the loop's seam, no frame with a non-finite or flipped rotation, the clip's length against what was asked.

Outputs: `character.glb` (the rig's, the clip added to its clips), `motion.json` (what was made and from what), `motion.metrics.json`
({metrics, gates}) and `look.png` (eight frames of the clip from the front above the same from the side). Result {clip, frames, fps,
seconds, missed}.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_motion"
PARAMS = ("words", "source", "seconds", "loop", "inPlace", "name", "seed")
MAX_MB = 45.0
FILE_ERROR_MM = 0.05     # the file's skinning against the rig's own (float32 storage), as grow_rig holds it
KEYS = 40                # keys of the clip the file's skin, the hair and the skin's crossings are looked at in (evenly spread, first and last among them)
HAIR_DEEP_MM = 5.0       # grow_rig's rule: a hair vertex this far inside the posed skin has gone through it
HAIR_THROUGH = 0         # hair vertices allowed deeper than that at any key looked at
LEAD_S, TAIL_S = 1.0, 0.5  # stillness the hair's simulation is given before and after a motion that does not loop
SLIDE_MM = 20.0          # the skin on the floor travels at most this far while a foot is down (a stretch of one step: about a second)
SOLE_MM = 6.0            # a foot that is down has its lowest point on the floor within this
BELOW_MM = 6.0           # no sole point goes this far under the floor at any frame
CROSS_MM = 15.0          # skin that has gone into other skin is this deep at most (a hand resting on the hip presses a few millimetres)
FILM_PUSH_M = 0.04        # with a film's points holding the hands, the contact pass moves a wrist this far at most (the points are read to a few centimetres)
FILM_WRIST_CM = 4.0       # a wrist stands this far from the film's point at most (the points are read to a few centimetres)
LIFT_MAX_M = 0.03        # the pelvis path of a film is raised this much at most to the character's standing height
TRUNK_DEG = 3.0          # the carried trunk leans this far from the motion model's skeleton at most
REACH_CM = 3.0           # the raised hand stands this far from the model's, over the head, at most
RANGE_DEG = 5.0          # a joint is out of its range this far past the plan's limit
SEAM = 1.5               # a loop's last frame runs into its first like any other two (clips: the rig's own seam limit)
STEP_DEG = 90.0          # a joint turns less than this in one frame; more is a flip
LENGTH_ERROR = 0.5       # the clip's length is within this share of what was asked (a model may trim the stillness at its ends)


def _metric(rows, id_, label, value, unit, group):
    rows.append({"id": id_, "label": label, "value": None if value is None or (isinstance(value, float) and not np.isfinite(value)) else
                 (round(float(value), 4) if isinstance(value, float) else value), "unit": unit, "group": group})


def _gate(rows, id_, label, ok, value, limit, unit, comparison, hint):
    rows.append({"id": id_, "label": label, "ok": bool(ok), "value": None if value is None or not np.isfinite(value) else round(float(value), 4),
                 "limit": limit, "unit": unit, "comparison": comparison, "hint": hint})


def params(raw: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(raw) - set(PARAMS))
    if unknown:
        raise ValueError(f"grow_motion has no param {', '.join(unknown)}; its params are {', '.join(PARAMS)}.")
    words = raw.get("words", "")
    if not isinstance(words, str) or len(words) > 2000:
        raise ValueError("words must be text of at most 2000 characters.")
    source = raw.get("source", "words")
    if source not in ("words", "video", "video-model"):
        raise ValueError("source must be words, video or video-model.")
    seconds = raw.get("seconds")
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0.5 <= float(seconds) <= 60):
        raise ValueError("seconds must be a number from 0.5 to 60.")
    for flag in ("loop", "inPlace"):
        if not isinstance(raw.get(flag, False), bool):
            raise ValueError(f"{flag} must be true or false.")
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32):
        raise ValueError("seed must be a whole number from 0 to 4294967295.")
    name = raw.get("name", "")
    if not isinstance(name, str) or len(name) > 200:
        raise ValueError("name must be text.")
    return {"words": words.strip(), "source": source, "seconds": None if seconds is None else float(seconds), "loop": raw.get("loop", False),
            "inPlace": raw.get("inPlace", True), "name": name.strip(), "seed": seed}


def run(job: Job) -> dict[str, Any]:
    from anatomy.grow import clips as C, deform as D, film as F, hair as H, motion as M, rig as R, rig_glb as G
    from anatomy.ops import grow_rig

    started = time.monotonic()
    feed = Feed(job)
    p = params(job.params)
    metrics: list[dict] = []
    gates: list[dict] = []

    job.progress("Reading the inputs", 0, 1)
    loaded = G.read(job.input("character.glb"))
    body = M.body_of(loaded)
    if "rig.glb" in job.inputs:
        M.check_engine_rig(job.input("rig.glb"), body)
        feed.log("rig.glb is this character's engine rig: the motion was made on it.")
    else:
        feed.log("No rig.glb given: the motion is taken to have been made on the engine rig this character gives.")
    curves = json.loads(job.input("curves.json").read_text())
    take = M.resampled(M.read_take(curves))
    name = M.clip_name(p["name"] or p["words"], set(loaded.clips))
    p["inPlace"] = bool(p["loop"] and p["inPlace"])  # only a cycle can be held in place: any other motion keeps the travel the model gave it
    cyclic = p["inPlace"]
    feed.log(f"The take: {take.frames} frames at {M.FPS} a second ({take.frames / M.FPS:.2f} s), {len(take.names)} of 52 joints driven"
             + (f" (not driven, at rest: {', '.join(sorted(set(M.ORDER) - set(take.names))[:6])})" if len(take.names) < 52 else "") + f"; the clip is named {name}.")
    hair = grow_rig.read_hair(job)
    h = cards = None
    if hair is not None:
        wear, doc = hair
        base = R.Joints(names=body.joints.names[:body.carrier], parents=body.joints.parents[:body.carrier], bind=body.joints.bind[:body.carrier])
        extended, cards, h = grow_rig.hair_rig(base, wear, doc)
        if tuple(extended.names) != tuple(body.joints.names):
            raise ValueError("The hair given is not the hair in character.glb (its joints differ): give the files the rig was made with.")
        feed.log(f"Hair: {len(h.chains)} chains with {len(body.hair_joints)} joints to simulate against the motion.")
    elif body.hair_joints:
        raise ValueError("character.glb has hair joints but hair.cards.glb and hair.rig.json were not given: they are needed to move the hair.")
    else:
        feed.log("The character has no hair.")
    job.progress("Reading the inputs", 1, 1)

    # the feet, then the carry
    job.progress("Planting the feet", 0, 1)
    world = M.engine_world(take)
    gave = world
    offset = (curves.get("stance") or {}).get("trunkOffsetDeg") if isinstance(curves, dict) else None
    if isinstance(offset, (int, float)) and not isinstance(offset, bool) and np.isfinite(offset):
        world = M.trunk_offset_removed(body, world, float(offset))
        feed.log(f"The engine measured its retarget's trunk lean {offset:+.1f}° off its own skeleton's (the spine's segments are this character's lengths): the upper body is turned back by it.")
    else:
        offset = None
        feed.log("The engine wrote no stance offset (an older engine): the trunk stays as its retarget left it.")
    turned: dict[str, float] = {}
    if p["source"] == "video-model":  # a film made from the reference picture: its pose is known, so the model's bias in reading the stance is measurable
        world, turned = M.stance_taken_out(world, M.reference_stance(loaded, body))
        feed.log("The film starts from the reference picture, so the stance the model read is set to the reference pose's on average (the motion about it kept): "
                 + ", ".join(f"{n} {d:.0f}°" for n, d in turned.items()) + " turned; the arms hang from the chest and turn with it.")
    root = body.head("root")
    offsets = take.hips - root
    lifted = 0.0
    film = None
    if "film.json" in job.inputs and p["source"] == "video-model":
        film = F.Film(json.loads(job.input("film.json").read_text()))
        feed.log(f"The film's body points: {len(film.times)} frames of {film.width:.0f}×{film.height:.0f} at {film.fps:g} a second, {sorted({n for n in film.xy if film.weight(n).any()})[:6]}… "
                 "the carried motion is fitted to them after the feet are planted.")
    elif p["source"] == "video-model":
        feed.log("No film.json: the film's body points were not read, the motion is carried as the motion reader made it.")
    if p["source"] == "video-model":
        # a motion reader bends the knees of a woman standing straight (FlowHMR: about 20° for the whole clip, its foot lock clamping the reach at
        # 98.5% of the leg) and so holds the pelvis below the character's standing height; the film is of a standing figure, so the pelvis path is
        # raised by what its highest stretch (the 95th percentile) lacks of that height, at most LIFT_MAX_M, and the legs stand as long as they are (the film's points then only ever lift it further, film.py)
        lifted = float(np.clip(root[1] - np.percentile(take.hips[:, 1], 95), 0.0, LIFT_MAX_M))
        offsets[:, 1] += lifted
        feed.log(f"The pelvis path is raised {1000 * lifted:.0f} mm: the motion reader's pelvis stands that far under the character's standing height at its highest.")
    plant = M.plant(body, world, offsets, cyclic)
    feed.log("Feet planted on the character's soles: down for " + ", ".join(f"{plant['frames'][s]} frames ({'left' if s == 'L' else 'right'})" for s in 'LR')
             + f"; the skin on the floor slid {1000 * max(plant['before'].values()):.0f} mm in the worst stretch before; the ankle was moved up to "
               f"{plant['movedMm']:.0f} mm, the pelvis lowered up to {plant['pelvisLoweredMm']:.0f} mm.")
    job.progress("Planting the feet", 1, 1)
    reached = F.reach(body, world, offsets, gave, take.hips)
    feed.log("A raised hand stands where the motion model has it (reach): " + ", ".join(
        f"{side} hand {r['dropBeforeCm']:+.1f} cm against the model's vector before, {r['dropAfterCm']:+.1f} after ({r['framesCorrected']} frames)" for side, r in reached.items()) + ".")
    fitted = None
    if film is not None:
        job.progress("Fitting the motion to the film", 0, 1)
        fitted = F.fit(body, world, offsets, film, lambda: M.plant(body, world, offsets, cyclic), cyclic)
        plant = fitted["plant"]
        lo, hi = fitted["pelvisLiftMm"]
        feed.log(f"The motion fitted to the film's points (camera {fitted['cameraScalePxPerM'][0] / 100:.1f} to {fitted['cameraScalePxPerM'][1] / 100:.1f} px a cm, {fitted['side']}): the pelvis moved "
                 f"{lo:+.0f} to {hi:+.0f} mm, the arms' wrists moved up to " + ", ".join(f"{k} {1000 * v:.0f} mm" for k, v in fitted["armMovedMaxM"].items()) + "; feet planted again.")
        job.progress("Fitting the motion to the film", 1, 1)
    job.progress("Carrying the motion", 0, 1)
    world, pronation = M.clamp_pronation(body, world)
    feed.log(f"The forearm's twist held to the plan's range: {pronation['overBeforeDeg']:.1f}° over before, {pronation['overAfterDeg']:.1f}° after; the upper arm rolled up to "
             f"{pronation['upperArmRollDeg']:.0f}° to take the excess, the wrist turned up to {pronation['wristTurnDeg']:.1f}° for what that could not.")
    replanted = {"plant": plant}

    def replant() -> dict[str, Any]:
        replanted["plant"] = M.plant(body, world, offsets, cyclic)
        return replanted["plant"]

    touched = M.contact_pass(body, world, offsets, replant, loaded.morphs, FILM_PUSH_M if film is not None else None)
    if fitted is not None:  # the arms moved since the fit: the film's misses are read again from the motion as it now stands
        for point, row in F.misses(body, world, offsets, film).items():
            fitted["joints"].setdefault(point, {}).update(row)
    plant = replanted["plant"]
    feed.log("Skin pushed out of the skin it was in (deepest vertex at each pass, mm): " + ", ".join(f"{mm:.0f}" for mm in touched["passMm"]) + f"; {touched['framesPushed']} limb-frames pushed.")
    G_, deltas = M.carried(body, world, "relaxed" if p["source"] == "words" else "take")
    if p["source"] == "words":
        feed.log("The fingers are held as the rig holds them (relaxed): Kimodo's own relaxed hand is another hand's.")
    ranges = M.out_of_range(body.joints, G_)
    frames = len(deltas)
    if p["loop"]:  # each loop ends on its first frame, as the rig's clips do
        deltas = np.concatenate([deltas, deltas[:1]])
        closing = offsets[:1].copy()  # a loop that travels carries on one step past its last frame; one in place comes back
        if not cyclic:
            closing[0, [0, 2]] = offsets[-1, [0, 2]] + (offsets[-1] - offsets[-2])[[0, 2]]
        offsets = np.concatenate([offsets, closing])
    times = np.arange(len(deltas)) / M.FPS
    morphs = M.corrective_weights(body, deltas)
    extras = {"source": p["source"], **({"seed": p["seed"]} if p["seed"] is not None else {}), "loop": bool(p["loop"]), "inPlace": bool(p["inPlace"]), "words": p["words"][:200]}
    clip = C.Clip(name, times, deltas, morphs, offsets, extras)
    job.progress("Carrying the motion", 1, 1)

    # the hair, against the body in motion
    hair_motion: dict[str, float] = {}
    if h is not None and h.chains:
        job.progress("Moving the hair", 0, 1)
        d, o = deltas, offsets
        lead = tail = 0
        if not p["loop"]:
            lead, tail = int(round(LEAD_S * M.FPS)), int(round(TAIL_S * M.FPS))
            d = np.concatenate([np.repeat(deltas[:1], lead, axis=0), deltas, np.repeat(deltas[-1:], tail, axis=0)])
            o = np.concatenate([np.repeat(offsets[:1], lead, axis=0), offsets, np.repeat(offsets[-1:], tail, axis=0)])
        # the rig's clips are in place, and `clips.hair` runs a clip HAIR_PASSES times over: a body that travels would be put back where it
        # began at every pass and the hair yanked after it. So the body is simulated where it stands: the hair feels its pose, turns, bobs and
        # jumps (the vertical offset stays), not its steady speed along the ground
        o = o.copy()
        o[:, [0, 2]] = 0.0
        simulated = C.Clip(name, np.arange(len(d)) / M.FPS, d, np.zeros((len(d), len(body.morphs))), o, extras)
        skin = (body.positions, body.faces, body.ids, body.weights)
        (done,), moved = C.hair([simulated], extended, h, cards=cards, skin=skin)
        d = done.deltas[lead:len(done.deltas) - tail] if lead or tail else done.deltas
        clip = C.Clip(name, times, d, morphs, offsets, extras)
        hair_motion = moved[name]
        feed.log(f"Hair: the chains' spring bones simulated against the motion; the tips swing from riding the head by {hair_motion['tipMm']:.0f} mm"
                 + (f" (the loop closes within {hair_motion['loopDeg']:.1f}°)." if p["loop"] else "."))
        job.progress("Moving the hair", 1, 1)
    else:
        feed.log("Hair: no chains, nothing to simulate." if h is None else "Hair: no chains, every card rides the head.")

    # the file
    job.progress("Writing character.glb", 0, 1)
    out = job.output("character.glb")
    size = M.add_clip(job.input("character.glb"), out, loaded, clip)
    job.progress("Writing character.glb", 1, 1)
    feed.log(f"character.glb: {size / 1e6:.1f} MB, the clip {name} ({len(times)} keys, {times[-1]:.2f} s) added to its {len(loaded.clips)} clips.")

    # the proof
    job.progress("Checking the file", 0, 1)
    file_issues = G.problems(out)
    checked = G.read(out)
    if name not in checked.clips:
        file_issues.append(f"The clip {name} is not in the file.")
    for issue in file_issues:
        feed.log(f"File problem: {issue}")
    looked = np.unique(np.linspace(0, len(times) - 1, min(len(times), KEYS)).round().astype(int))
    bind_pose, worlds0, _ = G.pose_at(checked, None, 0.0)
    skinned = R.Skinned(body.positions, body.faces, body.ids, body.weights, len(body.joints.names))
    file_err = 0.0
    hair_in = h is not None and "hair" in checked.inner
    deep = 0
    cross_baseline = D.crossings(bind_pose, body.faces, np.arange(len(bind_pose))) > 0
    cross_mm, cross_count = 0.0, 0
    flips = 0.0
    solid_rows = np.flatnonzero(~cross_baseline)
    for n, key in enumerate(looked):
        t = float(times[key])
        got, worlds_t, weights = G.pose_at(checked, name, t)
        skin_m = R.pose(body.joints, clip.deltas[key])
        skin_m[:, :3, 3] += clip.root()[key]
        want = skinned.lbs(body.positions + (np.tensordot(clip.morphs[key], checked.morphs, axes=1) if np.any(clip.morphs[key]) else 0.0), skinned.maps(skin_m))
        if not np.all(np.isfinite(got)):
            file_issues.append(f"The clip gives NaN vertices at {t:.3f} s.")
            continue
        file_err = max(file_err, float(np.linalg.norm(got - want, axis=1).max()))
        if hair_in:
            posed_hair = G.pose_part(checked, "hair", worlds_t, np.zeros(0))
            deep = max(deep, int((H.Solid(got, body.faces).signed(posed_hair) < -HAIR_DEEP_MM / 1000).sum()))
        depth = D.crossings(got, body.faces, solid_rows)
        cross_mm = max(cross_mm, 1000 * float(depth.max()))
        cross_count = max(cross_count, int((depth > 0.005).sum()))
        job.progress("Checking the file", n + 1, len(looked))
    faults = M.rotation_faults(clip.deltas, body.carrier)
    skin_final = M.posed(body.joints, clip.deltas[:frames], clip.root()[:frames])  # the take's own frames (a loop's repeated first key left out)
    feet = M.sole_points(body, skin_final)
    slides, off_floor, below = [], 0.0, 0.0
    for s in "LR":
        c = M.contact(feet[s], cyclic)
        slides.append(M.slide(c, plant["spans"][s]))
        if plant["core"][s].any():
            off_floor = max(off_floor, float(np.abs(c["low"][plant["core"][s]] - body.floor).max()))
        below = max(below, float(max(body.floor - c["low"].min(), 0.0)))
    stood = M.stance(body, world, take.hips, skin_final)
    given = M.stance(body, gave, take.hips, skin_final)["leanMeanDeg"]
    posture = M.posture(body, skin_final)
    standing = M.reference_numbers(loaded, body)
    knees = M.knee_bends(body, skin_final)
    both = plant["core"]["L"] & plant["core"]["R"]
    standing_bend = float(np.median(knees[both])) if both.any() else float("nan")
    film_facts: dict[str, Any] | None = None
    if fitted is not None:
        joints = fitted["joints"]
        wave = F.wave(fitted["pointsAfter"], film, fitted["cameraAfter"])
        film_facts = {"cameraScalePxPerM": fitted["cameraScalePxPerM"], "side": fitted["side"], "pelvisLiftMm": fitted["pelvisLiftMm"], "armMovedMaxM": fitted["armMovedMaxM"],
                      "joints": {k: {m: round(v, 2) for m, v in row.items()} for k, row in joints.items()}, "wave": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in wave.items()},
                      "kneeBendStandingDeg": None if np.isnan(standing_bend) else round(standing_bend, 2)}
        for label, names in (("wrist", ("left_wrist", "right_wrist")), ("elbow", ("left_elbow", "right_elbow")), ("hip", ("left_hip", "right_hip")),
                             ("ankle", ("left_ankle", "right_ankle")), ("knee", ("left_knee", "right_knee"))):
            rows = [joints[n] for n in names if n in joints and "afterMeanPx" in joints[n]]
            for when in ("before", "after"):
                have = [r for r in rows if f"{when}MeanPx" in r]
                if have:
                    _metric(metrics, f"film_{label}_{when}MeanCm", f"Film points: {label}s' mean miss {when} the fit, at her distance", float(np.mean([r[f"{when}MeanCm"] for r in have])), "cm", "film")
                    _metric(metrics, f"film_{label}_{when}P95Cm", f"Film points: {label}s' 95th percentile miss {when} the fit", float(np.max([r[f"{when}P95Cm"] for r in have])), "cm", "film")
                    _metric(metrics, f"film_{label}_{when}MeanPx", f"Film points: {label}s' mean miss {when} the fit, in the film's pixels", float(np.mean([r[f"{when}MeanPx"] for r in have])), "px", "film")
        for key, label in (("filmTipOverEyesCm", "The raised hand's tip over her eyes, in the film"), ("carriedTipOverEyesCm", "The raised hand's tip over her eyes, carried"),
                           ("filmTipOverSkullTopCm", "The raised hand's tip over her skull top, in the film"), ("carriedTipOverSkullTopCm", "The raised hand's tip over her skull top, carried")):
            if key in wave:
                _metric(metrics, f"wave_{key}", label, float(wave[key]), "cm", "film")
    down_frames = sum(plant["frames"].values())
    flat = clip.root()[:frames].copy()
    flat[:, [0, 2]] = 0.0  # the pose closes, wherever the cycle has travelled to
    seam = M.seam(clip.deltas[:frames], flat, body.joints) if p["loop"] else 1.0
    seconds = float(times[-1])

    _metric(metrics, "frames", "Frames", int(len(times)), "", "motion")
    _metric(metrics, "fps", "Frames a second", float(M.FPS), "", "motion")
    _metric(metrics, "seconds", "Length", seconds, "s", "motion")
    _metric(metrics, "drivenJoints", "Mixamo joints the take drives", len(take.names), "", "motion")
    _metric(metrics, "footDown", "Frames a foot is down (both feet)", down_frames, "", "feet")
    _metric(metrics, "slideBeforeMm", "Slide of the skin on the floor before the feet were planted (worst stretch)", 1000 * max(plant["before"].values()), "mm", "feet")
    _metric(metrics, "slideMm", "Slide of the skin on the floor, worst stretch a foot is down", 1000 * max(slides), "mm", "feet")
    _metric(metrics, "ankleMovedMm", "Most a foot was moved to plant it", plant["movedMm"], "mm", "feet")
    _metric(metrics, "pelvisLoweredMm", "Most the pelvis was lowered for the legs' reach", plant["pelvisLoweredMm"], "mm", "feet")
    _metric(metrics, "soleOffMm", "Lowest sole point off the floor while a foot is down (worst)", 1000 * off_floor, "mm", "feet")
    _metric(metrics, "soleBelowMm", "Deepest a sole point goes under the floor", 1000 * below, "mm", "feet")
    for key, label, unit in (("trunkLeanMeanDeg", "The carried body's trunk lean over the clip, mean (forward positive)", "°"), ("trunkLeanMaxDeg", "The carried trunk's most forward lean", "°"),
                             ("trunkLeanMinDeg", "The carried trunk's most backward lean", "°"), ("headPitchMeanDeg", "The carried head's pitch over the clip, mean (down positive)", "°"),
                             ("headPitchMaxDeg", "The carried head's lowest pitch (down positive)", "°"), ("headPitchMinDeg", "The carried head's highest pitch (down positive)", "°")):
        _metric(metrics, key, label, posture[key], unit, "stance")
    _metric(metrics, "waveTipOverHeadTopCm", "The highest a hand's fingers get over the top of the head (negative: below it)", posture["waveTipOverHeadTopCm"], "cm", "stance")
    _metric(metrics, "kneeBendMinDeg", "The least the knees are bent in the carried body (straight: 0)", posture["kneeBendMinDeg"], "°", "stance")
    _metric(metrics, "kneeBendMeanDeg", "The knees' mean bend in the carried body", posture["kneeBendMeanDeg"], "°", "stance")
    _metric(metrics, "pelvisRaisedMm", "The pelvis path raised to the character's standing height (a film's)", 1000 * lifted, "mm", "stance")
    if not np.isnan(standing_bend):
        _metric(metrics, "kneeBendStandingDeg", "The knees' bend (median) while both feet are down and held (straight: 0)", standing_bend, "°", "stance")
    _metric(metrics, "referenceTrunkLeanDeg", "The reference pose's trunk lean: what the film shows her standing at", standing["trunkLeanDeg"], "°", "stance")
    _metric(metrics, "referenceHeadPitchDeg", "The reference pose's head pitch (down positive): what the film shows her head at", standing["headPitchDeg"], "°", "stance")
    _metric(metrics, "modelTrunkLeanMeanDeg", "The motion model's own trunk lean as the engine gave it on this rig, mean (before any correction)", given, "°", "stance")
    if offset is not None:
        _metric(metrics, "trunkOffsetDeg", "The engine's retarget trunk lean offset taken out", float(offset), "°", "stance")
    _metric(metrics, "forearmTwistOverBeforeDeg", "The forearm's twist past the plan's range, before it was held to it", pronation["overBeforeDeg"], "°", "contact")
    _metric(metrics, "forearmTwistOverAfterDeg", "The forearm's twist past the plan's range, after", pronation["overAfterDeg"], "°", "contact")
    _metric(metrics, "upperArmRollDeg", "The upper arm's roll that took the forearm's excess twist, at its most", pronation["upperArmRollDeg"], "°", "contact")
    _metric(metrics, "wristTurnDeg", "The hand's turn about the forearm for the excess the upper arm could not take, at its most", pronation["wristTurnDeg"], "°", "contact")
    for side, r in reached.items():
        _metric(metrics, f"reach_{side}_dropBeforeCm", f"The {side} raised hand's height against the shoulder, short of the motion model's, before the reach correction", r["dropBeforeCm"], "cm", "contact")
        _metric(metrics, f"reach_{side}_dropAfterCm", f"The same after the reach correction", r["dropAfterCm"], "cm", "contact")
    _metric(metrics, "contactDeepestFirstPassMm", "Skin through skin, deepest vertex in the frames looked at, before the contact pass", touched["passMm"][0], "mm", "contact")
    _metric(metrics, "contactDeepestLastPassMm", "Skin through skin, deepest vertex in the frames looked at, at the contact pass' last look", touched["passMm"][-1], "mm", "contact")
    for n, d in turned.items():
        _metric(metrics, f"stanceTurn_{n}", f"The turn of the model's stance taken out at {n} (against the reference pose)", d, "°", "stance")
    _metric(metrics, "trunkLeanDeg", "Most the trunk's lean differs from the motion model's skeleton (hips to neck)", stood["trunkDeg"], "°", "stance")
    _metric(metrics, "reachCm", f"How far the {stood['reachHand'].lower()} hand's height over the head differs from the model's, where it is highest", stood["reachCm"], "cm", "stance")
    _metric(metrics, "crossMm", "Deepest skin inside other skin (keys looked at)", cross_mm, "mm", "skin")
    _metric(metrics, "crossVertices", "Vertices inside other skin by more than 5 mm (most at one key)", cross_count, "", "skin")
    for kind, value in sorted(ranges.items()):
        _metric(metrics, f"range_{kind}", f"Most {kind} goes past its limit", value, "°", "ranges")
    if hair_motion:
        _metric(metrics, "hairTipMm", "Hair tips' swing from riding the head", hair_motion["tipMm"], "mm", "hair")
        if p["loop"]:
            _metric(metrics, "hairLoopDeg", "Hair joints' turn across the loop", hair_motion["loopDeg"], "°", "hair")
    _metric(metrics, "sizeMb", "File size", size / 1e6, "MB", "file")

    _gate(gates, "motionFile", "The file reads cleanly (strict glTF checks)", not file_issues, float(len(file_issues)), 0, "problems", "<=",
          "; ".join(file_issues[:3]) or "Accessors, bounds, alignment, weights, morphs and channels all check.")
    _gate(gates, "motionSkinning", "Skinning from the file's own data against the rig, every key looked at", file_err * 1000 <= FILE_ERROR_MM, 1000 * file_err,
          FILE_ERROR_MM, "mm", "<=", f"The clip's keys posed from the file against the rig's own skinning, {len(looked)} keys.")
    _gate(gates, "finite", "No frame with a rotation that is not finite or not a rotation", faults["badFrames"] == 0, faults["badFrames"], 0, "frames", "<=",
          "Every joint's turn is a proper rotation in every frame.")
    _gate(gates, "noFlip", "No joint turns more than a flip in one frame", faults["maxStepDeg"] <= STEP_DEG, faults["maxStepDeg"], STEP_DEG, "°", "<=",
          "A joint of the body that turns this far between two frames has flipped; the take's rotations are broken there.")
    _gate(gates, "footSlide", "The skin on the floor does not slide while a foot is down", 1000 * max(slides) <= SLIDE_MM, 1000 * max(slides), SLIDE_MM, "mm",
          "<=", "The worst stretch one foot is down, measured on this character's own soles.")
    _gate(gates, "soleOnFloor", "A foot that is down has its lowest point on the floor", 1000 * off_floor <= SOLE_MM, 1000 * off_floor, SOLE_MM, "mm", "<=",
          "Compared with the bind's lowest sole point, where the studio's floor is.")
    _gate(gates, "soleAboveFloor", "No sole goes under the floor", 1000 * below <= BELOW_MM, 1000 * below, BELOW_MM, "mm", "<=", "At any frame.")
    _gate(gates, "trunkLean", "The trunk stands as the motion model stood it", stood["trunkDeg"] <= TRUNK_DEG, stood["trunkDeg"], TRUNK_DEG, "°", "<=",
          "The lean from vertical of the hips-to-neck vector in every frame, against the model's own skeleton (its bones on this character's joint heads).")
    _gate(gates, "handReach", "The raised hand reaches as high as the motion model's", stood["reachCm"] <= REACH_CM, stood["reachCm"], REACH_CM, "cm", "<=",
          f"The {stood['reachHand'].lower()} hand's height over the head's at frame {stood['reachFrame']}, where the model's hand is highest over the head.")
    _gate(gates, "skinThroughSkin", "Skin does not pass through skin", cross_mm <= CROSS_MM, cross_mm, CROSS_MM, "mm", "<=",
          f"Winding-number test of every skin vertex at {len(looked)} keys, vertices already inside at the bind pose left out; an arm in the body is the usual cause.")
    if hair_in:
        _gate(gates, "hairThrough", "Hair stays out of the body in this motion", deep <= HAIR_THROUGH, float(deep), HAIR_THROUGH, "vertices", "<=",
              f"Hair vertices more than {HAIR_DEEP_MM:g} mm inside the posed skin, at {len(looked)} keys (the rig's own rule).")
    worst_kind = max(ranges, key=ranges.get) if ranges else "none"
    _gate(gates, "jointRange", "Joints stay within the plan's ranges", max(ranges.values(), default=0.0) <= RANGE_DEG, max(ranges.values(), default=0.0), RANGE_DEG, "°",
          "<=", f"The most any joint goes past its limit ({worst_kind}); elbow and knee flexion, forearm twist, wrist, fingers.")
    if film_facts is not None:
        wrist = [film_facts["joints"][n] for n in ("left_wrist", "right_wrist") if n in film_facts["joints"] and "afterMeanCm" in film_facts["joints"][n]]
        if wrist:
            worst = max(r["afterMeanCm"] for r in wrist)
            _gate(gates, "filmWrist", "The wrists stand where the film's points are", worst <= FILM_WRIST_CM, worst, FILM_WRIST_CM, "cm", "<=",
                  "The wrists' mean miss against the film's points in the sampled frames, at her distance from the camera, after the fit.")
    if p["loop"]:
        _gate(gates, "loopSeam", "The loop's last frame runs into its first like any other two", seam <= SEAM, seam, SEAM, "", "<=",
              "The largest joint step across the seam over the median step inside the clip.")
    if p["seconds"]:
        error = abs(seconds - p["seconds"]) / p["seconds"]
        _gate(gates, "length", "The clip is about the length asked for", error <= LENGTH_ERROR, error, LENGTH_ERROR, "", "<=",
              f"{seconds:.1f} s made, {p['seconds']:g} s asked; a motion model may trim the stillness at its ends.")
    _gate(gates, "size", "File size", size / 1e6 <= MAX_MB, size / 1e6, MAX_MB, "MB", "<=", "The viewer's budget.")
    job.output("motion.metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=1))
    job.progress("Checking the file", 1, 1)

    job.progress("Drawing the look", 0, 1)
    missed = [g["label"] for g in gates if not g["ok"]]
    M.filmstrip(job.output("look.png"), checked, name, f"Motion {name}: " + ("every check holds" if not missed else "missed: " + "; ".join(missed)))
    job.progress("Drawing the look", 1, 1)
    job.output("motion.json").write_text(json.dumps({
        "schema": M.SCHEMA_MOTION, "clip": name, "source": p["source"], "seed": p["seed"], "words": p["words"], "askedSeconds": p["seconds"], "loop": p["loop"],
        "inPlace": p["inPlace"], "frames": int(len(times)), "fps": M.FPS, "seconds": seconds, "takeFrames": int(frames), "takeFps": take.fps,
        "drivenJoints": take.names, "stanceTurnedDeg": {n: round(d, 2) for n, d in turned.items()}, "trunkOffsetDeg": offset, "posture": {k: round(v, 2) for k, v in posture.items()}, "map": {"joints": {n: M.PRIMARY[n] for n in M.ORDER}, "shares": {k: [[m, round(float(w), 6)] for m, w in v] for k, v in M.SHARES.items()},
                                           "eyes": M.EYES, "twist": [list(c[:3]) + [list(c[3])] for c in D.TWIST_CHAINS], "rest": "the character's bind pose"},
        "film": film_facts, "reach": reached, "pronation": pronation, "contact": touched, "feet": {"down": plant["frames"], "slideBeforeMm": {s: 1000 * v for s, v in plant["before"].items()}, "slideMm": 1000 * max(slides),
                 "pelvisLoweredMm": plant["pelvisLoweredMm"]}, "hair": hair_motion or None, "character": job.input("character.glb").name}, indent=1))
    feed.log("Every check held." if not missed else f"Missed: {', '.join(missed)}.")
    feed.flush()
    return {"clip": name, "frames": int(len(times)), "fps": M.FPS, "seconds": round(seconds, 3), "sizeMb": round(size / 1e6, 2), "missed": missed,
            "elapsed": round(time.monotonic() - started, 1)}
