"""grow_motion_rig and grow_motion (docs/grow.md, Rig; anatomy/grow/motion.py, anatomy/ops/grow_motion*.py): the rig the motion models move,
a motion carried onto a rigged character, the feet planted on its soles, the clip written into its file and measured, in temporary
folders. The motions are made here from known joint angles and written in the engines' own output format (Kimodo's `write_curves` and
`write_clip`, infrastructure/engines/kimodo/run.py), since no engine runs in a test; no real engine output has been seen."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("anny")

from scipy.spatial.transform import Rotation as Rot  # noqa: E402

from anatomy.grow import carrier, clips as C, deform as D, film as F, motion as M, rig as R, rig_glb as G  # noqa: E402

FPS = 30
SOLE_OK, SLIDE_OK = 2.0, 8.0  # mm: what a planted foot of a known walk must come to
ARM_MM = 12.0  # the shoulder01 joint turns 0.12 of the way to the arm (the rig's own share), which moves the arm joint under it, and the hand with it: 8.6 mm at 70°
Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])


# --------------------------------------------------------------------------------------------------------- the engines' format


def write_engine_files(folder: Path, rig_path: Path, world: np.ndarray, hips: np.ndarray, fps: float = FPS, translation_key: str = "translation") -> None:
    """`curves.json` and `clip.glb` of motion given as the Mixamo joints' world rotations (T, 52, 3, 3) and the hips' places, as Kimodo
    writes them (`write_curves`: fps, frames, bones as node names, rootBone, rotations frames × bones × xyzw, translation, order;
    `write_clip`: the rig with one animation `kimodo`, a rotation channel per bone and the hips' translation, LINEAR)."""
    from pygltflib import GLTF2, Accessor, Animation, AnimationChannel, AnimationChannelTarget, AnimationSampler, BufferView

    local = np.empty_like(world)
    for k, name in enumerate(M.ORDER):
        parent = M.PARENT[name]
        local[:, k] = world[:, k] if parent is None else np.swapaxes(world[:, M.ORDER.index(parent)], -1, -2) @ world[:, k]
    quats = {k: Rot.from_matrix(local[:, k]).as_quat() for k in range(52)}
    for q in quats.values():  # one hemisphere per bone, as the engine keeps its keys
        sign = np.sign(np.einsum("tj,tj->t", q[1:], q[:-1]))
        q[1:] *= np.cumprod(np.where(sign == 0, 1, sign))[:, None]
    frames = len(hips)
    gltf = GLTF2().load(str(rig_path))
    bones = {name: i for i, node in enumerate(gltf.nodes) for name in M.ORDER if node.name == M.PREFIX + name}
    curves = {"fps": fps, "frames": frames, "bones": [gltf.nodes[bones[n]].name for n in M.ORDER], "rootBone": gltf.nodes[bones["Hips"]].name,
              "rotations": np.round(np.stack([quats[k] for k in range(52)], axis=1), 6).tolist(), translation_key: np.round(hips, 5).tolist(),
              "order": "quaternion xyzw, local to the parent, per frame then per bone; translation is the hips node local"}
    (folder / "curves.json").write_text(json.dumps(curves))
    blob = bytearray(gltf.binary_blob() or b"")

    def add(array, kind, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        data = np.ascontiguousarray(array, dtype=np.float32)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
        blob.extend(data.tobytes())
        accessor = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=5126, count=int(data.shape[0]), type=kind)
        if minmax:
            accessor.min, accessor.max = [float(data.min())], [float(data.max())]
        gltf.accessors.append(accessor)
        return len(gltf.accessors) - 1

    times = add(np.arange(frames) / fps, "SCALAR", True)
    animation = Animation(name="kimodo", samplers=[], channels=[])
    for k, name in enumerate(M.ORDER):
        animation.samplers.append(AnimationSampler(input=times, output=add(quats[k], "VEC4"), interpolation="LINEAR"))
        animation.channels.append(AnimationChannel(sampler=len(animation.samplers) - 1, target=AnimationChannelTarget(node=bones[name], path="rotation")))
    animation.samplers.append(AnimationSampler(input=times, output=add(hips, "VEC3"), interpolation="LINEAR"))
    animation.channels.append(AnimationChannel(sampler=len(animation.samplers) - 1, target=AnimationChannelTarget(node=bones["Hips"], path="translation")))
    gltf.animations = [animation]
    while len(blob) % 4:
        blob.append(0)
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    gltf.save_binary(str(folder / "clip.glb"))


# ----------------------------------------------------------------------------------------------------------------- known motions


def rz(deg):
    return Rot.from_rotvec(np.outer(np.radians(deg), Z)).as_matrix()


def rx(deg):
    return Rot.from_rotvec(np.outer(np.radians(deg), X)).as_matrix()


def ry(deg):
    return Rot.from_rotvec(np.outer(np.radians(deg), Y)).as_matrix()


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hands_follow(world):
    """Every finger joint turns with its hand (a relaxed hand: no finger bent against it), whatever the hand's world rotation is."""
    for side in ("Left", "Right"):
        for name in M.ORDER:
            if name.startswith(f"{side}Hand") and name != f"{side}Hand":
                world[:, M.ORDER.index(name)] = world[:, M.ORDER.index(f"{side}Hand")]
    return world


def rest_world(frames):
    return np.broadcast_to(np.eye(3), (frames, 52, 3, 3)).copy()


def arm_raise(body, frames: int = 60):
    """The left arm raised sideways to 70° above its bind and the elbow bent 40° as it goes (world rotations about the front axis
    and the up axis), the right arm waving at the end; the hips where they stand. Returns the world rotations and the hips."""
    t = np.arange(frames) / (frames - 1)
    world = rest_world(frames)
    up = 70.0 * smooth(t)
    bend = 40.0 * smooth(t)
    world[:, M.ORDER.index("LeftArm")] = rz(up)
    world[:, M.ORDER.index("LeftForeArm")] = rz(up) @ ry(bend)
    world[:, M.ORDER.index("LeftHand")] = world[:, M.ORDER.index("LeftForeArm")]
    wave = 60.0 * smooth(t) + 15.0 * np.sin(2 * np.pi * 3 * t) * smooth(t)
    world[:, M.ORDER.index("RightArm")] = rz(-wave)
    world[:, M.ORDER.index("RightForeArm")] = rz(-wave)
    world[:, M.ORDER.index("RightHand")] = rz(-wave)
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    return hands_follow(world), hips, up, bend


def walk(body, seconds: float = 3.0, stride: float = 0.5, cycle: float = 1.0, travel: float = 1.0, lift_mm: float = 0.0, slide: float = 0.0,
         rise_mm: float = 0.0):
    """A walk made from known ankle paths: each stance ankle fixed in the world (going back at `slide` m/s when it is given), each swing
    ankle on an arc to the next place, the feet flat, the legs by two-bone IK on the character's own bones, the body travelling past the
    feet (`travel` 0: in place, a treadmill, the stance foot going back under the body, a cycle that closes). `lift_mm` raises every
    ankle over the floor, `rise_mm` the pelvis (a leg that would have to stretch). Returns the world rotations and the hips' places."""
    frames = int(round(seconds * FPS))
    t = np.arange(frames) / FPS
    rest = M.rest_positions(body)
    hips0 = rest[0]
    speed = 2 * stride / cycle  # the body's speed: a step of `stride` in half a cycle per foot
    hips = np.tile(hips0, (frames, 1))
    hips[:, 1] += rise_mm / 1000 - 0.008 * (1 - np.cos(4 * np.pi * t / cycle)) / 2
    hips[:, 2] += speed * travel * t
    world = rest_world(frames)
    for side, sign, offset in (("Left", -1.0, 0.5), ("Right", 1.0, 0.0)):  # the arms hang 35° out and swing against the legs
        swing = 14.0 * np.sin(2 * np.pi * (t / cycle + offset))
        world[:, M.ORDER.index(f"{side}Arm")] = np.einsum("tij,tjk->tik", rx(swing), rz(np.full(frames, sign * 45.0)))
        world[:, M.ORDER.index(f"{side}ForeArm")] = world[:, M.ORDER.index(f"{side}Hand")] = world[:, M.ORDER.index(f"{side}Arm")]
        world[:, M.ORDER.index(f"{side}Shoulder")] = rz(np.full(frames, sign * 5.0))  # the clavicle takes a tenth of the arm's lowering
    for s, side, offset in (("L", "Left", 0.0), ("R", "Right", 0.5)):
        hip0, knee0, ankle0 = (body.head(f"{n}.{s}") for n in ("upperleg01", "lowerleg01", "foot"))
        phase = (t / cycle + offset) % 1.0
        k = np.floor(t / cycle + offset)
        start = (k - offset) * cycle  # when this stride's stance began
        here = ankle0[2] + speed * (k + 0.25 - offset) * cycle  # the ankle where the body's stride leaves it
        there = ankle0[2] + speed * (k + 1.25 - offset) * cycle
        u = np.clip((phase - 0.5) / 0.5, 0, 1)
        ankle = np.stack([np.full(frames, ankle0[0]), ankle0[1] + lift_mm / 1000 + np.where(phase < 0.5, 0.0, 0.07 * np.sin(np.pi * u)),
                          np.where(phase < 0.5, here - slide * (t - start), here + (there - here) * smooth(u)) - (1 - travel) * speed * t], axis=1)
        v1, v2 = knee0 - hip0, ankle0 - knee0
        first, second = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        for f in range(frames):
            hip = hip0 + (hips[f] - hips0)
            knee, aim = M.two_bone(hip, 0.5 * (hip + ankle[f]) + 0.02 * Z, ankle[f], first, second, Z)  # the knee forward, as a knee bends
            world[f, M.ORDER.index(f"{side}UpLeg")] = C._swing(v1, knee - hip)
            world[f, M.ORDER.index(f"{side}Leg")] = C._swing(v2, aim - knee)
    return hands_follow(world), hips


# ---------------------------------------------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """grow_rig on the default carrier with a fitted hair (tests/test_grow_rig.py's fixtures): character.glb with its six clips."""
    from anatomy.grow.cli import run
    from test_grow_rig import _fitted_hair, _fixture

    tmp = tmp_path_factory.mktemp("motion")
    c = carrier.load()
    fit = carrier.default_fit(pose="t")
    posed = carrier.pose(fit)
    body = (c, fit, posed, R.joints(c.bones, c.parents, posed.matrices))
    src = _fixture(tmp, body)
    _fitted_hair(tmp, body, src)
    out = tmp / "rig"
    run("grow_rig", src, out, {}, quiet=True)
    return {"rig": out, "src": src, "tmp": tmp}


@pytest.fixture(scope="module")
def engine(made):
    """The engines' rig made by the op, and the character."""
    from anatomy.grow.cli import run

    out = made["tmp"] / "engine-rig"
    inputs = made["tmp"] / "engine-rig-in"
    inputs.mkdir()
    (inputs / "character.glb").write_bytes((made["rig"] / "character.glb").read_bytes())
    result = run("grow_motion_rig", inputs, out, {}, quiet=True)
    loaded = G.read(made["rig"] / "character.glb")
    return {"out": out, "result": result, "body": M.body_of(loaded), "loaded": loaded}


def run_motion(made, engine, name, world, hips, params, fps=FPS, key="translation", hair=True):
    """The op on a motion given as world rotations; returns the folder."""
    from anatomy.grow.cli import run

    inputs = made["tmp"] / f"{name}-in"
    inputs.mkdir()
    for file in ("character.glb", *(("hair.cards.glb", "hair.rig.json") if hair else ())):
        source = made["rig"] / file if file == "character.glb" else made["src"] / file
        (inputs / file).write_bytes(source.read_bytes())
    (inputs / "rig.glb").write_bytes((engine["out"] / "rig.glb").read_bytes())
    write_engine_files(inputs, engine["out"] / "rig.glb", world, hips, fps, key)
    out = made["tmp"] / f"{name}-out"
    result = run("grow_motion", inputs, out, params, quiet=True)
    return out, result


# ------------------------------------------------------------------------------------------------------------------------- tests


def test_the_engines_rig_is_the_52_joints_at_the_characters_centres(engine):
    from pygltflib import GLTF2

    body, out = engine["body"], engine["out"]
    g = GLTF2().load(str(out / "rig.glb"))
    names = [n.name for n in g.nodes]
    assert [names[i] for i in g.skins[0].joints] == [M.PREFIX + m for m in M.ORDER]
    assert all(n.rotation == [0.0, 0.0, 0.0, 1.0] for n in g.nodes[:52]) and names[52] == "skin"
    M.check_engine_rig(out / "rig.glb", body, 1e-4)
    # a joint stands at its partner's head; the hips (root) are the tree's one root
    from anatomy.gltf_rig import load_gltf, world_matrices

    gltf, _ = load_gltf(out / "rig.glb")
    world = world_matrices(gltf)
    for m in ("LeftArm", "RightLeg", "Head", "LeftHandIndex2", "RightHandThumb3", "Spine2"):
        assert np.allclose(world[names.index(M.PREFIX + m), :3, 3], body.head(M.PRIMARY[m]), atol=1e-5), m
    ball = np.mean([body.head(f"toe{k}-1.L") for k in range(1, 6)], axis=0)
    assert np.allclose(world[names.index(M.PREFIX + "LeftToeBase"), :3, 3], ball, atol=1e-5)
    assert sum(1 for n in g.nodes[:52] if n.name.endswith(":Hips")) == 1 and g.nodes[0].name == M.PREFIX + "Hips"
    # what Kimodo's body_grids reads: the first skinned primitive's POSITION, JOINTS_0 and WEIGHTS_0, one weight set per vertex summing to one
    p = g.meshes[0].primitives[0]
    ids, w = G.accessor(g, g.binary_blob(), p.attributes.JOINTS_0), G.accessor(g, g.binary_blob(), p.attributes.WEIGHTS_0)
    assert ids.max() < 52 and np.allclose(w.sum(axis=1), 1, atol=1e-6) and len(ids) == len(body.positions)
    info = json.loads((out / "rig.json").read_text())
    assert info["schema"] == M.SCHEMA_RIG and info["unmapped"] == [] and set(info["joints"]) == set(M.ORDER)
    gates = json.loads((out / "engine-rig.metrics.json").read_text())["gates"]
    assert all(g_["ok"] for g_ in gates)


def test_every_carrier_joint_has_a_partner_a_share_or_is_the_hairs(engine):
    body = engine["body"]
    for name in body.joints.names[:body.carrier]:
        assert name in M.SHARES or name in M.EYES, name
    for shares in M.SHARES.values():
        assert abs(sum(w for _, w in shares) - 1.0) < 1e-12 and len(shares) <= 2 and all(m in M.PARENT for m, _ in shares)
    assert set(M.PRIMARY) == set(M.ORDER) and len(M.ORDER) == 52


def test_a_take_is_read_in_either_engines_format_and_a_broken_one_in_words(tmp_path, engine):
    body = engine["body"]
    world, hips, *_ = arm_raise(body, 20)
    for key in ("translation", "translations"):  # Kimodo's and FlowHMR's
        write_engine_files(tmp_path, engine["out"] / "rig.glb", world, hips, 30, key)
        take = M.read_take(json.loads((tmp_path / "curves.json").read_text()))
        assert take.frames == 20 and len(take.names) == 52 and np.allclose(take.hips, hips, atol=1e-5)
        assert np.allclose(M.engine_world(take), world, atol=1e-5)  # the local rotations come back to the world rotations
    doc = json.loads((tmp_path / "curves.json").read_text())
    for bad, words in (({**doc, "bones": ["mixamorig:Tail"]}, "rig does not have"), ({**doc, "rotations": [r[:3] for r in doc["rotations"]]}, "frames"),
                       ({**doc, "bones": [b for b in doc["bones"] if "Hips" not in b], "rotations": [r[1:] for r in doc["rotations"]]}, "hips"),
                       ({**doc, "fps": 0}, "frame rate")):
        with pytest.raises(ValueError, match=words):
            M.read_take(bad)
    slow = M.resampled(M.Take(fps=15.0, names=M.read_take(doc).names, quats=np.array(M.read_take(doc).quats[:11]), hips=hips[:11]))
    assert slow.fps == 30 and slow.frames == 21 and np.allclose(slow.hips[::2], hips[:11], atol=1e-9)


def test_the_hand_ends_where_the_angles_say(engine):
    """An arm raised 70° sideways with the elbow bent 40°: the elbow, wrist and the middle finger's knuckle, carried through the twist
    chain, are where the angles put them within ARM_MM, measured on the skin joints' posed heads (the rig's own shoulder share moves them
    by a few millimetres; the angles themselves are exact, which the twist test below shows)."""
    body = engine["body"]
    world, hips, up, bend = arm_raise(body, 40)
    take = M.Take(fps=30.0, names=list(M.ORDER), quats=np.zeros((40, 52, 4)), hips=hips)
    quats = np.empty((40, 52, 4))
    for k, name in enumerate(M.ORDER):
        parent = M.PARENT[name]
        local = world[:, k] if parent is None else np.swapaxes(world[:, M.ORDER.index(parent)], -1, -2) @ world[:, k]
        quats[:, k] = Rot.from_matrix(local).as_quat()
    take.quats = quats
    w = M.engine_world(take)
    G_, deltas = M.carried(body, w)
    skin = M.posed(body.joints, deltas, np.zeros((40, 3)))
    j = body.joints
    head = lambda n: body.head(n)  # noqa: E731
    shoulder, elbow, wrist, knuckle = head("upperarm01.L"), head("lowerarm01.L"), head("wrist.L"), head("finger3-1.L")
    # independent of the carry: the angles applied to the bind positions
    for f in (0, 13, 26, 39):
        a = np.radians(up[f])
        turn_up = Rot.from_rotvec(a * Z).as_matrix()
        turn_fore = turn_up @ Rot.from_rotvec(np.radians(bend[f]) * Y).as_matrix()
        want_elbow = shoulder + turn_up @ (elbow - shoulder)
        want_wrist = want_elbow + turn_fore @ (wrist - elbow)
        want_knuckle = want_wrist + turn_fore @ (knuckle - wrist)
        for name, want in (("lowerarm01.L", want_elbow), ("wrist.L", want_wrist), ("finger3-1.L", want_knuckle)):
            m = skin[f, j.index(name)]
            got = m[:3, :3] @ head(name) + m[:3, 3]
            assert np.linalg.norm(got - want) < ARM_MM / 1000, (f, name)
    # and a forearm turned about its own axis with the hand turned further is shared out along its two segments
    world2 = rest_world(5)
    twist = np.array([0, 20, 40, 60, 80.0])
    axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    world2[:, M.ORDER.index("LeftHand")] = Rot.from_rotvec(np.radians(twist)[:, None] * axis).as_matrix()
    G2, _ = M.carried(body, world2)
    own = lambda n: Rot.from_matrix(np.swapaxes(G2[:, j.index("upperarm02.L")], -1, -2) @ G2[:, j.index(n)]).as_rotvec() @ axis  # noqa: E731
    assert np.allclose(np.degrees(own("lowerarm01.L")), 0.25 * twist, atol=1e-6) and np.allclose(np.degrees(own("lowerarm02.L")), 0.75 * twist, atol=1e-6)
    assert np.allclose(np.degrees(own("wrist.L")), twist, atol=1e-6)


def test_joints_with_no_partner_share_their_neighbours_turn(engine):
    body = engine["body"]
    world = rest_world(3)
    world[:, M.ORDER.index("Spine")] = rx(np.array([0.0, 10.0, 20.0]))
    world[:, M.ORDER.index("Spine1")] = rx(np.array([0.0, 30.0, 60.0]))
    world[:, M.ORDER.index("Head")] = ry(np.array([0.0, 30.0, 90.0]))
    G_ = M.accumulated(body, world)
    j = body.joints
    angle = lambda n, f, axis: np.degrees(Rot.from_matrix(G_[f, j.index(n)]).as_rotvec() @ axis)  # noqa: E731
    assert abs(angle("spine04", 2, X) - 20) < 1e-9 and abs(angle("spine02", 2, X) - 60) < 1e-9
    assert abs(angle("spine03", 2, X) - 20) < 1e-9 and abs(angle("spine03", 1, X) - 10) < 1e-9  # with Spine: the partners stand where the model's bones put them
    assert abs(angle("neck02", 2, Y) - 30) < 1e-9 and abs(angle("neck03", 2, Y) - 60) < 1e-9 and abs(angle("head", 2, Y) - 90) < 1e-9
    assert np.allclose(G_[:, j.index("eye.L")], G_[:, j.index("head")]) and np.allclose(G_[:, j.index("metacarpal2.R")], G_[:, j.index("wrist.R")])
    assert np.allclose(G_[:, j.index("toe3-2.L")], G_[:, j.index("foot.L")])
    assert all(np.allclose(G_[:, k], np.eye(3)) for k in range(body.carrier, len(j.names)))  # the hair is simulated afterwards


def test_the_carried_body_stands_as_the_motion_model_stood_it(engine):
    """A trunk bent forward through the spine with a raised arm: the partners stand where the model's bones put them, so the hips-to-neck lean and
    the raised hand's height over the head match to a hair; a spine03 turned half way between its partners (the old share) bends the chain and the
    measure sees the lean off by more than the gate allows."""
    body = engine["body"]
    frames = 40
    t = np.arange(frames) / (frames - 1)
    world = rest_world(frames)
    for name, deg in (("Spine", 5.0), ("Spine1", 60.0), ("Spine2", 60.0), ("Neck", 50.0), ("Head", 30.0)):
        world[:, M.ORDER.index(name)] = rx(deg * smooth(t))
    for name in ("RightArm", "RightForeArm", "RightHand"):
        world[:, M.ORDER.index(name)] = rz(-150.0 * smooth(t))
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    local = np.empty_like(world)
    for k, name in enumerate(M.ORDER):
        parent = M.PARENT[name]
        local[:, k] = world[:, k] if parent is None else np.swapaxes(world[:, M.ORDER.index(parent)], -1, -2) @ world[:, k]
    take = M.Take(float(FPS), list(M.ORDER), Rot.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(frames, 52, 4), hips)

    def measure():
        _, deltas = M.carried(body, M.engine_world(take))
        return M.stance(body, M.engine_world(take), take.hips, M.posed(body.joints, deltas, hips - body.head("root")))

    stood = measure()
    assert stood["trunkDeg"] < 0.1 and stood["reachCm"] < 3.0 and stood["reachHand"] == "Right"
    shipped = M.SHARES["spine03"]
    M.SHARES["spine03"] = (("Spine", 0.5), ("Spine1", 0.5))
    try:
        assert measure()["trunkDeg"] > 3.0
    finally:
        M.SHARES["spine03"] = shipped


def test_a_films_stance_bias_is_taken_out_against_the_reference_pose(made, engine):
    """A model that reads a film's woman with trunk, neck and head hung forward (8 to 30°, a nod about it): a film from the reference picture starts
    in the reference pose, so the mean stance is turned onto it and the nod kept; the carried body still stands as that corrected skeleton does."""
    body = engine["body"]
    frames = 45
    t = np.arange(frames) / (frames - 1)
    bias = {"Spine": 8.0, "Spine1": 12.0, "Spine2": 10.0, "Neck": 25.0, "Head": 30.0}
    world = rest_world(frames)
    for name, deg in bias.items():
        world[:, M.ORDER.index(name)] = rx(deg + 6.0 * np.sin(2 * np.pi * t))
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    reference = {n: np.eye(3) for n in M.STANCE_JOINTS}
    fixed, taken = M.stance_taken_out(world, reference)
    for name, deg in bias.items():
        k = M.ORDER.index(name)
        assert abs(taken[name] - deg) < 1.0
        assert np.degrees(Rot.from_matrix(M.mean_rotation(fixed[:, k])).magnitude()) < 0.5   # on average in the reference pose
        nod = lambda w: np.degrees(Rot.from_matrix(np.swapaxes(w[0], -1, -2) @ w[frames // 4]).magnitude())  # noqa: E731
        assert abs(nod(fixed[:, k]) - nod(world[:, k])) < 0.5   # the motion about the mean kept
    out, result = run_motion(made, engine, "biased", world, hips, {"words": "A woman stands and nods", "seconds": 1.5, "source": "video-model"})
    doc = json.loads((out / "motion.json").read_text())
    ref = M.reference_stance(G.read(made["rig"] / "character.glb"), body)   # the idle pose's own stance, not the bind's
    for name in M.STANCE_JOINTS:
        turn = ref[name] @ M.mean_rotation(world[:, M.ORDER.index(name)]).T
        assert abs(doc["stanceTurnedDeg"][name] - np.degrees(Rot.from_matrix(turn).magnitude())) < 0.5
    gates = {g["id"]: g for g in json.loads((out / "motion.metrics.json").read_text())["gates"]}
    assert gates["trunkLean"]["ok"] and gates["handReach"]["ok"], gates
    ids = {m["id"]: m["value"] for m in json.loads((out / "motion.metrics.json").read_text())["metrics"]}
    for key in ("trunkLeanMeanDeg", "headPitchMeanDeg", "waveTipOverHeadTopCm", "referenceTrunkLeanDeg", "referenceHeadPitchDeg", "modelTrunkLeanMeanDeg"):
        assert key in ids, key
    assert ids["trunkLeanMeanDeg"] < ids["modelTrunkLeanMeanDeg"] - 2   # the model's hunch is taken out of the carried body
    again, _ = run_motion(made, engine, "unbiased", world, hips, {"words": "A woman stands and nods", "seconds": 1.5, "source": "words"})
    assert json.loads((again / "motion.json").read_text())["stanceTurnedDeg"] == {}   # only a film from the reference picture has a known stance


def test_the_engines_trunk_offset_is_taken_out_in_the_facing_of_the_hips(engine):
    """An engine says its retarget leans the trunk -8° off its source skeleton's: the upper body turns back by it about the hips' lateral axis,
    whichever way the hips face, so the hips-to-neck lean moves by exactly 8° and the legs do not move."""
    body = engine["body"]
    frames = 6
    world = rest_world(frames)
    yaw = np.array([0.0, 30.0, 60.0, 90.0, 150.0, 200.0])
    for name in ("Hips", *M.STANCE_JOINTS):
        world[:, M.ORDER.index(name)] = ry(yaw) @ rx(np.full(frames, 5.0)) if name != "Hips" else ry(yaw)
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    fixed = M.trunk_offset_removed(body, world, -8.0)
    lean = lambda w: M.stance(body, w, hips, M.posed(body.joints, M.carried(body, w)[1], hips - body.head("root")))["leanMeanDeg"]  # noqa: E731
    assert abs((lean(fixed) - lean(world)) - 8.0) < 0.05
    assert np.allclose(fixed[:, M.ORDER.index("LeftUpLeg")], world[:, M.ORDER.index("LeftUpLeg")]) and np.allclose(fixed[:, M.ORDER.index("Hips")], world[:, M.ORDER.index("Hips")])
    assert M.trunk_offset_removed(body, world, 0.0) is world


def test_the_reference_stance_is_the_poses_turn_not_the_bind_orientation(made, engine):
    """The character's nodes carry their bind orientation (bone frames tens of degrees off the axes): taking the idle pose's world rotation for its turn
    sent the trunk 20 to 60° off the pose (and the head's pitch with it). The turn is the world rotation with the bind taken off: small for an idle."""
    loaded = G.read(made["rig"] / "character.glb")
    body = engine["body"]
    bind = {n: np.degrees(Rot.from_matrix(body.joints.bind[body.joints.index(M.PRIMARY[n]), :3, :3]).magnitude()) for n in M.STANCE_JOINTS}
    assert max(bind.values()) > 10   # the trap is there: the bind has orientation of its own
    ref = M.reference_stance(loaded, body)
    assert all(np.degrees(Rot.from_matrix(ref[n]).magnitude()) < 15 for n in M.STANCE_JOINTS), {n: np.degrees(Rot.from_matrix(ref[n]).magnitude()) for n in ref}
    numbers = M.reference_numbers(loaded, body)
    assert abs(numbers["headPitchDeg"]) < 15


def film_doc(points: dict[str, np.ndarray], camera: tuple[float, float, float, float], frames: int, every: int = 12, drop: tuple[str, ...] = (), score: float = 0.9):
    """A film.json for these carried points (T, 3) seen by a scaled orthographic camera (sgn, s, tu, tv): every `every`-th frame, the points named."""
    sgn, s, tu, tv = camera
    out = []
    for f in range(0, frames, every):
        shown = {n: [round(tu + sgn * s * p[f, 0], 2), round(tv - s * p[f, 1], 2), score] for n, p in points.items() if n not in drop}
        out.append({"frame": f * 24 // 30, "time": round(f / 30, 3), "points": shown})
    return {"schema": F.SCHEMA, "width": 704, "height": 1216, "fps": 24, "every": every, "frames": out, "missing": []}


def test_the_film_is_read_checked_and_a_camera_is_fitted_to_what_does_not_move(engine):
    body = engine["body"]
    frames = 60
    world = rest_world(frames)
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    _, deltas = M.carried(body, world)
    points = F.positions(body, M.posed(body.joints, deltas, hips - body.head("root")))
    truth = (-1.0, 520.0, 352.0, 1100.0)    # her right on the image's left: a camera the fit must find, mirror included
    doc = film_doc(points, truth, frames)
    film = F.Film(doc)
    camera = F.camera_of(points, film, frames)
    assert camera.sgn == -1.0 and np.allclose(camera.scale, 520.0, rtol=2e-3) and np.allclose(camera.tu, 352.0, atol=0.6) and np.allclose(camera.tv, 1100.0, atol=0.6)
    miss = F.residuals(points, film, camera)
    assert all(np.abs(r[w > 0.9]).max() < 0.7 for r, w in miss.values())     # every point lands where it is read
    for bad, words in (({"schema": "x"}, "is not a"), ({**doc, "frames": doc["frames"][:1]}, "fewer than two"), ({**doc, "frames": doc["frames"][::-1]}, "time order")):
        with pytest.raises(ValueError, match=words):
            F.Film(bad)


def test_the_motion_is_fitted_to_the_film_arms_by_ik_feet_staying_planted(engine):
    """The film shows the right arm turned 14° about the shoulder in the picture's plane: the arm's IK puts the wrist and the elbow there (in
    the camera's plane, the depth the carry's), nothing else of the body moves off its place, no corrections where the film was not read, and the
    planted feet stay where they were planted."""
    body = engine["body"]
    frames = 90
    world, hips, _, _ = arm_raise(body, frames)
    offsets = hips - body.head("root")
    plant = M.plant(body, world, offsets, False)
    _, deltas = M.carried(body, world)
    before = F.positions(body, M.posed(body.joints, deltas, offsets))
    shown = {n: p.copy() for n, p in before.items()}
    turn = Rot.from_rotvec([0.0, 0.0, np.radians(14.0)]).as_matrix()   # the arm turned 14° about the shoulder in the picture's plane: reachable whatever its length
    for name in ("right_wrist", "right_elbow"):
        shown[name] = before["right_shoulder"] + (before[name] - before["right_shoulder"]) @ turn.T
    truth = (1.0, 560.0, 352.0, 1120.0)
    doc = film_doc(shown, truth, frames, drop=("left_wrist", "left_elbow", "left_hand_middle_4", "right_hand_middle_4", "left_hip", "right_hip", "left_knee", "right_knee"))
    film = F.Film(doc)
    fitted = F.fit(body, world, offsets, film, lambda: M.plant(body, world, offsets, False))
    _, deltas = M.carried(body, world)
    after = F.positions(body, M.posed(body.joints, deltas, offsets))
    row = fitted["joints"]["right_wrist"]
    assert row["beforeMeanCm"] > 8.0 and row["afterMeanCm"] < 1.5, row
    assert fitted["joints"]["right_elbow"]["afterMeanCm"] < fitted["joints"]["right_elbow"]["beforeMeanCm"]
    assert np.abs(after["left_wrist"] - before["left_wrist"]).max() < 2e-3   # the arm the film did not show is as it was carried
    assert np.abs(after["left_ankle"] - before["left_ankle"]).max() < 0.01 and np.abs(after["right_ankle"] - before["right_ankle"]).max() < 0.01   # feet where they were planted
    assert abs(float(np.linalg.norm(after["right_wrist"] - after["right_elbow"]) - np.linalg.norm(before["right_wrist"] - before["right_elbow"]))) < 2e-3   # a forearm keeps its length


def test_a_film_with_no_pose_to_fit_to_leaves_the_motion_and_says_so(made, engine):
    """The op with a film.json whose points are the carried ones: nothing to correct, so the motion is as without it, with the film's numbers written."""
    body = engine["body"]
    world, hips = walk(body, seconds=2.0)
    out, result = run_motion(made, engine, "filmless", world, hips, {"words": "A person walks forward", "seconds": 2.0, "source": "video-model"})
    doc = json.loads((out / "motion.json").read_text())
    assert doc["film"] is None   # no film.json given: said so, and carried as made


def test_the_film_never_lowers_the_pelvis_and_never_wrings_the_forearm(engine):
    """Vision's hips sit lower on the body than the rig's hip joints, for the whole clip (7 cm on a real film): read as a miss, that lowers the pelvis
    into a crouch the film does not show, and the film cannot see a knee's bend anyway. The pelvis is lifted by hips that stand higher, never lowered; an
    arm swung to its points keeps its pronation (the forearm's twist against the upper arm)."""
    body = engine["body"]
    frames = 90
    world, hips, _, _ = arm_raise(body, frames)
    offsets = hips - body.head("root")
    M.plant(body, world, offsets, False)
    _, deltas = M.carried(body, world)
    before = F.positions(body, M.posed(body.joints, deltas, offsets))
    base = offsets.copy()

    def fitted(hip_shift: float):
        w, o = world.copy(), offsets.copy()
        shown = {n: p.copy() for n, p in before.items()}
        for side in ("left", "right"):
            shown[f"{side}_hip"][:, 1] += hip_shift
        turn = Rot.from_rotvec([0.0, 0.0, np.radians(14.0)]).as_matrix()
        for name in ("right_wrist", "right_elbow"):
            shown[name] = before["right_shoulder"] + (before[name] - before["right_shoulder"]) @ turn.T
        doc = film_doc(shown, (1.0, 560.0, 352.0, 1120.0), frames, drop=("left_wrist", "left_elbow", "left_hand_middle_4", "right_hand_middle_4", "left_knee", "right_knee"))
        report = F.fit(body, w, o, F.Film(doc), lambda: M.plant(body, w, o, False))
        return report, w, o

    low, w_low, o_low = fitted(-0.07)   # the film's hips 7 cm under the carried ones
    assert low["pelvisLiftMm"][0] >= 0.0 and low["pelvisLiftMm"][1] <= 1e-6, low["pelvisLiftMm"]
    assert np.abs(o_low[:, 1] - base[:, 1]).max() < 2e-3
    high, _, o_high = fitted(0.03)      # hips 3 cm over: lifted, by no more than that
    assert 5.0 < high["pelvisLiftMm"][1] <= 31.0 and o_high[:, 1].min() > base[:, 1].min() - 2e-3   # asked up by 3 cm (its legs already stand at their reach here: planting holds it there), never down
    # pronation (the twist of the hand against the upper arm about the forearm's bind axis) as it was before the swing
    j = body.joints
    axis = body.head("wrist.R") - body.head("lowerarm01.R")
    axis /= np.linalg.norm(axis)
    pronation = lambda w: np.degrees(D.twist_angle(np.swapaxes(w[:, M.ORDER.index("RightArm")], -1, -2) @ w[:, M.ORDER.index("RightHand")], axis))  # noqa: E731
    assert np.abs(pronation(w_low) - pronation(world)).max() < 3.0, np.abs(pronation(w_low) - pronation(world)).max()


def _posed_points(body, world, hips):
    offsets = hips - body.head("root")
    _, deltas = M.carried(body, world)
    skin = M.posed(body.joints, deltas, offsets)
    return offsets, skin, F.positions(body, skin)


def test_the_forearms_twist_is_held_to_the_plan_range_and_its_excess_is_moved_not_dropped(engine):
    """A hand rolled 150° about a forearm whose elbow is bent 60°: past the plan's pronation range, which reads as a broken wrist. The upper arm takes the roll
    (about its own axis: the elbow and the hand do not move), so the twist lands inside the range and the hand is where and as it was."""
    body = engine["body"]
    frames = 5
    world = rest_world(frames)
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    ix = M.ORDER.index
    world[:, ix("RightForeArm")] = rz(np.full(frames, -60.0))
    axis = body.head("wrist.R") - body.head("lowerarm01.R")
    axis /= np.linalg.norm(axis)
    twist = M._turns(np.einsum("tij,j->ti", world[:, ix("RightForeArm")], axis), np.full(frames, np.radians(150.0)))
    for name in M.ORDER:
        if name.startswith("RightHand"):
            world[:, ix(name)] = twist @ world[:, ix("RightForeArm")]
    _, _, before = _posed_points(body, world, hips)
    lo, hi = M.plan_ranges()["pronation"]
    fixed, report = M.clamp_pronation(body, world)
    assert report["overBeforeDeg"] > 20 and report["overAfterDeg"] < 0.75, report
    assert report["upperArmRollDeg"] > 20, report                                  # the excess went up the arm
    _, _, after = _posed_points(body, fixed, hips)
    for name in ("right_elbow", "right_wrist", "right_hand_middle_4"):
        assert np.abs(after[name] - before[name]).max() < 0.005, name                # nothing of the arm or the hand moved
    G_ = M.carried(body, fixed)[0]
    assert M.out_of_range(body.joints, G_)["forearmTwist"] < 0.75
    assert np.allclose(M.clamp_pronation(body, rest_world(frames))[0], rest_world(frames))   # a motion inside the range is left as it is


def test_a_raised_hand_is_brought_back_to_where_the_motion_model_has_it(engine):
    """The trunk's corrections turn the arms hanging from the chest: a hand held above the shoulder ends lower than the model's skeleton has it. The reach
    correction puts the shoulder-to-hand vector back (the raised arm only; the hanging arm is left)."""
    body = engine["body"]
    frames = 40
    raw = rest_world(frames)
    for name in M.ORDER:
        if name.startswith(("RightArm", "RightForeArm", "RightHand")):
            raw[:, M.ORDER.index(name)] = rz(np.full(frames, -150.0))
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    turned = M.trunk_offset_removed(body, raw, -14.0)            # the lean correction turns the chest and what hangs from it
    offsets, _, before = _posed_points(body, turned, hips)
    places = F.engine_places(body, raw, hips)
    vector = places["RightHand"] - places["RightArm"]
    miss = lambda p: np.abs(vector - (p["right_wrist"] - p["right_shoulder"])).max()   # noqa: E731
    assert miss(before) > 0.02
    left_before = before["left_wrist"] - before["left_shoulder"]
    report = F.reach(body, turned, offsets, raw, hips)
    _, _, after = _posed_points(body, turned, hips)
    assert miss(after) < 0.012 < miss(before), (miss(before), miss(after))
    assert report["right"]["dropAfterCm"] < report["right"]["dropBeforeCm"] and report["right"]["framesCorrected"] > 10
    assert np.abs((after["left_wrist"] - after["left_shoulder"]) - left_before).max() < 1e-6      # the arm that hangs was not touched


def test_skin_through_skin_is_pushed_out_along_the_way_it_went_in(engine):
    """An arm swung into the flank: the crossing measure finds it buried, the contact pass swings the arm back out and the measure falls, the trunk and the
    hips untouched."""
    from anatomy.grow import deform as Dm

    body = engine["body"]
    frames = 6
    world = rest_world(frames)
    for name in M.ORDER:
        if name.startswith(("LeftArm", "LeftForeArm", "LeftHand")):
            world[:, M.ORDER.index(name)] = rz(np.full(frames, -80.0)) @ ry(np.full(frames, 60.0))
    hips = np.tile(M.rest_positions(body)[0], (frames, 1))
    offsets = hips - body.head("root")
    rows = np.flatnonzero(Dm.crossings(body.positions, body.faces, np.arange(len(body.positions))) <= 0)

    def deepest():
        _, deltas = M.carried(body, world)
        skin = M.posed(body.joints, deltas, offsets)
        return max(float(Dm.crossings(R.lbs(body.positions, body.ids, body.weights, skin[f]), body.faces, rows).max()) for f in range(frames))

    start = deepest()
    trunk = world[:, M.ORDER.index("Spine1")].copy()
    report = M.contact_pass(body, world, offsets, lambda: M.plant(body, world, offsets, False))
    assert start > 0.012, start                                       # the trap is there
    assert deepest() < 0.5 * start and report["passMm"][-1] < report["passMm"][0], (start, deepest(), report)
    assert np.allclose(world[:, M.ORDER.index("Spine1")], trunk)


def test_a_walk_has_its_feet_planted_on_the_characters_soles(made, engine):
    """A walk whose feet float 14 mm over the floor and slide back at 8 cm/s while they are down: the carry plants them, measured on the
    character's own skin from the written file."""
    body = engine["body"]
    world, hips = walk(body, seconds=3.0, lift_mm=14.0, slide=0.08)
    out, result = run_motion(made, engine, "walk", world, hips, {"words": "A person walks forward", "seconds": 3.0, "source": "words"})
    metrics = {m["id"]: m["value"] for m in json.loads((out / "motion.metrics.json").read_text())["metrics"]}
    gates = {g["id"]: g for g in json.loads((out / "motion.metrics.json").read_text())["gates"]}
    assert metrics["slideBeforeMm"] > 20 and metrics["soleOffMm"] < SOLE_OK and metrics["slideMm"] < SLIDE_OK and metrics["footDown"] > 40
    assert result["clip"] == "walks-forward" and result["missed"] == [], [g for g in gates.values() if not g["ok"]]
    loaded = G.read(out / "character.glb")
    assert sorted(loaded.clips) == sorted([*C.NAMES, "walks-forward"]) and G.problems(out / "character.glb") == []
    # the soles from the written file: while a foot is down its lowest point is on the floor and does not move
    floor = engine["body"].floor
    lows = []
    for t in np.arange(0, 3.0, 1 / 30):
        v, _, _ = G.pose_at(loaded, "walks-forward", float(t))
        lows.append([v[engine["body"].feet[s], 1].min() for s in "LR"])
    lows = np.array(lows)
    assert lows.min() > floor - 0.003 and np.sum(np.abs(lows - floor) < 0.002) > 40
    assert (out / "look.png").stat().st_size > 1000 and json.loads((out / "motion.json").read_text())["clip"] == "walks-forward"


def test_a_leg_that_would_stretch_lowers_the_pelvis_instead(made, engine):
    body = engine["body"]
    world, hips = walk(body, seconds=1.0, rise_mm=40.0)
    offsets = hips - body.head("root")
    info = M.plant(body, world, offsets, False)  # changes the rotations and the offsets in place
    assert info["pelvisLoweredMm"] > 15 and info["frames"]["L"] > 10
    _, d_ = M.carried(body, world)
    skin = M.posed(body.joints, d_, offsets)
    feet = M.sole_points(body, skin)
    low = np.array([feet[s][..., 1].min(axis=1) for s in "LR"])
    held = [info["core"][s] for s in "LR"]  # the frames a foot is held whole, not the eased ends of its stretches
    assert all(held[i].sum() > 5 and np.abs(low[i][held[i]] - body.floor).max() < 0.003 for i in range(2))
    assert low.min() > body.floor - 0.003  # nothing under the floor


def test_a_loop_closes_and_a_broken_take_fails_its_checks(made, engine):
    body = engine["body"]
    world, hips = walk(body, seconds=2.0, travel=0.0)  # in place, a treadmill: the stance foot goes back under the body
    out, result = run_motion(made, engine, "loop", world, hips, {"words": "walk in place", "seconds": 2.0, "loop": True, "inPlace": True})
    gates = {g["id"]: g for g in json.loads((out / "motion.metrics.json").read_text())["gates"]}
    assert gates["loopSeam"]["ok"] and gates["loopSeam"]["value"] < 1.5, gates["loopSeam"]
    loaded = G.read(out / "character.glb")
    times = max((c[2] for c in loaded.clips["walk-in-place"]["channels"]), key=len)
    assert len(times) == 61 and loaded.clips["walk-in-place"]["extras"]["loop"] is True
    q = [c for c in loaded.clips["walk-in-place"]["channels"] if c[1] == "rotation"]
    assert all(np.allclose(c[3][0], c[3][-1], atol=1e-6) or np.allclose(c[3][0], -c[3][-1], atol=1e-6) for c in q)  # each loop ends on its first key
    # a take with a joint broken (a flipped frame) and a wrong length fails its checks in words, and the numbers are still written
    world2, hips2, *_ = arm_raise(body, 30)
    world2[15, M.ORDER.index("LeftArm")] = rz(179.0) @ world2[15, M.ORDER.index("LeftArm")]
    world2[:, M.ORDER.index("LeftForeArm")] = rz(170.0)  # an elbow bent far past its range (a knee would be solved again by the planting and the contact pass)
    out2, result2 = run_motion(made, engine, "broken", world2, hips2, {"words": "raises both arms", "seconds": 10.0})
    gates2 = {g["id"]: g for g in json.loads((out2 / "motion.metrics.json").read_text())["gates"]}
    assert not gates2["jointRange"]["ok"] and not gates2["length"]["ok"] and not gates2["noFlip"]["ok"]
    assert "Joints stay within the plan's ranges" in result2["missed"] or any("ranges" in f for f in result2["missed"])


def test_a_rig_with_hair_needs_its_hair_files_and_another_characters_rig_is_refused(made, engine):
    world, hips, *_ = arm_raise(engine["body"], 10)
    with pytest.raises(ValueError, match="hair joints but hair.cards.glb and hair.rig.json were not given"):
        run_motion(made, engine, "nohair", world, hips, {"words": "raises an arm"}, hair=False)
    # a rig.glb made on another body (every joint 5 cm to the side) is not this character's
    from pygltflib import GLTF2

    other = made["tmp"] / "other-rig.glb"
    g = GLTF2().load(str(engine["out"] / "rig.glb"))
    g.nodes[0].translation = [g.nodes[0].translation[0] + 0.05, *g.nodes[0].translation[1:]]
    g.save_binary(str(other))
    with pytest.raises(ValueError, match="another character's rig"):
        M.check_engine_rig(other, engine["body"])


def test_params_and_names_are_checked_in_words():
    from anatomy.ops import grow_motion

    assert grow_motion.params({"words": "  waves  ", "seconds": 4})["words"] == "waves"
    for bad, words in (({"speed": 2}, "no param speed"), ({"source": "mocap"}, "video-model"), ({"seconds": 99}, "from 0.5 to 60"), ({"loop": 1}, "true or false")):
        with pytest.raises(ValueError, match=words):
            grow_motion.params(bad)
    taken = set(C.NAMES)
    assert M.clip_name("walk", taken) == "walk-2" and M.clip_name("", taken) == "motion" and M.clip_name("A person waves!", taken) == "waves"
    long = M.clip_name("walks forward and waves with the right hand while looking around the room", taken)
    assert len(long) <= 40 and not long.endswith("-") and long.startswith("walks-forward-and-waves") and "the-right-hand-while".startswith(long[-3:]) is False


def test_plan_ranges_are_read_from_the_plan():
    r = M.plan_ranges()
    assert r["humeroulnar"] == (-15.0, 165.0) and r["knee"] == (-15.0, 165.0) and r["pronation"] == (-100.0, 100.0) and r["wrist"] == (-70.0, 80.0)


def test_correctives_are_keyed_by_the_rigs_rule_and_only_when_it_has_them(engine):
    """The face at rest; the rig's `corr_…` shapes keyed from the joint angles by deform.weights_of (its own rule), matched by name."""
    import dataclasses

    body = engine["body"]
    T_ = 6
    deltas = np.broadcast_to(np.eye(3), (T_, len(body.joints.names), 3, 3)).copy()
    arm = body.joints.index("upperarm01.L")
    deltas[:, arm] = rz(np.linspace(0.0, -70.0, T_))  # the left arm lowered through the armDown keys
    elbow = body.joints.index("lowerarm01.L")
    deltas[:, elbow] = ry(np.linspace(0.0, 120.0, T_))  # and the elbow bent
    corr = [k for k, n in enumerate(body.morphs) if n.startswith("corr_")]
    assert corr, "the rig under test carries correctives"
    w = M.corrective_weights(body, deltas)
    face = [k for k in range(len(body.morphs)) if k not in corr]
    assert w.shape == (T_, len(body.morphs)) and not w[:, face].any(), "the face stays at rest"
    keyed = D.weights_of(body.joints, deltas)
    names = [n for n, *_ in D.corrective_names(body.joints)]
    assert np.allclose(w[:, corr], keyed[:, [names.index(body.morphs[k]) for k in corr]]) and w[:, corr].max() > 0.5
    bare = dataclasses.replace(body, morphs=body.morphs[:52])
    assert not M.corrective_weights(bare, deltas).any()  # a rig without them: nothing keyed
    unknown = dataclasses.replace(body, morphs=[*body.morphs, "corr_wing"])
    with pytest.raises(ValueError, match="not one the rule keys"):
        M.corrective_weights(unknown, deltas)


def test_skin_in_skin_is_measured_and_a_motion_with_a_flipped_joint_is_caught():
    def cube(low, high):
        v = np.array([[x, y, z] for x in (low, high) for y in (low, high) for z in (low, high)], float)
        f = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
        # outward: each triangle turned to face away from the cube's centre
        c = v.mean(axis=0)
        for k, tri in enumerate(f):
            if np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]]) @ (v[tri].mean(axis=0) - c) < 0:
                f[k] = tri[[0, 2, 1]]
        return v, f
    a, fa = cube(-1.0, 1.0)
    b, fb = cube(0.5, 1.5)
    points, faces = np.concatenate([a, b]), np.concatenate([fa, fb + 8])
    depth = D.crossings(points, faces, np.arange(16))
    # each cube has one corner inside the other (A's (1, 1, 1), B's (0.5, 0.5, 0.5)); every other corner is in the open
    assert depth[7] > 0.4 and depth[8] > 0.4 and np.all(depth[:7] == 0) and np.all(depth[9:] == 0), depth
    assert D.crossings(a, fa, np.arange(8)).max() == 0  # one cube alone has nothing in itself
    ok = np.broadcast_to(np.eye(3), (5, 3, 3, 3)).copy()
    assert M.rotation_faults(ok) == {"badFrames": 0.0, "maxStepDeg": 0.0}
    flipped = ok.copy()
    flipped[2, 1] = R.rotation([0, 1, 0], 170.0)
    flipped[3, 1] = flipped[2, 1]
    assert M.rotation_faults(flipped)["maxStepDeg"] > 160
    assert M.rotation_faults(flipped, body=1)["maxStepDeg"] == 0  # a joint past the body's (a hair link) is left out
    broken = ok.copy()
    broken[1, 0] = np.nan
    broken[3, 2] = np.diag([2.0, 1.0, 1.0])  # not a rotation
    assert M.rotation_faults(broken)["badFrames"] == 2


def test_the_reference_picture_is_the_whole_character_on_plain_grey_at_the_canvas_shape(made):
    from PIL import Image

    from anatomy.grow.cli import run

    inputs = made["tmp"] / "picture-in"
    inputs.mkdir()
    (inputs / "character.glb").write_bytes((made["rig"] / "character.glb").read_bytes())
    out = made["tmp"] / "picture-out"
    result = run("grow_motion_picture", inputs, out, {"width": 704, "height": 1216}, quiet=True)
    picture = np.asarray(Image.open(out / "reference.png").convert("RGB"))
    assert picture.shape == (1216, 704, 3) and result["pose"] == "idle"
    assert all(np.abs(picture[y, x].astype(int) - 128).max() <= 1 for y, x in ((0, 0), (-1, -1), (0, -1), (-1, 0)))  # plain mid-grey in the corners
    gates = json.loads((out / "reference.metrics.json").read_text())["gates"]
    assert gates[0]["ok"] and gates[0]["value"] >= 0.03, gates  # the head and the feet are inside with a margin
    assert result["margin"] < 0.2  # and the figure fills the frame
    facts = json.loads((out / "reference.json").read_text())
    assert facts["hair"] is False and "without hair" in facts["note"]
    # the camera the picture was drawn with, written exactly: the skull's top and the soles land on the picture's own top and bottom rows
    cam = facts["camera"]
    assert cam["kind"] == "orthographic" and cam["intrinsics"] is None and cam["tile"] == 1216 and cam["cropLeft"] == (1216 - 704) // 2
    body0 = M.body_of(G.read(made["rig"] / "character.glb"))
    pose, _, v = M.posed_parts(G.read(made["rig"] / "character.glb"), "idle", 0.0, "ref", np.zeros(3), M.REFERENCE_WITHOUT)
    up, centre = np.array(cam["up"]), np.array(cam["centre"])
    row = lambda p: (cam["tile"] - 1) / 2 - ((p - centre) @ up) * cam["pixelsPerMetre"]  # noqa: E731
    drawn = np.nonzero((np.abs(picture.astype(int) - 128).max(axis=2) > 6).any(axis=1))[0]
    assert abs(row(v[v[:, 1].argmax()]) - drawn[0]) < 3 and abs(row(v[v[:, 1].argmin()]) - drawn[-1]) < 3, (row(v[v[:, 1].argmax()]), drawn[0], row(v[v[:, 1].argmin()]), drawn[-1])
    loaded = G.read(made["rig"] / "character.glb")
    shown, _, _ = M.posed_parts(loaded, "idle", 0.0, "ref", np.zeros(3), M.REFERENCE_WITHOUT)
    assert not any(part.name.startswith(("hair_", "scalp_")) for part in shown)
    everything, _, _ = M.posed_parts(loaded, "idle", 0.0, "ref", np.zeros(3))
    assert len(everything) >= len(shown) and ("hair" not in loaded.inner or len(everything) > len(shown))
    with pytest.raises(ValueError, match="at most its height"):
        run("grow_motion_picture", inputs, made["tmp"] / "bad", {"width": 1216, "height": 704}, quiet=True)
