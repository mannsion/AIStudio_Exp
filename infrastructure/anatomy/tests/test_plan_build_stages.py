"""The resumable body steps on the human plan: the skeleton does not read the fat, chest or states dials, the cache key of a
step holds the dial groups of itself and of the steps before it, and a later step resumes an earlier build as it is."""

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import body, build_cache  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402

PLAN = load_plan("human")


def keys_of(**dials):
    res = resolve(PLAN, dials, 0)
    return build_cache.step_keys(PLAN, res, seed=0, pose={}, dtype=torch.float32, envelope_voxel=2.5,
                                 parts=body.PARTS)


def skeleton_of(**dials):
    return body.grow(PLAN, resolve(PLAN, dials, 0), {}, "skeleton", parts=("bone",))


def test_the_skeleton_ignores_fat_chest_and_state_dials():
    base = skeleton_of()
    for dial, value in (("breast_volume_L", 900.0), ("fat_glutes", 2.0), ("visceral", 2.0), ("arousal", 1.0)):
        other = skeleton_of(**{dial: value})
        assert set(other.skel.bones) == set(base.skel.bones)
        for bone, frame in base.skel.bones.items():
            assert torch.allclose(other.skel.bones[bone], frame), (dial, bone)
        for bone, marks in base.skel.landmarks.items():
            for name, point in marks.items():
                assert torch.allclose(other.skel.landmarks[bone][name], point), (dial, bone, name)


def test_the_cache_key_of_a_step_holds_its_own_and_earlier_groups():
    base = keys_of()
    assert keys_of(fat_glutes=2.0)["skeleton"] == base["skeleton"]
    assert keys_of(fat_glutes=2.0)["muscles"] == base["muscles"]
    assert keys_of(fat_glutes=2.0)["soft"] != base["soft"]
    assert keys_of(stature=1800.0)["skeleton"] != base["skeleton"]
    assert keys_of(stature=1800.0)["soft"] != base["soft"]
    assert PLAN.species["build_groups"]["muscles"] == ["build"]


def test_a_dial_of_no_listed_group_is_a_skeleton_dial_and_skin_and_flesh_are_in_no_key():
    assert build_cache.dial_step(PLAN, "stature") == "skeleton"
    assert build_cache.dial_step(PLAN, "nsfw") == "skeleton"
    assert build_cache.dial_step(PLAN, "fat_glutes") == "soft"
    skin_or_flesh = [d for d, r in PLAN.kind("dials").items() if r.get("group") in build_cache.INERT]
    assert all(build_cache.dial_step(PLAN, d) is None for d in skin_or_flesh)


def test_the_muscles_step_resumes_the_skeleton_build():
    res = resolve(PLAN, {}, 0)
    first = body.grow(PLAN, res, {}, "skeleton", parts=("bone", "muscle"))
    assert first.done == ("skeleton",)
    keys = keys_of()
    build_cache.clear()
    build_cache.remember(keys, "skeleton", first)
    found, covered = build_cache.resume(keys, "muscles")
    assert found is first and covered == {"skeleton"}
    second = body.grow(PLAN, res, {}, "muscles", parts=("bone", "muscle"), resume=found)
    assert second.skel is first.skel and second.bones is first.bones
    assert second.done == ("skeleton", "muscles") and first.done == ("skeleton",)
    assert len(second.muscles) > 0
    build_cache.clear()
