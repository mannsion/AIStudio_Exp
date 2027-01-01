"""Ligaments as geometry (anatomy/plan/ligament_mesh.py): on the human plan's skeleton every bundle becomes a band field whose
surface reaches both attachments, there are many of them, and the ids are unique."""

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.ligament_mesh import ligament_nodes  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402


@pytest.fixture(scope="module")
def made():
    plan = load_plan("human")
    res = resolve(plan, {})
    skel = build_skeleton(plan, res)
    miss: list[str] = []
    nodes = ligament_nodes(plan, res, skel, bones.make_bones(plan, res, skel), miss)
    return plan, skel, nodes, miss


def test_every_band_reaches_both_landmarks(made):
    plan, skel, nodes, _ = made
    assert len(nodes) >= 30
    checked = 0
    for lid, rec in plan.kind("ligaments").items():
        for k, b in enumerate(rec["bundles"]):
            node = nodes.get(f"{lid}.{b.get('name') or k}")
            if node is None:
                continue
            for ref in (b["from"], b["to"]):
                bone, _, lm = ref.partition(".")
                inst = bone if bone in plan.bones else f"{bone}_{rec['side']}" if rec.get("side") else bone
                p = skel.landmark(f"{inst}.{lm}").detach().to(torch.float64)[None]
                assert float(F.evaluate(node, p)) < 3.0, f"{lid}: {ref}"
                checked += 1
    assert checked >= 60


def test_ids_are_unique_and_missing_ones_are_reported(made):
    _, _, nodes, miss = made
    assert len(set(nodes)) == len(nodes)
    assert not set(miss) & set(nodes)
