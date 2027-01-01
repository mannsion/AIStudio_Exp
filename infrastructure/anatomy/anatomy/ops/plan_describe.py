"""Describes a body plan's dials for one sex (docs/design.md §5, §11): what the app's Dials panel and the agent's
`anatomy.describe` read. Params: `plan` (a plan name under anatomy/plans or a plan folder; default `human`), `sex` (F or M;
default F). Writes `describe.json` and returns the same object: { plan, label, sexes, groups (dials meta `groups`), dials:
[{ id, group, label, kind, unit, min, max, step, options, auto, default, note }] (the default resolved for that sex: a `"mean"`
default is plan.json's size mean; an `auto` dial has `auto: true` and `default: null`, unset means the model derives it), poses: [{ id, label }], counts (anatomy/plan/validate.py `counts`) }.
"""

from __future__ import annotations

import json
from typing import Any

from anatomy.job import Job
from anatomy.plan.resolve import defaults
from anatomy.plan.schema import SEXES, Plan, load_plan
from anatomy.plan.validate import counts

OP = "plan_describe"
FIELDS = ("group", "label", "kind", "unit", "min", "max", "step", "options", "note")


def describe(plan: Plan, sex: str = "F") -> dict[str, Any]:
    if sex not in SEXES:
        raise ValueError(f"sex must be F or M, not {sex!r}.")
    values = defaults(plan, sex)
    dials = []
    for did, rec in plan.bases("dials").items():
        d = {"id": did, **{k: rec.get(k) for k in FIELDS}, "default": values.get(did)}
        d["kind"] = d["kind"] or "number"
        d["auto"] = rec.get("auto") is True
        dials.append(d)
    poses = [{"id": pid, "label": rec.get("label", pid)} for pid, rec in plan.bases("poses").items()]
    return {"plan": plan.name, "label": plan.species.get("label", plan.name), "sexes": plan.species.get("sexes", list(SEXES)),
            "groups": plan.meta.get("dials", {}).get("groups", []), "dials": dials, "poses": poses, "counts": counts(plan)}


def run(job: Job) -> dict[str, Any]:
    out = describe(load_plan(job.params.get("plan", "human")), job.params.get("sex", "F"))
    job.output("describe.json").write_text(json.dumps(out, indent=1))
    return out
