"""Validates a body plan (docs/design.md §11, spec/body-plan-schema.md §7): measures, records, counts, resolution at the default
dials of each sex, the skeleton, a dry run of every bone generator, symmetry, dials that nothing reads and landmark references
(anatomy/plan/validate.py). Params: `plan` (a plan name under anatomy/plans or a plan folder; default `human`), `generate`
(run the generators; default true). Writes `validation.json` ({ok, errors, warnings, counts, ledger}) and `ledger.json` (every
unverified number: kind, id, field, note). Result: { ok, errors, warnings (counts of each), counts, unverified }.
"""

from __future__ import annotations

import json
from typing import Any

from anatomy.job import Job
from anatomy.plan.validate import validate

OP = "plan_validate"


def run(job: Job) -> dict[str, Any]:
    out = validate(job.params.get("plan", "human"), generate=bool(job.params.get("generate", True)), progress=job.progress)
    job.output("validation.json").write_text(json.dumps(out, indent=1))
    job.output("ledger.json").write_text(json.dumps(out["ledger"], indent=1))
    return {"ok": out["ok"], "errors": len(out["errors"]), "warnings": len(out["warnings"]), "counts": out["counts"],
            "unverified": len(out["ledger"])}
