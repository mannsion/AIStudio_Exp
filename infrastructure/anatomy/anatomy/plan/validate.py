"""Plan validation (docs/design.md §4, §5, §11, §14; spec/body-plan-schema.md §7): everything about a plan folder that can be
checked without building a mesh, in plain words.

`validate(plan, generate=True)` returns `{ok, errors, warnings, counts, ledger}`. It checks:

- measures: every `dims` entry of every kind is a well-formed Measure with a `src` or an `unverified` mark (schema.py);
- records: required fields per kind; sides are exactly ["L", "R"]; bones have a known class, a registered generator (not
  segments or measures records), a frame joint that carries them and anchors whose expressions compile; joints join existing
  bones (a sided joint a sided child), hang `at` an anchor of the parent, and have unique DOFs with a valid axis, sign ±1,
  norm/trained ranges lo < hi, and no DOFs exactly when fixed;
- counts: plan.json `counts.bones` against the bone instances that are not segments or measures records (206 for the human);
- resolution: the default dials of each sex resolve (expressions, derived cycles, unknown names), the skeleton builds
  (connected, frames carried, stature closed) and every anchor evaluates;
- generators (`generate`): one dry run per bone instance at the female defaults; the landmarks returned equal the record's
  declared `landmarks`;
- symmetry: sided bones' rest origins mirror within 1e-6 mm;
- dials: id, group, kind, min < max, default in range, and READ by something: an `applies` pattern that matches a resolved
  name, a plan expression reading `dial.<id>`, or a module under anatomy/plan that mentions it (named by `read_by`, or any
  module that reads `dial.<id>`; identity dials are read by resolve.py). A dial no code reads is an error;
- references: `<bone>.<name>` strings in the reference fields of muscles, ligaments, fascia, fat, volumes, skin and seams
  name an existing bone and one of its declared landmarks or anchors;
- kind hooks: `validate_records(plan) -> list[str]` of anatomy.plan.muscles / volumes / fat / skin / sim, when the module is
  there and the plan has records of a kind it covers.
"""
from __future__ import annotations

import fnmatch
import importlib
import re
from pathlib import Path
from typing import Any, Callable

import torch

from . import expr, frames
from .resolve import IDENTITY, defaults, dial_specs, resolve
from .schema import Plan, PlanError, SEXES, SIDES, iter_measures, ledger, load_plan, measure_issues
from .skeleton import AXES, anchor_local, build_skeleton

PLAN_DIR = Path(__file__).resolve().parent
CLASSES = ("long", "short", "flat", "irregular", "vertebra", "rib", "sesamoid", "digit", "segment", "measures")
FRAMELESS = ("segment", "measures")  # classes with no generator (and, for measures records, no frame)
REQUIRED = {
    "bones": ("class",),
    "joints": ("type", "parent", "child", "at", "dofs"),
    "dials": ("group", "kind"),
}
DIAL_KINDS = ("number", "choice", "bool")
TRANSLATIONS = ("TX", "TY", "TZ")
REF_KINDS = ("muscles", "ligaments", "fascia", "fat", "volumes", "skin", "seams")
REF_FIELDS = ("origin", "insertion", "via", "from", "to", "at", "landmark", "path", "line")
REF_SKIP = ("note", "src", "label", "id")
REF = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*$")
HOOKS = {"muscles": ("muscles",), "volumes": ("volumes",), "fat": ("fat",), "skin": ("skin", "seams"), "sim": ("states",)}
SYMMETRY_MM = 1e-6


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def counts(plan: Plan) -> dict[str, int]:
    """How many of each thing the plan holds (instances, sides expanded)."""
    bones = plan.bones.values()
    return {
        "bones": sum(1 for r in bones if r.get("class") not in FRAMELESS),
        "segments": sum(1 for r in bones if r.get("class") == "segment"),
        "measures_records": sum(1 for r in bones if r.get("class") == "measures"),
        "joints": len(plan.joints),
        "dofs": sum(len(j.get("dofs") or []) for j in plan.joints.values() if isinstance(j.get("dofs") or [], list)),
        "muscles": len(plan.kind("muscles")),
        "ligaments": len(plan.kind("ligaments")),
        "volumes": len(plan.kind("volumes")),
        "fat_regions": len(plan.kind("fat")),
        "dials": len(plan.kind("dials")),
        "measures": sum(1 for _ in iter_measures(plan)),
        "unverified": len(ledger(plan)),
    }


def _compiles(v: Any, where: str, errors: list[str]) -> None:
    """Every expression in a plan value (number, string or nested list) compiles."""
    if isinstance(v, str):
        try:
            expr.compile_expr(v)
        except expr.ExprError as e:
            errors.append(f"{where}: {e}")
    elif isinstance(v, (list, tuple)):
        for x in v:
            _compiles(x, where, errors)
    elif isinstance(v, bool) or not isinstance(v, (int, float)):
        errors.append(f"{where}: {v!r} is not a number or an expression.")


def _vector(v: Any, where: str, errors: list[str]) -> None:
    if not isinstance(v, list) or len(v) != 3:
        errors.append(f"{where}: must be [x, y, z].")
        return
    _compiles(v, where, errors)


# ------------------------------------------------------------------------------------------------------------- records


def _check_sides(plan: Plan, errors: list[str]) -> None:
    for kind in plan.records:
        for base, rec in plan.bases(kind).items():
            sides = rec.get("sides")
            if sides is not None and list(sides) != list(SIDES):
                errors.append(f"{kind} {base}: sides must be {list(SIDES)} (paired, authored for the left), not {sides!r}.")


def _check_required(plan: Plan, errors: list[str]) -> None:
    for kind, fields in REQUIRED.items():
        for base, rec in plan.bases(kind).items():
            for f in fields:
                if f not in rec:
                    errors.append(f"{kind} {base}: `{f}` is missing.")


def _check_bones(plan: Plan, gens: dict[str, Any], errors: list[str], warnings: list[str]) -> None:
    joints = plan.bases("joints")
    for base, rec in plan.bases("bones").items():
        where = f"bones {base}"
        cls = rec.get("class")
        if cls is not None and cls not in CLASSES:
            errors.append(f"{where}: class {cls!r} is not one of {', '.join(CLASSES)}.")
        if cls not in FRAMELESS:
            name = rec.get("generator")
            if not name:
                errors.append(f"{where}: `generator` is missing.")
            elif name not in gens:
                errors.append(f"{where}: generator {name!r} is not registered (anatomy/plan/bones/ has {_plural(len(gens), 'generator')}).")
        if cls != "measures":
            f = rec.get("frame")
            if f == "root":
                pass
            elif not isinstance(f, dict) or not isinstance(f.get("joint"), str):
                errors.append(f"{where}: `frame` must be \"root\" or {{\"joint\": <joint id>}}, not {f!r}.")
            elif f["joint"] not in joints:
                errors.append(f"{where}: frame joint {f['joint']!r} does not exist.")
            elif joints[f["joint"]].get("child") != base:
                errors.append(f"{where}: frame joint {f['joint']!r} carries {joints[f['joint']].get('child')!r}, not this bone.")
        anchors = rec.get("anchors") or {}
        if not isinstance(anchors, dict):
            errors.append(f"{where}: `anchors` must be an object of name → {{pos, rot}}.")
            anchors = {}
        for name, spec in anchors.items():
            if not isinstance(spec, dict):
                errors.append(f"{where}: anchors.{name} must be {{pos, rot}}.")
                continue
            _vector(spec.get("pos", [0, 0, 0]), f"{where}: anchors.{name}.pos", errors)
            _vector(spec.get("rot", [0, 0, 0]), f"{where}: anchors.{name}.rot", errors)
            c = spec.get("contact")
            if c is not None and not isinstance(c, bool):
                _compiles(c, f"{where}: anchors.{name}.contact", errors)
        for name, text in (rec.get("derived") or {}).items():
            if not isinstance(text, str):
                errors.append(f"{where}: derived.{name} must be an expression string.")
            else:
                _compiles(text, f"{where}: derived.{name}", errors)
        marks = rec.get("landmarks")
        if marks is not None and not isinstance(marks, dict):
            errors.append(f"{where}: `landmarks` must be an object of name → {{skin_visible, note}}.")
        elif marks:
            for name, spec in marks.items():
                if not isinstance(spec, dict) or not isinstance(spec.get("skin_visible"), bool):
                    warnings.append(f"{where}: landmarks.{name} has no skin_visible true/false.")


def _range(r: Any, where: str, errors: list[str]) -> None:
    if not isinstance(r, dict):
        errors.append(f"{where}: a range is {{\"F\": [lo, hi], \"M\": [lo, hi]}} or {{\"both\": [lo, hi]}}.")
        return
    keys = [k for k in ("both", *SEXES) if k in r]
    if not keys:
        errors.append(f"{where}: give `both` or `F` and `M` as [lo, hi].")
    for k in keys:
        pair = r[k]
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pair)):
            errors.append(f"{where}.{k}: must be [lo, hi] numbers.")
        elif not pair[0] < pair[1]:
            errors.append(f"{where}.{k}: lo {pair[0]} is not below hi {pair[1]}.")


def _check_joints(plan: Plan, errors: list[str], warnings: list[str]) -> None:
    bones = plan.bases("bones")
    for base, j in plan.bases("joints").items():
        where = f"joints {base}"
        sided = bool(j.get("sides"))
        parent, child = j.get("parent"), j.get("child")
        prec = bones.get(parent) if isinstance(parent, str) else None
        crec = bones.get(child) if isinstance(child, str) else None
        if "parent" in j and prec is None:
            errors.append(f"{where}: parent bone {parent!r} does not exist.")
        if "child" in j and crec is None:
            errors.append(f"{where}: child bone {child!r} does not exist.")
        if crec is not None:
            if sided and not crec.get("sides"):
                errors.append(f"{where}: the joint is sided but its child {child!r} is not.")
            if not sided and crec.get("sides"):
                errors.append(f"{where}: child {child!r} is sided, so the joint needs sides [\"L\", \"R\"] too.")
        if prec is not None and not sided and prec.get("sides"):
            errors.append(f"{where}: parent {parent!r} is sided, so the joint needs sides [\"L\", \"R\"] too.")
        at = j.get("at")
        if prec is not None and "at" in j and at != "origin" and at not in (prec.get("anchors") or {}):
            errors.append(f"{where}: at {at!r} is not an anchor of {parent!r} (nor \"origin\").")
        for key in ("offset", "rest", "rest_world"):
            if key in j:
                _vector(j[key], f"{where}: {key}", errors)
        dofs = j.get("dofs")
        if dofs is None:
            continue
        if not isinstance(dofs, list):
            errors.append(f"{where}: `dofs` must be a list.")
            continue
        fixed = j.get("type") == "fixed"
        if fixed and dofs:
            errors.append(f"{where}: type is fixed but it has {_plural(len(dofs), 'DOF')}.")
        if not fixed and not dofs and "type" in j:
            errors.append(f"{where}: no DOFs, so type must be \"fixed\" (not {j.get('type')!r}).")
        seen: set[str] = set()
        for i, d in enumerate(dofs):
            if not isinstance(d, dict) or not isinstance(d.get("name"), str):
                errors.append(f"{where}: dofs[{i}] needs a name.")
                continue
            dw = f"{where}: DOF {d['name']}"
            if d["name"] in seen:
                errors.append(f"{dw}: the name is used twice.")
            seen.add(d["name"])
            axis = d.get("axis")
            if isinstance(axis, list):
                _vector(axis, f"{dw}: axis", errors)
            elif axis not in AXES and axis not in TRANSLATIONS:
                errors.append(f"{dw}: axis must be X, Y, Z, TX, TY, TZ or a vector [x, y, z], not {axis!r}.")
            sign = d.get("sign", 1)
            if isinstance(sign, bool) or sign not in (1, -1):
                errors.append(f"{dw}: sign must be 1 or -1, not {sign!r}.")
            for key in ("norm", "trained"):
                if key in d:
                    _range(d[key], f"{dw}: {key}", errors)
            if "norm" in d and not (d.get("src") or d.get("unverified") is True or j.get("unverified") is True
                                    or (isinstance(d["norm"], dict) and (d["norm"].get("src") or d["norm"].get("unverified") is True))):
                warnings.append(f"{dw}: norm range has no `src` and no `unverified` mark.")


def _check_dials(plan: Plan, errors: list[str]) -> None:
    # the groups plan_describe lists: a dial in another group is one the app and the agent cannot set
    declared = {g.get("id") for g in ((plan.meta.get("dials") or {}).get("groups") or []) if isinstance(g, dict)}
    for base, d in plan.bases("dials").items():
        where = f"dials {base}"
        if declared and d.get("group") not in declared:
            errors.append(f"{where}: group {d.get('group')!r} is not one of the declared dial groups ({', '.join(sorted(declared))}).")
        kind = d.get("kind", "number")
        if kind not in DIAL_KINDS:
            errors.append(f"{where}: kind {kind!r} is not one of {', '.join(DIAL_KINDS)}.")
            continue
        if kind == "choice":
            options = d.get("options")
            if not isinstance(options, list) or not options:
                errors.append(f"{where}: a choice dial needs `options`.")
            elif d.get("default") not in options:
                errors.append(f"{where}: default {d.get('default')!r} is not one of its options {options}.")
        elif kind == "bool":
            if not isinstance(d.get("default"), bool):
                errors.append(f"{where}: a bool dial's default is true or false, not {d.get('default')!r}.")
        else:
            lo, hi = d.get("min"), d.get("max")
            if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
                errors.append(f"{where}: a number dial needs numeric `min` and `max`.")
                continue
            if not lo < hi:
                errors.append(f"{where}: min {lo} is not below max {hi}.")
            if d.get("auto") is True:
                if d.get("default") is not None:
                    errors.append(f"{where}: an auto dial has no `default` (unset means auto).")
                continue
            for sex in SEXES:
                try:
                    v = defaults(plan, sex)[base]
                except PlanError as e:
                    errors.append(f"{where}: default: {e}")
                    break
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    errors.append(f"{where}: default for {sex} is {v!r}, not a number.")
                elif not lo <= v <= hi:
                    errors.append(f"{where}: default for {sex} is {v:g}, outside [{lo}, {hi}].")


# --------------------------------------------------------------------------------------------------------------- reading


def _strings(v: Any):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)


def _expression_names(plan: Plan) -> set[str]:
    """Every name any expression anywhere in the plan reads (strings that are not expressions are skipped)."""
    out: set[str] = set()
    pools = [r for kind in plan.records for r in plan.bases(kind).values()]
    for s in _strings([pools, plan.species.get("derived", {}), plan.species.get("root", {})]):
        try:
            out |= expr.compile_expr(s).names
        except expr.ExprError:
            continue
    return out


def _module_file(token: str) -> Path | None:
    """A read_by token as a module file under anatomy/plan (`anatomy.plan.fat`, `plan/fat.py`, `bones/spine`, `fat`)."""
    t = token.strip().strip("`'\",;:()")
    for prefix in ("anatomy.plan.", "anatomy/plan/", "plan/", "plan."):
        if t.startswith(prefix):
            t = t[len(prefix):]
            break
    if t.endswith(".py"):
        t = t[:-3]
    t = t.replace(".", "/")
    if not t or ".." in t:
        return None
    path = PLAN_DIR / f"{t}.py"
    return path if path.is_file() else None


def _mentions(text: str, did: str) -> bool:
    return f"dial.{did}" in text or f'"{did}"' in text or f"'{did}'" in text


def _check_dials_read(plan: Plan, names: set[str], errors: list[str]) -> None:
    sources = {p: p.read_text(errors="replace") for p in PLAN_DIR.rglob("*.py") if p.name != "validate.py"}
    exprs = _expression_names(plan)
    for base, d in plan.bases("dials").items():
        if f"dial.{base}" in exprs or d.get("external") is True:  # `external`: read by code outside anatomy/plan (`read_by` says which)
            continue
        hit = False
        for app in d.get("applies") or []:
            if not isinstance(app, dict):
                continue
            if "set" in app and (app["set"] in exprs or any(f"{app['set']}" in t for t in sources.values())):
                hit = True
            for op in ("multiply", "add"):
                if any(fnmatch.fnmatchcase(n, pat) for pat in app.get(op, []) for n in names):
                    hit = True
        if hit:
            continue
        readers: list[Path] = []
        rb = d.get("read_by")
        for token in ([rb] if isinstance(rb, str) else rb or []):
            for word in str(token).split():
                p = _module_file(word)
                if p is not None:
                    readers.append(p)
        if base in IDENTITY:
            readers.append(PLAN_DIR / "resolve.py")
        if any(_mentions(sources.get(p, ""), base) for p in readers):
            continue
        if any(f"dial.{base}" in t for t in sources.values()):
            continue
        named = f" (read_by names {', '.join(str(p.relative_to(PLAN_DIR)) for p in readers)}, which never mention it)" if readers else ""
        errors.append(f"dials {base}: nothing reads this dial: no `applies` pattern matches a resolved name, no plan expression "
                      f"reads dial.{base} and no module under anatomy/plan mentions it{named}. A dial no code reads is a defect.")


# ------------------------------------------------------------------------------------------------------------ references


def _check_references(plan: Plan, errors: list[str]) -> None:
    bones = plan.bases("bones")
    instances = plan.bones
    for kind in REF_KINDS:
        for base, rec in plan.bases(kind).items():
            for f in REF_FIELDS:
                if f not in rec:
                    continue
                for s in _ref_strings(rec[f]):
                    if not REF.match(s):
                        continue
                    bone, _, name = s.partition(".")
                    brec = bones.get(bone) or instances.get(bone)
                    if brec is None:
                        errors.append(f"{kind} {base}: {f} {s!r}: no bone {bone!r}.")
                    elif name != "origin" and name not in (brec.get("landmarks") or {}) and name not in (brec.get("anchors") or {}):
                        errors.append(f"{kind} {base}: {f} {s!r}: {bone!r} declares no landmark or anchor {name!r}.")


def _ref_strings(v: Any):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for k, x in v.items():
            if k not in REF_SKIP:
                yield from _ref_strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _ref_strings(x)


def _check_hooks(plan: Plan, errors: list[str], warnings: list[str]) -> None:
    for module, kinds in HOOKS.items():
        held = [k for k in kinds if plan.kind(k)]
        if not held:
            continue
        name = f"{__package__}.{module}"
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name == name:
                warnings.append(f"{name} is not there yet: {', '.join(held)} records got only the generic checks.")
                continue
            errors.append(f"{name} failed to import: {e}")
            continue
        except Exception as e:  # noqa: BLE001 - a broken module is reported, not raised
            errors.append(f"{name} failed to import: {type(e).__name__}: {e}")
            continue
        hook = getattr(mod, "validate_records", None)
        if not callable(hook):
            warnings.append(f"{name} has no validate_records: {', '.join(held)} records got only the generic checks.")
            continue
        try:
            errors.extend(str(m) for m in hook(plan) or [])
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}.validate_records raised {type(e).__name__}: {e}")


# ------------------------------------------------------------------------------------------------------------- building


def _check_anchors_evaluate(plan: Plan, res, sex: str, errors: list[str]) -> None:
    for bone, rec in plan.bones.items():
        if rec.get("side") == "R":
            continue
        for name in rec.get("anchors") or {}:
            try:
                anchor_local(plan, res, bone, name)
            except Exception as e:  # noqa: BLE001
                errors.append(f"bones {rec['base']}: anchors.{name} at the {sex} defaults: {e}")


def _check_generators(plan: Plan, res, skel, errors: list[str], step: Callable[[int, int], None]) -> None:
    from .bones import make_bone

    items = [(b, r) for b, r in plan.bones.items() if r.get("class") not in FRAMELESS]
    probe = torch.zeros((1, 3), dtype=torch.float32)
    for i, (bone, rec) in enumerate(items):
        step(i, len(items))
        try:
            made = make_bone(plan, res, skel, bone)
            made.world.sdf(probe)
        except Exception as e:  # noqa: BLE001 - every bone is tried; its failure names it
            errors.append(f"bones {bone}: generator {rec.get('generator')!r} failed: {type(e).__name__}: {e}")
            continue
        got = set(made.shape.landmarks)
        declared = set(rec.get("landmarks") or {})
        missing, extra = sorted(declared - got), sorted(got - declared)
        if missing:
            errors.append(f"bones {bone}: landmarks {', '.join(missing)} are declared but generator {rec.get('generator')!r} does not return them.")
        if extra:
            errors.append(f"bones {bone}: generator {rec.get('generator')!r} returns landmarks {', '.join(extra)} the record does not declare.")
    step(len(items), len(items))


def _check_symmetry(plan: Plan, skel, errors: list[str]) -> None:
    S = torch.tensor([-1.0, 1.0, 1.0], dtype=frames.DTYPE)
    for base, rec in plan.bases("bones").items():
        left, right = f"{base}_L", f"{base}_R"
        if not rec.get("sides") or left not in skel.rest or right not in skel.rest:
            continue
        d = float((skel.rest[left][:3, 3] * S - skel.rest[right][:3, 3]).abs().max())
        if d > SYMMETRY_MM:
            errors.append(f"bones {base}: the right origin is {d:.3g} mm off the mirror of the left.")


# ---------------------------------------------------------------------------------------------------------------- entry


def validate(plan: Plan | str | Path, *, generate: bool = True,
             progress: Callable[[str, float, float], None] | None = None) -> dict[str, Any]:
    """Every check above on a plan (or a plan name/folder, loaded first): {ok, errors, warnings, counts, ledger}."""
    report = progress or (lambda stage, value, maximum: None)
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(plan, Plan):
        try:
            plan = load_plan(plan)
        except PlanError as e:
            return {"ok": False, "errors": [f"The plan does not load: {e}"], "warnings": [], "counts": {}, "ledger": []}

    report("records", 0, 6)
    for kind, base, name, v in iter_measures(plan):
        errors.extend(measure_issues(v, f"{kind} {base}: dims.{name}"))
    from .bones import discover

    gens = discover()
    _check_sides(plan, errors)
    _check_required(plan, errors)
    _check_bones(plan, gens, errors, warnings)
    _check_joints(plan, errors, warnings)
    _check_dials(plan, errors)

    n = counts(plan)
    want = (plan.species.get("counts") or {}).get("bones")
    if want is not None and n["bones"] != want:
        errors.append(f"plan.json counts.bones is {want}, but the plan has {_plural(n['bones'], 'bone')} "
                      f"(instances that are not segments or measures records).")

    report("resolve", 1, 6)
    names: set[str] = set()
    built = None
    for sex in SEXES:
        if sex not in plan.species.get("sexes", SEXES):
            continue
        try:
            res = resolve(plan, {"sex": sex})
        except Exception as e:  # noqa: BLE001
            errors.append(f"Resolving the {sex} defaults: {e}")
            continue
        names |= {k for k in res.ns if not k.startswith("dial.")}
        try:
            skel = build_skeleton(plan, res)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Building the {sex} skeleton: {e}")
            continue
        _check_anchors_evaluate(plan, res, sex, errors)
        if built is None:
            built = (res, skel)

    report("dials", 2, 6)
    _check_dials_read(plan, names, errors)
    _check_references(plan, errors)
    _check_hooks(plan, errors, warnings)

    if built is not None:
        res, skel = built
        _check_symmetry(plan, skel, errors)
        if generate:
            _check_generators(plan, res, skel, errors, lambda i, total: report("generators", 3 + 2 * i / max(total, 1), 6))
    elif generate:
        warnings.append("The skeleton did not build, so no generator was run.")
    report("done", 6, 6)
    return {"ok": not errors, "errors": errors, "warnings": warnings, "counts": n, "ledger": ledger(plan)}
