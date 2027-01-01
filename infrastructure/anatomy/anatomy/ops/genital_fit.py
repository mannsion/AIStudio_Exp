"""The genital internals fitted beneath the reconstructed surface and the physiological states as shapes of body.glb (3d-plan.md
B2.14; the method is anatomy/plan/genital_states.py). The openings and structures are found on the shell near their landmarks;
the erectile bodies, the glands, the perineal body and the levator ring are fitted beneath the body mesh, scaled and placed from
the landmarks; each requested state (F `arousal`, M `erection`) is a quasi-static inflation pushing the skin; every state's sizes
are gated against the measured ranges in plans/human/volumes/pelvic.json (`genital_states.gates`) and a size outside its range
fails the job.

Params (contracts/api.ts `GenitalFitParams`): `body` (body.glb, the topology mesh the states are shapes of), `shell` (where the
openings are found), `layers` (layers.glb, carried into the output with the internals added), `skeleton` (skeleton.json),
`sex`, `states`. The landmarks (`aistudio.landmarks/1`, metres) are the input `landmarks.json` when the job was posted with it,
else skeleton.json's `landmarks`. Outputs genitals.npz (state name → per-vertex deltas on body.glb, metres, float32) and
layers.glb. Live: each internal a part on layer `volume`, each state a part on layer `flesh`, every gated size measured.
Result: { openings (the openings found), states, seconds }.
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.mesh import load_mesh
from anatomy.plan import genital_states as gs
from anatomy.plan.export import LAYER_COLORS, read_glb_meshes, write_glb
from anatomy.plan.sim.bake import glb_mesh

OP = "genital_fit"

LANDMARKS = "landmarks.json"
NPZ = "genitals.npz"
LAYERS = "layers.glb"
PART_FACES = 4000
STATE_FACES = 80000
PREFIX = "genital:"


def _landmarks(job: Job, skeleton: dict) -> dict[str, np.ndarray]:
    if LANDMARKS in job.inputs:
        doc = json.loads(job.input(LANDMARKS).read_text())
    else:
        doc = skeleton.get("landmarks") or {}
    points = doc.get("points", doc) if isinstance(doc, dict) else {}
    if not points:
        raise ValueError("No landmarks: post landmarks.json with the job or give skeleton.json its `landmarks`.")
    return {str(k): np.asarray(v, np.float64) * 1000.0 for k, v in points.items()}


def run(job: Job) -> dict:
    t0 = time.monotonic()
    p = job.params or {}
    sex = p.get("sex")
    if sex not in ("F", "M"):
        raise ValueError(f"sex must be F or M, not {sex!r}.")
    for key in ("body", "shell", "layers", "skeleton"):
        if not p.get(key):
            raise ValueError(f"genital_fit needs `{key}`.")
    pr = gs.priors(sex)
    states = [str(s) for s in (p.get("states") or [])]
    bad = [s for s in states if s not in pr["states"]]
    if bad:
        raise ValueError(f"No state {', '.join(bad)} for sex {sex}; its states are {', '.join(pr['states'])}.")
    feed = Feed(job)
    total = 4 + len(states)

    feed.step("read", "Reading the body, shell and landmarks", 0, total)
    job.progress("reading", 0, total)
    skeleton = json.loads(job.input(p["skeleton"]).read_text())
    lm = _landmarks(job, skeleton if isinstance(skeleton, dict) else {})
    missing = [k for k in gs.REQUIRED[sex] if k not in lm]
    if missing:
        raise ValueError(f"The landmarks lack {', '.join(missing)} for sex {sex}.")
    bv, bf, _ = glb_mesh(job.input(p["body"]))
    body = gs.skin(np.asarray(bv, np.float64) * 1000.0, bf)
    sv, sf = load_mesh(job.input(p["shell"]))
    shell = gs.skin(sv * 1000.0, sf)
    layers = read_glb_meshes(job.input(p["layers"]))
    feed.log(f"body {len(body.V):,} vertices; shell {len(shell.V):,} vertices; {len(layers)} layer meshes")

    feed.step("openings", "Finding the openings on the shell", 1, total)
    job.progress("openings", 1, total)
    features = gs.find_features(shell, lm, sex)
    openings = []
    for fid, f in features.items():
        if f["kind"] == "opening":
            feed.measured([{"id": "depth", "on": fid, "value": f["depth"]}])
            if f["found"]:
                openings.append(fid)
                feed.log(f"{fid}: found, {f['depth']:.1f} mm deep")
            else:
                feed.log(f"{fid}: not found (deepest pit {f['depth']:.2f} mm < {gs.MIN_PIT} mm); landmark kept")
            if f["found"] and f["landmark"] == fid:
                lm[fid] = np.asarray(f["point"], np.float64)
        else:
            feed.measured([{"id": "convexity", "on": fid, "value": -f["depth"]}])

    feed.step("fit", "Fitting the internals", 2, total)
    job.progress("fitting", 2, total)
    if sex == "F":
        parts, scale = gs.fit_female(body, lm, pr)
        sh = None
    else:
        parts, scale, sh = gs.fit_male(body, lm, pr)
        rest = gs.shaft_sizes(sh, body.V)
        feed.measured([{"id": "flaccid_length", "on": "rest", "value": rest["length"]},
                       {"id": "flaccid_circ", "on": "rest", "value": rest["circ"]}])
    feed.log(f"scale {scale:.2f} from the landmarks; {len(parts)} internals")
    meshes = {}
    for k, part in enumerate(parts):
        V, F = gs.part_mesh(part)
        meshes[part.id] = (V, F)
        feed.part("volume", f"{PREFIX}{part.id}", V, F, max_faces=PART_FACES, replaces=PREFIX if k == 0 else None)

    deltas: dict[str, np.ndarray] = {}
    failed: list[str] = []
    for j, state in enumerate(states):
        feed.step(f"state:{state}", f"Simulating {state}", 3 + j, total)
        job.progress(state, 3 + j, total)
        if state == "arousal":
            delta, _, sizes = gs.arousal(body, parts, pr)
        else:
            delta, _, sizes = gs.erection(body, parts, sh, pr)
        deltas[state] = delta
        feed.part("flesh", f"{PREFIX}{state}", body.V + delta, body.F, max_faces=STATE_FACES)
        rows = gs.gate(state, sizes, pr["gates"])
        feed.measured([{"id": k, "on": state, "value": v} for k, v in sizes.items()])
        moved = int((np.linalg.norm(delta, axis=1) > 1e-9).sum())
        feed.log(f"{state}: {moved:,} vertices moved; " + ", ".join(
            f"{r['id']} {r['value']:.1f} {'in' if r['ok'] else 'OUTSIDE'} [{r['range'][0]:g}, {r['range'][1]:g}]" for r in rows))
        failed += [f"{state} {r['id']} {r['value']:.1f} outside [{r['range'][0]:g}, {r['range'][1]:g}]" for r in rows if not r["ok"]]

    feed.step("write", "Writing the states and layers", total - 1, total)
    job.progress("writing", total - 1, total)
    np.savez(job.output(NPZ), **{k: (v / 1000.0).astype(np.float32) for k, v in deltas.items()})
    out = [{"name": m["name"], "vertices_mm": m["vertices_m"] * 1000.0, "faces": m["faces"],
            "layer": (m["extras"] or {}).get("layer"), "extras": m["extras"],
            "color": LAYER_COLORS.get((m["extras"] or {}).get("layer"), (0.7, 0.7, 0.7))}
           for m in layers if not str(m["name"]).startswith(PREFIX)]
    out += [{"name": f"{PREFIX}{part.id}", "vertices_mm": meshes[part.id][0], "faces": meshes[part.id][1], "layer": "volume",
             "extras": {"genital": part.group}} for part in parts]
    write_glb(job.output(LAYERS), out)
    if failed:
        raise ValueError("Genital states outside their measured ranges: " + "; ".join(failed) + ".")
    feed.step("done", "Genital states ready", total, total)
    job.progress("done", total, total)
    return {"openings": openings, "states": states, "seconds": time.monotonic() - t0}
