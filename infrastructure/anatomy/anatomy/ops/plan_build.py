"""`plan_build`: a body grown from a body plan and dials, one stage at a time (docs/design.md §6).

Params: `plan` (a plan under anatomy/plans, default "human"), `dials` (dial id → value), `seed` (int, default 0), `pose` (a
pose id of the plan's `poses` collection, whose record holds `joints`: joint instance → {dof: degrees}; or that object
itself; omitted for the reference position), `stage` (`skeleton`: bones and ligaments; `muscles`: plus muscles; `skin`: plus
volumes, fat, the skin and the skinned body; default `skin` with `body`, else the deepest of `layers`), `layers` (which
layers go into layers.glb at the skin stage: any of "bones", "muscles", "volumes", "fat", "skin"; default ["bones"]), `body`
(true: the skin stage also grows the whole body on the species canonical mesh: body.glb skinned in the pose, canonical.npz,
keypoints.json, regions.npz and the body's measurements; default false), `quality` ("preview", "full" or "max": the
canonical mesh's density, the layers' voxels and the envelope's grid), `voxel` (bone extraction, mm, default 0.6, clamped to
0.3–2), `flexibility` (true: the flexibility card in measurements.json at the skeleton or skin stage; default false) and
`previewSize` ([w, h] of each preview view, default [1024, 1536]).

The body grows in three resumable steps (anatomy/plan/body.py `grow`: skeleton, muscles, soft) and the worker keeps what it
grew (anatomy/plan/build_cache.py), keyed by the dial groups each step reads (plan.json `build_groups`), so the muscles stage
after a skeleton stage with the same skeleton dials starts from that skeleton and its bone meshes.

With `body`, the species canonical mesh (anatomy/plan/canonical.py) is built once per plan content, sex, nudity and quality at
the plan's mean dials in the same pose and cached under $ANATOMY_DATA/canonical/<key>/; every body conforms that topology onto
its own skin, so UVs, loops and weights are shared by every body of the species.

Named steps, timed, with progress between them: resolve (anatomy.plan.resolve), skeleton (the body's skeleton and bones, or
the cached ones), bones (the muscles and soft tissue the stage needs; the stature), extract (each part's field on its own
bounds, anatomy.plan.grid), canonical and conform (the skin stage with `body`), write. Every stage writes:
- `layers.view.glb`: layers.glb with every mesh decimated (anatomy.plan.decimate) to 1.2M triangles in all, for the page; body.glb has no view copy
  (a skinned mesh keeps its weights only at full resolution).
- `layers.glb`: every layer built so far, each part a node (anatomy.plan.export; metres, Y-up; bones named by their instance id);
- `skeleton.json` (`aistudio.body-skeleton/1`): bones {id: {frame (row-major 4×4, mm, posed), joint, class}}, joints {id:
  {center, frame, type, dofs, parent, child, pose}}, landmarks {"bone.name": [x, y, z]} (anchors and generator landmarks,
  posed world mm), statureMm (built: the plan's root.top landmark plus root.scalp, reference position), liftMm, dials;
- `measurements.json` when `anatomy.plan.measure.measure_skeleton(plan, res, skel)` exists: the skeleton's rows, plus the
  muscle mass (muscles stage), plus the tape girths, breadths, depths and composition (anatomy.plan.measure.measure_body,
  against ANSUR II young adults and the build's targets), fat by region and breasts (skin stage), and with
  `flexibility: true` (skeleton or skin stage) the flexibility card (anatomy.plan.rom: every joint's ranges, minutes);
- `preview.png`: front, left, back and three-quarter views of what was built (anatomy.plan.preview);
- `report.json`: stage, seconds per step, cache hit or miss and seconds per body step, per-bone vertices/faces/watertight,
  counts, the soft-tissue envelope's grid and seconds per pass (anatomy/plan/envelope.py) and warnings.
Stage outputs besides: skeleton: the ligaments (anatomy.plan.ligament_mesh, layer "ligament"); skin with `body`: `body.glb`,
`canonical.npz`, `keypoints.json`, `regions.npz` (`labels` int16, one per vertex of body.glb in its order, and `names`) and
`muscles.json` (`aistudio.body-muscles/1`: every routed strand's centerline and radius and the deform joints its ends ride with,
for the Blender rig's muscle actuators) and `skin.glb` (the skin's level set at the canonical voxel: the high surface the
texture stage bakes); every stage with a design solve (or an inverse fit) also `fit.json` (`aistudio.body-fit/1`, docs/design.md §7).
`live/<seq>.part` while it runs (anatomy/live.py): every bone, ligament, muscle and volume as it is extracted, the fat and
skin layers in chunks then whole, and the canonical mesh as it is made, with the step running (the body's own steps too) and a
log of every step and part on the job's watch state.
Result by stage: skeleton {stage, bones, ligaments, statureMm, vertices, faces, seconds}; muscles {stage, muscles, muscleKg,
seconds}; skin {stage, statureMm, massKg, volumeL, vertices, faces, seconds, bones, muscles}. Errors are exceptions that say
what is wrong.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.live import outward as live_outward
from anatomy.plan import build_cache

OP = "plan_build"
LAYERS = ("bones", "muscles", "volumes", "fat", "skin")
STAGES = ("skeleton", "muscles", "skin")
BODY_STEP = {"skeleton": "skeleton", "muscles": "muscles", "skin": "soft"}  # the body step each stage ends with
LIVE_FACES = {"bone": 4000, "ligament": 3000, "muscle": 3000, "volume": 4000, "chunk": 6000, "layer": 150000}  # the live feed's face caps
QUALITY = {"preview": {"quads": 24000, "canon_voxel": 2.0, "muscle_voxel": 2.0, "fat_voxel": 3.0, "envelope_voxel": 3.0},
           "full": {"quads": 50000, "canon_voxel": 1.25, "muscle_voxel": 1.25, "fat_voxel": 2.0, "envelope_voxel": 2.5},
           "max": {"quads": 120000, "canon_voxel": 1.0, "muscle_voxel": 1.0, "fat_voxel": 1.25, "envelope_voxel": 2.0}}
VOXEL = (0.6, 0.3, 2.0)  # default, min, max (mm)
PREVIEW = (1024, 1536)
PREVIEW_VIEWS = ("front", "left", "back", "three_quarter")
SCHEMA = "aistudio.body-skeleton/1"
GLB, SKELETON, MEASUREMENTS, PREVIEW_PNG, REPORT = "layers.glb", "skeleton.json", "measurements.json", "preview.png", "report.json"
BODY_GLB, CANONICAL, KEYPOINTS, REGIONS = "body.glb", "canonical.npz", "keypoints.json", "regions.npz"
MUSCLES, FIT, SKIN_GLB = "muscles.json", "fit.json", "skin.glb"
GLB_VIEW = "layers.view.glb"


@dataclass
class Build:
    job: Job
    plan_name: str
    dials: dict[str, Any]
    seed: int
    pose: Any
    layers: list[str]
    voxel: float
    preview_size: tuple[int, int]
    stage: str = "skeleton"
    plan: Any = None
    res: Any = None
    pose_angles: dict[str, dict[str, float]] = field(default_factory=dict)
    keys: dict[str, str] = field(default_factory=dict)
    build: Any = None  # the body.BodyBuild grown so far
    cache: dict[str, str] = field(default_factory=dict)  # body step → "hit" | "miss"
    body_seconds: dict[str, float] = field(default_factory=dict)
    skel: Any = None
    bones: dict[str, Any] = field(default_factory=dict)
    meshes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stature: float | None = None
    grow: bool = False
    quality: str = "full"
    flexibility: bool = False
    body: Any = None
    canon: Any = None
    conformed: Any = None
    conform_report: dict[str, Any] = field(default_factory=dict)
    layer_meshes: dict[str, list[tuple[str, Any, Any]]] = field(default_factory=dict)
    ligaments: int = 0
    muscle_kg: float | None = None
    tissue: dict[str, Any] = field(default_factory=dict)
    feed: Feed | None = None
    design: Any = None  # the design solve (anatomy.plan.fit.DesignSolve): the targets and the report of fit.json's `design`
    fit_report: dict[str, Any] | None = None  # the inverse fit's report, set by the stage that runs it: its `measured` ({target
    # name: mm} on the built skin) is what `built_canons` scores, and fit.json carries it whole under `inverse`

    def at(self, stage: str, done: float, total: float) -> None:
        """Progress of the step running: on the job (which checks cancellation) and on the live feed."""
        self.job.progress(stage, done, total)
        if self.feed is not None:
            self.feed.step(stage, stage[:1].upper() + stage[1:], done, total)

    def part(self, layer: str, name: str, V: Any, F_: Any, cap: str, t0: float, replaces: str | None = None) -> None:
        if self.feed is not None:
            self.feed.part(layer, name, V, F_, max_faces=LIVE_FACES[cap], replaces=replaces,
                           seconds=time.monotonic() - t0)


def _default_stage(layers: list[str], grow: bool) -> str:
    if grow or any(x in layers for x in ("volumes", "fat", "skin")):
        return "skin"
    return "muscles" if "muscles" in layers else "skeleton"


def _params(job: Job) -> Build:
    p = job.params or {}
    plan = p.get("plan", "human")
    if not isinstance(plan, str) or not plan:
        raise ValueError("plan must be the name of a body plan, such as \"human\".")
    dials = p.get("dials") or {}
    if not isinstance(dials, dict):
        raise ValueError("dials must be an object of dial id to value.")
    seed = p.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be a whole number.")
    pose = p.get("pose")
    if pose is not None and not isinstance(pose, (str, dict)):
        raise ValueError("pose must be a pose id of the plan or an object of joint to {dof: degrees}.")
    layers = p.get("layers", ["bones"])
    if not isinstance(layers, list) or not layers or not all(isinstance(x, str) for x in layers):
        raise ValueError("layers must be a list of layer names, such as [\"bones\"].")
    unknown = [x for x in layers if x not in LAYERS]
    if unknown:
        raise ValueError(f"There is no layer {', '.join(unknown)}; layers are {', '.join(LAYERS)}.")
    grow = p.get("body", False)
    if not isinstance(grow, bool):
        raise ValueError("body must be true or false.")
    stage = p.get("stage", _default_stage(layers, grow))
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}.")
    if grow and stage != "skin":
        raise ValueError("body belongs to the skin stage.")
    quality = p.get("quality", "full")
    if quality not in QUALITY:
        raise ValueError("quality must be \"preview\", \"full\" or \"max\".")
    flexibility = p.get("flexibility", False)
    if not isinstance(flexibility, bool):
        raise ValueError("flexibility must be true or false.")
    voxel = p.get("voxel", VOXEL[0])
    if not isinstance(voxel, (int, float)) or isinstance(voxel, bool) or not voxel > 0:
        raise ValueError("voxel must be a positive size in millimetres.")
    size = p.get("previewSize", list(PREVIEW))
    if (not isinstance(size, list) or len(size) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in size)
            or not all(16 <= x <= 4096 for x in size)):
        raise ValueError("previewSize must be [width, height] in pixels, each from 16 to 4096.")
    build = Build(job, plan, dict(dials), seed, pose, list(layers), min(max(float(voxel), VOXEL[1]), VOXEL[2]),
                  (size[0], size[1]), stage=stage, grow=grow, quality=quality, flexibility=flexibility)
    if build.voxel != float(voxel):
        build.warnings.append(f"voxel {voxel:g} mm was clamped to {build.voxel:g} mm (allowed {VOXEL[1]:g} to {VOXEL[2]:g}).")
    return build


def _pose_angles(b: Build) -> dict[str, dict[str, float]]:
    from anatomy.plan.schema import PlanError

    pose = b.pose
    if pose is None:
        return {}
    if isinstance(pose, str):
        if pose not in b.plan.kind("poses"):
            have = ", ".join(sorted(b.plan.kind("poses"))) or "none"
            raise ValueError(f"The plan {b.plan.name!r} has no pose {pose!r} (poses: {have}).")
        pose = b.plan.get("poses", pose).get("joints")
        if not isinstance(pose, dict):
            raise PlanError(f"Pose {b.pose!r} needs `joints`: an object of joint to {{dof: degrees}}.")
    out: dict[str, dict[str, float]] = {}
    for joint, dofs in pose.items():
        if joint not in b.plan.joints:
            raise ValueError(f"The pose names joint {joint!r}, which the plan does not have (joints are named with their side: knee_L).")
        if not isinstance(dofs, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in dofs.values()):
            raise ValueError(f"The pose of joint {joint!r} must be an object of DOF name to degrees.")
        out[joint] = {k: float(v) for k, v in dofs.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------- steps


def step_resolve(b: Build) -> None:
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    b.plan = load_plan(b.plan_name)
    b.res = resolve(b.plan, b.dials, b.seed)


def _parts(b: Build) -> tuple[str, ...]:
    """The body layers to grow: the stage's own, or at the skin stage everything for a whole body, else what layers.glb shows."""
    if b.stage == "skeleton":
        return ("bone",)
    if b.stage == "muscles":
        return ("bone", "muscle")
    if b.grow:
        return ("bone", "muscle", "volume", "fat", "skin")
    want = {"muscles": "muscle", "volumes": "volume", "fat": "fat", "skin": "skin"}
    parts = ["bone"] + [want[x] for x in b.layers if x in want]
    if "skin" in parts and "fat" not in parts:
        parts.append("fat")
    return tuple(dict.fromkeys(parts))


def _body_progress(b: Build) -> Callable[[str, int, int], None]:
    """The body's steps on the job and the live feed, each new step logged with how long the one before it took."""
    last: dict[str, Any] = {"name": None, "t": time.monotonic()}

    def progress(stage: str, done: int, total: int) -> None:
        if stage != last["name"]:
            if last["name"] is not None and b.feed is not None:
                b.feed.log(f"{last['name']}: {time.monotonic() - last['t']:.1f} s")
            last["name"], last["t"] = stage, time.monotonic()
        b.at(stage, done, total)
    return progress


def _shower(b: Build) -> Callable[..., None] | None:
    """The live view's hand for geometry a step makes on the way (the envelope's steps, each volume, the skin and the fit's
    rounds): `show(layer, name, V mm, F, replaces=None)` sends it as a part at once."""
    if b.feed is None:
        return None

    def show(layer: str, name: str, V: Any, F_: Any, replaces: str | None = None) -> None:
        b.part(layer, name, V, F_, "layer", time.monotonic(), replaces=replaces)
    return show


def _advance(b: Build, name: str) -> None:
    """The body step `name` done: taken from the cache when its key was built before, else grown on the build before it."""
    from anatomy.plan import body

    if b.build is not None and name in b.build.done:
        b.cache[name] = "hit"
        b.body_seconds[name] = 0.0
        if b.feed is not None:
            b.feed.log(f"body {name}: cached")
        return
    t0 = time.monotonic()
    b.at("body", 0, 1)
    b.build = body.grow(b.plan, b.res, b.pose_angles, name, parts=_parts(b), progress=_body_progress(b), resume=b.build,
                        envelope_voxel=QUALITY[b.quality]["envelope_voxel"], show=_shower(b))
    build_cache.remember(b.keys, name, b.build)
    b.cache[name] = "miss"
    b.body_seconds[name] = round(time.monotonic() - t0, 3)


def _blocks(b: Build, name: str) -> Callable[[str, int, int], None]:
    """A whole-body layer's extraction takes minutes: it reports every percent of its blocks and stops between blocks."""
    def tick(_part: str, done: int, total: int) -> None:
        if done == total or done % max(1, total // 100) == 0:
            b.at(name, done, total)
        b.job.check()
    return tick


def _chunks(b: Build, layer: str, node: Any) -> Callable[[str, Any, Any], None] | None:
    """The layer drawn as it is extracted, replaced by the finished layer; each chunk faces out of the layer's field."""
    from anatomy.plan import grid

    if b.feed is None:
        return None
    piece = b.feed.chunks(layer, LIVE_FACES["chunk"])
    probe = lambda p: grid._values(node, p, 10.0, torch.float32)
    return lambda _part, V, F_: piece(V, live_outward(probe, V, F_))


def step_skeleton(b: Build) -> None:
    b.pose_angles = _pose_angles(b)
    b.keys = build_cache.step_keys(b.plan, b.res, seed=b.seed, pose=b.pose_angles, dtype=torch.float32,
                                   envelope_voxel=QUALITY[b.quality]["envelope_voxel"], parts=_parts(b))
    b.build, _ = build_cache.resume(b.keys, BODY_STEP[b.stage])
    _advance(b, "skeleton")
    b.skel = b.build.skel
    b.bones = dict(b.build.bones)
    if not b.bones:
        raise ValueError(f"The plan {b.plan.name!r} has no bones with geometry to build.")


def step_bones(b: Build) -> None:
    from anatomy.plan.body import STEPS, body_of

    for name in STEPS[1:STEPS.index(BODY_STEP[b.stage]) + 1]:
        _advance(b, name)
    if b.stage != "skeleton":
        b.body = body_of(b.build)
        env = b.body.envelope
        if env is not None and b.feed is not None:
            shape = "×".join(str(int(x)) for x in env.node.values.shape)
            took = ", ".join(f"{k} {v:.0f} s" for k, v in env.seconds.items())
            b.feed.log(f"envelope: {shape} voxels of {env.h:g} mm, {len(env.segments)} segments ({took})")
    # stature is measured once the generators gave their landmarks (root.top may be one: the skull's vertex)
    top = b.plan.species.get("root", {}).get("top")
    if top:
        scalp = float(b.res.value(b.plan.species.get("root", {}).get("scalp", 0.0)))
        try:
            b.stature = float(b.skel.landmark(top, posed=False)[1]) + scalp
        except Exception as error:  # a plan still growing region by region may lack its top landmark
            b.warnings.append(f"Stature not measured: {error}")


_STATS_CACHE: dict[tuple[str, str, float], dict[str, Any]] = {}


def _extracted(b: Build, step: str, name: str, node: Any, voxel: float) -> tuple[Any, Any]:
    """A part's mesh: the cached one for this body step, else extracted at `voxel` mm and kept."""
    from anatomy.plan import grid

    got = build_cache.mesh(b.keys, step, name, voxel)
    if got is None:
        got = grid.extract_parts({name: node}, voxel)[name]
        build_cache.keep_mesh(b.keys, step, name, voxel, *got)
    return got


def _cached_stats(b: Build, step: str, name: str, voxel: float, V: Any, F_: Any) -> dict[str, Any]:
    from anatomy.plan import grid

    skey = (b.keys[step], name, float(voxel))
    st = _STATS_CACHE.get(skey)
    if st is None:
        st = grid.mesh_stats(V, F_)
        if len(_STATS_CACHE) > 2048:
            _STATS_CACHE.clear()
        _STATS_CACHE[skey] = st
    return st


def step_extract(b: Build) -> None:
    from anatomy.plan import grid

    q = QUALITY[b.quality]
    ids = list(b.bones)
    for i, bid in enumerate(ids):
        b.at("extract", i, len(ids))
        t0 = time.monotonic()
        V, F_ = _extracted(b, "skeleton", bid, b.bones[bid].world, b.voxel)
        b.job.check()
        stats = _cached_stats(b, "skeleton", bid, b.voxel, V, F_)
        b.stats[bid] = {"vertices": stats["vertices"], "faces": stats["faces"], "watertight": stats["watertight"],
                        "boundaryEdges": stats["boundary_edges"], "nonmanifoldEdges": stats["nonmanifold_edges"],
                        "genus": stats["genus"], "volumeMm3": round(stats["volume_mm3"], 3)}
        if len(F_) == 0:
            b.warnings.append(f"Bone {bid!r} gave no surface at {b.voxel:g} mm; it is left out of layers.glb and the preview.")
            continue
        if not stats["watertight"]:
            b.warnings.append(f"Bone {bid!r} is not closed: {stats['boundary_edges']} boundary and "
                              f"{stats['nonmanifold_edges']} non-manifold edges.")
        b.meshes[bid] = (V, F_)
        b.part("bone", bid, V, F_, "bone", t0)
    if not b.meshes:
        raise ValueError("No bone produced a surface; nothing can be written.")
    if b.stage == "skeleton" and b.plan.kind("ligaments"):
        from anatomy.plan.ligament_mesh import ligament_nodes

        nodes = ligament_nodes(b.plan, b.res, b.skel, b.bones)
        b.ligaments = len(nodes)
        for i, (lid, node) in enumerate(nodes.items()):
            b.at("ligaments", i, len(nodes))
            t0 = time.monotonic()
            V, F_ = _extracted(b, "skeleton", lid, node, q["muscle_voxel"])
            if len(F_):
                b.layer_meshes.setdefault("ligament", []).append((lid, V, F_))
                b.part("ligament", lid, V, F_, "ligament", t0)
            b.job.check()
    if b.body is None:
        return
    body = b.body
    # the skin stage's muscles are the envelope-clipped ones: kept apart from the muscles stage's
    muscle_step = "muscles" if b.stage == "muscles" else "soft"
    if b.stage == "muscles" or "muscles" in b.layers:
        items = list(body.muscles.items())
        for i, (mid, m) in enumerate(items):
            b.at("muscles", i, len(items))
            t0 = time.monotonic()
            step_for_m = "muscles" if (b.stage == "muscles" or (m.raw is not None and m.node is m.raw)) else muscle_step
            V, F_ = _extracted(b, step_for_m, mid, m.node, q["muscle_voxel"])
            if len(F_):
                b.layer_meshes.setdefault("muscle", []).append((mid, V, F_))
                b.part("muscle", mid, V, F_, "muscle", t0)
            b.job.check()
    if b.stage == "muscles":
        return
    if "volumes" in b.layers:
        vols = list(body.volumes.items())
        for i, (vid, vol) in enumerate(vols):
            b.at("volumes", i, len(vols))
            t0 = time.monotonic()
            V, F_ = _extracted(b, "soft", vid, vol.node, 1.0)
            if len(F_):
                b.layer_meshes.setdefault("volume", []).append((vid, V, F_))
                b.part("volume", vid, V, F_, "volume", t0)
            b.job.check()
    if "fat" in b.layers and body.layers.get("fat") is not None:
        b.at("fat", 0, 1)
        t0 = time.monotonic()
        V, F_ = grid.extract_parts({"fat": body.layers["fat"]}, q["fat_voxel"], progress=_blocks(b, "fat"), chunks=_chunks(b, "fat", body.layers["fat"]))["fat"]
        if len(F_):
            b.layer_meshes.setdefault("fat", []).append(("fat", V, F_))
            b.part("fat", "fat", V, F_, "layer", t0, replaces="fat:chunk|fat:preview")
    if "skin" in b.layers and not b.grow and body.skin is not None:
        b.at("skin", 0, 1)
        t0 = time.monotonic()
        V, F_ = grid.extract_parts({"skin": body.skin}, q["fat_voxel"], progress=_blocks(b, "skin"), chunks=_chunks(b, "skin", body.skin))["skin"]
        if len(F_):
            b.layer_meshes.setdefault("skin", []).append(("skin", V, F_))
            b.part("skin", "skin", V, F_, "layer", t0, replaces="skin:chunk|skin:preview")


def step_design(b: Build) -> None:
    """The design solve (anatomy/plan/fit.py) on these bones: the measurement targets and the canons, in milliseconds, written
    to fit.json and the measurement rows so the targets are seen before the long stages run. Nothing for a plan that ships no
    prior (derived/ansur_cov.json)."""
    from anatomy.plan.shell import form

    if not ((b.plan.folder / "derived" / "ansur_cov.json").is_file() and form.design(b.plan)):
        return
    from anatomy.plan.fit import design_solve

    fr = form.frame_of(b.skel, form.design(b.plan))
    b.design = design_solve(b.plan, b.res, form.heights(fr))
    if b.feed is not None:
        prior = b.design.report.get("prior") or {}
        b.feed.log(f"design solve: closer to the average than {100.0 - float(prior.get('percentile', float('nan'))):.0f} % of young adults")


def step_fit(b: Build) -> None:
    """The inverse fit (docs/design.md §7, anatomy/plan/inverse/fit.py `fit_soft`): on the skin stage, the depot fat of the body
    just grown fitted so its skin's girths, breadths and depths hit the design targets, each iteration on the live feed; the
    fitted build replaces the grown one (and in the cache, so a rerun of the same dials starts from it) and its report goes to
    fit.json `inverse`, its built measures (`measured`) to the canons. Nothing for another stage, a body without an envelope or
    a plan without targets."""
    if b.stage != "skin" or b.build is None or b.design is None or getattr(b.build, "envelope", None) is None:
        return
    from dataclasses import replace as dc_replace
    from anatomy.plan.body import SHOW_SKIN_MM, body_of, show_node
    from anatomy.plan.inverse.fit import fit_soft

    cached_report = getattr(b.build, "fit_report", None)
    if cached_report is not None:
        b.fit_report = cached_report
        b.body = body_of(b.build)
        if b.feed is not None:
            b.feed.log("inverse fit: cached")
        return

    log = b.feed.log if b.feed is not None else None
    shower = _shower(b)
    fitted, report = fit_soft(b.build, b.res, b.design.targets, log=log, progress=b.at, show=None)
    if shower is not None:
        show_node(shower, "skin", "skin:preview", fitted.skin, SHOW_SKIN_MM, replaces="skin:preview")
    report["measured"] = {row["name"]: row["after"] for row in report.get("rows", []) if row.get("after") is not None}
    b.fit_report = report
    b.build = dc_replace(fitted, fit_report=report)
    b.body = body_of(b.build)
    build_cache.remember(b.keys, BODY_STEP[b.stage], b.build)


def _canonical_folder(b: Build):
    import hashlib
    import os
    from pathlib import Path

    from anatomy.plan import canonical

    nsfw = bool(b.res.dials.get("nsfw", True))
    key = canonical.cache_key(b.plan, b.res.sex, nsfw)
    pose_tag = "" if b.pose == "A" else f"-{hashlib.sha256(json.dumps(b.pose, sort_keys=True, default=str).encode()).hexdigest()[:8]}"
    root = Path(os.environ.get("ANATOMY_DATA", "/data")) / "canonical"
    return root / f"{key}-{b.quality}{pose_tag}", nsfw


def step_canonical(b: Build) -> None:
    """The species canonical mesh for this plan, sex, nudity and quality: loaded from the cache, else grown at the plan's mean
    dials in the same pose, remeshed, unwrapped and weighted once (minutes), then cached."""
    if not b.grow:
        return
    from anatomy.plan import canonical
    from anatomy.plan.body import build_body
    from anatomy.plan.resolve import resolve

    folder, nsfw = _canonical_folder(b)
    if (folder / "canonical.npz").is_file():
        b.canon = canonical.load(folder)
        if b.feed is not None:
            b.feed.log("canonical mesh: loaded from the cache")
        return
    b.at("canonical mesh (first build of this plan, sex and quality)", 0, 1)
    mean_dials = {"sex": b.res.sex, "nsfw": nsfw}
    if b.body is not None and b.seed == 0 and b.dials == mean_dials:
        mean_body = b.body  # this body is the mean, in the same pose: grown once
    else:
        mean = resolve(b.plan, mean_dials, 0)
        mean_body = build_body(b.plan, mean, _pose_angles(b))
    q = QUALITY[b.quality]
    folder.mkdir(parents=True, exist_ok=True)
    steps = canonical.BUILD_STEPS
    def blocks(done: int, total: int) -> None:
        # the skin's extraction is most of the build: every percent of its blocks, and a stop between blocks
        if done == total or done % max(1, total // 100) == 0:
            b.at("canonical mesh: extract", done, total)
        b.job.check()

    began: list[Any] = [None, 0.0]  # the canonical step running and when it started

    def stage(name: str) -> None:
        now = time.monotonic()
        if b.feed is not None:
            if began[0] is not None:
                b.feed.log(f"canonical mesh: {began[0]} done, {now - began[1]:.1f} s")
            b.feed.log(f"canonical mesh: {name}")
        began[0], began[1] = name, now
        b.at(f"canonical mesh: {name}", steps.index(name), len(steps))

    b.canon = canonical.build(mean_body, voxel=q["canon_voxel"], target_quads=q["quads"], out=folder, progress=stage,
                              blocks=blocks, live=b.feed)
    if b.feed is not None and began[0] is not None:
        b.feed.log(f"canonical mesh: {began[0]} done, {time.monotonic() - began[1]:.1f} s")


def step_conform(b: Build) -> None:
    if not b.grow:
        return
    from anatomy.plan import canonical

    b.at("conform", 0, 1)
    t0 = time.monotonic()
    with torch.no_grad():
        b.conformed = canonical.conform(b.canon, b.body, b.conform_report).detach().to(torch.float64).cpu().numpy()
    b.layer_meshes.setdefault("skin", []).append(("skin", b.conformed, b.canon.faces))
    b.part("skin", "skin", b.conformed, b.canon.faces, "layer", t0, replaces="canonical|skin:preview")


def _glb_sources(canon: Any) -> Any:
    """For each vertex of body.glb, in its order, the canonical vertex it copies: body_glb splits a vertex wherever its
    corners' UVs differ and orders the pieces by (vertex, u, v)."""
    import numpy as np

    faces = np.asarray(canon.faces, np.int64)
    uv = np.asarray(canon.uv, np.float64).reshape(len(faces), 3, 2)
    corner_v = faces.reshape(-1)
    q = np.round(uv.reshape(-1, 2) * (1 << 20)).astype(np.int64)
    _, first = np.unique(np.stack([corner_v, q[:, 0], q[:, 1]], 1), axis=0, return_index=True)
    return corner_v[first]


# the soft-tissue landmarks aesthetics.face_measures reads, from the skeleton's: (landmark, mirrored to the right side, mm of soft
# tissue outward across the face: the T-Table depth at zygion)
FACE_POINTS = {
    "glabella": ("skull.glabella", False, 0.0), "nasion": ("skull.nasion", False, 0.0), "gnathion": ("mandible.gnathion", False, 0.0),
    "menton": ("mandible.menton", False, 0.0), "zygion_l": ("skull.zygion", False, 7.5), "zygion_r": ("skull.zygion", True, 7.5),
    "gonion_l": ("mandible.gonion", False, 0.0), "gonion_r": ("mandible.gonion", True, 0.0),
    "condylion_l": ("mandible.condylion", False, 0.0), "condylion_r": ("mandible.condylion", True, 0.0),
}


def face_canons(b: Build) -> list[dict[str, Any]]:
    """The face canons of the aesthetics dials scored on the skeleton's face (aesthetics.face_measures over FACE_POINTS; a
    canon whose landmarks the plan lacks is listed with what it misses)."""
    from anatomy.plan import aesthetics

    if b.skel is None or not b.plan.kind("canons"):
        return []
    points: dict[str, list[float]] = {}
    for name, (ref, mirrored, skin) in FACE_POINTS.items():
        try:
            x, y, z = (float(v) for v in b.skel.landmark(ref).detach().to(torch.float64).cpu())
        except Exception:
            continue
        x = -x if mirrored else x
        points[name] = [x + (skin if x >= 0 else -skin), y, z]
    canons, _, _ = aesthetics.canons_from_dials(b.plan, b.res)
    return aesthetics.score([c for c in canons if c.scope == "face"], aesthetics.face_measures(points))


def built_canons(b: Build) -> list[dict[str, Any]]:
    """The body canons scored on the body as built: the design solve's targets with the values the inverse fit measured on the
    built skin (`b.fit_report["measured"]`) laid over them, so a canon reads the body, not the plan for it. Empty without a
    design solve."""
    if b.design is None:
        return []
    from anatomy.plan.aesthetics import canons_from_dials, score

    canons, _, _ = canons_from_dials(b.plan, b.res)
    canons = [c for c in canons if c.scope != "face" and not any(t.startswith("face.") for t in c.terms)]
    measures = {k: float(v.value) for k, v in b.design.targets.items()}
    measures.update({k: float(v) for k, v in ((b.fit_report or {}).get("measured") or {}).items()})
    return score(canons, measures)


def _canon_rows(b: Build) -> list[dict[str, Any]]:
    """The canons as measurement rows of the group `canons`: each canon as the built form scores it, against its band."""
    scored = built_canons(b) + face_canons(b)
    rows = []
    for row in scored:
        if row.get("value") is None:
            continue
        rows.append({"id": f"canon_{row['id']}", "label": row["label"], "group": "canons", "value": round(float(row["value"]), 4),
                     "unit": row.get("unit") or "", "band": [float(v) for v in row["band"]], "inside": bool(row["inside"]),
                     "src": row.get("src", "") + (" (UNVERIFIED)" if row.get("unverified") else "")})
    return rows


def fit_file(b: Build) -> dict[str, Any] | None:
    """fit.json (`aistudio.body-fit/1`, docs/design.md §7): the design solve's report (its `canons` scored on the built body,
    `solvedCanons` on the solve's targets) with the face canons added, the inverse fit's report under `inverse` when it ran,
    and at the skin stage the canonical conform's residual. None without a design solve or an inverse fit."""
    if b.design is None and b.fit_report is None:
        return None
    design = dict(b.design.report) if b.design is not None else {}
    # the canons as the built body scores them; the solve's own scores (of its targets) stay beside them
    design["solvedCanons"] = list(design.get("canons") or [])
    design["canons"] = built_canons(b) + face_canons(b)
    out: dict[str, Any] = {"schema": "aistudio.body-fit/1", "stage": b.stage, "design": design}
    if b.fit_report is not None:
        out["inverse"] = b.fit_report
    if b.stage == "skin":
        out["conform"] = dict(b.conform_report or {})
    return out


def muscles_file(b: Build) -> dict[str, Any] | None:
    """muscles.json: every routed strand of the body's muscles as its centerline (mm, the frame skeleton.json uses), its radius
    along it (the mean of its width and thickness), its rest length, and the deform joints its origin and insertion ride with
    (the group of the attachment's bone in the canonical rig), so the Blender rig stretches an actuator between them. None when
    the body has no muscles."""
    import numpy as np

    from anatomy.plan.muscles import _att_bones
    from anatomy.plan.schema import PlanError
    from anatomy.plan.skeleton import bone_instance

    muscles = getattr(b.body, "muscles", None) or {}
    if not muscles or b.canon is None:
        return None
    deform = b.canon.deform
    owner = {bone: deform.ids[g] for g, members in enumerate(deform.members) for bone in members}

    def joint_of(att: Any, side: str | None) -> str | None:
        if att is None:
            return None
        for base in sorted(_att_bones(b.plan, att)):
            try:
                bone = bone_instance(b.plan, base, side)
            except PlanError:
                continue
            if bone in owner:
                return owner[bone]
        return None

    out = []
    for mid in sorted(muscles):
        m = muscles[mid]
        heads = {h["id"]: h for h in b.plan.get("muscles", mid).get("heads", [])}
        strands = []
        for s in m.strands:
            head = heads.get(s.head) or next(iter(heads.values()), {})
            P = s.points.detach().to(torch.float64).cpu().numpy()
            r = ((s.rx + s.ry) / 2).detach().to(torch.float64).cpu().numpy()
            strands.append({"head": s.head, "points": np.round(P, 2).tolist(), "radiusMm": np.round(r, 2).tolist(),
                            "origin": {"joint": joint_of(head.get("origin"), m.side)},
                            "insertion": {"joint": joint_of(head.get("insertion"), m.side)},
                            "restLengthMm": round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 2)})
        out.append({"id": mid, "group": m.group, "side": m.side, "strands": strands})
    return {"schema": "aistudio.body-muscles/1", "units": "mm, the anatomy frame (Y-up, as skeleton.json)", "muscles": out}


def _write_skin(b: Build, path: Any) -> None:
    """skin.glb: the skin's level set at the canonical build's voxel as one mesh named `skin` (metres, Y-up): the high
    surface the texture stage bakes onto the canonical mesh (Blender `bake_body_maps`), creases, nipples and folds included."""
    from anatomy.ops import remesh
    from anatomy.ops.repair import compact, pieces
    from anatomy.plan import export, grid

    voxel = max(float(QUALITY[b.quality]["canon_voxel"]), 1.5)
    lo, hi = b.body.skin.bounds()

    def tick(done: int, total: int) -> None:
        b.at("skin detail", done, total)
        b.job.check()

    V, F_ = grid.extract(b.body.skin, lo, hi, voxel, progress=tick)
    if len(F_):
        V, F_ = compact(V, F_[pieces(F_)[0]])
        V = remesh.taubin(V, F_, iterations=6)
    export.write_glb(path, [{"name": "skin", "vertices_mm": V, "faces": F_, "layer": "skin", "extras": {"voxelMm": voxel}}],
                     extras={"aistudioBody": {"schema": SCHEMA, "layers": ["skin"]}})


def _write_regions(b: Build, path: Any) -> None:
    """regions.npz: the region of every vertex of body.glb (`labels`, int16 into `names`)."""
    import numpy as np

    from anatomy.plan.regions import REGIONS, vertex_regions

    labels = np.asarray(vertex_regions(b.body, b.conformed)).astype(np.int16)
    with open(path, "wb") as handle:
        np.savez_compressed(handle, labels=labels[_glb_sources(b.canon)], names=np.array(REGIONS))


def step_write(b: Build) -> None:
    import numpy as np

    from anatomy.plan import export, preview

    skeleton = skeleton_json(b)
    meshes = [{"name": bid, "vertices_mm": V, "faces": F_, "layer": "bone", "extras": {"bone": bid, "class": b.plan.get("bones", bid).get("class")}}
              for bid, (V, F_) in b.meshes.items()]
    for layer, items in b.layer_meshes.items():
        meshes += [{"name": f"{layer}:{name}" if layer != name else layer, "vertices_mm": V, "faces": F_, "layer": layer,
                    "extras": {"part": name}} for name, V, F_ in items]
    scene_extras = {"aistudioBody": {"schema": SCHEMA, "layers": ["bone", *b.layer_meshes], "statureMm": skeleton["statureMm"]}}
    export.write_glb(b.job.output(GLB), meshes, extras=scene_extras)
    b.job.output(SKELETON).write_text(json.dumps(skeleton, indent=1))
    # the page loads this copy (a muscles layers.glb is hundreds of MB); the full file stays for export
    from anatomy.plan import decimate

    before, after, view_meshes = decimate.write_view_meshes(meshes, b.job.output(GLB_VIEW), scene_extras=scene_extras)
    b.feed.log(f"layers.view.glb: {before:,} -> {after:,} triangles")
    if b.grow:
        from anatomy.plan import body_glb

        body_glb.export(b.job.output(BODY_GLB), b.canon, b.body, b.conformed)
        try:
            _write_regions(b, b.job.output(REGIONS))
        except Exception as error:  # a texture aid must never lose a finished body
            import numpy as np
            b.feed.log(f"regions: {error}; the skin is one region this build")
            np.savez(b.job.output(REGIONS), labels=np.zeros(len(b.conformed), np.int16), names=np.array(["skin"]))
        _write_skin(b, b.job.output(SKIN_GLB))
        folder, _ = _canonical_folder(b)
        # one file for the GPU nodes: the canonical arrays with canonical.json (deform skeleton, length sources) embedded
        with np.load(folder / "canonical.npz", allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        meta = (folder / "canonical.json").read_bytes() if (folder / "canonical.json").is_file() else b"{}"
        arrays["canonical_json"] = np.frombuffer(meta, dtype=np.uint8)
        with open(b.job.output(CANONICAL), "wb") as handle:
            np.savez_compressed(handle, **arrays)
        kp = keypoints_file(b)
        if kp is not None:
            b.job.output(KEYPOINTS).write_text(json.dumps(_plain(kp)))
        routed = muscles_file(b)
        if routed is not None:
            b.job.output(MUSCLES).write_text(json.dumps(routed))
    fitted = fit_file(b)
    if fitted is not None:
        b.job.output(FIT).write_text(json.dumps(_plain(fitted), indent=1))
    measured = measurements(b)
    if measured is not None:
        b.job.output(MEASUREMENTS).write_text(json.dumps(_plain(measured), indent=1))
    if b.grow:
        shown = [(b.conformed, b.canon.faces, export.LAYER_COLORS["skin"])]
    elif b.layer_meshes.get("skin"):
        shown = [(V, F_, export.LAYER_COLORS["skin"]) for _, V, F_ in b.layer_meshes["skin"]]
    else:
        shown = [(m["vertices_mm"], m["faces"], export.LAYER_COLORS.get(m.get("layer") or "bone", export.LAYER_COLORS["bone"]))
                 for m in view_meshes if (m.get("layer") or "bone") in ("bone", "ligament", "muscle")]
    lo = np.min([V.min(0) for V, _, _ in shown], 0)
    hi = np.max([V.max(0) for V, _, _ in shown], 0)
    cams = [c for c in preview.standard_cameras(lo, hi, b.preview_size) if c["label"] in PREVIEW_VIEWS]
    images = preview.render(shown, cams, size=b.preview_size)
    preview.sheet(images, [c["label"].replace("_", " ") for c in cams], columns=len(cams)).save(b.job.output(PREVIEW_PNG))


STEPS: tuple[tuple[str, Callable[[Build], None]], ...] = (
    ("resolve", step_resolve),
    ("skeleton", step_skeleton),
    ("bones", step_bones),
    ("design", step_design),
    ("fit", step_fit),
    ("extract", step_extract),
    ("canonical", step_canonical),
    ("conform", step_conform),
    ("write", step_write),
)


# ---------------------------------------------------------------------------------------------------------------- outputs


def _plain(v: Any) -> Any:
    """JSON-ready: tensors and numpy values as numbers and lists."""
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu()
        return float(v) if v.dim() == 0 else v.tolist()
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _rows(M: torch.Tensor) -> list[list[float]]:
    return M.detach().to(torch.float64).cpu().tolist()


def skeleton_json(b: Build) -> dict[str, Any]:
    from anatomy.plan.skeleton import bone_instance, tree_bones

    skel, plan = b.skel, b.plan
    out_bones = {bid: {"frame": _rows(skel.bones[bid]), "joint": skel.parent_joint.get(bid), "class": rec.get("class")}
                 for bid, rec in tree_bones(plan).items()}
    joints = {}
    for jid, j in plan.joints.items():
        side = j.get("side")
        M = skel.joints.get(jid)
        joints[jid] = {"center": None if M is None else _rows(M[:3, 3]), "frame": None if M is None else _rows(M),
                       "type": j.get("type"), "dofs": j.get("dofs", []),
                       "parent": bone_instance(plan, j["parent"], side), "child": bone_instance(plan, j["child"], side),
                       "pose": skel.pose.get(jid, {})}
    landmarks: dict[str, list[float]] = {}
    for bid, rec in tree_bones(plan).items():
        for name in (rec.get("anchors") or {}):
            landmarks[f"{bid}.{name}"] = _rows(skel.anchor(bid, name)[:3, 3])
        for name in skel.landmarks.get(bid, {}):
            landmarks[f"{bid}.{name}"] = _rows(skel.landmark(f"{bid}.{name}"))
    return {"schema": SCHEMA, "plan": plan.name, "sex": b.res.sex, "seed": b.seed, "bones": out_bones, "joints": joints,
            "landmarks": landmarks, "statureMm": b.stature, "liftMm": None if skel.lift is None else float(skel.lift),
            "dials": _plain(b.res.dials)}


def keypoints_file(b: Build) -> Any:
    """keypoints.json of the grown body (anatomy.plan.keypoints), or None when the plan has no keypoint set."""
    if importlib.util.find_spec("anatomy.plan.keypoints") is None or "dwpose" not in b.plan.kind("keypoints"):
        return None
    from anatomy.plan import keypoints

    with torch.no_grad():
        return keypoints.keypoints_json(b.body if b.body is not None else b.skel)


def _rows_from_skeleton(measured: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in (measured.get("skeleton") or {}).get("rows", []):
        if r.get("value_mm") is None:
            continue
        norm = r.get("norm")
        row = {"id": r["id"], "label": r.get("label", r["id"]), "group": "segment" if r["id"].endswith("_segment") else "skeleton",
               "value": float(r["value_mm"]), "unit": "mm"}
        if isinstance(norm, dict) and norm.get("mean") is not None:
            row["norm"] = {"mean": float(norm["mean"]), "sd": float(norm.get("sd") or 0.0), "src": str(norm.get("src", ""))}
            if r.get("z") is not None:
                row["z"] = float(r["z"])
        rows.append(row)
    return rows


def _targets(b: Build) -> dict[str, dict[str, Any]]:
    """What the skin aimed at per measured level: the pinned dials, then the design solve's targets for the levels no dial
    pins."""
    from anatomy.plan.measure import LEVELS, targets_from_dials

    out = targets_from_dials(dict(b.res.dials))
    if b.design is not None:
        for rid, (_, _, dial) in LEVELS.items():
            t = b.design.targets.get(dial.removesuffix("_cm")) if dial else None
            if t is not None and rid not in out:
                out[rid] = {"value": float(t.value), "src": t.source, "pinned": bool(t.pinned)}
    return out


def _rows_from_body(measured: dict[str, Any]) -> list[dict[str, Any]]:
    """The fat by region and the breasts (the girths and the composition are anatomy/plan/measure.py's rows)."""
    rows = []
    for region, mm in ((measured.get("fat") or {}).get("regions_mm") or {}).items():
        rows.append({"id": f"fat_{region}", "label": f"Fat, {region.replace('_', ' ')}", "group": "fat", "value": float(mm), "unit": "mm"})
    for bid, br in (measured.get("breasts") or {}).items():
        if isinstance(br, dict):
            rows.append({"id": f"{bid}_volume", "label": f"{bid.replace('_', ' ').capitalize()} volume", "group": "breast",
                         "value": float(br.get("measured_ml", br.get("volume_ml", 0.0))), "unit": "mL"})
        else:
            rows.append({"id": bid, "label": bid.replace("_", " ").capitalize(), "group": "breast", "value": float(br), "unit": "mm"})
    return rows


def _flexibility(card: dict[str, Any] | None) -> Any:
    if not card:
        return None
    joints = []
    for r in card.get("dofs", []):
        norm = r.get("norm")
        joints.append({"joint": r["joint"], "dof": r["dof"], "lo": float(r["lo"]), "hi": float(r["hi"]),
                       "limiterLo": r.get("limiter_lo"), "limiterHi": r.get("limiter_hi"),
                       "norm": [float(norm[0]), float(norm[1])] if isinstance(norm, (list, tuple)) and len(norm) == 2 else None})
    tests = []
    for t in card.get("tests", []):
        if t.get("value") is None:
            continue
        tests.append({"id": t["id"], "label": t.get("label", t["id"]), "value": float(t["value"]), "target": float(t.get("target") or 0.0),
                      "unit": t.get("unit", "deg"), "pass": bool(t.get("passed", t.get("pass", False))), "limiter": t.get("limiter")})
    return {"class": str(card.get("class", "average")), "joints": joints, "tests": tests}


def measurements(b: Build) -> Any:
    """measurements.json (`aistudio.body-measurements/1`): the skeleton's rows (anatomy.plan.measure) and, by stage, the
    muscle mass (muscles) or the grown body's girths and composition (anatomy.plan.measure), fat by region and breasts,
    with the flexibility card when the job asks for it. None when the measure module is missing."""
    if importlib.util.find_spec("anatomy.plan.measure") is None:
        return None
    module = importlib.import_module("anatomy.plan.measure")
    fn = getattr(module, "measure_skeleton", None)
    if fn is None:
        return None
    skel_rows = fn(b.plan, b.res, b.skel, b.bones)
    rows = _rows_from_skeleton(skel_rows)
    card = None
    rows += _canon_rows(b)
    if b.stage == "muscles":
        from anatomy.plan.body import tissue_masses

        b.at("measurements", 0, 1)
        layer = tissue_masses(b.body)["layers"].get("muscle")
        b.muscle_kg = float(layer["mass_kg"]) if layer else 0.0
        rows.append({"id": "muscle_mass", "label": "Muscle mass", "group": "tissue", "value": b.muscle_kg, "unit": "kg"})
    elif b.stage == "skin":
        from anatomy.plan.body import body_measurements
        from anatomy.plan.measure import measure_body

        b.at("measurements", 0, 1)
        measured = body_measurements(b.body, rings=False)
        b.tissue = measured.get("tissue") or {}
        rows += measure_body(b.body, _targets(b), b.tissue)
        rows += _rows_from_body(measured)
    # the card sweeps every joint's every DOF against its ligaments, muscles and bones: minutes, so only when asked
    if b.flexibility and b.stage in ("skeleton", "skin") and b.plan.kind("ligaments"):
        from anatomy.plan.rom import flexibility_card

        card = flexibility_card(b.plan, b.res, b.skel, b.bones, progress=b.at)
    return {"schema": "aistudio.body-measurements/1", "sex": b.res.sex, "rows": rows, "flexibility": _flexibility(card),
            "warnings": (skel_rows.get("skeleton") or {}).get("warnings", [])}


def run(job: Job) -> dict[str, Any]:
    b = _params(job)
    b.feed = Feed(job)
    start = time.monotonic()
    for i, (name, step) in enumerate(STEPS):
        b.at(name, i, len(STEPS))
        b.feed.log(f"{name}: started")
        t0 = time.monotonic()
        step(b)
        b.seconds[name] = round(time.monotonic() - t0, 3)
        b.feed.log(f"{name}: done, {b.seconds[name]:.1f} s")
    b.at("done", len(STEPS), len(STEPS))
    b.feed.flush()
    seconds = round(time.monotonic() - start, 3)
    vertices = sum(int(len(V)) for V, _ in b.meshes.values())
    faces = sum(int(len(F_)) for _, F_ in b.meshes.values())
    muscles = len(b.body.muscles) if b.body is not None else 0
    if b.grow:
        vertices, faces = int(len(b.conformed)), int(len(b.canon.faces))
    report = {"plan": b.plan.name, "stage": b.stage, "layers": b.layers, "body": b.grow, "quality": b.quality, "voxelMm": b.voxel,
              "seconds": {**b.seconds, "total": seconds}, "cache": b.cache, "bodySeconds": b.body_seconds,
              "counts": {"bones": len(b.bones), "ligaments": b.ligaments, "muscles": muscles, "meshes": len(b.meshes),
                         "vertices": vertices, "faces": faces, "watertight": sum(1 for s in b.stats.values() if s["watertight"])},
              "conform": _plain(b.conform_report), "bones": b.stats, "warnings": b.warnings}
    if b.body is not None and b.body.envelope is not None:
        env = b.body.envelope
        report["envelope"] = {"voxelMm": env.h, "grid": [int(x) for x in env.node.values.shape], "seconds": env.seconds,
                              "segments": [s.id for s in env.segments]}
    job.output(REPORT).write_text(json.dumps(report, indent=1))
    if b.stage == "skeleton":
        return {"stage": b.stage, "bones": len(b.bones), "ligaments": b.ligaments, "statureMm": b.stature,
                "vertices": vertices, "faces": faces, "seconds": seconds}
    if b.stage == "muscles":
        return {"stage": b.stage, "muscles": muscles, "muscleKg": b.muscle_kg, "seconds": seconds}
    volume_l = sum(float(t["volume_cm3"]) for t in (b.tissue.get("layers") or {}).values()) / 1000.0
    return {"stage": b.stage, "statureMm": b.stature, "massKg": float(b.res.f("mass")), "volumeL": volume_l,
            "vertices": vertices, "faces": faces, "seconds": seconds, "bones": len(b.bones), "muscles": muscles}
