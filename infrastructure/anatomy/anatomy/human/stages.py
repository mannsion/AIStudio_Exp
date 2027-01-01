"""The engine's stages in order, each a pure function of the dials it reads (docs/peak-human.md section 2):

person    the brief: who this is, the tissue budget, the population's expectation for this size;
skeleton  206 bones and the routed muscles, in the A-pose;
muscle    the trunk's cavity and the muscles packed around it, every muscle at its volume;
fascia    the deep fascia: the packed tissue closed and faired into a taut sheet;
surface   the fat over the fascia and the skin's equilibrium on it, closed against the body's volume;
hands, feet, head, pelvis   the fine zones, each grown by the same steps at its own resolution;
join      one closed skin from the body and the zones;
optics    the Monte Carlo table skin's colours come from (once per version of its code);
hair      the strands grown on that skin: scalp, brows, lashes and pubic hair;
appearance  the UV atlas, the chromophore and micro maps of the joined skin.

A stage's nodes (the generator's fields, which are not arrays) stay in this process; its arrays go through the stage graph. Dial names:
`brief.sex`, `brief.age`, `brief.stature_cm`, `brief.mass_kg`, `brief.body_fat_pct`; `fascia.closing_mm`, `fascia.fair_mm`; `fat.smooth_mm`,
`fat.normal_mm`, `fat.mu_kpa`; `skin.tension_n_m`; `breast.volume_ml`, `breast.notch_to_nipple_mm`, `breast.inter_nipple_mm`; `join.faces`, `join.error_mm`;
`look.melanin`, `look.blood`, `look.so2`, `look.thickness`, `look.veins`, `look.redness`, `look.tile_px`; `hair.length_mm`, `hair.strands`, `hair.brow`, `hair.pubic`; `face.<dial>` (head_features.DIALS).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anatomy.human import budget as B, core as C, fatfield as FF, sat as SAT, surface as S
from anatomy.human.breast import BreastSpec, mound
from anatomy.human.gates import Diagnostic, Gate, components, edge_counts, require_adult
from anatomy.human.graph import Context, Output, Stage

VOXEL_MM = 3.0
BRIEF = ("brief.",)
_BUILDS: dict[tuple, Any] = {}


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _brief(ctx: Context) -> dict[str, Any]:
    return {"sex": str(ctx.dial("brief.sex", "female")), "age": float(ctx.dial("brief.age", 25)), "stature_mm": 10.0 * float(ctx.dial("brief.stature_cm", 168)),
            "mass_kg": float(ctx.dial("brief.mass_kg", 60)), "bodyfat": float(ctx.dial("brief.body_fat_pct", 28))}


def _plan_and_res(brief: dict[str, Any], seed: int):
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    plan = load_plan("human")
    dials = {"sex": "F" if brief["sex"] == "female" else "M", "stature": brief["stature_mm"], "mass": brief["mass_kg"], "bodyfat": brief["bodyfat"], "age": brief["age"]}
    return plan, resolve(plan, dials, seed)


def _build_of(brief: dict[str, Any], seed: int):
    from anatomy.plan import body

    key = (brief["sex"], brief["stature_mm"], brief["mass_kg"], brief["bodyfat"], brief["age"], seed)
    if key not in _BUILDS:
        _BUILDS.clear()  # one body at a time: its fields hold most of a gigabyte
        plan, res = _plan_and_res(brief, seed)
        _BUILDS[key] = body.grow(plan, res, plan.get("poses", "A")["joints"], "muscles")
    return _BUILDS[key]


def _budget(build, brief: dict[str, Any]) -> B.Budget:
    groups: dict[str, float] = {}
    for m in build.muscles.values():
        groups[m.group] = groups.get(m.group, 0.0) + float(m.target_volume_mm3) / 1e6
    return B.budget(groups, mass_kg=brief["mass_kg"], stature_mm=brief["stature_mm"], bodyfat_pct=brief["bodyfat"])


def _grid(build) -> C.Grid:
    from anatomy.plan import field as F

    nodes = [q.node for q in build.tissue if q.layer == "bone"]
    lo, hi = (F._vec(x).numpy() for x in F.Union(nodes).bounds())
    lo = np.floor((lo - 100.0) / VOXEL_MM) * VOXEL_MM
    n = (np.ceil((hi + 100.0 - lo) / VOXEL_MM) + 1).astype(int)
    # centred on the midline, with x = 0 on a node, so a voxel's mirror is a voxel and the two sides sample the same field
    half = float(np.ceil(max(-lo[0], hi[0] + 100.0) / VOXEL_MM)) * VOXEL_MM
    lo[0], n[0] = -half, int(round(2.0 * half / VOXEL_MM)) + 1
    return C.Grid(lo, tuple(n.tolist()), VOXEL_MM, _device())


def _mesh_of(field: torch.Tensor, grid: C.Grid) -> tuple[np.ndarray, np.ndarray]:
    from skimage.measure import marching_cubes

    V, Fc, _, _ = marching_cubes(field.detach().cpu().numpy().astype(np.float32), 0.0, spacing=(grid.h,) * 3, allow_degenerate=False)
    return (V + grid.lo).astype(np.float32), Fc.astype(np.int32)


def _sampler(field: torch.Tensor, grid: C.Grid):
    lo = torch.as_tensor(grid.lo, dtype=torch.float32, device=field.device)
    top = torch.tensor(field.shape, dtype=torch.float32, device=field.device) - 1

    def at(p) -> torch.Tensor:
        u = (torch.as_tensor(p, dtype=torch.float32, device=field.device) - lo) / grid.h
        return torch.nn.functional.grid_sample(field[None, None], (u / top * 2 - 1).flip(-1)[None, None, None], align_corners=True, padding_mode="border")[0, 0, 0, 0]

    return at


def _named_y(build, name: str) -> float:
    from anatomy.plan.body import named_point

    return float(named_point(build.skel, name, "L")[1])


def person(ctx: Context) -> Output:
    from anatomy.plan.prior import load_prior

    brief = _brief(ctx)
    require_adult(brief["age"])
    plan, _ = _plan_and_res(brief, ctx.seed)
    prior = load_prior(plan, "F" if brief["sex"] == "female" else "M").condition({"stature": brief["stature_mm"], "weightkg": brief["mass_kg"]})
    expect = {}
    for column, name in (("waistcircumference", "waist"), ("buttockcircumference", "hip"), ("thighcircumference", "thigh"), ("chestcircumference", "chest"),
                         ("waistbreadth", "waist_breadth"), ("hipbreadth", "hip_breadth"), ("waistdepth", "waist_depth"), ("buttockdepth", "buttock_depth"),
                         ("waistheightomphalion", "waist_height"), ("buttockheight", "buttock_height"), ("crotchheight", "crotch_height")):
        i = prior.index(column)
        expect[f"expect_{name}_mm"] = float(prior.mean[i])
        expect[f"expect_{name}_sd_mm"] = float(prior.sd(column))
    numbers = {"stature_mm": brief["stature_mm"], "mass_kg": brief["mass_kg"], "bmi": brief["mass_kg"] / (brief["stature_mm"] / 1000.0) ** 2,
               "body_volume_l": B.body_volume_l(brief["mass_kg"], brief["bodyfat"]) + B.lung_air_l(brief["sex"], brief["stature_mm"], brief["age"]), **expect}
    ctx.log(f"{brief['sex']}, {brief['stature_mm'] / 10:.0f} cm, {brief['mass_kg']:.0f} kg, {brief['bodyfat']:.0f} % fat: body volume {numbers['body_volume_l']:.1f} L")
    return Output(numbers=numbers)


def skeleton(ctx: Context) -> Output:
    brief = _brief(ctx)
    ctx.step("growing the bones and routing the muscles", 0, 1)
    build = _build_of(brief, ctx.seed)
    grid = _grid(build)
    bones = C.bone_field(grid, {q.id: q.node for q in build.tissue if q.layer == "bone"})
    V, Fc = _mesh_of(bones, grid)
    ctx.show("bone", "bone", V, Fc, replaces="bone")
    return Output(arrays={"bone.vertices": V, "bone.faces": Fc, "bone.field": bones.cpu().numpy().astype(np.float16)},
                  numbers={"bones": float(len(build.bones)), "muscles": float(len(build.muscles)), "bone_l": float((bones < 0).sum()) * grid.h ** 3 / 1e6})


def muscle(ctx: Context) -> Output:
    brief = _brief(ctx)
    build = _build_of(brief, ctx.seed)
    grid = _grid(build)
    device = grid.device
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    bones = torch.as_tensor(ctx.deps["skeleton"].arrays["bone.field"].astype(np.float32), device=device)
    bud = _budget(build, brief)
    skin_l = 3.2 + 0.06 * (brief["mass_kg"] - 60.0)
    target = B.cavity_l(body_l=B.body_volume_l(brief["mass_kg"], brief["bodyfat"]), muscle_l=bud.muscle_l, subcutaneous_l=bud.subcutaneous_l,
                        bone_l=float((bones < 0).sum()) * grid.h ** 3 / 1e6, skin_l=skin_l) + B.lung_air_l(brief["sex"], brief["stature_mm"], brief["age"])
    ctx.step("the trunk's cavity", 0, 1)
    cavity, numbers = C.trunk_cavity(grid, nodes, target)
    ctx.check()
    keep = torch.zeros(grid.n, dtype=torch.bool, device=device)
    for m in build.muscles.values():
        if m.base in C.INTERNAL_MUSCLES:
            got = C.sampled(grid, m.node, 4.0)
            if got is not None:
                keep[got[0]] |= got[1] < 0
    blocked = (bones < 0) | (cavity & ~keep)
    targets = {k: float(m.target_volume_mm3) * bud.muscle_scale[m.group] for k, m in build.muscles.items()}
    wall_ids = [k for k, m in build.muscles.items() if m.base in C.WALL_MUSCLES]
    bottom = _named_y(build, "hip_bone.pubic_tubercle") - 10.0
    wall, wall_numbers = C.abdominal_wall(grid, cavity, bones < 0, sum(targets[k] for k in wall_ids), numbers["y_rib_mm"] + 30.0, bottom)
    numbers.update(wall_numbers)
    packed = C.pack(grid, {k: m for k, m in build.muscles.items() if k not in wall_ids}, targets, blocked | wall, step=ctx.step)
    ctx.check()
    tissue = (packed.label >= 0) | wall
    tissue = tissue | tissue.flip(0)
    V, Fc = _mesh_of(C.signed_distance(grid, tissue, 1.6), grid)
    ctx.show("muscle", "muscle", V, Fc, replaces="muscle")
    report = packed.report
    worst = sorted(report.volumes_l.items(), key=lambda kv: (kv[1][1] - kv[1][0]) / max(kv[1][0], 1e-6))[:8]
    diagnostics = [Diagnostic(f"held_{name}", f"{name}: held of target (L)", round(held, 3), [round(want * 0.9, 3), round(want * 1.1, 3)], name) for name, (want, held) in worst]
    held_share = (report.numbers["held_l"] + wall_numbers["wall_held_l"]) / max(report.numbers["target_l"] + wall_numbers["wall_target_l"], 1e-6)
    gates = [Gate("muscle_volume", "All muscle held against the target", held_share, [0.95, 1.05],
                  0.95 <= held_share <= 1.05, region="muscle",
                  cause="The packed muscles do not hold their budget.", fix="Look at the muscle layer for a muscle with no room.")]
    inside = tissue | (bones < 0) | cavity
    inside = inside | inside.flip(0)
    return Output(arrays={"muscle.vertices": V, "muscle.faces": Fc, "inside": inside.cpu().numpy()},
                  numbers={**numbers, **report.numbers, "cavity_target_l": target, "subcutaneous_l": bud.subcutaneous_l, "lower_limb_l": bud.lower_limb_l},
                  gates=gates, diagnostics=diagnostics)


def fascia(ctx: Context) -> Output:
    brief = _brief(ctx)
    build = _build_of(brief, ctx.seed)
    grid = _grid(build)
    inside = torch.as_tensor(ctx.deps["muscle"].arrays["inside"], device=grid.device)
    closing = float(ctx.dial("fascia.closing_mm", 13.0))
    fair_mm = float(ctx.dial("fascia.fair_mm", 12.0))
    ctx.step("closing the tissue", 0, 3)
    whole = C.closed_envelope(grid, inside, closing) | inside
    sides = C.closed_sides(grid, inside, float(ctx.dial("fascia.leg_closing_mm", 24.0)))
    # below the crotch each leg closes alone; above it the back does for a while (the cleft), and the two fade into one sheet: a hard change of closing is a crease round the body
    ys = torch.arange(grid.n[1], dtype=torch.float32, device=grid.device) * grid.h + float(grid.lo[1])
    zs = torch.arange(grid.n[2], dtype=torch.float32, device=grid.device) * grid.h + float(grid.lo[2])
    crotch = ctx.deps["person"].numbers["expect_crotch_height_mm"] - 10.0
    split = 880.0 * brief["stature_mm"] / 1680.0
    ease = lambda t: (lambda c: c * c * (3.0 - 2.0 * c))(t.clamp(0.0, 1.0))
    front = ease((zs + 40.0) / 80.0)[None, None, :]
    above_crotch = ease((ys - crotch) / 30.0)[None, :, None]
    above_split = ease((ys - (split - 50.0)) / 100.0)[None, :, None]
    share_whole = torch.maximum(front * above_crotch, above_split)
    # one body, the same on both sides: a person's real asymmetry is a thing to add on purpose, not what is left of a solver's noise
    E = C.mirror_average(grid, share_whole * C.signed_distance(grid, whole, 1.0) + (1.0 - share_whole) * C.signed_distance(grid, sides, 1.0))
    V, Fc = _mesh_of(E, grid)
    ctx.check()
    ctx.step("relaxing the mesh", 1, 3)
    at = _sampler(E, grid)
    # what the sheet may not sink into is the tissue's form, not its voxels: a thin muscle sampled at this grid is rough, and the sheet would copy it
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    obstacle = _sampler(gaussian_filter_3d_tensor(E, 2.0), grid)

    def obstacle_gradient(p: torch.Tensor, d: float = 3.0) -> torch.Tensor:
        parts = []
        for k in range(3):
            o = torch.zeros(3, device=p.device)
            o[k] = d
            parts.append((obstacle(p + o) - obstacle(p - o)) / (2.0 * d))
        return torch.stack(parts, 1)

    edges = torch.as_tensor(S.edges_of(Fc.astype(np.int64)), device=grid.device)
    Vt = torch.as_tensor(V, device=grid.device)

    def gradient(p: torch.Tensor, d: float = 2.0) -> torch.Tensor:
        parts = []
        for k in range(3):
            o = torch.zeros(3, device=p.device)
            o[k] = d
            parts.append((at(p + o) - at(p - o)) / (2.0 * d))
        return torch.stack(parts, 1)

    for _ in range(8):
        Vt = Vt + 0.6 * (S.umbrella(Vt, edges) - Vt)
        g = gradient(Vt)
        Vt = Vt - (at(Vt) / (g * g).sum(1).clamp_min(1e-3))[:, None] * g
    ctx.step("fairing the sheet", 2, 3)
    Vf = torch.as_tensor(S.faired(Vt.double().cpu().numpy(), Fc.astype(np.int64), fair_mm), dtype=torch.float32, device=grid.device)
    # one-sided: the sheet bridges hollows but never sinks into the tissue it wraps
    for _ in range(4):
        below = obstacle(Vf).clamp_min(0.0)
        g = obstacle_gradient(Vf)
        # where the smoothed field is nearly flat (a midline between two sides) a Newton step is not to be trusted
        Vf = Vf - (below / (g * g).sum(1).clamp_min(0.25))[:, None] * g
    Vn = Vf.cpu().numpy()
    ctx.show("fascia", "fascia", Vn, Fc, replaces="fascia")
    hole, nonmanifold = edge_counts(Fc)
    pieces = components(Fc)
    return Output(arrays={"fascia.vertices": Vn, "fascia.faces": Fc, "fascia.field": gaussian_filter_3d_tensor(E, 2.0).cpu().numpy().astype(np.float16)},
                  numbers={"vertices": float(len(Vn)), "boundary_edges": float(hole), "nonmanifold_edges": float(nonmanifold), "pieces": float(pieces)},
                  diagnostics=[Diagnostic("fascia_pieces", "Separate pieces of the fascia", float(pieces), [1, 1], "fascia")],
                  gates=[Gate("fascia_watertight", "The fascia has no holes", float(hole + nonmanifold), [0, 0], hole + nonmanifold == 0, region="fascia",
                              cause="The closed tissue meshed with open edges.", fix="Raise fascia.closing_mm.", example={"fascia.closing_mm": 15})])


def _girth(V: np.ndarray, F_: np.ndarray, y: float, x_range: tuple[float, float]) -> tuple[float, float, float]:
    from scipy.spatial import ConvexHull

    e = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
    a, b = V[e[:, 0]], V[e[:, 1]]
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
    a, b = a[cross], b[cross]
    q = a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
    q = q[(q[:, 0] > x_range[0]) & (q[:, 0] < x_range[1])]
    if len(q) < 8:
        return 0.0, 0.0, 0.0
    return float(ConvexHull(q[:, [0, 2]]).area), float(np.ptp(q[:, 0])), float(np.ptp(q[:, 2]))


def tethers(plan, build, V: np.ndarray, brief: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Where the skin is tied down (the plan's fascia paths: linea alba, iliotibial band, thoracolumbar fascia, and the inguinal crease):
    per vertex the share of the fat kept, and how much harder the skin is held. Profiles are calibration values."""
    from anatomy.plan import fat as fatplan, field as F
    from anatomy.plan.body import named_point

    inner = F.Union([q.node for q in build.tissue])
    device = _device()
    p = torch.as_tensor(V, dtype=torch.float32, device=device)
    pinch = torch.ones(len(V), dtype=torch.float32, device=device)
    hold = torch.ones(len(V), dtype=torch.float32, device=device)

    def apply(points: torch.Tensor, half: float, keep: float, grip: float) -> None:
        d = torch.full((len(p),), 1e9, device=device)
        for c in range(0, len(p), 1 << 18):
            a, b = points[:-1], points[1:]
            q = p[c:c + (1 << 18)]
            ap = q[:, None, :] - a[None]
            ab = (b - a)[None]
            u = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-6)).clamp(0.0, 1.0)
            d[c:c + (1 << 18)] = (ap - u[..., None] * ab).norm(dim=-1).min(dim=1).values
        x = (d / (2.0 * half)).clamp(0.0, 1.0)
        share = x * x * (3.0 - 2.0 * x)
        pinch[:] = torch.minimum(pinch, keep + (1.0 - keep) * share)
        hold[:] = torch.maximum(hold, 1.0 + (grip - 1.0) * (1.0 - share))

    for pin in fatplan.fascia_pins(plan, build.skel, inner):
        points = pin.points.detach().to(device, dtype=torch.float32)
        if len(points) >= 2:
            apply(points, max(6.0, float(torch.as_tensor(pin.half).mean())), max(0.35, float(pin.keep)), 3.0)
    for side in ("L", "R"):
        try:
            asis = named_point(build.skel, "hip_bone.asis", side).detach().to(device, dtype=torch.float32)
            tubercle = named_point(build.skel, "hip_bone.pubic_tubercle", side).detach().to(device, dtype=torch.float32)
        except Exception:
            continue
        apply(torch.stack([asis, tubercle]), 12.0, 0.8, 2.0)
    # the folds that tie skin to deep fascia where a soft form ends: under each breast, under each buttock
    Vt = np.asarray(V)
    def on_skin(points_xy: np.ndarray, facing: float) -> torch.Tensor:
        from scipy.spatial import cKDTree

        side_ok = np.nonzero(facing * Vt[:, 2] > 0.0)[0]
        _, k = cKDTree(Vt[side_ok, :2]).query(points_xy)
        return torch.as_tensor(Vt[side_ok[k]], dtype=torch.float32, device=device)
    if brief["sex"] == "female":
        notch = 0.5 * (named_point(build.skel, "sternoclavicular_L") + named_point(build.skel, "sternoclavicular_R")).detach().cpu().numpy()
        for sign in (-1.0, 1.0):
            a = np.radians(np.linspace(200.0, 340.0, 24))
            cx, cy = sign * 97.5, float(notch[1]) - 170.0
            apply(on_skin(np.column_stack([cx + 74.0 * np.cos(a), cy + 56.0 * np.sin(a)]), 1.0), 5.0, 0.6, 3.0)
    fold_y = float(brief["fold_y"]) if "fold_y" in brief else None
    if fold_y is not None:
        for sign in (-1.0, 1.0):
            xs = np.linspace(28.0, 150.0, 24)
            apply(on_skin(np.column_stack([sign * xs, fold_y + 26.0 * ((xs - 28.0) / 122.0) ** 2]), -1.0), 6.0, 0.62, 3.0)
    return pinch.cpu().numpy().astype(np.float64), hold.cpu().numpy().astype(np.float64)


def surface(ctx: Context) -> Output:
    from anatomy.plan import fat as fatplan, field as F
    from anatomy.plan.body import named_point
    from anatomy.plan.skin import skin_thickness

    brief = _brief(ctx)
    build = _build_of(brief, ctx.seed)
    grid = _grid(build)
    person_out, fascia_out = ctx.deps["person"], ctx.deps["fascia"]
    V = fascia_out.arrays["fascia.vertices"].astype(np.float64)
    Fc = fascia_out.arrays["fascia.faces"].astype(np.int64)
    plan, res = build.plan, build.res
    ctx.step("the fat field", 0, 3)
    normals = S.smooth_normals(V, Fc, float(ctx.dial("fat.normal_mm", 18.0)))
    L, A = S.cot_operators(V, Fc)
    bmi = person_out.numbers["bmi"]
    field = fatplan.depot_field(plan, res, build.skel, SAT.amplitudes(brief["sex"], bmi, fatplan.depot_amplitudes(plan, res)))
    points = torch.as_tensor(V, dtype=torch.float32, device=F.default_device())
    with torch.no_grad():
        t = np.concatenate([field.value(points[c:c + 200000]).detach().cpu().numpy() for c in range(0, len(points), 200000)]).astype(np.float64)
    raw_l = float((t * A).sum()) / 1e6
    t = FF.smoothed(t, L, A, float(ctx.dial("fat.smooth_mm", 36.0)))
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    # further than the thinning reaches, or the field's jump at its edge is a step in the fat: a crumple along the clavicles and the scapular spines
    near = _sampler(C.bone_field(grid, nodes, [n for n in C.SUBCUTANEOUS if n in nodes], pad=30.0), grid)
    bone_mm = near(V).double().cpu().numpy()
    t = FF.smoothed(FF.over_bone(t, bone_mm), L, A, 10.0)
    bud_l = ctx.deps["muscle"].numbers["subcutaneous_l"]
    # the sites stay as measured and the rest of the skin carries what the depots leave out, a layer everywhere: multiplying the depots to close the volume would double every site
    cover = FF.smoothed(FF.over_bone(np.ones_like(t), bone_mm), L, A, 10.0)
    per_mm_l = float((cover * A).sum()) / 1e6
    st = skin_thickness(plan, res, build.skel, F.Union([q.node for q in build.tissue]))
    skin = np.concatenate([st.value(points[c:c + 200000]).detach().cpu().numpy() for c in range(0, len(points), 200000)]).astype(np.float64)
    extra = np.zeros(len(V))
    if brief["sex"] == "female":
        notch = 0.5 * (named_point(build.skel, "sternoclavicular_L") + named_point(build.skel, "sternoclavicular_R")).detach().cpu().numpy()
        extra = mound(V, normals, A, np.asarray(notch, float), BreastSpec(volume_ml=float(ctx.dial("breast.volume_ml", 420.0)), notch_to_nipple_mm=float(ctx.dial("breast.notch_to_nipple_mm", 195.0)),
                                                                          inter_nipple_mm=float(ctx.dial("breast.inter_nipple_mm", 195.0))))
    mech = S.Mechanics(tension=0.001 * float(ctx.dial("skin.tension_n_m", 20.0)), mu_fat=0.001 * float(ctx.dial("fat.mu_kpa", 1.0)))
    target = person_out.numbers["body_volume_l"]
    pinch, hold = tethers(plan, build, V, {**brief, "fold_y": person_out.numbers["expect_crotch_height_mm"] + 4.0})
    E = torch.as_tensor(fascia_out.arrays["fascia.field"].astype(np.float32), device=grid.device)
    fascia_at = _sampler(E, grid)
    inside = lambda x: fascia_at(x).double().cpu().numpy()

    def solved(fill: float, contact: bool = False) -> tuple[S.Result, float]:
        result = S.solve_skin(S.Layer(V, Fc, normals, t + fill * cover, skin, hold, pinch, extra), mech, inside=inside if contact else None, operators=(L, A))
        tri = result.vertices[Fc]
        return result, abs(float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6e6))

    ctx.step("the skin's equilibrium", 1, 3)
    s0 = max(0.0, (bud_l - float((t * A).sum()) / 1e6) / per_mm_l)
    r, v0 = solved(s0)
    ctx.show("skin", "skin", r.vertices.astype(np.float32), Fc, replaces="skin")
    ctx.check()
    s1 = max(0.0, s0 + (target - v0) / per_mm_l)
    r, v1 = solved(s1)
    s1 = max(0.0, s1 + (target - v1) * (s1 - s0) / (v1 - v0 if abs(v1 - v0) > 1e-3 else per_mm_l))
    r, v1 = solved(s1, contact=True)
    # skin has a bending length: nothing shorter than a few millimetres survives in it, whatever the grid left behind (real wrinkles are in the relief maps)
    X = S.faired(r.vertices, Fc, float(ctx.dial("skin.fair_mm", 5.0))).astype(np.float32)
    ctx.show("skin", "skin", X, Fc, replaces="skin")
    final = t + s1 * cover
    numbers = {"body_l": v1, "fat_fill_mm": s1, "fat_raw_l": raw_l, "contact_vertices": r.numbers.get("contact_0", 0.0), "fat_mm_p50": float(np.percentile(final, 50)), "fat_mm_p95": float(np.percentile(final, 95)), "skin_moved_mm_mean": r.numbers["moved_mm_mean"],
               "area_m2": float(A.sum()) / 1e6}
    diagnostics: list[Diagnostic] = []
    # measured where ANSUR II measures: the waist at the omphalion, the hip at the buttock's height, the thigh just under the crotch
    heights = {"waist": person_out.numbers["expect_waist_height_mm"], "hip": person_out.numbers["expect_buttock_height_mm"], "thigh": person_out.numbers["expect_crotch_height_mm"] - 15.0}
    for name, y, xr in (("waist", heights["waist"], (-280.0, 280.0)), ("hip", heights["hip"], (-280.0, 280.0)), ("thigh", heights["thigh"], (5.0, 280.0))):
        girth, breadth, depth = _girth(X.astype(np.float64), Fc, y, xr)
        numbers[f"{name}_mm"], numbers[f"{name}_breadth_mm"], numbers[f"{name}_depth_mm"] = girth, breadth, depth
        mean, sd = person_out.numbers[f"expect_{name}_mm"], person_out.numbers[f"expect_{name}_sd_mm"]
        diagnostics.append(Diagnostic(f"{name}_girth", f"{name} girth (mm) against ANSUR II for this stature and mass", round(girth, 1), [round(mean - 2 * sd, 1), round(mean + 2 * sd, 1)], name))
    closure = abs(v1 - target) / target
    gates = [Gate("mass_closes", "Body volume against the mass (share off)", closure, [0, 0.03], closure <= 0.03, region="body", cause="The parts do not add up to the body's mass.", fix="Change brief.mass_kg or brief.body_fat_pct.")]
    # the fat where the ultrasound series measure it, against their women's and men's normal-BMI means (tables in docs/peak-human.md)
    sites = {"abdomen": ((abs(V[:, 0]) < 90) & (V[:, 2] > 40) & (abs(V[:, 1] - person_out.numbers["expect_waist_height_mm"] + 40) < 40), (17.48, 12.34)),
             "thigh": ((abs(abs(V[:, 0]) - 110) < 60) & (V[:, 2] > 20) & (abs(V[:, 1] - 0.73 * person_out.numbers["expect_crotch_height_mm"] - 100) < 60), (18.03, 6.26)),
             "hip": ((abs(V[:, 0]) > 120) & (abs(V[:, 2]) < 60) & (abs(V[:, 1] - person_out.numbers["expect_buttock_height_mm"]) < 40), (15.79, 8.0))}
    for name, (where, (female, male)) in sites.items():
        if where.any():
            value = float(np.median(final[where]))
            numbers[f"fat_{name}_mm"] = value
            mean = female if brief["sex"] == "female" else male
            diagnostics.append(Diagnostic(f"fat_{name}", f"Fat at the {name} (mm) against the normal-BMI ultrasound mean", round(value, 1), [round(0.6 * mean, 1), round(1.6 * mean, 1)], name))
    return Output(arrays={"skin.vertices": X, "skin.faces": Fc.astype(np.int32), "fat.thickness": final.astype(np.float32)}, numbers=numbers, gates=gates, diagnostics=diagnostics)


ZONE_H_MM = 0.5
PELVIS_ON_SHEET = True
JOIN_FACES = 1500000
JOIN_ERROR_MM = 0.05
AREOLA_MM = 19.0     # about 38 mm across in young women (calibration of the surveyed range)


def _zone_output(*zones: Any) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for zone in zones:
        arrays[f"{zone.name}.zone_vertices"] = np.asarray(zone.vertices, np.float32)
        arrays[f"{zone.name}.zone_faces"] = np.asarray(zone.faces, np.int32)
        arrays[f"{zone.name}.zone_box"] = np.array([*zone.lo, *zone.hi, zone.blend_mm], np.float32)
        for mark, values in getattr(zone, "marks", {}).items():
            arrays[f"{zone.name}.mark_{mark}"] = np.asarray(values, np.float32)
        for name, values in getattr(zone, "extras", {}).items():
            arrays[f"{zone.name}.extra_{name}"] = np.asarray(values)
    return arrays


def _zones_in(output: Output) -> list[Any]:
    from anatomy.human.zones import ZoneMesh

    out = []
    for key in output.arrays:
        if key.endswith(".zone_box"):
            name = key[:-len(".zone_box")]
            box = output.arrays[key]
            prefix = f"{name}.mark_"
            marks = {k[len(prefix):]: output.arrays[k] for k in output.arrays if k.startswith(prefix)}
            out.append(ZoneMesh(name, box[:3].astype(np.float64), box[3:6].astype(np.float64), output.arrays[f"{name}.zone_vertices"].astype(np.float64), output.arrays[f"{name}.zone_faces"].astype(np.int64), float(box[6]), marks=marks))
    return out


def _mirrored(zone: Any, name: str) -> Any:
    """The zone on the other side: the body is the same on both, so one hand is grown and reflected."""
    from anatomy.human.zones import ZoneMesh

    flip = np.array([-1.0, 1.0, 1.0])
    lo, hi = np.asarray(zone.lo, float) * flip, np.asarray(zone.hi, float) * flip
    return ZoneMesh(name, np.minimum(lo, hi), np.maximum(lo, hi), np.asarray(zone.vertices, float) * flip, np.asarray(zone.faces)[:, ::-1].copy(), zone.blend_mm)


def _pair(ctx: Context, grow: Any, label: str, h: float, blend_mm: float) -> Output:
    brief = _brief(ctx)
    build = _build_of(brief, ctx.seed)
    ctx.step(f"the left {label}", 0, 2)
    left = grow(build, brief, "L", h)
    ctx.check()
    left_zone = _renamed(left, f"{label}_L")
    left_zone.blend_mm = blend_mm
    if label == "foot":
        # the foot hands over just above the ankle: the body's own shank has the calf and the Achilles tendon
        left_zone = _cut_above(left_zone, float(left.numbers["ankle_y_mm"]) + 32.0)
    right_zone = _mirrored(left_zone, f"{label}_R")
    ctx.show("skin", f"{label}_L", left_zone.vertices.astype(np.float32), left_zone.faces)
    ctx.show("skin", f"{label}_R", right_zone.vertices.astype(np.float32), right_zone.faces)
    numbers = {k: float(v) for k, v in getattr(left, "numbers", {}).items() if isinstance(v, (int, float))}
    return Output(arrays=_zone_output(left_zone, right_zone), numbers=numbers, quantum=0.05)


def _cut_above(zone: Any, y: float) -> Any:
    from anatomy.human.zones import ZoneMesh

    V, F_ = np.asarray(zone.vertices, float), np.asarray(zone.faces)
    keep = F_[(V[F_, 1] < y).all(axis=1)]
    used, inverse = np.unique(keep, return_inverse=True)
    hi = np.array(zone.hi, float)
    hi[1] = y
    return ZoneMesh(zone.name, np.asarray(zone.lo, float), hi, V[used], inverse.reshape(-1, 3), zone.blend_mm)


def _renamed(zone: Any, name: str) -> Any:
    from anatomy.human.zones import ZoneMesh

    return ZoneMesh(name, np.asarray(zone.lo, float), np.asarray(zone.hi, float), np.asarray(zone.vertices, float), np.asarray(zone.faces), zone.blend_mm)


def hands(ctx: Context) -> Output:
    from anatomy.human import hand

    return _pair(ctx, hand.zone, "hand", ZONE_H_MM, 24.0)


def feet(ctx: Context) -> Output:
    from anatomy.human import foot

    return _pair(ctx, foot.zone, "foot", ZONE_H_MM, 42.0)


def head_zone(ctx: Context) -> Output:
    from anatomy.human import face

    brief = _brief(ctx)
    body = ctx.deps["surface"]
    overrides = {k[len("face."):]: float(v) for k, v in ctx.dials.items() if k.startswith("face.")}
    made = face.zone(_build_of(brief, ctx.seed), brief, ctx.seed, ZONE_H_MM, overrides, step=ctx.step, body=(body.arrays["skin.vertices"].astype(np.float64), body.arrays["skin.faces"].astype(np.int64)))
    ctx.show("skin", "head", made.vertices.astype(np.float32), made.faces)
    return Output(arrays=_zone_output(made), numbers=dict(made.numbers), quantum=0.05)


def pelvis_stage(ctx: Context) -> Output:
    """The pelvis zone joins the skin once it is built on the sheet; until then the body's own skin stands there, honestly plain."""
    brief = _brief(ctx)
    from anatomy.human.gates import require_adult

    require_adult(brief["age"])
    if brief["sex"] != "female" or not PELVIS_ON_SHEET:
        return Output(numbers={"built": 0.0})
    from anatomy.human import perineum

    body = ctx.deps["surface"]
    made = perineum.zone(_build_of(brief, ctx.seed), brief, ctx.seed, ZONE_H_MM, body=(body.arrays["skin.vertices"].astype(np.float64), body.arrays["skin.faces"].astype(np.int64)), step=ctx.step)
    ctx.show("skin", "pelvis", made.vertices.astype(np.float32), made.faces)
    return Output(arrays=_zone_output(made), numbers={"built": 1.0, **made.numbers}, quantum=0.05)


def _nipples(V: np.ndarray, Fc: np.ndarray, build, ctx: Context) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each nipple's place on the skin and the skin's normal there: straight forward of the breast's measured point."""
    import open3d as o3d
    from anatomy.plan.body import named_point

    notch = 0.5 * (named_point(build.skel, "sternoclavicular_L") + named_point(build.skel, "sternoclavicular_R")).detach().cpu().numpy()
    inter = float(ctx.dial("breast.inter_nipple_mm", 195.0))
    below = float(ctx.dial("breast.notch_to_nipple_mm", 195.0))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))
    out = []
    for side in (-1.0, 1.0):
        lateral = side * 0.5 * inter
        y = float(notch[1]) - float(np.sqrt(max(below ** 2 - lateral ** 2, 1.0))) - 12.0
        ray = np.array([[lateral, y, 400.0, 0.0, 0.0, -1.0]], np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(ray))
        t = float(hit["t_hit"].numpy()[0])
        if not np.isfinite(t):
            continue
        out.append((np.array([lateral, y, 400.0 - t]), hit["primitive_normals"].numpy()[0].astype(np.float64)))
    return out


def join(ctx: Context) -> Output:
    from scipy.spatial import cKDTree

    from anatomy.human.compose import compose, decimated, nipple_solids
    from anatomy.human.zones import ZoneMesh

    brief = _brief(ctx)
    body = ctx.deps["surface"]
    Vb, Fb = body.arrays["skin.vertices"].astype(np.float64), body.arrays["skin.faces"].astype(np.int64)
    zones = [z for stage in ("hands", "feet", "head", "pelvis") for z in _zones_in(ctx.deps[stage])]
    additions, fine, nipple_points = [], [], []
    if brief["sex"] == "female":
        for place, normal in _nipples(Vb, Fb, _build_of(brief, ctx.seed), ctx):
            additions.extend(nipple_solids(place, normal))
            nipple_points.append(place)
            fine.append((place - 26.0, place + 26.0))
    V, Fc, numbers = compose(Vb, Fb, zones, additions=additions, fine_boxes=fine, step=ctx.step)
    ctx.check()
    hole, nonmanifold = edge_counts(Fc)
    ctx.step("thinning flat skin", 0, 1)
    Vd, Fd, thin = decimated(V, Fc, int(ctx.dial("join.faces", JOIN_FACES)), max_error_mm=float(ctx.dial("join.error_mm", JOIN_ERROR_MM)))
    ctx.show("skin", "skin", Vd.astype(np.float32), Fd.astype(np.int32), replaces="skin")
    pieces = components(Fd)
    numbers = {**numbers, **thin, "boundary_edges": float(hole), "nonmanifold_edges": float(nonmanifold), "pieces": float(pieces)}
    arrays = {"skin.vertices": Vd.astype(np.float32), "skin.faces": Fd.astype(np.int32)}
    # which tissue each vertex is, from the zones that know
    marks: dict[str, np.ndarray] = {}
    for zone in zones:
        if not zone.marks:
            continue
        distance, nearest = cKDTree(zone.vertices).query(Vd, distance_upper_bound=1.4)
        found = np.isfinite(distance)
        for name, values in zone.marks.items():
            m = marks.setdefault(name, np.zeros(len(Vd), np.float32))
            m[found] = np.maximum(m[found], np.asarray(values)[nearest[found]])
    if nipple_points:
        dist = np.min(np.stack([np.linalg.norm(Vd - p, axis=1) for p in nipple_points]), axis=0)
        marks["areola"] = np.clip((AREOLA_MM - dist) / 3.5, 0.0, 1.0).astype(np.float32)
    arrays.update({f"mark.{k}": v for k, v in marks.items()})
    gates = [Gate("skin_closed", "The joined skin has no holes", float(hole + nonmanifold), [0, 0], hole + nonmanifold == 0, region="skin", cause="The joined field meshed with open edges.", fix="Look at the zones' box edges."),
             Gate("skin_one_piece", "The joined skin is one piece", float(pieces), [1, 1], pieces == 1, region="skin", cause="A part of the skin came apart when it was thinned.", fix="Raise join.faces.")]
    diagnostics = [Diagnostic("stray_faces", "Faces of stray pieces left out of the joined skin", numbers["stray_faces"], [0, 2000], "skin")]
    return Output(arrays=arrays, numbers=numbers, gates=gates, diagnostics=diagnostics, quantum=0.02)


def hair_stage(ctx: Context) -> Output:
    from anatomy.human import hair as HR

    brief = _brief(ctx)
    skin, head = ctx.deps["join"], ctx.deps["head"]
    a, n = head.arrays, head.numbers
    points = HR.HeadPoints(a["head.extra_chart_center"].astype(np.float64), n["y_g"], n["z_g"], n["y_n"], n["y_me"], a["head.extra_eye_center"].astype(np.float64), a["head.extra_eye_upper"].astype(np.float64), a["head.extra_eye_lower"].astype(np.float64), n["skull_top"])
    from anatomy.plan.body import named_point

    tubercle = named_point(_build_of(brief, ctx.seed).skel, "hip_bone.pubic_tubercle", "L").detach().cpu().numpy()
    commissure = np.array([0.0, float(tubercle[1]) - 30.0, float(tubercle[2]) + 12.0])
    dials = {k[len("hair."):]: float(v) for k, v in ctx.dials.items() if k.startswith("hair.")}
    ctx.step("growing the hair", 0, 1)
    made = HR.grow(skin.arrays["skin.vertices"].astype(np.float64), skin.arrays["skin.faces"].astype(np.int64), points, dials=dials, seed=ctx.seed, sex=brief["sex"], commissure=commissure)
    numbers = {"strands": float(len(made["counts"])), "points": float(len(made["points"]))}
    lids = {"hair.eye_upper": a["head.extra_eye_upper"].astype(np.float32), "hair.eye_lower": a["head.extra_eye_lower"].astype(np.float32)}
    return Output(arrays={f"hair.{k}": v for k, v in made.items()} | lids | {"eyes.center": a["head.extra_eye_center"].astype(np.float32)}, numbers=numbers, quantum=0.05)


def optics(ctx: Context) -> Output:
    from anatomy.human import skin_optics as O
    import tempfile

    ctx.step("walking light through skin", 0, 1)
    lut = O.build_lut(photons=1 << 19)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "lut.npz"
        lut.save(path)
        stored = dict(np.load(path))
    return Output(arrays={f"lut.{k}": v for k, v in stored.items()}, numbers={"photons": float(1 << 19)}, quantum=1e-4)


def appearance(ctx: Context) -> Output:
    from anatomy.human import appearance as A, skin_optics as O
    import tempfile

    skin = ctx.deps["join"]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "lut.npz"
        np.savez(path, **{k[len("lut."):]: v for k, v in ctx.deps["optics"].arrays.items()})
        lut = O.LUT.load(path)
    dials = {name: ctx.dial(f"look.{name}", default) for name, default in (("melanin", 0.014), ("blood", 0.006), ("so2", 0.84), ("thickness", 0.035), ("veins", 0.6), ("redness", 1.0))}
    marks = {k[len("mark."):]: v for k, v in skin.arrays.items() if k.startswith("mark.")}
    arrays, numbers = A.bake(skin.arrays["skin.vertices"].astype(np.float64), skin.arrays["skin.faces"].astype(np.int64), lut, A.person_of(dials), tile_px=int(ctx.dial("look.tile_px", 2048)), seed=ctx.seed, marks=marks, step=ctx.step)
    return Output(arrays=arrays, numbers=numbers, diagnostics=[Diagnostic("calibrated_share", "Share of the skin's colour that is a calibration value, not a measurement", numbers["calibrated_share"], [0, 1], "skin")], quantum=1e-3)


def _code_hash(*names: str) -> str:
    """The hash of the engine's modules a stage runs, so changed code never reads a stale cache."""
    h = hashlib.blake2b(digest_size=8)
    folder = Path(__file__).parent
    for name in names:
        h.update((folder / name).read_bytes())
    return h.hexdigest()


def graph() -> list[Stage]:
    code = _code_hash("stages.py", "core.py", "surface.py", "fatfield.py", "budget.py", "breast.py", "sat.py")
    base = ("core.py", "surface.py", "zones.py", "budget.py")
    return [
        Stage("person", "Person", (), BRIEF, person, code),
        Stage("skeleton", "Skeleton", ("person",), BRIEF, skeleton, code),
        Stage("muscle", "Muscle", ("skeleton",), BRIEF, muscle, code),
        Stage("fascia", "Fascia", ("person", "muscle"), (*BRIEF, "fascia."), fascia, code),
        Stage("surface", "Surface", ("person", "muscle", "fascia"), (*BRIEF, "fat.", "skin.", "breast."), surface, code),
        Stage("hands", "Hands", ("person",), BRIEF, hands, _code_hash(*base, "hand.py")),
        Stage("feet", "Feet", ("person",), BRIEF, feet, _code_hash(*base, "hand.py", "foot.py")),
        Stage("head", "Head", ("person", "surface"), (*BRIEF, "face."), head_zone, _code_hash(*base, "sheet.py", "face.py", "head.py", "head_features.py")),
        Stage("pelvis", "Pelvis", ("person", "surface"), BRIEF, pelvis_stage, _code_hash(*base, "sheet.py", *(("perineum.py",) if PELVIS_ON_SHEET else ()))),
        Stage("join", "One skin", ("surface", "hands", "feet", "head", "pelvis"), ("join.",), join, _code_hash("compose.py")),
        Stage("hair", "Hair", ("person", "head", "join"), (*BRIEF, "hair."), hair_stage, _code_hash("hair.py")),
        Stage("optics", "Light in skin", (), (), optics, _code_hash("skin_optics.py")),
        Stage("appearance", "Skin maps", ("join", "optics"), ("look.",), appearance, _code_hash("appearance.py", "uv.py", "chromophores.py", "microgeometry.py")),
    ]
