"""Leg bones: the femur, the patella, the tibia and the fibula (docs/design.md §6), from plans/human/bones/leg.json.

Sizes are the record's resolved measures: femur length and head diameter by sex (spec/skeleton.md §5), the neck-shaft angle
and anteversion at 18 y (§5), the posterior condyle radius, biepicondylar and plateau breadths and patella sizes (spec/joints.md
§7), the ANSUR tibial and lateral malleolus heights (spec/skeleton.md §4.1; the tibia's length is their difference) and the
tibial torsion (spec/joints.md §3.2). Each bone is built in its LEFT local frame (frames.py axes):

- `femur` (origin the head centre, the hip joint centre): the head sphere with the fovea; the neck along the neck-shaft angle,
  rotated forward by the anteversion against the condylar axis, onto a straight shaft axis `offset` lateral of the head; the
  greater trochanter, the lesser trochanter (posteromedial), the intertrochanteric line (front) and crest with the quadrate
  tubercle (back); the shaft as a swept ellipse with its anterior bow, the linea aspera and the gluteal tuberosity; the
  distal metaphysis; then, built in the level knee frame (the `knee` anchor, rotated by the bicondylar angle against the
  shaft), the medial (wider) and lateral condyles around the flexion axis with the posterior condyle radius, the trochlea as
  an arc about the patellofemoral centre with its groove and the higher lateral facet, the intercondylar notch, the
  epicondyles at the biepicondylar breadth and the adductor tubercle. Max length (head top to the medial condyle,
  perpendicular to the infracondylar plane) is exact by construction through `femur.knee_drop`.
- `patella` (origin the trochlear centre): a rounded triangle, apex down, with its articular ridge a cartilage gap off the
  groove floor; the `track` DOF swings it about the trochlear centre, so it follows the groove arc distally.
- `tibia` (origin the knee centre, level): medial and lateral plateaus directly under the femoral condyles a cartilage gap
  below them, the intercondylar eminence, the tuberosity, Gerdy's tubercle, the facet for the fibular head; a shaft of
  rounded-triangle section (superellipse power > 2) twisting by the tibial torsion with the anterior crest and the soleal
  line; the distal end, the medial malleolus and the fibular notch on the malleolar axis (the plateau axis turned
  externally by the torsion); the plafond is carved concave about the ankle joint by the talar dome's cylinder (foot.json's
  talus: radius 20 mm, width 30 mm at the reference foot, about the talus' toe-out turned X) grown by the joint space, so
  the dome turns in a congruent mortise and only the talus' processes and neck can meet the tibia's lips.
- `fibula` (origin the head centre): the head with its apex under the lateral condyle, a thin shaft through the fibular
  notch to the lateral malleolus, which ends lower and (by the torsion) more posterior than the medial.
"""
from __future__ import annotations

import math

import torch

from .. import field as F, frames
from . import BoneShape, GenContext, generator, hollow_diaphysis

DEG = math.pi / 180.0
ANKLE_SPACE = 3.0  # mm: the talocrural joint space (both cartilages) the plafond is carved wide of the talar dome
TALAR_DOME = (20.0, 15.0)  # mm at the reference foot (× foot.scale): the dome's radius and half-width (bones/foot.json talus)
# femoral shaft section factors over t = 0 (below the trochanters) … 1 (distal metaphysis), nine nodes
FEMUR_ML = [1.45, 1.2, 1.05, 1.0, 0.98, 1.0, 1.08, 1.3, 1.75]
FEMUR_AP = [1.05, 1.0, 1.0, 1.03, 1.05, 1.03, 1.0, 1.0, 1.1]
# tibial shaft section factors over t = 0 (under the condyles) … 1 (above the distal end), nine nodes
TIBIA_ML = [2.1, 1.5, 1.15, 1.0, 0.95, 0.93, 0.98, 1.15, 1.55]
TIBIA_AP = [1.45, 1.2, 1.05, 1.0, 0.97, 0.93, 0.92, 1.0, 1.15]
# the patella's outline in (width, height) units: base up, apex down
PATELLA = [[0.0, 0.5], [0.42, 0.38], [0.5, 0.12], [0.3, -0.25], [0.0, -0.5], [-0.3, -0.25], [-0.5, 0.12], [-0.42, 0.38]]


def _unit(v):
    return v / torch.sqrt(torch.clamp((v * v).sum(), min=1e-18))


def _on_ellipsoid(c, radii, u, R=None):
    """The point of an ellipsoid's surface in the direction `u` from its centre (exact; R columns are its axes)."""
    ul = u if R is None else u @ R
    return c + u / torch.sqrt(((ul / radii) ** 2).sum())


def _apply(M, p):
    return M[:3, :3] @ p + M[:3, 3]


def _ry(deg, dtype):
    return frames.rot("Y", deg).to(dtype)


def _tibia_instance(ctx: GenContext) -> str:
    return f"tibia_{ctx.side}" if ctx.side else "tibia"


@generator("femur")
def femur(ctx: GenContext) -> BoneShape:
    V = ctx.vec
    r = ctx.dim("head_r")
    W = ctx.dim("bicondylar_breadth")
    Rc = ctx.dim("posterior_condyle_radius")
    ml, ap, bow = ctx.dim("midshaft_ml"), ctx.dim("midshaft_ap"), ctx.dim("sagittal_bow")
    J = V(ctx.dim("neck_x"), ctx.dim("neck_y"), ctx.dim("neck_z"))  # neck base on the shaft axis
    jx, jz = J[0], J[2]
    Mk = ctx.anchor("knee")  # the level knee frame in the femur's frame
    K = Mk[:3, 3]

    def k(*xyz):  # knee frame → femur frame
        return _apply(Mk, V(*xyz))

    d = _unit(-J)  # neck axis toward the head
    O = torch.zeros(3, dtype=ctx.dtype)

    # proximal femur
    head = F.Sphere(O, r)
    neck = F.Tube(torch.stack([J, 0.5 * J, 0.1 * J]), torch.stack([0.95 * r, 0.72 * r, 0.68 * r]),
                  torch.stack([0.78 * r, 0.6 * r, 0.6 * r]), up=V(0, 1, 0))
    troch_body = F.Ellipsoid(J + V(0.2 * r, -0.4 * r, -0.1 * r), V(0.75 * r, 1.1 * r, 0.65 * r))
    gt_c, gt_r = V(jx + 0.65 * r, -0.95 * r, jz - 0.25 * r), V(0.6 * r, 0.85 * r, 0.7 * r)
    gt = F.Ellipsoid(gt_c, gt_r)
    lt_c, lt_r = V(jx - 0.45 * r, -2.3 * r, jz - 0.45 * r), V(0.38 * r, 0.5 * r, 0.38 * r)
    lt = F.Ellipsoid(lt_c, lt_r)
    itl_pts = torch.stack([V(jx + 0.7 * r, -1.4 * r, jz + 0.55 * r), V(jx + 0.15 * r, -1.75 * r, jz + 0.68 * r),
                           V(jx - 0.5 * r, -2.3 * r, jz + 0.1 * r)])
    itl = F.Tube(itl_pts, 0.1 * r)
    crest_pts = torch.stack([gt_c + V(0.05 * r, -0.35 * r, -0.62 * r), V(jx + 0.05 * r, -1.7 * r, jz - 0.75 * r),
                             lt_c + V(0.1 * r, 0.2 * r, -0.25 * r)])
    crest = F.Tube(crest_pts, 0.2 * r)

    # shaft: straight axis x = jx through the neck base and the knee centre, bowed forward
    y_top, y_bot = J[1] + 0.3 * r, K[1] + 1.6 * Rc
    ts = [i / 8 for i in range(9)]
    ys = [y_top + (y_bot - y_top) * t for t in ts]
    zs = [jz + bow * math.sin(math.pi * t) for t in ts]
    axis = torch.stack([torch.stack([jx, y, z]) for y, z in zip(ys, zs)])
    rx = torch.stack([ml / 2 * f for f in FEMUR_ML])
    ry = torch.stack([ap / 2 * f for f in FEMUR_AP])
    shaft = F.Tube(axis, rx, ry, up=V(1, 0, 0))  # rx medio-lateral, ry antero-posterior
    ra = 0.14 * ap
    la_centre, la_crest = [], []
    for i in range(2, 7):
        back = zs[i] - ry[i]
        la_centre.append(torch.stack([jx, ys[i], back + ra - 3.0]))
        la_crest.append(torch.stack([jx, ys[i], back - 3.0]))
    linea = F.Tube(torch.stack(la_centre), ra)
    glut_c, glut_r = V(jx + 0.6 * rx[1], ys[1], zs[1] - 0.75 * ry[1]), V(0.12 * ml, 0.55 * ml, 0.12 * ml)
    glut = F.Ellipsoid(glut_c, glut_r)
    metaphysis = F.Ellipsoid(V(jx, K[1] + 1.65 * Rc, jz + 0.1 * Rc), V(0.4 * W, 1.55 * Rc, 1.0 * Rc))

    # distal femur in the level knee frame (origin the flexion axis midpoint)
    med = F.Ellipsoid(V(-0.27 * W, 0, 0.3 * Rc), V(0.17 * W, Rc, 1.35 * Rc))
    lat = F.Ellipsoid(V(0.25 * W, 0, 0.3 * Rc), V(0.155 * W, Rc, 1.35 * Rc))
    T = V(ctx.dim("trochlea_x"), ctx.dim("trochlea_y"), ctx.dim("trochlea_z"))
    Rt, depth = ctx.dim("trochlea_r"), ctx.dim("groove_depth")
    rg = 0.85 * Rc
    ex = V(0.18 * W, 0, 0)
    arc = F.Intersect([F.Cylinder(T - ex, T + ex, Rt, round=3.0), F.HalfSpace(V(0, 0, -1), 0.0)])
    lat_facet = F.Ellipsoid(V(0.17 * W, 0.6 * Rc, 0.95 * Rc), V(0.1 * W, 0.75 * Rc, 0.6 * Rc))
    swap_xy = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=ctx.dtype)
    groove = F.Torus(T, Rt + rg - depth, rg, rot=swap_xy)  # a ring about the X axis through T: floor at Rt - depth
    trochlea = F.Subtract(F.Union([arc, lat_facet], k=2.0), groove, k=1.0)
    med_epi = F.Ellipsoid(V(-0.41 * W, 0.2 * Rc, -0.05 * Rc), V(0.09 * W, 0.5 * Rc, 0.5 * Rc))
    lat_epi = F.Ellipsoid(V(0.42 * W, 0.2 * Rc, 0), V(0.08 * W, 0.45 * Rc, 0.45 * Rc))
    add_tub = F.Ellipsoid(V(-0.38 * W, 1.25 * Rc, -0.25 * Rc), V(0.05 * W, 0.3 * Rc, 0.2 * Rc))
    rn = 0.12 * W
    notch = F.Capsule(V(0.01 * W, -0.15 * Rc, -1.3 * Rc), V(0.01 * W, -0.15 * Rc, -0.2 * Rc), rn)
    distal = F.Subtract(F.Union([med, lat, trochlea, med_epi, lat_epi, add_tub], k=2.0), notch, k=1.5)

    body = F.Union([head, neck, troch_body, gt, lt, itl, crest, shaft, linea, glut, metaphysis, F.Transform(distal, Mk)], k=2.5)
    fov = _unit(d + V(0, -0.25, -0.15))
    node = F.Subtract(body, F.Sphere(1.1 * r * fov, 0.18 * r), k=1.0)
    node = hollow_diaphysis(ctx, node, axis, rx, ry, up=V(1, 0, 0))

    phi = ctx.dim("patella_rest_angle") * DEG
    toward_patella = V(0, torch.sin(phi), torch.cos(phi))
    landmarks = {
        "head_center": O,
        "fovea": 0.92 * r * fov,
        "greater_trochanter": gt_c + V(gt_r[0], 0, 0),
        "trochanterion": gt_c + V(0, gt_r[1], 0),
        "lesser_trochanter": _on_ellipsoid(lt_c, lt_r, _unit(V(-0.6, 0, -0.8))),
        "gluteal_tuberosity": _on_ellipsoid(glut_c, glut_r, _unit(V(0.6, 0, -0.8))),
        "adductor_tubercle": k(-0.43 * W, 1.25 * Rc, -0.25 * Rc),
        "medial_epicondyle": k(-0.5 * W, 0.2 * Rc, -0.05 * Rc),
        "lateral_epicondyle": k(0.5 * W, 0.2 * Rc, 0),
        "medial_condyle_posterior": k(-0.27 * W, 0, -1.05 * Rc),
        "lateral_condyle_posterior": k(0.25 * W, 0, -1.05 * Rc),
        "patellar_groove": _apply(Mk, T + (Rt - depth) * toward_patella),
        "intercondylar_notch": k(0.01 * W, -0.15 * Rc + rn, -0.75 * Rc),
        "linea_aspera_mid": la_crest[2],
        "quadrate_tubercle": crest_pts[1] + V(0, 0, -0.2 * r),
        "neck_base": J,
        "shaft_axis_distal": torch.stack([jx, y_bot, jz]),
    }
    curves = {"linea_aspera": torch.stack(la_crest), "intertrochanteric_line": itl_pts}
    return BoneShape(node, landmarks=landmarks, curves=curves, meta={"head_radius": r, "posterior_condyle_radius": Rc})


@generator("patella")
def patella(ctx: GenContext) -> BoneShape:
    V = ctx.vec
    H, Wp, t = ctx.dim("height"), ctx.dim("width"), ctx.dim("thickness")
    Rt, depth = ctx.get("femur.trochlea_r"), ctx.get("femur.groove_depth")
    phi = ctx.get("femur.patella_rest_angle") * DEG
    gap, ridge = ctx.param("gap"), ctx.param("ridge")
    d = V(0, torch.sin(phi), torch.cos(phi))  # from the trochlear centre out through the patella
    ey = V(0, torch.cos(phi), -torch.sin(phi))  # the patella's long axis (up)
    ex = V(1, 0, 0)
    h = (t - ridge) / 2  # half thickness of the plate; the ridge stands `ridge` proud behind it
    rho = Rt - depth + gap  # the ridge's distance from the trochlear centre: groove floor plus cartilage
    shift = 0.08 * Wp * ex  # the ridge lies medial of the centre (the lateral facet is the wider)
    C = (rho + ridge + h) * d + shift
    poly = torch.stack([torch.stack([a * Wp, b * H]) for a, b in PATELLA])
    plate = F.Slab(C, ex, ey, poly, h, round=0.8 * h)
    rr = 0.25 * t
    behind = C - shift - (h + ridge - rr) * d
    ridge_node = F.Capsule(behind - 0.28 * H * ey, behind + 0.33 * H * ey, rr)
    node = F.Union([plate, ridge_node], k=1.5)
    landmarks = {
        "apex": C - 0.5 * H * ey,
        "base": C + 0.5 * H * ey,
        "center": C,
        "articular_ridge": C - shift - (h + ridge) * d,
    }
    return BoneShape(node, landmarks=landmarks, meta={"track_radius": rho})


def _plafond(ctx: GenContext) -> F.Node | None:
    """The talar dome's cylinder about the ankle joint's center and the talus' X (turned out by the toe-out), grown by the
    joint space: carved from the tibia, the convex pilon would otherwise sit inside the dome and a turning dome would meet it
    as bone. None in a plan without the foot (no ankle joint or foot scale)."""
    jid = f"ankle_{ctx.side}" if ctx.side else "ankle"
    if jid not in ctx.plan.joints or "foot.scale" not in ctx.res.ns:
        return None
    Ja, s = ctx.joint("ankle"), ctx.get("foot.scale")
    centre, ax = Ja[:3, 3], Ja[:3, 0]
    half = TALAR_DOME[1] * s + ANKLE_SPACE
    return F.Cylinder(centre - half * ax, centre + half * ax, TALAR_DOME[0] * s + ANKLE_SPACE, round=1.0)


@generator("tibia")
def tibia(ctx: GenContext) -> BoneShape:
    V = ctx.vec
    Wt, L = ctx.dim("plateau_width"), ctx.dim("max_length")
    Pt, ay = ctx.dim("plateau_y"), ctx.dim("ankle_y")
    tau, bim = ctx.dim("tibial_torsion"), ctx.dim("bimalleolar_breadth")
    Wf, Rc = ctx.get("femur.bicondylar_breadth"), ctx.get("femur.posterior_condyle_radius")

    # plateaus directly under the femoral condyles' lowest points
    cxm, cxl, cz = -0.27 * Wf, 0.25 * Wf, 0.3 * Rc
    rxm = torch.maximum(Wt / 2 - cxm.abs(), 0.12 * Wt)
    rxl = torch.maximum(Wt / 2 - cxl, 0.12 * Wt)
    med = F.Ellipsoid(V(cxm, Pt - 0.2 * Wt, cz), V(rxm, 0.2 * Wt, 0.32 * Wt))
    lat = F.Ellipsoid(V(cxl, Pt - 0.2 * Wt, cz), V(rxl, 0.2 * Wt, 0.29 * Wt))
    block = F.Ellipsoid(V(0, Pt - 0.42 * Wt, cz - 0.04 * Wt), V(0.46 * Wt, 0.32 * Wt, 0.33 * Wt))
    xn = 0.01 * Wf
    eminence = [F.Ellipsoid(V(xn + s * 0.06 * Wt, Pt, cz - 0.02 * Wt), V(0.035 * Wt, 0.09 * Wt, 0.07 * Wt)) for s in (-1, 1)]
    tub_c, tub_r = V(0.06 * Wt, Pt - 0.5 * Wt, cz + 0.25 * Wt), V(0.14 * Wt, 0.2 * Wt, 0.12 * Wt)
    tub = F.Ellipsoid(tub_c, tub_r)
    gerdy_c, gerdy_r = V(0.44 * Wt, Pt - 0.2 * Wt, cz + 0.14 * Wt), 0.06 * Wt
    gerdy = F.Sphere(gerdy_c, gerdy_r)

    # shaft: rounded triangle section twisting externally by the torsion toward the ankle
    y0, y1 = Pt - 0.35 * Wt, ay + 0.35 * bim
    ts = [i / 8 for i in range(9)]
    axis = torch.stack([torch.stack([0 * Wt, y0 + (y1 - y0) * t, (cz - 0.05 * Wt) * (1 - t)]) for t in ts])
    ang = [tau * t * DEG for t in ts]
    up = torch.stack([torch.stack([torch.cos(a), 0 * a, -torch.sin(a)]) for a in ang])
    fwd = [torch.stack([torch.sin(a), 0 * a, torch.cos(a)]) for a in ang]
    ml, ap = 0.055 * L, 0.075 * L
    rx = torch.stack([ml / 2 * f for f in TIBIA_ML])
    ry = torch.stack([ap / 2 * f for f in TIBIA_AP])
    shaft = F.Tube(axis, rx, ry, up=up, power=2.6)
    rc = 2.5
    crest_pts = torch.stack([axis[i] + (ry[i] + 1.7 - rc) * fwd[i] for i in range(1, 8)])
    crest = F.Tube(crest_pts, rc)
    rs = 2.5
    sol_a = axis[1] + V(0.35 * rx[1], 0, -(0.974 * ry[1] + 2.0 - rs))
    sol_b = axis[2] + V(-0.3 * rx[2], 0, -(0.974 * ry[2] + 2.0 - rs))
    soleal = F.Capsule(sol_a, sol_b, rs)

    # distal end on the malleolar axis m (the plateau axis X turned externally by the torsion)
    Rm = _ry(tau, ctx.dtype)
    m = Rm[:, 0]
    A = V(0, ay, 0)
    pilon = F.Ellipsoid(A + V(0, 0.4 * bim, 0), V(0.38 * bim, 0.25 * bim, 0.3 * bim), R=Rm)
    mm_c = A - 0.38 * bim * m + V(0, 0.02 * bim, 0)
    malleolus = F.Ellipsoid(mm_c, V(0.12 * bim, 0.3 * bim, 0.16 * bim), R=Rm)

    body = F.Union([med, lat, block, *eminence, tub, gerdy, shaft, crest, soleal, pilon, malleolus], k=3.0)
    notch_axis = A + 0.42 * bim * m
    notch = F.Capsule(notch_axis + V(0, 0.25 * bim, 0), notch_axis + V(0, 0.65 * bim, 0), 0.12 * bim)
    facet = F.Sphere(ctx.anchor("fibula_head")[:3, 3], 0.15 * Wt + 1.5)
    node = F.Subtract(F.Subtract(body, notch, k=1.0), facet, k=1.0)
    plafond = _plafond(ctx)
    if plafond is not None:
        node = F.Subtract(node, plafond, k=1.0)
    node = hollow_diaphysis(ctx, node, axis, rx, ry, up=up, power=2.6)

    landmarks = {
        "medial_condyle": V(cxm, Pt, cz),
        "lateral_condyle": V(cxl, Pt, cz),
        "tuberosity": tub_c + V(0, 0, tub_r[2]),
        "crest_mid": axis[4] + (ry[4] + 1.7) * fwd[4],
        "medial_malleolus": mm_c - 0.12 * bim * m,
        "gerdys_tubercle": gerdy_c + gerdy_r * _unit(V(0.6, 0, 0.8)),
        "soleal_line_mid": 0.5 * (sol_a + sol_b) + V(0, 0, -rs),
        "fibular_notch": notch_axis - 0.12 * bim * m + V(0, 0.45 * bim, 0),
    }
    return BoneShape(node, landmarks=landmarks, meta={"malleolar_axis": m})


@generator("fibula")
def fibula(ctx: GenContext) -> BoneShape:
    V = ctx.vec
    Wt = ctx.get("tibia.plateau_width")
    bim, tau = ctx.get("tibia.bimalleolar_breadth"), ctx.get("tibia.tibial_torsion")
    A = ctx.anchor_of(_tibia_instance(ctx), "ankle")[:3, 3]  # the ankle centre in the fibula's frame
    Rm = _ry(tau, ctx.dtype)
    m = Rm[:, 0]
    O = torch.zeros(3, dtype=ctx.dtype)

    head_r = V(0.15 * Wt, 0.13 * Wt, 0.14 * Wt)
    head = F.Ellipsoid(O, head_r)
    apex = F.RoundCone(V(0.03 * Wt, 0.08 * Wt, -0.05 * Wt), V(0.05 * Wt, 0.17 * Wt, -0.07 * Wt), 0.06 * Wt, 0.025 * Wt)
    notch_axis = A + 0.42 * bim * m
    top, low = notch_axis + V(0, 0.65 * bim, 0), notch_axis + V(0, 0.25 * bim, 0)
    lm_c = A + 0.4 * bim * m + V(0, -0.12 * bim, 0)
    start = V(0, -0.1 * Wt, 0)
    pts = torch.stack([start, start + (top - start) / 3, start + 2 * (top - start) / 3, top, low, lm_c])
    radii = torch.stack([0.11 * Wt, 0.085 * Wt, 0.08 * Wt, 0.085 * Wt, 0.085 * Wt, 0.06 * Wt])
    shaft = F.Tube(pts, radii, up=V(1, 0, 0), power=2.4)
    malleolus = F.Ellipsoid(lm_c, V(0.1 * bim, 0.28 * bim, 0.15 * bim), R=Rm)
    node = F.Union([head, apex, shaft, malleolus], k=2.0)
    node = hollow_diaphysis(ctx, node, pts, radii, up=V(1, 0, 0), power=2.4, span=(0.2, 0.6))
    landmarks = {
        "head": V(head_r[0], 0, 0),
        "lateral_malleolus": lm_c + 0.1 * bim * m,
    }
    return BoneShape(node, landmarks=landmarks)
