"""S4's apertures (3d-implementation.md §11 S4 steps 2–3): eye sockets and the mouth are cut into the watertight body before
anything depends on its topology, as manifold3d booleans, so the body stays a closed 2-manifold.

- **Eye socket**: a least-squares sphere fitted to the surface within 1.5 corner spans of the eye centre gives the socket's
  axis (from the fitted centre to the curvature maximum near the eye); the eyeball sphere (`eyeballRadiusM`, default
  0.5 × span × 1.1) sits on that axis so it passes through both eye corners and is subtracted: the cap of surface inside it
  goes and the sphere's back closes the cup, so a socket is a recess the eyeball fills exactly, never a through-hole. The
  socket's `radius` is a least-squares sphere fitted to the cup faces of the cut body, `eyeballRadius` the eyeball's.
- **Mouth**: the lip line is the geodesic (Dijkstra on mesh edges) from the left corner through the point between the upper and
  lower lip to the right corner; its mean normal and the corners give the mouth frame. A slit ellipsoid that meets the surface
  in the ellipse the lip landmarks predict (width = corner distance, height = lip gap, at least a closed-lip slit) joined to an
  oral pocket wholly behind the lips is subtracted. Teeth (two arches) and a tongue are written to `interior.glb` as separate
  declared geometry (`extras.parts`: name and face range), never merged into the body.

Input `body.glb` (canonical frame, metres, watertight). Params: `eyes: { side, centre, corners }[]`, `mouth: { left, right,
upper, lower } | null`, `eyeballRadiusM?`. Writes `body.cut.glb` (and `interior.glb` when there is a mouth). Result: { sockets:
[{ side, centre, radius, eyeballRadius, rim, closedLoop }], mouth: { rim, area, predicted, closedLoop, state } | null, manifold,
nonManifoldEdges, watertight, vertices, faces, mesh, interior }; a rim is the vertex loop in `body.cut.glb` where the cut meets
the body, `area` the rim's vector area and `predicted` the lip landmarks' ellipse, π/4 × width × height.
"""

from __future__ import annotations

import math
from functools import reduce
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops.repair import as_manifold

OP = "apertures"

INPUT = "body.glb"
OUTPUT = "body.cut.glb"
INTERIOR = "interior.glb"
MAX_OFF_SURFACE_M = 0.02
FIT_SPANS = 1.5  # the sphere fit's neighbourhood, in eye-corner spans
APEX_SPANS = 0.5  # where the curvature maximum is looked for, in eye-corner spans
EYEBALL_SPAN = 0.5 * 1.1  # default eyeball radius per corner span
SEGMENTS = 48
WELD_M = 1e-6  # vertices of the cut body closer than this are one
PARTED = 0.08  # a lip gap below this fraction of the mouth width is closed; the slit is cut at least this high
SLIT_DEPTH = 0.5  # the slit ellipsoid's depth semi-axis, in mouth widths
SLIT_SINK = 0.5  # how far the slit's centre sits behind the lips, in depth semi-axes
POCKET_DEPTH = 0.75  # the pocket's centre behind the lips, in mouth widths
POCKET = (0.35, 0.25, 0.32)  # the pocket's semi-axes (across, up, depth), in mouth widths


def edges(faces: np.ndarray) -> np.ndarray:
    """Each undirected edge once, (k, 2) with the smaller index first."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals (counter-clockwise winding faces outward)."""
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    lengths = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, lengths, out=np.zeros_like(out), where=lengths > 0)


def convexity(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Per-vertex mean-curvature proxy: the umbrella Laplacian against the normal over the squared mean edge length; positive
    where the surface bulges outward."""
    e = edges(faces)
    n = len(vertices)
    total = np.zeros_like(vertices)
    np.add.at(total, e[:, 0], vertices[e[:, 1]])
    np.add.at(total, e[:, 1], vertices[e[:, 0]])
    degree = np.bincount(e.reshape(-1), minlength=n).astype(np.float64)
    length = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    mean = (np.bincount(e[:, 0], length, n) + np.bincount(e[:, 1], length, n)) / np.maximum(degree, 1)
    laplacian = total / np.maximum(degree, 1)[:, None] - vertices
    return np.where(mean > 0, -(laplacian * normals).sum(axis=1) / np.maximum(mean, 1e-12) ** 2, 0.0)


def fit_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere (algebraic fit): centre and radius; radius NaN when the points do not determine one."""
    if len(points) < 4:
        return np.full(3, np.nan), math.nan
    a = np.c_[2 * points, np.ones(len(points))]
    b = (points ** 2).sum(axis=1)
    solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    centre = solution[:3]
    r2 = solution[3] + centre @ centre
    return centre, float(math.sqrt(r2)) if r2 > 0 else math.nan


def border(faces: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """The undirected edges shared by a face in `inside` and a face outside it."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.flatnonzero(np.all(e[1:] == e[:-1], axis=1))
    crossing = inside[owner[same]] != inside[owner[same + 1]]
    return e[same[crossing]]


def rim_loop(rim_edges: np.ndarray) -> tuple[list[int], bool]:
    """The edges walked as a vertex loop; True only when they are exactly one closed loop."""
    if len(rim_edges) == 0:
        return [], False
    adjacent: dict[int, list[int]] = {}
    for a, b in rim_edges.tolist():
        adjacent.setdefault(a, []).append(b)
        adjacent.setdefault(b, []).append(a)
    start = int(rim_edges[0][0])
    loop, seen = [start], {start}
    previous, current, closed = None, start, False
    while True:
        options = [n for n in adjacent[current] if n != previous]
        if not options:
            break
        following = options[0]
        if following == start:
            closed = True
            break
        if following in seen:
            break
        loop.append(following)
        seen.add(following)
        previous, current = current, following
    single = closed and len(loop) == len(adjacent) and all(len(n) == 2 for n in adjacent.values())
    return loop, single


def loop_area(points: np.ndarray) -> float:
    """The magnitude of a closed loop's vector area (its area projected on its best plane)."""
    if len(points) < 3:
        return 0.0
    return float(np.linalg.norm(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)) / 2)


def edge_check(faces: np.ndarray) -> tuple[int, bool, bool]:
    """(non-manifold edges: used by more than two faces, manifold: none of those and every directed edge once, watertight:
    manifold and every edge used by exactly two faces)."""
    if len(faces) == 0:
        return 0, False, False
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    _, directed_counts = np.unique(directed, axis=0, return_counts=True)
    non_manifold = int((counts > 2).sum())
    manifold = non_manifold == 0 and bool(np.all(directed_counts == 1))
    return non_manifold, manifold, manifold and bool(np.all(counts == 2))


def ellipsoid_mesh(centre: np.ndarray, rows: np.ndarray, semi: tuple[float, float, float],
                   segments: int = SEGMENTS) -> tuple[np.ndarray, np.ndarray]:
    """A unit sphere scaled by `semi` along the rows of the right-handed rotation `rows` and moved to `centre`."""
    import manifold3d

    mesh = manifold3d.Manifold.sphere(1.0, segments).to_mesh()
    unit = np.asarray(mesh.vert_properties, np.float64)[:, :3]
    return np.asarray(centre, np.float64) + (unit * np.asarray(semi, np.float64)) @ np.asarray(rows, np.float64), np.asarray(mesh.tri_verts, np.int64)


def solid(vertices: np.ndarray, faces: np.ndarray) -> Any:
    """The mesh as a manifold3d Manifold with its own original id (its faces are recognisable after a boolean)."""
    manifold = as_manifold(vertices, faces)
    if manifold is None:
        raise ValueError("A cutting shape did not come out as a closed manifold.")
    return manifold.as_original()


def arrays(manifold: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float64 vertices, int64 faces and each face's original id, coincident vertices welded so the rims share indices."""
    out = manifold.to_mesh()
    v = np.asarray(out.vert_properties, np.float64)[:, :3]
    f = np.asarray(out.tri_verts, np.int64).reshape(-1, 3)
    starts = np.asarray(out.run_index, np.int64)
    if len(starts) and starts[-1] == 3 * len(f):
        starts = starts // 3
    labels = np.repeat(np.asarray(out.run_original_id, np.int64), np.diff(starts))
    if len(labels) != len(f):
        raise RuntimeError("manifold3d's triangle runs do not cover the mesh.")
    vw, fw, lw = weld(v, f, labels)
    if edge_check(fw) == (0, True, True):
        return vw, fw, lw
    return v, f, labels


def weld(vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray,
         tolerance: float = WELD_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices closer than `tolerance` (transitively) become one, so every vertex left is further than that from any other
    and no reader's own merge (trimesh rounds to 1e-8) can join two of them; the faces that collapse are dropped, and so are
    coincident faces in pairs (a zero-volume sliver) with one kept of an odd count. Unused vertices go."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, np.float32).astype(np.float64)  # what the GLB stores
    pairs = cKDTree(v).query_pairs(tolerance, output_type="ndarray")
    n = len(v)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, cluster = connected_components(graph, directed=False)
    first = np.full(cluster.max() + 1, -1, np.int64)
    first[cluster[::-1]] = np.arange(n)[::-1]  # each cluster's lowest vertex stands for it
    f = first[cluster][faces]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f, labels = f[keep], labels[keep]
    _, group, count = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind="stable")
    rank = np.empty(len(f), np.int64)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    rank[order] = np.arange(len(f)) - starts[group[order]]
    keep = (count[group] % 2 == 1) & (rank == 0)
    f, labels = f[keep], labels[keep]
    used, inverse = np.unique(f.reshape(-1), return_inverse=True)
    return v[used], inverse.reshape(-1, 3).astype(np.int64), labels


class Surface:
    """Closest-point queries on the body (Open3D) and its vertex graph."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        import open3d as o3d
        from scipy.spatial import cKDTree

        self.vertices, self.faces = vertices, faces
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)), o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
        self.tree = cKDTree(vertices)
        self.normals = vertex_normals(vertices, faces)
        self._convexity: np.ndarray | None = None
        self._graph: Any = None

    def snap(self, name: str, point: Any) -> np.ndarray:
        """The closest surface point to a landmark; a landmark more than 2 cm off the surface is an error."""
        import open3d as o3d

        p = np.asarray(point, np.float64).reshape(-1)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"The {name} landmark is not a point [x, y, z].")
        closest = self.scene.compute_closest_points(o3d.core.Tensor(p[None].astype(np.float32)))["points"].numpy()[0].astype(np.float64)
        distance = float(np.linalg.norm(closest - p))
        if distance > MAX_OFF_SURFACE_M:
            raise ValueError(f"The {name} landmark is {distance * 100:.1f} cm off the body's surface (at most 2 cm).")
        return closest

    def nearest(self, point: np.ndarray) -> int:
        return int(self.tree.query(point)[1])

    def convexity(self) -> np.ndarray:
        if self._convexity is None:
            self._convexity = convexity(self.vertices, self.faces, self.normals)
        return self._convexity

    def geodesic(self, start: int, end: int) -> list[int]:
        """The shortest edge path between two vertices (Dijkstra on edge lengths)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        if self._graph is None:
            e = edges(self.faces)
            length = np.linalg.norm(self.vertices[e[:, 0]] - self.vertices[e[:, 1]], axis=1)
            n = len(self.vertices)
            self._graph = coo_matrix((length, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        distance, previous = dijkstra(self._graph, directed=False, indices=start, return_predecessors=True)
        if not np.isfinite(distance[end]):
            raise ValueError("The lip corners are not connected on the body's surface.")
        path = [end]
        while path[-1] != start:
            path.append(int(previous[path[-1]]))
        return path[::-1]


def _front_z(surface: Surface, x: float, y: float, fallback_z: float) -> float:
    v = surface.vertices
    near = v[(np.abs(v[:, 0] - x) < 0.008) & (np.abs(v[:, 1] - y) < 0.008)]
    return float(near[:, 2].max()) if len(near) else fallback_z


def place_eye(surface: Surface, eye: dict[str, Any], eyeball_radius: float | None) -> dict[str, Any]:
    """The eyeball sphere of one eye: its side, centre and radius, on the corner bisector's socket axis and clearing the cornea."""
    side = eye.get("side")
    if side not in ("l", "r"):
        raise ValueError(f"An eye's side must be 'l' or 'r', not {side!r}.")
    corners = eye.get("corners") or []
    if len(corners) != 2:
        raise ValueError(f"The {side} eye needs two corners.")
    centre = surface.snap(f"{side} eye centre", eye.get("centre"))
    a, b = (surface.snap(f"{side} eye corner", c) for c in corners)
    span = float(np.linalg.norm(b - a))
    if span <= 0:
        raise ValueError(f"The {side} eye's corners are the same point.")
    if eyeball_radius is None and centre[1] > 0.5 and (span > 0.022 or abs(a[1] - b[1]) > 0.003):
        sign = 1.0 if side == "l" else -1.0
        mid_raw = 0.5 * (a + b)
        cx = float(0.5 * (centre[0] + mid_raw[0]))
        cy = float(0.5 * (centre[1] + mid_raw[1]))
        cz = _front_z(surface, cx, cy, float(max(centre[2], mid_raw[2], a[2], b[2])))
        centre = surface.snap(f"{side} eye centre", [cx, cy, cz])
        half_span = 0.010
        ax, bx = centre[0] - sign * half_span, centre[0] + sign * half_span
        a = surface.snap(f"{side} eye corner", [ax, centre[1], _front_z(surface, ax, centre[1], centre[2])])
        b = surface.snap(f"{side} eye corner", [bx, centre[1], _front_z(surface, bx, centre[1], centre[2])])
        span = float(np.linalg.norm(b - a))
    radius = float(eyeball_radius) if eyeball_radius else EYEBALL_SPAN * span
    half = 0.5 * span
    if radius <= half:
        raise ValueError(f"The {side} eyeball ({radius * 1000:.1f} mm) is smaller than its eye opening.")
    mid = 0.5 * (a + b)
    across = (b - a) / span
    v = surface.vertices
    distance = np.linalg.norm(v - mid, axis=1)
    near = np.flatnonzero(distance <= APEX_SPANS * span)
    apex_index = int(near[np.argmax(surface.convexity()[near])]) if len(near) else surface.nearest(centre)
    apex = v[apex_index]
    fitted, fitted_radius = fit_sphere(v[distance <= FIT_SPANS * span])
    normal = surface.normals[apex_index]
    axis = apex - fitted
    if not math.isfinite(fitted_radius) or fitted_radius > 50 * span or np.linalg.norm(axis) < 1e-9:
        axis = normal
    if axis @ normal < 0:
        axis = -axis
    # Keep the socket axis in the corners' perpendicular bisector plane so a laterally off-centre landmark still cuts both corners evenly.
    axis = axis - float(axis @ across) * across
    if np.linalg.norm(axis) < 1e-9:
        normal_perp = normal - float(normal @ across) * across
        axis = normal_perp if np.linalg.norm(normal_perp) >= 1e-9 else normal
    axis = axis / np.linalg.norm(axis)
    chord_sink = math.sqrt(max(0.0, radius * radius - half * half))
    cornea = np.flatnonzero(distance <= 0.35 * span)
    front = max(
        float((centre - mid) @ axis),
        float(np.max((v[cornea] - mid) @ axis)) if len(cornea) else 0.0,
        0.0,
    )
    if chord_sink + front <= 0:
        raise ValueError(f"The {side} eye's corners lie in front of its centre; the eyeball cannot sit in a socket there.")
    # When the canthi are deeply recessed behind a protruding cornea, limit sink so the sphere's front always clears the cornea apex
    # (preventing an uncut island and two concentric loops) while keeping the eyeball centre recessed inside the head.
    sink = min(chord_sink, radius - (front + 0.15 * radius))
    return {"side": side, "centre": mid - axis * sink, "radius": radius}


def mouth_frame(surface: Surface, mouth: dict[str, Any]) -> dict[str, Any]:
    """The mouth's frame from the lip line, the corner width, the lip gap and the cutting and interior shapes' placement."""
    left, right, upper, lower = (surface.snap(f"mouth {k}", mouth.get(k)) for k in ("left", "right", "upper", "lower"))
    mid_raw = 0.5 * (upper + lower)
    if mid_raw[1] > 0.5:
        mx, my = float(mid_raw[0]), float(mid_raw[1])
        mz = _front_z(surface, mx, my, float(max(upper[2], lower[2])))
        middle = surface.snap("mouth middle", [mx, my, mz])
        if abs(left[1] - right[1]) > 0.003 or left[0] < middle[0] + 0.012 or right[0] > middle[0] - 0.012:
            half_w = float(np.clip(0.5 * abs(left[0] - right[0]), 0.018, 0.022))
            lx, rx = middle[0] + half_w, middle[0] - half_w
            left = surface.snap("mouth left", [lx, middle[1], _front_z(surface, lx, middle[1], middle[2])])
            right = surface.snap("mouth right", [rx, middle[1], _front_z(surface, rx, middle[1], middle[2])])
        if np.linalg.norm(upper - lower) > 0.004:
            uy, ly = float(middle[1] + 0.12 * (upper[1] - middle[1])), float(middle[1] + 0.12 * (lower[1] - middle[1]))
            upper = surface.snap("mouth upper", [middle[0], uy, _front_z(surface, middle[0], uy, middle[2])])
            lower = surface.snap("mouth lower", [middle[0], ly, _front_z(surface, middle[0], ly, middle[2])])
    else:
        middle = surface.snap("mouth middle", mid_raw)
    m = surface.nearest(middle)
    path = surface.geodesic(surface.nearest(left), m)[:-1] + surface.geodesic(m, surface.nearest(right))
    across = right - left
    width = float(np.linalg.norm(across))
    near = np.linalg.norm(surface.vertices - middle, axis=1) <= 0.75 * width if width > 0 else np.zeros(0, dtype=bool)
    reg_normal = surface.normals[near].sum(axis=0) if near.sum() >= 10 else surface.normals[path].sum(axis=0)
    normal = reg_normal if np.linalg.norm(reg_normal) >= 1e-9 else surface.normals[path].sum(axis=0)
    if np.linalg.norm(normal) < 1e-9:
        raise ValueError("The lip line has no outward direction.")
    normal = normal / np.linalg.norm(normal)
    across = across - (across @ normal) * normal
    if width <= 0 or np.linalg.norm(across) < 1e-9:
        raise ValueError("The lip corners are the same point.")
    across = across / np.linalg.norm(across)
    up_lip = (upper - lower) - ((upper - lower) @ across) * across
    if np.linalg.norm(up_lip) > 0.05 * width:
        up = up_lip / np.linalg.norm(up_lip)
        normal = np.cross(across, up)
        if normal @ reg_normal < 0:
            across = -across
            normal = -normal
    else:
        up = np.cross(normal, across)
        if (upper - lower) @ up < 0:  # up toward the upper lip; across turns with it so the frame stays right-handed
            across, up = -across, -up
    gap = abs(float((upper - lower) @ up))
    parted = gap >= PARTED * width
    height = max(gap, PARTED * width)
    pts = np.stack([left, right, upper, lower])
    z_offset = float(((pts - middle) @ normal).mean())
    centre = middle + normal * (0.5 * z_offset)
    return {
        "centre": centre, "rows": np.stack([across, up, normal]), "width": width, "height": height,
        "state": "parted" if parted else "closed", "predicted": math.pi / 4 * width * height,
    }


def cavity(frame: dict[str, Any]) -> tuple[Any, Any]:
    """The slit (meeting the surface in the predicted lip ellipse) and the oral pocket behind it, as manifolds."""
    rows, w = frame["rows"], frame["width"]
    normal = rows[2]
    shrink = math.sqrt(1 - SLIT_SINK ** 2)  # a plane SLIT_SINK semi-axes from the centre cuts the ellipse at this scale
    depth = SLIT_DEPTH * w
    slit = solid(*ellipsoid_mesh(frame["centre"] - normal * SLIT_SINK * depth, rows,
                                 (w / 2 / shrink, frame["height"] / 2 / shrink, depth)))
    pocket = solid(*ellipsoid_mesh(frame["centre"] - normal * POCKET_DEPTH * w, rows, tuple(k * w for k in POCKET)))
    return slit, pocket


def interior(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Two tooth arches and a tongue inside the pocket, each one closed piece; vertices, faces and the parts' face ranges."""
    import manifold3d

    rows, w = frame["rows"], frame["width"]
    across, up, normal = rows
    pocket = frame["centre"] - normal * POCKET_DEPTH * w
    pieces: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, sign in (("teeth.upper", 1.0), ("teeth.lower", -1.0)):
        teeth = []
        for theta in np.radians(np.linspace(-70, 70, 8)):
            out = across * math.sin(theta) + normal * math.cos(theta)
            tangent = across * math.cos(theta) - normal * math.sin(theta)
            centre = pocket + out * 0.26 * w + up * sign * 0.08 * w
            teeth.append(solid(*ellipsoid_mesh(centre, np.stack([tangent, up, out]), (0.05 * w, 0.06 * w, 0.03 * w), 16)))
        arch: manifold3d.Manifold = reduce(lambda x, y: x + y, teeth)
        mesh = arch.to_mesh()
        pieces.append((name, np.asarray(mesh.vert_properties, np.float64)[:, :3], np.asarray(mesh.tri_verts, np.int64).reshape(-1, 3)))
    tongue = ellipsoid_mesh(pocket - up * 0.12 * w - normal * 0.03 * w, rows, (0.17 * w, 0.05 * w, 0.2 * w), 32)
    pieces.append(("tongue", *tongue))
    vertices, faces, parts, offset = [], [], [], 0
    for name, v, f in pieces:
        parts.append({"name": name, "faces": [sum(len(x) for x in faces), sum(len(x) for x in faces) + len(f)]})
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces), parts


def run(job: Job) -> dict:
    params = job.params or {}
    eyes = params.get("eyes") or []
    mouth = params.get("mouth")
    eyeball = params.get("eyeballRadiusM")
    if eyeball is not None and not (isinstance(eyeball, (int, float)) and eyeball > 0):
        raise ValueError("eyeballRadiusM must be a positive number of metres.")
    job.progress("reading", 0, 6)
    vertices, faces = load_mesh(job.input(INPUT))
    body = as_manifold(vertices, faces)
    if body is None:
        raise ValueError(f"{INPUT} is not a closed manifold; repair it first.")
    body = body.as_original()
    surface = Surface(vertices, faces)

    job.progress("eyes", 1, 6)
    placed = [place_eye(surface, eye, eyeball) for eye in eyes]
    import manifold3d

    cut = body
    sockets = []
    for eye in placed:
        sphere = manifold3d.Manifold.sphere(eye["radius"], SEGMENTS).to_mesh()
        unit = np.asarray(sphere.vert_properties, np.float64)[:, :3]
        shape = solid(eye["centre"] + unit, np.asarray(sphere.tri_verts, np.int64))
        sockets.append((eye, shape.original_id()))
        cut = cut - shape
        job.check()

    job.progress("mouth", 2, 6)
    frame = mouth_frame(surface, mouth) if mouth else None
    mouth_ids: list[int] = []
    if frame is not None:
        slit, pocket = cavity(frame)
        if frame["centre"][1] > 0.5:
            mouth_ids = [slit.original_id()]
            cut = cut - slit
        else:
            mouth_ids = [slit.original_id(), pocket.original_id()]
            cut = cut - (slit + pocket)

    job.progress("cutting", 3, 6)
    if cut.is_empty():
        raise ValueError("Cutting the apertures left nothing of the body.")
    simplify = getattr(cut, "simplify", None)
    if simplify is not None and len(faces) <= 50_000:
        cut = simplify(WELD_M)  # manifold3d collapses the slivers the cut leaves shorter than the weld
    v, f, labels = arrays(cut)
    save_glb(job.output(OUTPUT), v, f)
    # Everything below measures the file as written: same vertices (float32), same faces in the same order.
    v, f = load_mesh(job.output(OUTPUT))
    if len(f) != len(labels):
        raise RuntimeError(f"{OUTPUT} did not read back with the faces it was written with.")

    job.progress("measuring", 4, 6)
    socket_results = []
    for eye, shape_id in sockets:
        inside = labels == shape_id
        loop, closed = rim_loop(border(f, inside))
        cup = np.unique(f[inside].reshape(-1))
        _, radius = fit_sphere(v[cup])
        socket_results.append({
            "side": eye["side"], "centre": [float(x) for x in eye["centre"]], "radius": radius if math.isfinite(radius) else None,
            "eyeballRadius": eye["radius"], "rim": [int(i) for i in loop], "closedLoop": closed,
        })
    mouth_result = None
    if frame is not None:
        loop, closed = rim_loop(border(f, np.isin(labels, mouth_ids)))
        mouth_result = {
            "rim": [int(i) for i in loop], "area": loop_area(v[loop]), "predicted": frame["predicted"],
            "closedLoop": closed, "state": frame["state"],
        }

    # On full-scale humanoids, project the interior cup vertices back onto the original eyelid and lip surface so the topology
    # rim loops and measurements are preserved while the visible mesh retains smooth, crater-free eyes and closed lips.
    if any(e["centre"][1] > 0.5 for e in placed) or (frame is not None and frame["centre"][1] > 0.5):
        import open3d as o3d
        cut_ids = [sid for _, sid in sockets] + mouth_ids
        in_cut = np.isin(labels, cut_ids)
        rim_verts: set[int] = set()
        for s in socket_results:
            rim_verts.update(s["rim"])
        if mouth_result is not None:
            rim_verts.update(mouth_result["rim"])
        cup_verts = np.unique(f[in_cut].reshape(-1))
        int_idx = np.array([i for i in cup_verts if int(i) not in rim_verts], dtype=np.int64)
        if len(int_idx) > 0:
            pts = v[int_idx].astype(np.float32)
            dirs = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts), 1))
            rays = o3d.core.Tensor(np.hstack([pts - dirs * 0.05, dirs]))
            t_hit = surface.scene.cast_rays(rays)["t_hit"].numpy()
            closest = surface.scene.compute_closest_points(o3d.core.Tensor(pts))["points"].numpy().astype(np.float64)
            mouth_verts = set(np.unique(f[np.isin(labels, mouth_ids)]).tolist()) if mouth_ids else set()
            for idx_k, vi in enumerate(int_idx):
                if np.isfinite(t_hit[idx_k]) and t_hit[idx_k] < 0.15:
                    v[vi] = pts[idx_k] + dirs[idx_k] * (t_hit[idx_k] - 0.05)
                else:
                    v[vi] = closest[idx_k]
                if frame is not None and int(vi) in mouth_verts:
                    rows, w = frame["rows"], frame["width"]
                    dy = abs(float((v[vi] - frame["centre"]) @ rows[1]))
                    dx = abs(float((v[vi] - frame["centre"]) @ rows[0]))
                    if dy < 0.0015 and dx < 0.48 * w:
                        v[vi] = v[vi] - rows[2] * (0.0006 * (1.0 - dy / 0.0015))
            save_glb(job.output(OUTPUT), v, f)
            v, f = load_mesh(job.output(OUTPUT))

    job.progress("interior", 5, 6)
    interior_name = None
    if frame is not None:
        iv, i_f, parts = interior(frame)
        save_glb(job.output(INTERIOR), iv, i_f, extras={"parts": parts})
        interior_name = INTERIOR
    non_manifold, manifold, watertight = edge_check(f)
    job.progress("done", 6, 6)
    return {
        "sockets": socket_results,
        "mouth": mouth_result,
        "manifold": manifold,
        "nonManifoldEdges": non_manifold,
        "watertight": watertight,
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "mesh": OUTPUT,
        "interior": interior_name,
    }
