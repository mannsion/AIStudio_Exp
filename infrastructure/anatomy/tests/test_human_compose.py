"""One surface from a body and a zone: closed, one piece, and the zone's detail wins inside its box."""
import numpy as np
import pytest
import trimesh

from anatomy.human.compose import compose
from anatomy.human.gates import components, edge_counts
from anatomy.human.zones import ZoneMesh

pytest.importorskip("open3d")


def sphere(radius, center=(0.0, 0.0, 0.0), subdivisions=5):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(mesh.vertices) + np.asarray(center), np.asarray(mesh.faces, dtype=np.int64)


def test_body_alone_is_one_closed_surface():
    V, F = sphere(100.0)
    out, faces, numbers = compose(V, F, voxel=2.0, body_voxel=3.0)
    assert edge_counts(faces) == (0, 0)
    assert components(faces) == 1
    assert abs(np.linalg.norm(out, axis=1).mean() - 100.0) < 1.5


def test_a_zone_replaces_the_body_inside_its_box_and_joins_it():
    V, F = sphere(100.0)
    Zv, Zf = sphere(106.0)  # the same place, 6 mm further out: the zone's surface
    zone = ZoneMesh("patch", np.array([60.0, -40.0, -40.0]), np.array([130.0, 40.0, 40.0]), Zv, Zf, blend_mm=12.0)
    out, faces, _ = compose(V, F, [zone], voxel=2.0, body_voxel=3.0, zone_voxel=2.0)
    assert edge_counts(faces) == (0, 0)
    assert components(faces) == 1
    r = np.linalg.norm(out, axis=1)
    centre = (out[:, 0] > 90) & (np.abs(out[:, 1]) < 12) & (np.abs(out[:, 2]) < 12)
    far = out[:, 0] < -50
    assert abs(r[centre].mean() - 106.0) < 1.5
    assert abs(r[far].mean() - 100.0) < 1.5


def test_a_skin_crossing_itself_gives_only_its_outer_surface():
    a, fa = sphere(60.0, (-30.0, 0.0, 0.0))
    b, fb = sphere(60.0, (30.0, 0.0, 0.0))
    V, F = np.concatenate([a, b]), np.concatenate([fa, fb + len(a)])
    out, faces, _ = compose(V, F, voxel=2.0, body_voxel=3.0)
    assert edge_counts(faces) == (0, 0)
    assert components(faces) == 1
    # nothing of either sphere survives inside the other
    assert (np.minimum(np.linalg.norm(out - [-30.0, 0.0, 0.0], axis=1), np.linalg.norm(out - [30.0, 0.0, 0.0], axis=1)) > 57.0).all()


def test_a_stray_fragment_is_left_out_and_counted():
    V, F = sphere(100.0)
    s, fs = sphere(12.0, (160.0, 0.0, 0.0), subdivisions=3)
    out, faces, numbers = compose(np.concatenate([V, s]), np.concatenate([F, fs + len(V)]), voxel=2.0, body_voxel=3.0)
    assert components(faces) == 1
    assert numbers["stray_pieces"] == 1
    assert out[:, 0].max() < 105.0


def test_a_zone_open_at_its_box_has_a_true_inside():
    V, F = sphere(100.0)
    Zv, Zf = sphere(104.0)
    # the zone's skin is cut away where it would leave its box, leaving it open there
    keep = Zv[Zf].mean(axis=1)[:, 0] > 55.0
    zone = ZoneMesh("cap", np.array([60.0, -80.0, -80.0]), np.array([130.0, 80.0, 80.0]), Zv, Zf[keep], blend_mm=14.0)
    out, faces, numbers = compose(V, F, [zone], voxel=2.0, body_voxel=3.0, zone_voxel=2.0)
    assert edge_counts(faces) == (0, 0)
    assert components(faces) == 1
    r = np.linalg.norm(out, axis=1)
    assert abs(r[out[:, 0] > 95.0].mean() - 104.0) < 1.5
    assert numbers["stray_pieces"] == 0
