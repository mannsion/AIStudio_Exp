"""Distances between a fitted surface and a target: point-to-plane Chamfer and the signed distance to a mesh."""
import igl
import numpy as np
from scipy.spatial import cKDTree


def point_to_plane(A, An, B, Bn):
    """Bidirectional point-to-plane Chamfer of point sets A, B with unit normals: (mean squared distance, max |distance|).

    Each point is measured along the normal of its nearest neighbour in the other set; the mean is over both directions.
    """
    A, An, B, Bn = (np.asarray(x, np.float64) for x in (A, An, B, Bn))
    _, ib = cKDTree(B).query(A)
    _, ia = cKDTree(A).query(B)
    dab = np.einsum("ij,ij->i", A - B[ib], Bn[ib])
    dba = np.einsum("ij,ij->i", B - A[ia], An[ia])
    mean = 0.5 * (float(np.mean(dab ** 2)) + float(np.mean(dba ** 2)))
    return mean, float(max(np.abs(dab).max(), np.abs(dba).max()))


def signed_distance(P, V, F):
    """Signed distance of points P to the mesh (negative inside, by the winding number); a pseudo-normal fallback."""
    P = np.asarray(P, np.float64)
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    try:
        out = igl.signed_distance(P, V, F, igl.SIGNED_DISTANCE_TYPE_WINDING_NUMBER)
        return np.asarray(out[0], np.float64)
    except Exception:
        from .willmore import vertex_normals

        d, i = cKDTree(V).query(P)
        sign = np.sign(np.einsum("ij,ij->i", P - V[i], vertex_normals(V, F)[i]))
        return d * np.where(sign == 0, 1.0, sign)
