"""Rigid frames in torch (float64 by default): 4×4 transforms local → world, rotations from degrees, the left/right mirror.

Conventions of the generator (every plan file follows them):
- World is the character frame of contracts/api.ts in millimetres: +Y up, +Z toward the front camera (the subject's front),
  +X toward the subject's LEFT (the image's right in the front view); origin on the floor between the heels.
- Every bone and joint frame is authored for the LEFT side in the reference (anatomical) position with its axes parallel to
  world: local +X lateral (left), +Y proximal / superior, +Z anterior. A right-side instance is the mirror: its local transform
  is S·M·S with S = diag(-1, 1, 1), its geometry reflected in x (field.Mirror), its landmarks x-negated.
- Euler angles are degrees, applied in the order given (intrinsic: "XYZ" means rotate about X, then the new Y, then the new Z),
  so R = Rx · Ry · Rz. A DOF rotation is about one local axis of the joint frame.
"""
from __future__ import annotations

import torch

Tensor = torch.Tensor
DTYPE = torch.float64
S = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], dtype=DTYPE))


def _f(x, dtype=DTYPE) -> Tensor:
    return x.to(dtype) if isinstance(x, Tensor) else torch.as_tensor(x, dtype=dtype)


def rot(axis: str, deg) -> Tensor:
    """3×3 rotation about a local axis ('X', 'Y' or 'Z') by `deg` degrees (right-handed)."""
    a = _f(deg) * (torch.pi / 180.0)
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(c), torch.zeros_like(c)
    if axis == "X":
        rows = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        rows = [[c, z, s], [z, o, z], [-s, z, c]]
    elif axis == "Z":
        rows = [[c, -s, z], [s, c, z], [z, z, o]]
    else:
        raise ValueError(f"axis must be X, Y or Z, not {axis!r}.")
    return torch.stack([torch.stack(r) for r in rows])


def euler(deg, order: str = "XYZ") -> Tensor:
    """3×3 rotation from three angles in degrees applied intrinsically in `order` (R = R_order[0] · R_order[1] · R_order[2])."""
    d = _f(deg)
    R = torch.eye(3, dtype=DTYPE)
    for i, axis in enumerate(order):
        R = R @ rot(axis, d[i])
    return R


def axis_angle(axis, deg) -> Tensor:
    """3×3 rotation about a unit vector by `deg` degrees (Rodrigues)."""
    k = _f(axis)
    k = k / torch.sqrt((k * k).sum())
    a = _f(deg) * (torch.pi / 180.0)
    K = torch.stack([torch.stack([0 * k[0], -k[2], k[1]]), torch.stack([k[2], 0 * k[0], -k[0]]), torch.stack([-k[1], k[0], 0 * k[0]])])
    return torch.eye(3, dtype=DTYPE) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)


def make(R=None, t=None) -> Tensor:
    """4×4 transform from a 3×3 rotation and a translation (either may be None)."""
    M = torch.eye(4, dtype=DTYPE)
    if R is not None:
        M = torch.cat([torch.cat([_f(R), M[:3, 3:]], 1), M[3:]], 0)
    if t is not None:
        M = torch.cat([torch.cat([M[:3, :3], _f(t).reshape(3, 1)], 1), M[3:]], 0)
    return M


def translate(t) -> Tensor:
    return make(None, t)


def inverse(M: Tensor) -> Tensor:
    R, t = M[:3, :3], M[:3, 3]
    return make(R.T, -(R.T @ t))


def apply(M: Tensor, p: Tensor) -> Tensor:
    """Points (…, 3) through a 4×4 transform."""
    M = M.to(p.dtype) if isinstance(p, Tensor) else M
    p = _f(p, M.dtype)
    return p @ M[:3, :3].T + M[:3, 3]


def apply_dir(M: Tensor, v: Tensor) -> Tensor:
    v = _f(v, M.dtype)
    return v @ M[:3, :3].T


def mirror(M: Tensor) -> Tensor:
    """The right-side counterpart of a left-side transform: S · M · S."""
    return S.to(M.dtype) @ M @ S.to(M.dtype)


def mirror_point(p: Tensor) -> Tensor:
    p = _f(p)
    return p * torch.tensor([-1.0, 1.0, 1.0], dtype=p.dtype)


def rotation_angle(R: Tensor) -> Tensor:
    """The rotation angle of a 3×3 rotation in degrees."""
    c = torch.clamp((torch.trace(R) - 1) / 2, -1.0, 1.0)
    return torch.acos(c) * 180.0 / torch.pi
