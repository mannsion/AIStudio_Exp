"""The IPC barrier b(d, d̂) = −(d − d̂)²·ln(d/d̂) for 0 < d < d̂ (else 0): no bone through the skin, a minimum cover."""
import torch


def barrier(d, d_hat):
    """b(d, d̂); infinite as d → 0, zero for d ≥ d̂ (d ≤ 0 is clamped to 1e-12, a very large value)."""
    d = torch.as_tensor(d, dtype=torch.float64) if not torch.is_tensor(d) else d
    dc = d.clamp(min=1e-12)
    inside = dc < d_hat
    safe = torch.where(inside, dc, torch.full_like(dc, float(d_hat)))
    return torch.where(inside, -(safe - d_hat) ** 2 * torch.log(safe / d_hat), torch.zeros_like(dc))


def barrier_derivative(d, d_hat):
    """db/dd = −2(d − d̂)ln(d/d̂) − (d − d̂)²/d for 0 < d < d̂, else 0."""
    d = torch.as_tensor(d, dtype=torch.float64) if not torch.is_tensor(d) else d
    dc = d.clamp(min=1e-12)
    inside = dc < d_hat
    safe = torch.where(inside, dc, torch.full_like(dc, float(d_hat)))
    g = -2.0 * (safe - d_hat) * torch.log(safe / d_hat) - (safe - d_hat) ** 2 / safe
    return torch.where(inside, g, torch.zeros_like(dc))


def sdf_barrier(points, sdf_fn, d_hat, margin=0.0):
    """Sum of the barrier over skin points against a bone SDF (torch, differentiable).

    sdf_fn(points) is the distance to the bone (positive outside it); the cover is `sdf − margin`, so a point closer than
    `margin + d_hat` to the bone is pushed out.
    """
    return barrier(sdf_fn(points) - margin, d_hat).sum()
