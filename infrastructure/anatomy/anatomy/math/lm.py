"""Least-squares and quasi-Newton solvers in torch (docs/design.md §7, Argon engine v3).

`levenberg_marquardt` minimises ½|r(x)|² for a residual map r (1-D float64 tensor → 1-D tensor): the Jacobian by forward-mode-free
reverse autodiff (`torch.func.jacrev`, else `torch.autograd.functional.jacobian`), Marquardt scaling (JᵀJ + λ·diag(JᵀJ)), Nielsen's
damping update from the gain ratio, box bounds by projection. `lbfgs` wraps `torch.optim.LBFGS` with a strong-Wolfe line search for
a scalar objective."""
from __future__ import annotations

from typing import Callable

import torch

Tensor = torch.Tensor


def _jacobian(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    try:
        return torch.func.jacrev(fn)(x)
    except Exception:  # an op without a functorch rule: the plain autograd Jacobian
        return torch.autograd.functional.jacobian(fn, x)


def _clip(x: Tensor, lower, upper) -> Tensor:
    if lower is not None:
        x = torch.maximum(x, torch.as_tensor(lower, dtype=x.dtype, device=x.device))
    if upper is not None:
        x = torch.minimum(x, torch.as_tensor(upper, dtype=x.dtype, device=x.device))
    return x


def levenberg_marquardt(residual_fn, x0, lower=None, upper=None, max_iter: int = 50, tol: float = 1e-8, lam0: float = 1e-3, log=None):
    """(x, report): the minimiser and {iterations, cost (history of ½|r|²), converged, message}. Stops when the projected gradient,
    the step or the cost decrease falls under `tol` (relative). `log(iteration, cost, lam)` is called after each iteration."""
    x = _clip(torch.as_tensor(x0, dtype=torch.float64).detach().clone(), lower, upper)
    with torch.no_grad():
        r = residual_fn(x).detach()
    cost = 0.5 * float(r @ r)
    history = [cost]
    lam, nu = float(lam0), 2.0
    converged, message, it = False, "max_iter reached", 0
    for it in range(1, max_iter + 1):
        J = _jacobian(residual_fn, x).detach().reshape(r.shape[0], x.shape[0])
        g = J.T @ r
        free = torch.ones_like(x, dtype=torch.bool)  # variables pinned at a bound the gradient pushes into
        if lower is not None:
            free &= ~((x <= torch.as_tensor(lower, dtype=x.dtype)) & (g > 0))
        if upper is not None:
            free &= ~((x >= torch.as_tensor(upper, dtype=x.dtype)) & (g < 0))
        if (float(g[free].abs().max()) if bool(free.any()) else 0.0) <= tol:
            converged, message = True, "gradient under tol"
            break
        H = J.T @ J
        d = torch.diagonal(H).clone().clamp_min(1e-12)
        mask = free.to(x.dtype)
        improved = False
        for _ in range(30):  # raise λ until a step lowers the cost
            A = H + lam * torch.diag(d)
            A = A * mask[:, None] * mask[None, :] + torch.diag(1.0 - mask)
            try:
                step = torch.linalg.solve(A, -g * mask)
            except RuntimeError:
                lam, nu = lam * nu, nu * 2.0
                continue
            xn = _clip(x + step, lower, upper)
            s = xn - x
            with torch.no_grad():
                rn = residual_fn(xn).detach()
            new = 0.5 * float(rn @ rn)
            pred = 0.5 * float(s @ (lam * d * s - g))  # predicted decrease of the damped model (Nielsen: ½ hᵀ(μDh − g))
            rho = (cost - new) / pred if pred > 0 else -1.0
            if rho > 0 and bool(torch.isfinite(rn).all()):
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                improved = True
                break
            lam, nu = lam * nu, nu * 2.0
        if not improved:
            converged, message = True, "no descent step"
            break
        # a step small because of the damping is no convergence: λ must be small too
        small = float(s.norm()) <= tol * (float(x.norm()) + tol) and lam <= 1.0
        flat = cost - new <= 1e-15 * (cost + 1e-15) and lam <= 1.0
        x, r, cost = xn, rn, new
        history.append(cost)
        if log is not None:
            log(it, cost, lam)
        if small or flat:
            converged, message = True, "step under tol" if small else "cost decrease under tol"
            break
    return x, {"iterations": it, "cost": history, "converged": converged, "message": message}


def lbfgs(objective_fn, x0, max_iter: int = 100, lower=None, upper=None, lr: float = 1.0, tol: float = 1e-9, log=None):
    """(x, report) minimising a scalar `objective_fn(x)` with L-BFGS and a strong-Wolfe line search (bounds by projection after
    each outer step). The report is {iterations, cost, converged, message}."""
    x = _clip(torch.as_tensor(x0, dtype=torch.float64).detach().clone(), lower, upper).requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=lr, max_iter=20, tolerance_grad=tol, tolerance_change=tol * 1e-3, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        f = objective_fn(x)
        f.backward()
        return f

    history = [float(objective_fn(x.detach()))]
    converged, message, it = False, "max_iter reached", 0
    for it in range(1, max(1, -(-max_iter // 20)) + 1):
        opt.step(closure)
        with torch.no_grad():
            x.copy_(_clip(x, lower, upper))
        history.append(float(objective_fn(x.detach())))
        if log is not None:
            log(it, history[-1], 0.0)
        if abs(history[-2] - history[-1]) <= tol * (abs(history[-1]) + tol):
            converged, message = True, "cost change under tol"
            break
    return x.detach(), {"iterations": it, "cost": history, "converged": converged, "message": message}
