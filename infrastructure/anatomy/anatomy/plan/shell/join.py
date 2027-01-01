"""How the designed hands and feet join the inside-out skin (anatomy/plan/body.py): a smooth weight blends the two across the
last stretch of each forearm and shank, where the hand's wrist block and the foot's ankle column overlap the limb.

`Ends(skel, hands, feet)` is that weight (0 the inner anatomy's skin … 1 the designed hand or foot): along each forearm it
ramps from `fade` before the wrist joint to the wrist, along each shank from before the ankle joint to the ankle, but only
within `margin` mm of the hand or foot itself (the half-space past a joint also holds other parts of the body).
`Lerp(a, b, w)` is the blended field (1 − w)·a + w·b: where both are signed distances near the surface, so is the blend.
`Inset(node, t)` is the node moved inward by thickness fields (the fat under the hand's skin).
"""
from __future__ import annotations

from typing import Sequence

import torch

from .. import field as F

Tensor = torch.Tensor


def _smooth(t: Tensor) -> Tensor:
    t = torch.clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Ends(F.Scalar):
    """The share of the designed hands and feet at a point: 1 on them, 0 on the rest of the body."""

    def __init__(self, skel, hands: Sequence[F.Node] = (), feet: Sequence[F.Node] = (), fade: float = 34.0, margin: float = 28.0):
        j = lambda n: skel.center(n).detach().double().cpu()
        self.margin, self.fade = margin, fade
        self.ends = []  # (joint before, joint at the end, shift, node): the weight rises from fade before `at` along before→at
        for node, side in zip(hands, ("L", "R")):
            self.ends.append((j(f"humeroulnar_{side}"), j(f"wrist_{side}"), 0.0, node))
        for node, side in zip(feet, ("L", "R")):
            self.ends.append((j(f"knee_{side}"), j(f"ankle_{side}"), 0.0, node))

    def value(self, p: Tensor) -> Tensor:
        w = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
        for a, b, shift, node in self.ends:
            a, b = F._t(a, p), F._t(b, p)
            ax = b - a
            length = torch.sqrt((ax * ax).sum())
            s = (p - b) @ (ax / length)  # mm past the joint along the segment
            ramp = _smooth((s - shift + self.fade) / self.fade)
            lo, hi = (F._vec(x).to(p) for x in node.bounds())
            near = (ramp > 0.0) & ((p >= lo - self.margin) & (p <= hi + self.margin)).all(1)
            idx = near.nonzero().squeeze(1)
            if not idx.numel():
                continue
            gate = 1.0 - _smooth((node.sdf(p[idx]) - 22.0) / self.margin)
            w = w.index_put((idx,), torch.maximum(w[idx], ramp[idx] * gate))
        return w

    def max(self) -> float:
        return 1.0


class Lerp(F.Node):
    """(1 − w)·a + w·b, each evaluated only where its weight is above zero."""

    def __init__(self, a: F.Node, b: F.Node, w: F.Scalar, name: str | None = None):
        self.a, self.b, self.w, self.name = a, b, w, name
        self._bounds = None

    def sdf(self, p, band=F.FAR):
        w = self.w.value(p)
        out = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
        sa = (w < 1.0).nonzero().squeeze(1)
        sb = (w > 0.0).nonzero().squeeze(1)
        da = torch.full_like(out, F.FAR)
        db = torch.full_like(out, F.FAR)
        if sa.numel():
            da = da.index_put((sa,), self.a.sdf(p[sa], band))
        if sb.numel():
            db = db.index_put((sb,), self.b.sdf(p[sb], band))
        return torch.where(w <= 0.0, da, torch.where(w >= 1.0, db, (1.0 - w) * da + w * db))

    def bounds(self):
        if self._bounds is None:
            la, ha = self.a.bounds()
            lb, hb = self.b.bounds()
            self._bounds = (torch.minimum(F._vec(la), F._vec(lb)), torch.maximum(F._vec(ha), F._vec(hb)))
        return self._bounds


class Inset(F.Node):
    """The node moved inward by a thickness field: node(p) + t(p) (the fascia under skin and fat)."""

    def __init__(self, node: F.Node, thickness: Sequence[F.Scalar], name: str | None = None):
        self.node, self.thickness, self.name = node, list(thickness), name

    def sdf(self, p, band=F.FAR):
        d = self.node.sdf(p, band)
        for t in self.thickness:
            d = d + t.value(p)
        return d

    def bounds(self):
        return self.node.bounds()
