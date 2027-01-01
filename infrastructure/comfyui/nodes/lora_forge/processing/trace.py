"""The tracer: per LoRA, module and SVD component push, accumulated on the device while sampling, written as f16 arrays."""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

BLOCKS = 32
EPS = 1e-6
ARRAYS = ("push", "inside", "outside", "spatial")


class TraceRecorder:
    """`loras`: per LoRA {name, sha256, strength, modules: [(key, block or None, module, rank)]}."""

    def __init__(self, loras, features, buckets, grid):
        self.loras = loras
        self.features = list(features) or [""]
        self.buckets = max(1, int(buckets))
        self.grid = max(1, int(grid))
        self.modules = max([len(l["modules"]) for l in loras] + [1])
        self.ranks = max([m[3] for l in loras for m in l["modules"]] + [1])
        self.steps = 0
        self.seen = 0
        self.acc = None
        self.masks = None
        self._mask_grids = {}

    def set_masks(self, masks):
        """masks: (F, H, W) float tensor, one per feature in `features` order, or None."""
        self.masks = masks
        self._mask_grids = {}

    def reset(self, steps):
        self.steps = int(steps)
        self.seen = 0
        self.acc = None

    def bucket_of(self, step):
        if self.steps <= 0:
            return 0
        return min(self.buckets - 1, step * self.buckets // self.steps)

    def bucket_starts(self):
        steps = max(self.steps, self.seen)
        return [math.ceil(b * steps / self.buckets) for b in range(self.buckets)]

    def _allocate(self, device):
        L, M, K, B, Fn, G = len(self.loras), self.modules, self.ranks, self.buckets, len(self.features), self.grid
        S = self.steps if self.steps > 0 else 256
        self.acc = {
            "device": device,
            "push": torch.zeros(L, M, S, device=device), "push_n": np.zeros((L, M, S)),
            "inside": torch.zeros(L, M, K, B, Fn, device=device), "inside_n": np.zeros((L, M, B, Fn)),
            "outside": torch.zeros(L, M, K, B, device=device), "outside_n": np.zeros((L, M, B)),
            "spatial": torch.zeros(L, BLOCKS, B, self.grid, self.grid, device=device), "spatial_n": np.zeros((L, BLOCKS, B)),
        }

    def _grid_masks(self, grid, device):
        """Masks on the token grid: ((F, n) float, [feature has tokens], (n,) outside float, outside has tokens)."""
        known = self._mask_grids.get(grid)
        if known is not None and known[0].device == device:
            return known
        n = grid[0] * grid[1]
        Fn = len(self.features)
        rows = torch.zeros(Fn, n, device=device)
        if self.masks is not None:
            count = min(Fn, self.masks.shape[0])
            small = F.adaptive_avg_pool2d(self.masks[:count].to(device=device, dtype=torch.float32).unsqueeze(1), grid).squeeze(1)
            rows[:count] = (small.reshape(count, n) > 0.5).float()
        has = [bool(v) for v in (rows.sum(dim=1) > 0).tolist()]
        outside = (rows.sum(dim=0) == 0).float() if self.masks is not None and any(has) else torch.ones(n, device=device)
        known = (rows, has, outside, bool(outside.sum() > 0))
        self._mask_grids[grid] = known
        return known

    def record(self, state, entry, a, w, y_base):
        """One module call: a = v^T x for every row, w the applied per-component weights, y_base the module's own output."""
        grid = state.grid
        block = entry.block
        if self.acc is None or self.acc["device"] != a.device:
            self._allocate(a.device)
        acc = self.acc
        step = min(state.step, acc["push"].shape[2] - 1)
        self.seen = max(self.seen, step + 1)
        l, mi = entry.lora, entry.index
        on_image = block is not None and grid is not None and a.ndim == 3
        if on_image:
            n = a.shape[1] - state.prefix_len
            if n != grid[0] * grid[1] or n <= 0:
                return
            a = a[:, state.prefix_len:]
            y_base = y_base[:, state.prefix_len:]
        elif a.ndim < 3:
            a = a.reshape(1, -1, a.shape[-1])
            y_base = y_base.reshape(1, -1, y_base.shape[-1])
        wa = a.float() * w.float()
        ynorm = y_base.float().norm(dim=-1)
        acc["push"][l, mi, step] += wa.pow(2).sum().sqrt() / ynorm.pow(2).sum().sqrt().clamp_min(EPS)
        acc["push_n"][l, mi, step] += 1
        if not on_image:
            # A global layer (the time embedding, the modulation, the input and output projections) acts on the whole picture,
            # never on one part of it: its components' push counts as outside every feature mask, where the whole-render
            # ranking (mining a LoRA whose effect lives there) finds it, while feature attribution, which needs push inside a
            # mask, leaves it out.
            m = wa.shape[-1]
            c = (wa.abs() / ynorm.clamp_min(EPS).unsqueeze(-1)).reshape(-1, m).mean(dim=0)
            acc["outside"][l, mi, :m, state.bucket] += c
            acc["outside_n"][l, mi, state.bucket] += 1
            return
        bucket = state.bucket
        Bt, n, m = wa.shape
        ynorm = ynorm.clamp_min(EPS)
        c = (wa.abs() / ynorm.unsqueeze(-1)).reshape(Bt * n, m)
        rows, has, outside, outside_has = self._grid_masks(tuple(grid), a.device)
        if any(has):
            mk = rows.repeat(1, Bt)
            means = (mk @ c) / mk.sum(dim=1, keepdim=True).clamp_min(1.0)
            acc["inside"][l, mi, :m, bucket, :] += means.T
            for f, present in enumerate(has):
                if present:
                    acc["inside_n"][l, mi, bucket, f] += 1
        if outside_has:
            ow = outside.repeat(Bt)
            acc["outside"][l, mi, :m, bucket] += (ow @ c) / ow.sum().clamp_min(1.0)
            acc["outside_n"][l, mi, bucket] += 1
        token = (wa.pow(2).sum(dim=-1).sqrt() / ynorm).mean(dim=0).reshape(1, 1, grid[0], grid[1])
        acc["spatial"][l, block, bucket] += F.adaptive_avg_pool2d(token, (self.grid, self.grid))[0, 0]
        acc["spatial_n"][l, block, bucket] += 1

    def finalize(self):
        """-> (header dict, bytes): the arrays little-endian f16, concatenated in `ARRAYS` order."""
        if self.acc is None or self.seen == 0:
            raise ValueError("The trace is empty: the model has not been sampled with trace on.")
        acc = self.acc
        steps = self.steps if self.steps > 0 else self.seen

        push = acc["push"][:, :, :steps].cpu() / torch.as_tensor(np.maximum(acc["push_n"][:, :, :steps], 1), dtype=torch.float32)
        inside = acc["inside"].cpu() / torch.as_tensor(np.maximum(acc["inside_n"], 1), dtype=torch.float32).unsqueeze(2)
        outside = acc["outside"].cpu() / torch.as_tensor(np.maximum(acc["outside_n"], 1), dtype=torch.float32).unsqueeze(2)
        spatial = acc["spatial"].cpu() / torch.as_tensor(np.maximum(acc["spatial_n"], 1), dtype=torch.float32)[..., None, None]
        tensors = {"push": push, "inside": inside, "outside": outside, "spatial": spatial}
        arrays, chunks, offset = [], [], 0
        for name in ARRAYS:
            data = tensors[name].numpy().astype("<f2")
            raw = data.tobytes()
            arrays.append({"name": name, "dtype": "f16", "shape": list(data.shape), "offset": offset})
            chunks.append(raw)
            offset += len(raw)
        header = {
            "version": 1,
            "loras": [
                {
                    "sha256": l["sha256"], "name": l["name"], "strength": l["strength"],
                    "modules": [{"name": module, "block": "global" if block is None else block, "rank": rank} for _, block, module, rank in l["modules"]],
                }
                for l in self.loras
            ],
            "steps": steps,
            "buckets": self.bucket_starts(),
            "grid": [self.grid, self.grid],
            "features": self.features,
            "arrays": arrays,
        }
        return header, b"".join(chunks)


def header_json(header):
    return json.dumps(header, separators=(",", ":"))
