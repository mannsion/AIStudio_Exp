"""The activation tracer: which weights work when a model draws a picture.

Forward hooks on the diffusion model's linear layers and blocks record, while the sampler runs, how hard each one works on the
image tokens: the mean energy and gain per step bucket, and a grid x grid map of where in the picture. Sums stay on the device in
float32; memory is O(modules x buckets x grid^2). No ComfyUI imports: the nodes in `nodes/trace.py` wire it in."""

import json
import math
import re

import torch
import torch.nn.functional as F

EPS = 1e-6
ATTACHMENT = "aistudio_merge_trace"
DEFAULT_SPEC = {"v": 1, "modules": [], "blocks": [], "grid": 32, "buckets": 4}


def parse_spec(text):
    """`{ "v": 1, "modules": [regex...], "blocks": [regex...], "grid": 32, "buckets": 4 }` -> a checked dict."""
    try:
        raw = json.loads(text) if isinstance(text, str) and text.strip() else {}
    except ValueError as error:
        raise ValueError(f"Trace spec is not valid JSON: {error}")
    if not isinstance(raw, dict):
        raise ValueError("Trace spec must be a JSON object.")
    spec = dict(DEFAULT_SPEC)
    for key in ("modules", "blocks"):
        patterns = raw.get(key, [])
        if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
            raise ValueError(f"Trace spec '{key}' must be a list of regular expressions.")
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Trace spec '{key}': bad regular expression {pattern!r}: {error}")
        spec[key] = patterns
    for key in ("grid", "buckets"):
        value = raw.get(key, spec[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 1:
            raise ValueError(f"Trace spec '{key}' must be a positive number.")
        spec[key] = int(value)
    spec["grid"] = min(spec["grid"], 128)
    spec["buckets"] = min(spec["buckets"], 64)
    return spec


def _tensors(values):
    return [v for v in values if torch.is_tensor(v) and v.ndim in (2, 3)]


def _as_tokens(t):
    return t.unsqueeze(1) if t.ndim == 2 else t


def image_tokens(length, latent_hw, options):
    """Where the image tokens sit in a sequence of `length` tokens -> (start, stop, (h, w) | None), or None for no layout.

    2x2-patch DiTs have h = ceil(H/2), w = ceil(W/2) tokens: a sequence of exactly h*w is all image, a longer one is
    `cat(text, image)` (the last h*w tokens; Krea 2 also says so in `img_slice`). A UNet attention level has a grid of the
    latent's aspect at some power-of-two downscale."""
    if latent_hw is None:
        return None
    height, width = latent_hw
    h2, w2 = math.ceil(height / 2), math.ceil(width / 2)
    img_slice = options.get("img_slice") if isinstance(options, dict) else None
    if img_slice is not None and len(img_slice) == 2 and int(img_slice[1]) == length and 0 <= int(img_slice[0]) < length:
        start = int(img_slice[0])
        return (start, length, (h2, w2) if length - start == h2 * w2 else None)
    if length == h2 * w2:
        return (0, length, (h2, w2))
    if length > h2 * w2:
        return (length - h2 * w2, length, (h2, w2))
    for factor in (1, 4, 8, 16, 32):
        h, w = math.ceil(height / factor), math.ceil(width / factor)
        if length == h * w:
            return (0, length, (h, w))
    return None


class _Cell:
    """One traced module's sums."""

    def __init__(self, kind, buckets, grid):
        self.kind = kind
        self.energy = None
        self.gain = None
        self.count = [0] * buckets
        self.maps = None
        self.map_count = [0] * buckets
        self.buckets = buckets
        self.grid = grid

    def allocate(self, device):
        if self.energy is None:
            self.energy = torch.zeros(self.buckets, device=device)
            self.gain = torch.zeros(self.buckets, device=device)

    def allocate_maps(self, device):
        if self.maps is None:
            self.maps = torch.zeros(self.buckets, self.grid, self.grid, device=device)


class TraceState:
    """The tracer: install its hooks around one model call with `hooked`, read the result with `finalize`."""

    def __init__(self, spec):
        self.spec = spec
        self.grid = spec["grid"]
        self.buckets = spec["buckets"]
        self.modules = [re.compile(p) for p in spec["modules"]]
        self.blocks = [re.compile(p) for p in spec["blocks"]]
        self.cells = {}
        self.error = None
        self.calls = 0
        self.steps = 0
        self.tokens = None
        self._last_sigma = None
        self._step = -1
        self._bucket = 0
        self._latent_hw = None
        self._options = {}

    # the state rides on the cloned patcher; clones made by the sampler share it
    def on_model_patcher_clone(self):
        return self

    def begin(self, args):
        """One sampler call: which step bucket it is, and the latent's size for placing tokens."""
        c = args.get("c") or {}
        options = c.get("transformer_options")
        self._options = options if isinstance(options, dict) else {}
        x = args["input"]
        # 4-D latents, or 5-D ones with a time axis (the Qwen-Image VAE that Qwen-Image and Krea 2 use): height and width come last
        self._latent_hw = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim >= 4 else None
        self.calls += 1
        sigma = args.get("timestep")
        sigmas = self._options.get("sample_sigmas")
        if torch.is_tensor(sigmas) and sigmas.numel() > 1 and torch.is_tensor(sigma) and sigma.numel() > 0:
            steps = max(1, sigmas.numel() - 1)
            index = int((sigmas.float().to(sigma.device) - sigma.float().reshape(-1)[0]).abs().argmin())
            step = min(index, steps - 1)
            self.steps = steps
        else:
            # no sigma schedule: count the distinct sigmas seen (a cfg pair shares one)
            value = float(sigma.float().reshape(-1)[0]) if torch.is_tensor(sigma) and sigma.numel() else None
            if value != self._last_sigma:
                self._step += 1
                self._last_sigma = value
            step = self._step
            steps = self.buckets
            self.steps = max(self.steps, self._step + 1)
        self._bucket = min(self.buckets - 1, max(0, step * self.buckets // steps))

    def _cell(self, name, kind, device):
        cell = self.cells.get(name)
        if cell is None:
            cell = self.cells[name] = _Cell(kind, self.buckets, self.grid)
        cell.allocate(device)
        return cell

    def _record(self, name, kind, x, y):
        x, y = _as_tokens(x), _as_tokens(y)
        place = image_tokens(y.shape[1], self._latent_hw, self._options)
        start, stop, layout = place if place is not None else (0, y.shape[1], None)
        x = x[:, start:stop].float() if x.shape[1] == y.shape[1] else x.float()
        y = y[:, start:stop].float()
        if kind == "block":
            energy = (y - x).norm(dim=-1)
            gain = energy / x.norm(dim=-1).clamp_min(EPS)
            token_map = gain
        else:
            energy = y.norm(dim=-1)
            gain = energy / x.norm(dim=-1).clamp_min(EPS) if x.shape[:2] == y.shape[:2] else energy
            token_map = energy
        cell = self._cell(name, kind, y.device)
        b = self._bucket
        cell.energy[b] += energy.sum()
        cell.gain[b] += gain.sum()
        cell.count[b] += energy.numel()
        if layout is not None:
            self.tokens = self.tokens or {"h": layout[0], "w": layout[1]}
            cell.allocate_maps(y.device)
            per_token = token_map.mean(dim=0).reshape(1, 1, layout[0], layout[1])
            cell.maps[b] += F.adaptive_avg_pool2d(per_token, (self.grid, self.grid))[0, 0]
            cell.map_count[b] += 1

    def _guard(self, fn, *args):
        try:
            with torch.no_grad():
                fn(*args)
        except Exception as error:  # a broken hook never kills the sampler; the save node reports it
            if self.error is None:
                self.error = f"{type(error).__name__}: {error}"

    def _linear_hook(self, name, kind):
        def hook(module, args, kwargs, output):
            x = (_tensors(args) or _tensors(kwargs.values()) or [None])[0]
            y = output if torch.is_tensor(output) else None
            if x is not None and y is not None and y.ndim in (2, 3):
                self._guard(self._record, name, kind, x, y)
        return hook

    def _block_hook(self, name):
        def hook(module, args, kwargs, output):
            inputs = _tensors(list(args) + list(kwargs.values()))
            outputs = _tensors(output if isinstance(output, (tuple, list)) else [output])
            pairs, used = [], set()
            for y in outputs:
                for i, x in enumerate(inputs):
                    if i not in used and x.shape == y.shape:
                        used.add(i)
                        pairs.append((x, y))
                        break
            if not pairs:
                return
            # the image stream: the first pair whose tokens can be placed on the picture
            chosen = next((p for p in pairs if (image_tokens(_as_tokens(p[1]).shape[1], self._latent_hw, self._options) or (0, 0, None))[2] is not None), pairs[0])
            self._guard(self._record, name, "block", chosen[0], chosen[1])
        return hook

    def hooked(self, diffusion_model):
        """A context manager: hooks on the matching submodules inside, every hook removed on the way out (also on errors)."""
        return _Hooks(self, diffusion_model)

    def finalize(self, render, arch, width, height):
        """-> (header dict, bytes): MergeTraceHeader and the float16 maps, module after module, bucket after bucket."""
        if not self.cells:
            raise ValueError("The trace is empty: the model matched none of the traced modules or was not sampled.")
        modules, chunks, mapped = [], [], 0
        for name, cell in self.cells.items():
            counts = torch.as_tensor([max(1, n) for n in cell.count], dtype=torch.float32)
            energy = (cell.energy.cpu() / counts).tolist()
            gain = (cell.gain.cpu() / counts).tolist()
            index = -1
            if cell.maps is not None:
                divisor = torch.as_tensor([max(1, n) for n in cell.map_count], dtype=torch.float32).reshape(-1, 1, 1)
                chunks.append((cell.maps.cpu() / divisor).numpy().astype("<f2").tobytes())
                index = mapped
                mapped += 1
            modules.append({"name": name, "kind": cell.kind, "energy": energy, "gain": gain, "map": index})
        header = {
            "v": 1, "render": render, "arch": arch, "grid": self.grid, "buckets": self.buckets,
            "steps": self.steps or self.calls, "width": int(width), "height": int(height),
            "tokens": self.tokens or {"h": 0, "w": 0}, "modules": modules,
        }
        return header, b"".join(chunks)


def _kind_of(name, module):
    if isinstance(module, torch.nn.Linear):
        return "linear"
    lowered = name.lower()
    if "attn" in lowered or "attention" in lowered:
        return "attention"
    if "mlp" in lowered or "ff" in lowered:
        return "mlp"
    return "linear"


class _Hooks:
    def __init__(self, state, model):
        self.state = state
        self.model = model
        self.handles = []

    def __enter__(self):
        state = self.state
        try:
            for name, module in self.model.named_modules():
                if not name:
                    continue
                if any(p.search(name) for p in state.blocks):
                    self.handles.append(module.register_forward_hook(state._block_hook(name), with_kwargs=True))
                elif any(p.search(name) for p in state.modules):
                    self.handles.append(module.register_forward_hook(state._linear_hook(name, _kind_of(name, module)), with_kwargs=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        return False


def make_wrapper(state, previous=None):
    """A `model_function_wrapper`: hooks on for each sampler call, off after it; chains an earlier wrapper."""

    def wrapper(apply_model, args):
        diffusion_model = getattr(getattr(apply_model, "__self__", None), "diffusion_model", None)
        if diffusion_model is None:
            raise ValueError("The tracer found no diffusion model behind the sampler call.")
        state.begin(args)
        with state.hooked(diffusion_model):
            if previous is not None:
                return previous(apply_model, args)
            return apply_model(args["input"], args["timestep"], **args["c"])

    return wrapper
