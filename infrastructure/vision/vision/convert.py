"""Weights to ONNX, once. A YOLO `.pt` is exported with ultralytics, a DeepLabCut SuperAnimal `.pt` (RTMPose-s pose model,
SSDLite detector) with plain PyTorch from the network definitions below (DeepLabCut is not in the image), into the writable
cache (never beside the read-only model mount) and found again by file hash, input size or role, converter version and
opset; an `.onnx` is used as it is."""
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Keep ultralytics offline and quiet: nothing is fetched or installed at run time.
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "1")

# The highest opset the CPU torch in this image exports (torch 2.8: 20). Ultralytics would ask for the newest one the
# onnx package knows (22 with onnx 1.19), which torch only warns about and writes anyway.
OPSET = 20
# The DeepLabCut networks below and their export: bump when either changes, so cached exports are made again.
DLC_VERSION = 1
DLC_ROLES = ("pose", "detector")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(stem: str, imgsz: int, sha: str, ultralytics_version: str, opset: int = OPSET) -> str:
    return f"{stem}-{imgsz}-{sha[:12]}-u{ultralytics_version}-o{opset}"


def dlc_cache_key(stem: str, role: str, sha: str, torch_version: str, opset: int = OPSET) -> str:
    return f"{stem}-{role}-{sha[:12]}-t{torch_version}-d{DLC_VERSION}-o{opset}"


def read_meta(meta: Path):
    try:
        return json.loads(meta.read_text())
    except (OSError, ValueError):
        return None


def names_of(meta: dict) -> dict:
    return {int(k): str(v) for k, v in (meta.get("names") or {}).items()}


def cached(onnx_dir: Path, key: str, produce):
    """The export `key` -> (ONNX path, its meta, made now). Missing, `produce(out)` writes it and answers its meta, under a
    file lock so two prepares never export the same file twice; the meta is written last: its presence says the ONNX file
    is complete."""
    out, meta_path = onnx_dir / f"{key}.onnx", onnx_dir / f"{key}.json"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    with open(onnx_dir / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = read_meta(meta_path)
        if meta and out.exists():
            return out, meta, False
        meta = produce(out)
        part = meta_path.with_name(meta_path.name + ".part")
        part.write_text(json.dumps(meta))
        os.replace(part, meta_path)
    return out, meta, True


def ensure_onnx(weights: Path, imgsz: int, cache: Path):
    """-> (ONNX path, class names or None)."""
    if weights.suffix.lower() == ".onnx":
        return weights, None
    sha = file_sha256(weights)
    key = cache_key(weights.stem, imgsz, sha, version("ultralytics"))
    onnx_dir = cache / "onnx"

    def produce(out):
        names = export(weights, imgsz, cache, out)
        return {"source": weights.name, "sha256": sha, "imgsz": imgsz, "opset": OPSET, "names": names,
                "exportedAt": datetime.now(timezone.utc).isoformat()}

    out, meta, fresh = cached(onnx_dir, key, produce)
    if fresh:
        drop_older_exports(onnx_dir, weights.stem, imgsz, sha, key)
    return out, names_of(meta)


def ensure_dlc_onnx(weights: Path, role: str, cache: Path) -> Path:
    """A SuperAnimal-Quadruped checkpoint (`role` pose: RTMPose-s; detector: SSDLite) -> its ONNX path."""
    if weights.suffix.lower() == ".onnx":
        return weights
    if role not in DLC_ROLES:
        raise ValueError(f"Unknown DeepLabCut network role '{role}'.")
    sha = file_sha256(weights)
    key = dlc_cache_key(weights.stem, role, sha, version("torch"))
    onnx_dir = cache / "onnx"

    def produce(out):
        export_dlc(weights, role, cache, out)
        return {"source": weights.name, "sha256": sha, "role": role, "converter": DLC_VERSION, "opset": OPSET,
                "exportedAt": datetime.now(timezone.utc).isoformat()}

    out, _, fresh = cached(onnx_dir, key, produce)
    if fresh:
        drop_others(onnx_dir, f"{weights.stem}-{role}-{sha[:12]}-t*", key)
    return out


def drop_others(onnx_dir: Path, pattern: str, key: str):
    """Exports matching `pattern` other than `key` are never read again: removed."""
    for old in onnx_dir.glob(pattern):
        if old.suffix in (".onnx", ".json") and old.name not in (f"{key}.onnx", f"{key}.json"):
            old.unlink(missing_ok=True)


def drop_older_exports(onnx_dir: Path, stem: str, imgsz: int, sha: str, key: str):
    """Exports of the same weights at the same size by another ultralytics or opset are never read again: removed."""
    drop_others(onnx_dir, f"{stem}-{imgsz}-{sha[:12]}-u*", key)


def export(weights: Path, imgsz: int, cache: Path, out: Path) -> dict:
    """Copy the weights into a temp folder, export there, move the ONNX into place; returns {class id: name}."""
    root = cache / "export"
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="export-", dir=root))
    try:
        src = work / weights.name
        shutil.copyfile(weights, src)
        from ultralytics import YOLO
        model = YOLO(str(src))
        produced = Path(model.export(format="onnx", imgsz=imgsz, opset=OPSET, dynamic=False, simplify=True, half=False, device="cpu"))
        part = out.with_name(out.name + ".part")
        shutil.move(str(produced), part)
        os.replace(part, out)
        return {int(k): str(v) for k, v in model.names.items()}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def dlc_state(checkpoint) -> dict:
    """A DeepLabCut snapshot (`{metadata, epoch, model}`) -> its state dict."""
    state = checkpoint
    for field in ("model", "state_dict"):
        if isinstance(state, dict) and isinstance(state.get(field), dict):
            state = state[field]
    if not isinstance(state, dict):
        raise ValueError("The DeepLabCut checkpoint holds no state dict.")
    return state


def export_dlc(weights: Path, role: str, cache: Path, out: Path) -> None:
    """Build the network in PyTorch, load the checkpoint (strictly), export it to `out` from a temp folder."""
    import pickle
    import torch
    try:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:  # metadata of a kind the safe loader refuses; the file is pinned by its sha256
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = dlc_state(checkpoint)
    nets = dlc_networks()
    if role == "pose":
        net = nets.RTMPose()
        net.load_state_dict({k: v for k, v in state.items() if k.startswith(("backbone.", "heads.bodypart."))}, strict=True)
        dummy, names, axes = torch.zeros(1, 3, 256, 256), ["simcc_x", "simcc_y"], {"input": {0: "n"}, "simcc_x": {0: "n"}, "simcc_y": {0: "n"}}
    else:
        net = nets.detector({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")})
        dummy, names, axes = torch.zeros(1, 3, 320, 320), ["boxes", "scores"], None
    net.eval()
    root = cache / "export"
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="export-", dir=root))
    try:
        produced = work / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(net, dummy, str(produced), input_names=["input"], output_names=names, dynamic_axes=axes,
                              opset_version=OPSET, dynamo=False)
        part = out.with_name(out.name + ".part")
        shutil.move(str(produced), part)
        os.replace(part, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def dlc_networks():
    """DeepLabCut's rtmpose_s (CSPNeXt-s backbone, P5, deepen 0.33, widen 0.5, channel attention; RTMCC head: 39 points,
    256 x 256 input, 8 x 8 features, SimCC split 2, GAU 256/s 128/x2 without relative bias) and its SSDLite detector, in
    plain PyTorch with DeepLabCut's module names so its state dicts load as they are. Built on demand: torch is only
    imported for a conversion."""
    import math
    from types import SimpleNamespace

    import torch
    from torch import nn

    class Conv(nn.Module):  # CSPConvModule: conv, batch norm, SiLU
        def __init__(self, cin, cout, k, stride=1, padding=0, groups=1):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, groups=groups, bias=False)
            self.norm = nn.BatchNorm2d(cout)
            self.activate = nn.SiLU()

        def forward(self, x):
            return self.activate(self.norm(self.conv(x)))

    class DepthwiseSeparable(nn.Module):
        def __init__(self, cin, cout, k):
            super().__init__()
            self.depthwise_conv = Conv(cin, cin, k, padding=k // 2, groups=cin)
            self.pointwise_conv = Conv(cin, cout, 1)

        def forward(self, x):
            return self.pointwise_conv(self.depthwise_conv(x))

    class Block(nn.Module):  # CSPNeXtBlock, expansion 1, depthwise kernel 5
        def __init__(self, c, identity):
            super().__init__()
            self.conv1 = Conv(c, c, 3, padding=1)
            self.conv2 = DepthwiseSeparable(c, c, 5)
            self.identity = identity

        def forward(self, x):
            out = self.conv2(self.conv1(x))
            return out + x if self.identity else out

    class ChannelAttention(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Conv2d(c, c, 1, 1, 0, bias=True)
            self.act = nn.Hardsigmoid()

        def forward(self, x):
            return x * self.act(self.fc(self.global_avgpool(x)))

    class CSPLayer(nn.Module):
        def __init__(self, c, blocks, identity):
            super().__init__()
            mid = c // 2
            self.main_conv, self.short_conv, self.final_conv = Conv(c, mid, 1), Conv(c, mid, 1), Conv(2 * mid, c, 1)
            self.blocks = nn.Sequential(*[Block(mid, identity) for _ in range(blocks)])
            self.attention = ChannelAttention(2 * mid)

        def forward(self, x):
            return self.final_conv(self.attention(torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)))

    class SPP(nn.Module):
        def __init__(self, c):
            super().__init__()
            mid = c // 2
            self.conv1 = Conv(c, mid, 1)
            self.poolings = nn.ModuleList([nn.MaxPool2d(k, stride=1, padding=k // 2) for k in (5, 9, 13)])
            self.conv2 = Conv(mid * 4, c, 1)

        def forward(self, x):
            x = self.conv1(x)
            return self.conv2(torch.cat([x] + [p(x) for p in self.poolings], dim=1))

    class CSPNeXt(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(Conv(3, 16, 3, 2, 1), Conv(16, 16, 3, 1, 1), Conv(16, 32, 3, 1, 1))
            # (in, out, blocks = round(n * 0.33), identity, spp) of P5 at widen 0.5
            for i, (cin, cout, blocks, identity, spp) in enumerate([(32, 64, 1, True, False), (64, 128, 2, True, False),
                                                                     (128, 256, 2, True, False), (256, 512, 1, False, True)], 1):
                stage = [Conv(cin, cout, 3, 2, 1)] + ([SPP(cout)] if spp else []) + [CSPLayer(cout, blocks, identity)]
                self.add_module(f"stage{i}", nn.Sequential(*stage))

        def forward(self, x):
            x = self.stem(x)
            for i in range(1, 5):
                x = getattr(self, f"stage{i}")(x)
            return x

    class ScaleNorm(nn.Module):
        def __init__(self, dim, eps=1e-5):
            super().__init__()
            self.scale, self.eps = dim ** -0.5, eps
            self.g = nn.Parameter(torch.ones(1))

        def forward(self, x):
            norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True)) * self.scale
            return x / norm.clamp(min=self.eps) * self.g

    class Scale(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x * self.scale

    class GAU(nn.Module):  # GatedAttentionUnit, self-attention, no relative bias, no position encoding, no dropout
        def __init__(self, dims=256, expansion=2, s=128):
            super().__init__()
            self.e, self.s = dims * expansion, s
            self.o = nn.Linear(self.e, dims, bias=False)
            self.uv = nn.Linear(dims, 2 * self.e + s, bias=False)
            self.gamma = nn.Parameter(torch.ones(2, s))
            self.beta = nn.Parameter(torch.zeros(2, s))
            self.ln = ScaleNorm(dims)
            self.res_scale = Scale(dims)
            self.act = nn.SiLU()
            self.sqrt_s = math.sqrt(s)

        def forward(self, x):
            uv = self.act(self.uv(self.ln(x)))
            u, v, base = torch.split(uv, [self.e, self.e, self.s], dim=2)
            base = base.unsqueeze(2) * self.gamma[None, None, :] + self.beta
            q, k = torch.unbind(base, dim=2)
            kernel = torch.square(torch.relu(torch.bmm(q, k.permute(0, 2, 1)) / self.sqrt_s))
            return self.res_scale(x) + self.o(u * torch.bmm(kernel, v))

    class RTMCCHead(nn.Module):
        def __init__(self, points=39, size=256, features=8 * 8, hidden=256, split=2):
            super().__init__()
            self.final_layer = nn.Conv2d(512, points, kernel_size=7, stride=1, padding=3)
            self.mlp = nn.Sequential(ScaleNorm(features), nn.Linear(features, hidden, bias=False))
            self.gau = GAU(hidden)
            self.cls_x = nn.Linear(hidden, size * split, bias=False)
            self.cls_y = nn.Linear(hidden, size * split, bias=False)

        def forward(self, x):
            feats = self.gau(self.mlp(torch.flatten(self.final_layer(x), start_dim=2)))
            return self.cls_x(feats), self.cls_y(feats)

    class RTMPose(nn.Module):  # DeepLabCut's PoseModel: `backbone`, `heads.bodypart`
        def __init__(self):
            super().__init__()
            self.backbone = CSPNeXt()
            self.heads = nn.ModuleDict({"bodypart": RTMCCHead()})

        def forward(self, x):
            return self.heads["bodypart"](self.backbone(x))

    class Detector(nn.Module):
        """torchvision's ssdlite320_mobilenet_v3_large (two classes) on a normalised 320 x 320 input without its own
        transform or postprocessing: every anchor's decoded box (x1, y1, x2, y2) and its animal probability."""

        def __init__(self, state: dict):
            super().__init__()
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
            from torchvision.models.detection.image_list import ImageList
            ssd = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
            ssd.load_state_dict(state, strict=True)
            ssd.eval()
            self.backbone, self.head, self.box_coder = ssd.backbone, ssd.head, ssd.box_coder
            with torch.no_grad():
                x = torch.zeros(1, 3, 320, 320)
                anchors = ssd.anchor_generator(ImageList(x, [(320, 320)]), list(ssd.backbone(x).values()))[0]
            self.register_buffer("anchors", anchors)

        def forward(self, x):
            out = self.head(list(self.backbone(x).values()))
            boxes = self.box_coder.decode_single(out["bbox_regression"][0], self.anchors)
            return boxes, torch.softmax(out["cls_logits"][0], dim=-1)[:, 1]

    return SimpleNamespace(RTMPose=RTMPose, detector=Detector)
