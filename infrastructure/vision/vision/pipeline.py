"""The active pipeline: validate it, convert and load its analyzers (with progress), and run it on pictures."""
import ast
import hashlib
import json
import os
import re
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import API_VERSION, convert, device as dev, dino, superanimal as quadruped
from .dwpose import MAX_PEOPLE, run_dwpose
from .face_id import DET_SIZE, REC_SIZE, run_face_id
from .raw import HAND_SIDES, NUDENET, as_result, detect_raw
from .rtmw import run_rtmw
from .tta import read_augmented
from .yolo import box_dict, detect_objects, detect_people, keypoint, r1, r3, COCO17

KINDS = ("yolo-seg", "yolo-detect", "yolo-pose", "dwpose", "rtmw", "face-id", "dino", "superanimal", "parts", "hands")
# Raw YOLOv8 detectors (raw.py): NudeNet's body parts and WiLoR's hands with their side, each with its input padding.
RAW_KINDS = {"parts": "corner", "hands": "letterbox"}
# Pose readers: 133 whole-body points on each person box, or on one subject whose box the request names (`box=`).
READERS = {"dwpose": run_dwpose, "rtmw": run_rtmw}
# Analyzers that read the subject a `box` names: the pose readers, the quadruped reader and the DINOv3 features.
BOX_KINDS = (*READERS, "superanimal", "dino")
# Analyzers that may be `explicit` (run only when `analyzers=` names them).
EXPLICIT_KINDS = ("rtmw", "dino", "superanimal", "parts", "hands")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class PipelineError(Exception):
    """A pipeline the service cannot accept; the message is a sentence for the app to show."""


class UnknownAnalyzer(Exception):
    """`analyzers=` named an id the active pipeline does not have."""


class BadBox(Exception):
    """`box=` is not a box this picture and pipeline can read; the message is a sentence for the app to show."""


def parse_box(text):
    """The `box` query (`x,y,width,height`, pixels) -> (x, y, w, h) floats, or None when absent."""
    if text is None or text == "":
        return None
    parts = text.split(",")
    try:
        values = [float(v) for v in parts]
    except ValueError:
        values = []
    if len(parts) != 4 or len(values) != 4 or not all(np.isfinite(values)):
        raise BadBox("The box must be four numbers: x,y,width,height in pixels.")
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise BadBox("The box needs a width and a height above zero.")
    return x, y, w, h


def fit_box(box, width: int, height: int):
    """The box cut to the picture; a box wholly outside it is refused."""
    x, y, w, h = box
    x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + w, float(width)), min(y + h, float(height))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise BadBox(f"The box lies outside the {width} x {height} picture.")
    return x1, y1, x2 - x1, y2 - y1


def pipeline_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def check_weights(aid: str, weights, root: Path, suffixes: tuple, what: str) -> None:
    """A model file name must be a string naming an existing file of the right type inside `root`."""
    if not isinstance(weights, str) or not weights.strip():
        raise PipelineError(f"{what} must name a model file.")
    path = (root / weights).resolve()
    if root != path and root not in path.parents:
        raise PipelineError(f"{what} must stay inside the model folder.")
    if path.suffix.lower() not in suffixes:
        raise PipelineError(f"{what} must be a {' or '.join(suffixes)} file.")
    if not path.is_file():
        raise PipelineError(f"{what} was not found ({weights}); the model files are not downloaded yet.")


def validate(spec, models_dir: Path) -> dict:
    """Check a `VisionPipeline` and return a clean copy. Weights must exist under `models_dir` and stay inside it."""
    if not isinstance(spec, dict):
        raise PipelineError("The pipeline must be a JSON object.")
    pid, label, items = spec.get("id"), spec.get("label"), spec.get("analyzers")
    if not isinstance(pid, str) or not pid.strip() or not isinstance(label, str):
        raise PipelineError("The pipeline needs an id and a label.")
    if not isinstance(items, list) or not items:
        raise PipelineError("The pipeline needs at least one analyzer.")
    root = models_dir.resolve()
    clean, seen = [], {}
    for item in items:
        if not isinstance(item, dict):
            raise PipelineError("Every analyzer must be a JSON object.")
        aid, kind, weights = item.get("id"), item.get("kind"), item.get("weights")
        if not isinstance(aid, str) or not ID_RE.match(aid):
            raise PipelineError("Analyzer ids are 1 to 40 letters, digits, dashes or underscores.")
        if aid in seen:
            raise PipelineError(f"The analyzer id '{aid}' is used twice.")
        if kind not in KINDS:
            raise PipelineError(f"Analyzer '{aid}' has an unknown kind '{kind}' (known: {', '.join(KINDS)}).")
        explicit = item.get("explicit", False)
        if kind in EXPLICIT_KINDS and not isinstance(explicit, bool):
            raise PipelineError(f"Analyzer '{aid}' has an explicit that is not true or false.")
        if kind == "dino":
            if "dino" in seen.values():
                raise PipelineError("A pipeline has at most one dino analyzer.")
            check_weights(aid, weights, root, (".onnx",), f"The weights of '{aid}'")
            entry = {"id": aid, "kind": kind, "weights": weights}
            if explicit:
                entry["explicit"] = True
            seen[aid] = kind
            clean.append(entry)
            continue
        conf = item.get("conf")
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not 0 <= conf <= 1:
            raise PipelineError(f"Analyzer '{aid}' needs a conf between 0 and 1.")
        if kind == "face-id":
            entry = {"id": aid, "kind": kind, "conf": float(conf)}
            for field in ("detector", "recognizer"):
                entry[field] = item.get(field)
                check_weights(aid, entry[field], root, (".onnx",), f"The {field} of '{aid}'")
            seen[aid] = kind
            clean.append(entry)
            continue
        check_weights(aid, weights, root, (".onnx",) if kind in READERS else (".pt", ".onnx"), f"The weights of '{aid}'")
        entry = {"id": aid, "kind": kind, "weights": weights, "conf": float(conf)}
        if kind == "superanimal":
            detector = item.get("detector")
            if detector is not None:
                check_weights(aid, detector, root, (".pt", ".onnx"), f"The detector of '{aid}'")
                entry["detector"] = detector
            if explicit:
                entry["explicit"] = True
        elif kind in READERS:
            on = item.get("on")
            if (kind == "dwpose" or on is not None) and seen.get(on) != "yolo-pose":
                raise PipelineError(f"Analyzer '{aid}' reads the people of '{on}', which must be an earlier yolo-pose analyzer.")
            if on is not None:
                entry["on"] = on
            if kind == "rtmw" and explicit:
                entry["explicit"] = True
        else:
            size = item.get("imgsz")
            if not isinstance(size, int) or isinstance(size, bool) or not 64 <= size <= 2048 or size % 32:
                raise PipelineError(f"Analyzer '{aid}' needs an imgsz that is a multiple of 32 between 64 and 2048.")
            entry["imgsz"] = size
            if kind in RAW_KINDS and explicit:
                entry["explicit"] = True
        seen[aid] = kind
        clean.append(entry)
    return {"id": pid, "label": label, "analyzers": clean}


def parse_names(text) -> dict:
    """The `names` metadata of an ultralytics ONNX file (a Python dict string) -> {id: name}."""
    try:
        return {int(k): str(v) for k, v in ast.literal_eval(text).items()}
    except (ValueError, SyntaxError, AttributeError, TypeError):
        return {}


def iou(a, b) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_people(people: list, objects: list, minimum: float = 0.5) -> list:
    """For each person (best first) the id of the unused 'person' object with the best IoU >= minimum, else None."""
    used, out = set(), []
    for p in people:
        best, best_iou = None, minimum
        for o in objects:
            if o["label"] != "person" or o["id"] in used:
                continue
            v = iou(p["box"], o["box"])
            if v >= best_iou:
                best, best_iou = o["id"], v
        if best is not None:
            used.add(best)
        out.append(best)
    return out


class Engine:
    """Owns the active pipeline and its loaded models. `loader`, `converter` (YOLO) and `dlc_converter` (SuperAnimal:
    weights, role, cache -> ONNX path) are seams for tests."""

    def __init__(self, models_dir, cache_dir, cpu: dict, device: dict, loader=None, converter=None, dlc_converter=None):
        self.models_dir, self.cache_dir = Path(models_dir), Path(cache_dir)
        self.cpu, self.device = cpu, device
        self.loader = loader or (lambda path: dev.load_model(path, self.device, self.cpu["threads"]))
        self.converter = converter or convert.ensure_onnx
        self.dlc_converter = dlc_converter or convert.ensure_dlc_onnx
        self.lock = threading.RLock()
        self.prepare_lock = threading.Lock()
        self.generation = 0
        self.state, self.spec, self.hash = "idle", None, None
        self.detail, self.progress, self.error = None, None, None
        self.models, self.loaded = [], {}

    # -- status ---------------------------------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def status(self, queue: int = 0) -> dict:
        with self.lock:
            return {
                "ok": self.state != "failed", "version": API_VERSION, "state": self.state,
                "pipeline": {"id": self.spec["id"], "label": self.spec["label"], "hash": self.hash} if self.spec else None,
                "detail": self.detail, "progress": self.progress, "device": dict(self.device),
                "cpu": {k: v for k, v in self.cpu.items()}, "models": list(self.models), "queue": queue, "error": self.error,
            }

    def _set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)

    # -- preparing --------------------------------------------------------------------------------------------------
    def submit(self, spec, wait: bool = False) -> None:
        """Validate and start preparing in a background thread. The same pipeline while ready or preparing is a no-op."""
        clean = validate(spec, self.models_dir)
        h = pipeline_hash(clean)
        with self.lock:
            if h == self.hash and self.state in ("ready", "preparing"):
                return
            self.generation += 1
            gen = self.generation
            self.state, self.spec, self.hash = "preparing", clean, h
            self.detail, self.error, self.models, self.loaded = "Waiting to start", None, [], {}
            self.progress = {"done": 0, "total": len(clean["analyzers"])}
        self._persist(clean)
        t = threading.Thread(target=self._prepare, args=(clean, gen), name="vision-prepare", daemon=True)
        t.start()
        if wait:
            t.join()

    def resume(self) -> None:
        """Prepare the pipeline saved by the last run, if any (an invalid or stale one is ignored)."""
        try:
            spec = json.loads((self.cache_dir / "pipeline.json").read_text())
            self.submit(spec)
        except (OSError, ValueError, PipelineError) as e:
            if not isinstance(e, OSError):
                print(f"vision: saved pipeline ignored: {e}", flush=True)

    def _persist(self, spec: dict) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            part = self.cache_dir / "pipeline.json.part"
            part.write_text(json.dumps(spec))
            os.replace(part, self.cache_dir / "pipeline.json")
        except OSError as e:
            print(f"vision: could not save the pipeline: {e}", flush=True)

    def _current(self, gen: int) -> bool:
        return gen == self.generation

    def _prepare(self, spec: dict, gen: int) -> None:
        with self.prepare_lock:
            if not self._current(gen):
                return
            try:
                if not self.cpu["capable"] and self.device["kind"] == "cpu":
                    raise RuntimeError("This CPU lacks AVX2 and FMA, which the vision models need to run on the CPU.")
                items, total = spec["analyzers"], len(spec["analyzers"])
                loaded, models = {}, []
                for i, a in enumerate(items):
                    if not self._current(gen):
                        return
                    self._set(progress={"done": i, "total": total})
                    if a["kind"] == "face-id":
                        pair = []
                        for field, shape in (("detector", [1, 3, DET_SIZE, DET_SIZE]), ("recognizer", [1, 3, REC_SIZE, REC_SIZE])):
                            name = Path(a[field]).name
                            self._set(detail=f"Loading {name}")
                            t0 = time.perf_counter()
                            model = self.loader(self.models_dir / a[field])
                            self._set(detail=f"Warming up {name}")
                            model.run(np.zeros(shape, np.float32))  # the detector's input is dynamic: warm it at its working size
                            pair.append(model)
                            path = self.models_dir / a[field]
                            models.append({"analyzer": a["id"], "weights": a[field], "onnx": str(path), "bytes": path.stat().st_size if path.exists() else 0,
                                           "loadMs": round((time.perf_counter() - t0) * 1000)})
                        loaded[a["id"]] = (a, tuple(pair), {})
                        continue
                    if a["kind"] in ("dino", "superanimal"):
                        parts = [("weights", "pose", [1, 3, quadruped.SIZE, quadruped.SIZE])] if a["kind"] == "superanimal" \
                            else [("weights", None, [1, 3, dino.SIZE, dino.SIZE])]
                        if a.get("detector"):
                            parts.append(("detector", "detector", [1, 3, quadruped.DET_SIZE, quadruped.DET_SIZE]))
                        nets = []
                        for field, role, shape in parts:
                            path = self.models_dir / a[field]
                            name = path.name
                            if role and path.suffix.lower() == ".pt":
                                self._set(detail=f"Converting {name} to ONNX")
                            onnx = self.dlc_converter(path, role, self.cache_dir) if role else path
                            self._set(detail=f"Loading {name}")
                            t0 = time.perf_counter()
                            model = self.loader(onnx)
                            self._set(detail=f"Warming up {name}")
                            model.run(np.zeros(shape, np.float32))  # DINOv3's input is dynamic: warm it at its working size
                            nets.append(model)
                            models.append({"analyzer": a["id"], "weights": a[field], "onnx": str(onnx),
                                           "bytes": Path(onnx).stat().st_size if Path(onnx).exists() else 0,
                                           "loadMs": round((time.perf_counter() - t0) * 1000)})
                        model = nets[0] if a["kind"] == "dino" else (nets[0], nets[1] if len(nets) > 1 else None)
                        loaded[a["id"]] = (a, model, {})
                        continue
                    path = self.models_dir / a["weights"]
                    name = Path(a["weights"]).name
                    if path.suffix.lower() == ".pt":
                        self._set(detail=f"Converting {name} to ONNX ({a['imgsz']} px)")
                    onnx, names = self.converter(path, a.get("imgsz", 0), self.cache_dir)
                    self._set(detail=f"Loading {name}")
                    t0 = time.perf_counter()
                    model = self.loader(onnx)
                    self._set(detail=f"Warming up {name}")
                    if a["kind"] in RAW_KINDS:  # NudeNet's input is dynamic: warm it at its working size, not 1 x 1
                        size = model_size(model, a)
                        model.run(np.zeros([1, 3, size, size], np.float32))
                    else:
                        dev.warm_up(model)
                    names = names or parse_names(model.meta.get("names"))
                    if a["kind"] == "yolo-pose" and not names:
                        names = {0: "person"}
                    if a["kind"] == "parts" and not names:
                        names = dict(enumerate(NUDENET))
                    if a["kind"] == "hands":
                        names = dict(HAND_SIDES)
                    loaded[a["id"]] = (a, model, names)
                    models.append({"analyzer": a["id"], "weights": a["weights"], "onnx": str(onnx),
                                   "bytes": Path(onnx).stat().st_size if Path(onnx).exists() else 0,
                                   "loadMs": round((time.perf_counter() - t0) * 1000)})
                with self.lock:
                    if not self._current(gen):
                        return
                    self.loaded, self.models = loaded, models
                    self.state, self.detail, self.error = "ready", None, None
                    self.progress = {"done": total, "total": total}
            except Exception as e:
                traceback.print_exc()
                with self.lock:
                    if self._current(gen):
                        self.state, self.detail, self.progress = "failed", None, None
                        self.error = failure_sentence(e)

    # -- analysing --------------------------------------------------------------------------------------------------
    def analyze(self, rgb, selected=None, polygons: bool = True, box=None, tta=()) -> dict:
        """Run the analyzers in order on an RGB picture -> a `VisionResult` dict (see contracts/api.ts). Without `selected`
        an `explicit` analyzer does not run. A `box` (x, y, w, h) stands in for the person detector: each pose reader reads
        the one subject inside it and the yolo-pose analyzers do not run; `superanimal` reads it instead of its detector's
        animals and `dino` describes it instead of the whole picture. `tta` (augmentation ids, tta.py) reads every pose
        reader's subjects (and `superanimal`'s animals) again under each augmentation: each gains its `augmentations`."""
        with self.lock:
            if not self.ready:
                raise PipelineError("The vision pipeline is not ready.")
            spec, loaded = self.spec, dict(self.loaded)
        analyzers = spec["analyzers"]
        if selected is not None:
            known = {a["id"] for a in analyzers}
            unknown = [s for s in selected if s not in known]
            if unknown:
                raise UnknownAnalyzer(f"Unknown analyzer '{unknown[0]}'; this pipeline has: {', '.join(sorted(known))}.")
            need = set(selected)
            for a in reversed(analyzers):  # an analyzer that reads people brings its pose analyzer along
                if a["id"] in need and a.get("on") and box is None:
                    need.add(a["on"])
            analyzers = [a for a in analyzers if a["id"] in need]
        else:
            analyzers = [a for a in analyzers if not a.get("explicit")]
        h, w = rgb.shape[:2]
        if box is not None:
            analyzers = [a for a in analyzers if a["kind"] != "yolo-pose"]  # the box is the person detector
            if not any(a["kind"] in BOX_KINDS for a in analyzers):
                raise BadBox("A box needs a pose analyzer (rtmw, dwpose or superanimal) or dino to read it.")
            box = fit_box(box, w, h)
        t_all = time.perf_counter()
        timings, objects, found, whole, augs, faces, subjects = {}, [], {}, {}, {}, [], []
        parts, sides = [], []
        features, animals = None, []
        # Run detectors (including face-id) before dependent whole-body readers so close-up portraits
        # where yolo-pose misses can promote unmatched person detections or SCRFD face boxes into DWPose/RTMW.
        ordered = [a for a in analyzers if not (a["kind"] in READERS and a.get("on") and box is None)] + \
                  [a for a in analyzers if a["kind"] in READERS and a.get("on") and box is None]
        for a in ordered:
            _, model, names = loaded[a["id"]]
            t0 = time.perf_counter()
            if a["kind"] == "dino":
                features = dino.run_dino(model, rgb, box)
            elif a["kind"] == "superanimal":
                pose, detector = model
                if box is not None:
                    boxes = [box]
                elif detector is not None:
                    boxes = [b for b, _ in quadruped.detect_animals(detector, rgb)]
                else:
                    boxes = [(0.0, 0.0, float(w), float(h))]
                reads = quadruped.run_superanimal(pose, rgb, boxes)
                more = quadruped.read_augmented(pose, rgb, boxes, tta) if tta else [None] * len(boxes)
                for b, read, extra in zip(boxes, reads, more):
                    item = quadruped.animal(b, read, a["id"])
                    if extra is not None:
                        item["augmentations"] = extra
                    animals.append(item)
            elif a["kind"] in ("yolo-seg", "yolo-detect"):
                objects += detect_objects(model, rgb, model_size(model, a), a["conf"], names, a["kind"] == "yolo-seg", polygons)
            elif a["kind"] == "yolo-pose":
                found[a["id"]] = detect_people(model, rgb, model_size(model, a), a["conf"])
            elif a["kind"] == "face-id":
                faces += run_face_id(*model, rgb, a["conf"])
            elif a["kind"] == "parts":
                parts += detect_raw(model, rgb, model_size(model, a), a["conf"], names, RAW_KINDS["parts"], "body parts")
            elif a["kind"] == "hands":
                sides += detect_raw(model, rgb, model_size(model, a), a["conf"], names, RAW_KINDS["hands"], "hands")
            elif box is not None or not a.get("on"):  # one subject: the named box, else the whole picture
                subject = box if box is not None else (0.0, 0.0, float(w), float(h))
                read = READERS[a["kind"]](model, rgb, [subject], a["conf"], body=True)[0]
                x, y, bw, bh = subject
                subject_read = {"score": read["score"], "box": (x, y, x + bw, y + bh), "body": read["body"], "whole": read,
                                "analyzer": a["id"]}
                if tta:
                    subject_read["augmentations"] = read_augmented(READERS[a["kind"]], model, rgb, [subject], tta)[0]
                subjects.append(subject_read)
            else:
                base = list(found.get(a["on"], []))
                promoted = promote_closeup_people(base, objects, faces, w, h)
                found[a["on"]] = promoted
                people = promoted[:MAX_PEOPLE]
                boxes = [(p["box"][0], p["box"][1], p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) for p in people]
                need_body = any(p.get("_need_body") for p in people)
                reads_here = READERS[a["kind"]](model, rgb, boxes, a["conf"], body=need_body)
                for p, read in zip(people, reads_here):
                    if p.get("_need_body"):
                        p["body"] = read["body"]
                whole[a["on"]] = reads_here
                if tta:
                    augs[a["on"]] = read_augmented(READERS[a["kind"]], model, rgb, boxes, tta)
            timings[a["id"]] = r1((time.perf_counter() - t0) * 1000)
        pose_id = next((a["id"] for a in analyzers if a["kind"] == "yolo-pose"), None)
        reads = whole.get(pose_id, [])
        detected = [dict(p, whole=reads[i] if i < len(reads) else None) for i, p in enumerate(found.get(pose_id, []))]
        for i, p in enumerate(detected[:len(augs.get(pose_id, []))]):
            p["augmentations"] = augs[pose_id][i]
        result = assemble(w, h, spec["id"], self.device["kind"], objects, detected, subjects)
        result["faces"] = sorted(faces, key=lambda f: -(f["box"]["width"] * f["box"]["height"]))
        if any(a["kind"] == "superanimal" for a in analyzers):
            result["animals"] = [{"id": i, **item} for i, item in enumerate(animals, 1)]
        if features is not None:
            result["features"] = features
        if any(a["kind"] == "parts" for a in analyzers):
            result["parts"] = as_result(parts)
        if any(a["kind"] == "hands" for a in analyzers):
            result["handSides"] = [{**row, "side": row["label"]} for row in as_result(sides)]
        result["timings"] = {"totalMs": r1((time.perf_counter() - t_all) * 1000), "byAnalyzer": timings}
        return result


def promote_closeup_people(people: list, objects: list, faces: list, width: int, height: int,
                           min_seg_score: float = 0.35, overlap_iou: float = 0.3) -> list:
    """Promote unmatched `person` object boxes (and, if still empty, expanded SCRFD face boxes) when yolo-pose
    misses close-up head-and-shoulders portraits. Promoted entries carry `_need_body: True` so the whole-body
    pose reader supplies their 17 body points along with face, hands and feet."""
    out = list(people)
    existing = [p["box"] for p in out]
    for obj in sorted(objects, key=lambda o: -o["score"]):
        if obj.get("label") != "person" or obj.get("score", 0.0) < min_seg_score:
            continue
        box = obj["box"]
        if any(iou(box, b) >= overlap_iou for b in existing):
            continue
        out.append({"score": float(obj["score"]), "box": box, "body": [], "_need_body": True})
        existing.append(box)
    if not out and faces:
        for face in sorted(faces, key=lambda f: -(f["box"]["width"] * f["box"]["height"])):
            fb = face["box"]
            fx, fy, fw, fh = float(fb["x"]), float(fb["y"]), float(fb["width"]), float(fb["height"])
            x1 = max(0.0, fx - 0.85 * fw)
            y1 = max(0.0, fy - 0.65 * fh)
            x2 = min(float(width), fx + fw + 0.85 * fw)
            y2 = min(float(height), fy + fh + 1.6 * fh)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                out.append({"score": float(face.get("score", 0.5)), "box": (x1, y1, x2, y2), "body": [], "_need_body": True})
    return out


def model_size(model, analyzer) -> int:
    """The square input size: the ONNX file's own when it is fixed, else the analyzer's imgsz."""
    s = model.input_shape[2] if len(model.input_shape) == 4 else None
    return int(s) if s else int(analyzer["imgsz"])


def failure_sentence(e: Exception) -> str:
    """A plain sentence for the status. Known failures keep their own words."""
    msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
    if isinstance(e, (PipelineError, RuntimeError, ValueError)) and msg:
        return msg
    if isinstance(e, MemoryError):
        return "The service ran out of memory while loading the models."
    return f"The models could not be prepared ({e.__class__.__name__}{': ' + msg if msg else ''})."


def assemble(width, height, pipeline_id, device_kind, raw_objects, raw_people, subjects=()) -> dict:
    """Numbers to the contract's `VisionResult`: ids from 1 in score order, people with their whole-body parts (`whole`),
    rounding. `subjects` (a pose reader's read of one known box, its body already keypoints) follow in pipeline order."""
    raw_objects = sorted(raw_objects, key=lambda o: -o["score"])
    objects = []
    for i, o in enumerate(raw_objects, 1):
        objects.append({"id": i, "label": o["label"], "classId": o["classId"], "score": r3(o["score"]),
                        "box": box_dict(*o["box"]), "area": o["area"], "polygon": o["polygon"], "_box": o["box"]})
    raw_people = sorted(raw_people, key=lambda p: -p["score"]) + list(subjects)
    links = match_people([{"box": p["box"]} for p in raw_people], [{"id": o["id"], "label": o["label"], "box": o["_box"]} for o in objects])
    people = []
    for i, (p, link) in enumerate(zip(raw_people, links), 1):
        extra = p.get("whole")
        body = p["body"] if "body" in p else [keypoint(n, x, y, s) for n, (x, y, s) in zip(COCO17, p["points"])]
        person = {"id": i, "score": r3(p["score"]), "box": box_dict(*p["box"]), "object": link, "body": body,
                  "face": extra["face"] if extra else None, "hands": extra["hands"] if extra else [],
                  "feet": extra["feet"] if extra else []}
        if "analyzer" in p:
            person["analyzer"] = p["analyzer"]
        if "augmentations" in p:
            person["augmentations"] = p["augmentations"]
        people.append(person)
    counts = {}
    for o in objects:
        counts[o["label"]] = counts.get(o["label"], 0) + 1
        del o["_box"]
    if people:
        counts["person"] = max(counts.get("person", 0), len(people))
    return {"version": API_VERSION, "image": {"width": width, "height": height}, "pipeline": pipeline_id,
            "device": device_kind, "objects": objects, "people": people,
            "summary": {"people": len(people), "objects": counts}}
