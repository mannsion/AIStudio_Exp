"""HTTP surface (contracts/api.ts): /health, /status, PUT /pipeline, POST /analyze (`tta=`: tta.py). One analysis at a time, a bounded queue,
every error body a `VisionError`."""
import asyncio
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import cpu as cpu_info, device as dev
from .images import ImageError, decode
from .pipeline import BadBox, Engine, PipelineError, UnknownAnalyzer, parse_box
from .tta import BadTta, parse_tta

PICTURE_TYPES = ("image/png", "image/jpeg", "image/webp", "application/octet-stream", "")


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v.strip().isdigit() else default


def error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"ok": False, "error": {"code": code, "message": message}}, status_code=status, headers=headers)


def build_engine() -> Engine:
    """The engine for this machine: its CPU, and the device `VISION_GPU` asks for (CUDA only when the build has it)."""
    cpu = cpu_info.detect()
    device = dev.select_device(os.environ.get("VISION_GPU", "").strip(), cpu["model"], dev.available_providers())
    return Engine(os.environ.get("VISION_MODELS", "/models"), os.environ.get("VISION_CACHE", "/cache"), cpu, device)


def create_app(engine: Engine | None = None) -> Starlette:
    max_bytes = env_int("VISION_MAX_BYTES", 67108864)
    max_queue = env_int("VISION_QUEUE", 8)
    state = {"inflight": 0}
    gate = asyncio.Semaphore(1)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-analyze")

    def get_engine() -> Engine:
        return app.state.engine

    async def health(request: Request):
        return JSONResponse({"ok": True})

    async def status(request: Request):
        return JSONResponse(get_engine().status(max(0, state["inflight"] - 1)))

    async def put_pipeline(request: Request):
        if int(request.headers.get("content-length") or 0) > 1 << 20:
            return error(413, "too_large", "The pipeline is larger than 1 MB.")
        try:
            spec = await request.json()
        except Exception:
            return error(400, "bad_pipeline", "The body must be a pipeline as JSON.")
        eng = get_engine()
        try:
            eng.submit(spec)
        except PipelineError as e:
            return error(400, "bad_pipeline", str(e))
        return JSONResponse(eng.status(max(0, state["inflight"] - 1)), status_code=202)

    async def read_body(request: Request) -> bytes:
        """The picture's bytes: the raw body or the multipart `file` field, never more than `max_bytes`."""
        too_big = ImageError(413, "too_large", f"The picture is larger than {max_bytes // (1 << 20)} MB.")
        if int(request.headers.get("content-length") or 0) > max_bytes + (1 << 16):
            raise too_big
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype.startswith("multipart/"):
            form = await request.form(max_files=1, max_fields=8)
            upload = form.get("file")
            if upload is None or isinstance(upload, str):
                raise ImageError(415, "not_a_picture", "The form needs a picture in its 'file' field.")
            data = await upload.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise too_big
            return data
        if ctype not in PICTURE_TYPES:
            raise ImageError(415, "not_a_picture", f"Content-Type '{ctype}' is not a picture; send image/png, image/jpeg or image/webp.")
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > max_bytes:
                raise too_big
        return bytes(buf)

    async def analyze(request: Request):
        eng = get_engine()
        if not eng.ready:
            msg = eng.error or "The vision pipeline is not ready yet; try again in a moment."
            return error(503, "not_ready", msg, {"Retry-After": "2"})
        if state["inflight"] >= max_queue + 1:
            return error(503, "busy", "The vision service is busy; try again in a moment.", {"Retry-After": "2"})
        selected = [s for s in request.query_params.get("analyzers", "").split(",") if s] or None
        polygons = request.query_params.get("polygons", "true").lower() not in ("false", "0", "no")
        try:
            box = parse_box(request.query_params.get("box"))
        except BadBox as e:
            return error(400, "bad_box", str(e))
        try:
            tta = parse_tta(request.query_params.get("tta"))
        except BadTta as e:
            return error(400, "bad_tta", str(e))
        state["inflight"] += 1
        try:
            data = await read_body(request)
            async with gate:
                t0 = time.perf_counter()
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(pool, lambda: run(eng, data, selected, polygons, box, tta))
            result["_ms"] = round((time.perf_counter() - t0) * 1000)
            print(f"vision: {result['image']['width']}x{result['image']['height']} people={len(result['people'])} "
                  f"objects={len(result['objects'])} {result.pop('_ms')} ms", flush=True)
            return JSONResponse(result)
        except ImageError as e:
            return error(e.status, e.code, e.message)
        except UnknownAnalyzer as e:
            return error(400, "unknown_analyzer", str(e))
        except BadBox as e:
            return error(400, "bad_box", str(e))
        except PipelineError as e:
            return error(503, "not_ready", str(e), {"Retry-After": "2"})
        except Exception as e:
            traceback.print_exc()
            return error(500, "analysis_failed", f"The picture could not be analysed ({e.__class__.__name__}).")
        finally:
            state["inflight"] -= 1

    @asynccontextmanager
    async def lifespan(_app):
        if engine is None:
            _app.state.engine = build_engine()
        _app.state.engine.resume()
        yield
        pool.shutdown(wait=False, cancel_futures=True)

    app = Starlette(routes=[Route("/health", health), Route("/status", status),
                            Route("/pipeline", put_pipeline, methods=["PUT"]),
                            Route("/analyze", analyze, methods=["POST"])], lifespan=lifespan)
    app.state.engine = engine
    return app


def run(eng: Engine, data: bytes, selected, polygons: bool, box=None, tta=()) -> dict:
    """Decode and analyse on the worker thread."""
    return eng.analyze(decode(data), selected, polygons, box, tta)


app = create_app()
