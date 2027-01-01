"""HTTP routes of the merge cache, on ComfyUI's own server (also reachable under /api)."""

from aiohttp import web
from server import PromptServer

from .merging.analysis import RESULTS
from .merging.cache import CACHE

routes = PromptServer.instance.routes


@routes.get("/aistudio/merge/cache")
async def merge_cache(request):
    return web.json_response(CACHE.stats())


@routes.post("/aistudio/merge/drop")
async def merge_drop(request):
    try:
        body = await request.json()
    except ValueError:
        return web.json_response({"error": "The body must be JSON."}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "The body must be a JSON object."}, status=400)
    keys = body.get("keys") if isinstance(body.get("keys"), list) else None
    tags = body.get("tags") if isinstance(body.get("tags"), list) else None
    dropped, freed = CACHE.drop(keys=keys, tags=tags, everything=body.get("all") is True)
    # ComfyUI unloads its models and resets its caches on its next idle moment
    PromptServer.instance.prompt_queue.set_flag("free_memory", True)
    return web.json_response({"dropped": dropped, "freed": freed})


@routes.get("/aistudio/merge/report/{key}")
async def merge_report(request):
    report = CACHE.report(request.match_info["key"])
    if report is None:
        return web.json_response({"error": "No report for that key."}, status=404)
    return web.json_response(report)


@routes.get("/aistudio/merge/analysis/{key}")
async def merge_analysis(request):
    result = RESULTS.get(request.match_info["key"])
    if result is None:
        return web.json_response({"error": "No analysis for that key."}, status=404)
    return web.json_response(result)
