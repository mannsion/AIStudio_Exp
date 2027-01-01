"""Explicit tool discovery and dispatch; public requests cannot execute code. Handlers import their modules (and with them
bpy) only when they run, in a pool worker: the supervisor builds the same registry for the names and parameter schemas and
never imports bpy."""

import importlib
import importlib.util

from .validation import validate


def _operation(module, name):
    """A built-in tool's handler, imported from server.operations.<module> on its first call."""
    def handler(context, arguments):
        return getattr(importlib.import_module(f"server.operations.{module}"), name)(context, arguments)
    handler.__name__ = name
    return handler


inspect_asset = _operation("inspection", "inspect_asset")
import_asset = _operation("assets", "import_asset")
export_asset = _operation("assets", "export_asset")
render_preview = _operation("preview", "render_preview")


PATH = {"type": "string", "minLength": 1, "maxLength": 4096}


def parameters(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def build_registry():
    tools = {
        "inspect_asset": {
            "handler": inspect_asset,
            "description": "Inspect GLB or Blender source topology, materials, bones, weights and shape-key inventory.",
            "parameters": parameters({"input_path": PATH}, ["input_path"]),
        },
        "import_asset": {
            "handler": import_asset,
            "description": "Import an asset and atomically save a separate Blender scene.",
            "parameters": parameters({"input_path": PATH, "output_path": PATH}, ["input_path", "output_path"]),
        },
        "export_asset": {
            "handler": export_asset,
            "description": "Convert a GLB or Blender scene to a separate GLB or Blender file, preserving skinning and morphs.",
            "parameters": parameters({"input_path": PATH, "output_path": PATH}, ["input_path", "output_path"]),
        },
        "render_preview": {
            "handler": render_preview,
            "description": "Render a deterministic studio PNG preview of an imported asset.",
            "parameters": parameters({
                "input_path": PATH,
                "output_path": PATH,
                "width": {"type": "integer", "minimum": 64, "maximum": 4096},
                "height": {"type": "integer", "minimum": 64, "maximum": 4096},
                "samples": {"type": "integer", "minimum": 1, "maximum": 1024},
                "yaw_degrees": {"type": "number", "minimum": -360, "maximum": 360},
                "transparent": {"type": "boolean"},
            }, ["input_path", "output_path"]),
        },
    }
    if importlib.util.find_spec("pipeline") is not None and importlib.util.find_spec("pipeline.tools") is not None:
        extension = importlib.import_module("pipeline.tools")
        for name, definition in extension.TOOLS.items():
            if name in tools:
                raise ValueError(f"Duplicate tool registration: {name}")
            if not callable(definition.get("handler")) or not isinstance(definition.get("parameters"), dict):
                raise ValueError(f"Invalid tool registration: {name}")
            tools[name] = definition
    return ToolRegistry(tools)


class ToolRegistry:
    def __init__(self, tools):
        self._tools = tools

    def describe(self):
        return [{"name": name, "description": definition["description"], "parameters": definition["parameters"]} for name, definition in self._tools.items()]

    def validate(self, tool, arguments):
        if tool not in self._tools:
            raise ValueError(f"Unknown tool: {tool}")
        validate(arguments, self._tools[tool]["parameters"])

    def run(self, tool, context, arguments):
        return self._tools[tool]["handler"](context, arguments)

