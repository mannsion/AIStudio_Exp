"""Meta's Sapiens2 for AIStudio's 3D Humans: surface normals of a person (OpenGL camera space, at the picture's size) and
body-part labels with the person mask, on transformers' own Sapiens2 classes and the checkpoints Weightroom fetches
(stages sapiens2 and sapiens2-5b)."""

from comfy_api.latest import ComfyExtension

from .nodes.load import AIStudioSapiens2Load
from .nodes.normal import AIStudioSapiens2Normal
from .nodes.parts import AIStudioSapiens2Parts


class Sapiens2Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            AIStudioSapiens2Load,
            AIStudioSapiens2Normal,
            AIStudioSapiens2Parts,
        ]


async def comfy_entrypoint():
    return Sapiens2Extension()
