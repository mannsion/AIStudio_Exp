from .nodes.rigging import AIStudioSkinTokensLoader, AIStudioSkinTokensRig

NODE_CLASS_MAPPINGS = {
    "AIStudioSkinTokensLoader": AIStudioSkinTokensLoader,
    "AIStudioSkinTokensRig": AIStudioSkinTokensRig,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioSkinTokensLoader": "SkinTokens — Offline Model",
    "AIStudioSkinTokensRig": "SkinTokens — Preserve Surface and Save Character",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
