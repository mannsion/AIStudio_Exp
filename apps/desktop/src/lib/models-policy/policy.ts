import { nsfwByTerms } from '../../../../../infrastructure/weightroom/packages/core/src/nsfw'

/**
 * The one authority for whether an image model (checkpoint, LoRA or VAE) may be used by a
 * workspace: allowed when the workspace's NSFW setting (`workspace/settings` `nsfw`) is on, or
 * weightroom does not flag the model NSFW. Image models only — chat/LLM models are never gated
 * by this. The server reads the setting (src/server/models-policy/policy.ts); this stays pure so
 * both server and client code resolve the same rule against a model's `nsfw` flag.
 */
export function allowedModel(nsfwAllowed: boolean, model: { nsfw: boolean }): boolean {
  return nsfwAllowed || !model.nsfw
}

/**
 * Whether a model Weightroom knows only from its source is NSFW (a search hit, a store page, a catalog row, a digest, a note):
 * the source flags it, or its name, version name or tags carry an explicit term. It is Weightroom's own rule for the models it
 * holds (core/src/nsfw.ts `effectiveNsfw`), which a source's raw flag misses (Civitai marks some explicit LoRAs safe).
 */
export function sourceNsfw(model: { nsfw?: boolean | null; name?: string; version?: string; tags?: readonly string[] }): boolean {
  return Boolean(model.nsfw) || nsfwByTerms(model.name, model.version, model.tags)
}

/** Invalid reason shown when a saved model/LoRA/VAE choice is no longer allowed by the NSFW setting. */
export const HIDDEN_BY_NSFW_REASON = 'Hidden by the NSFW setting'

/**
 * Weightroom is one shared library across every open workspace, so its own NSFW setting (pushed through
 * `weightroomConfiguration`, src/lib/engines/weightroom.ts) cannot be narrower than any of them: the
 * ceiling is allowed as soon as one currently open workspace allows NSFW. Per-workspace narrowing
 * (which models a given workspace's agent/UI actually shows) stays on `allowedModel` above, unaffected
 * by this ceiling.
 */
export function nsfwCeiling(openWorkspaces: Iterable<{ nsfw?: boolean }>): boolean {
  for (const workspace of openWorkspaces) if (workspace.nsfw) return true
  return false
}
