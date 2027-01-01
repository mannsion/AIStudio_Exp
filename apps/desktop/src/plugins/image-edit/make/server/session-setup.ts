import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ImageModelCatalog } from '~/lib/image-inference/catalog'
import { type ActiveImageInference, type ImageChoiceProblem, type ImageInferenceConfig, generationSizes, resolveImageSize } from '~/lib/image-inference/config'
import type { AppPolicies } from '~/lib/policies/schema'
import { SETUP_BUILT_IN, type SetupLevel } from '~/lib/picture-setup'
import { engineOf, inferenceConfigOf, scopeRules, scopeSetup, setupLevelOf } from '~/plugins/image-edit/make/domain/scopes'
import type { ResolvedScopeConfig, ScopeKey, ScopeView } from '~/plugins/image-edit/make/contracts/types'
import type { ImageSessionStore } from '~/plugins/image-edit/make/server/session-store'
import { cachedSessionInference } from '~/plugins/image-edit/make/server/setup-cache'
import type { AgentServices } from '~/server/agents/services'

/**
 * Image setup of image sessions, on the server: a session's effective setup (the workspace's presets for its engine, its
 * folders and its own, domain/scopes.ts) resolved into the engine its images are made with. The engine is the setup's own
 * (any image engine); no model installed for an engine that needs one makes the engine invalid (`invalid`), so a run is
 * refused instead of drifting. Shared by the session's runs, the image agent's turns and the gallery's size.
 */

/** What setup needs from the app: an engine's catalog, and the engine a configured choice resolves to. */
export type SetupDeps = {
  catalog?(engine: string): Promise<ImageModelCatalog>
  resolve(config: ImageInferenceConfig, docs: Pick<AgentDocs, 'prompting' | 'policies'>): Promise<ActiveImageInference>
  /** The workspace's store id: with it, a session's resolved engine is kept in RAM until an event forgets it (setup-cache.ts); without (tests' deps) every call resolves. */
  cacheKey?: string
}

/** The setup dependencies the agent services provide, or null when they lack the resolver. */
export function setupDepsOf(services: AgentServices): SetupDeps | null {
  const resolve = services.resolveImageInference
  if (!resolve) return null
  return { catalog: services.imageCatalog, resolve: (config, docs) => resolve(config, docs), cacheKey: services.workspace?.() || undefined }
}

/** The app's own setup dependencies, loaded on use so this module stays light to import. */
export const defaultSetupDeps: SetupDeps = {
  catalog: async (engine) => (await import('~/server/image-inference/catalog')).imageModelCatalog(engine),
  resolve: async (config, docs) => (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs),
}

/** The app's setup dependencies for the open workspace: its sessions' engines are kept in RAM. */
export async function appSetupDeps(): Promise<SetupDeps> {
  const { activeWorkspace } = await import('~/server/workspaces/session')
  return { ...defaultSetupDeps, cacheKey: activeWorkspace()?.storeId }
}

/**
 * The workspace's picture levels (`workspacePictureLevels`): for every engine and, with an engine, that engine's own: the
 * setup every picture the workspace makes inherits, above the folders. Empty when no workspace is open.
 */
export async function workspaceLevelsOf(engine: string | null): Promise<SetupLevel[]> {
  return (await import('~/server/picture-setup/workspace')).workspacePictureLevels(engine)
}

/**
 * A scope's setup and rules as people read them: labels are a folder's name or a session's name. `options.engine` asks for the
 * setup as it resolves on that engine (nothing is saved).
 */
export async function scopeView(store: ImageSessionStore, scope: ScopeKey, options: { engine?: string } = {}): Promise<ScopeView> {
  const levels = await store.scopeLevels(scope)
  const all = await workspaceLevelsOf(null)
  const inheritedEngine = engineOf([...all, ...levels.above.map(setupLevelOf)], SETUP_BUILT_IN.engine)
  const engine = options.engine ?? levels.own.config.engine ?? inheritedEngine
  const workspace = await workspaceLevelsOf(engine)
  return {
    scope: { ...scope, label: levels.label },
    setup: scopeSetup({ above: levels.above, own: levels.own.config, workspace, inheritedEngine, engine: options.engine }),
    rules: scopeRules(levels.above, levels.own.rules, levels.own.hidden),
    levels: levels.above.map(setupLevelOf),
  }
}

/**
 * The image engine a session's runs use: its effective setup (on `engine`, else the session's own) resolved with the model it
 * runs (an empty model is the engine's default, else its first installed one), and the problem that makes it refused: no
 * model installed when the engine needs one. A generation-edit (edits run the generation's model) carries it too.
 */
async function inferenceOn(store: ImageSessionStore, sessionId: string, engine: string | undefined, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: SetupDeps, override: Partial<ResolvedScopeConfig>): Promise<ActiveImageInference> {
  const session = await store.get(sessionId)
  if (!session) throw new Error('This image session no longer exists.')
  const { setup } = await scopeView(store, { kind: 'session', id: sessionId }, { engine })
  const effective = { ...setup.effective, ...override }
  const catalog = deps.catalog ? await deps.catalog(effective.engine) : null
  const model = effective.model || catalog?.defaultModel || catalog?.models[0]?.name || undefined
  const active = await deps.resolve(inferenceConfigOf(effective, model), docs)
  // an empty list because Weightroom is not answering is no reason to refuse: the session's model is on disk and runs
  if (!(catalog && !catalog.error && catalog.models.length === 0 && active.definition.model.required)) return active
  const problems: ImageChoiceProblem[] = [{ field: 'model', name: active.model.name ?? '', reason: `No ${active.definition.short} model is installed: download one in Models.` }]
  return {
    ...active,
    invalid: [...(active.invalid ?? []), ...problems],
    ...(effective.edit.use === 'generation' ? { edit: { ...active.edit, invalid: [...(active.edit.invalid ?? []), ...problems] } } : {}),
  }
}

/**
 * `override`: fields resolved in place of the session's own (a LoRA search's combination), never saved. With `deps.cacheKey`
 * and no override the answer comes from RAM (setup-cache.ts): a loop's every image knows its engine without a read, and a
 * change to the session, its folders, the presets, the docs or the library forgets it through its event.
 */
export function sessionInference(store: ImageSessionStore, sessionId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: SetupDeps, override: Partial<ResolvedScopeConfig> = {}): Promise<ActiveImageInference> {
  if (!deps.cacheKey || Object.keys(override).length) return inferenceOn(store, sessionId, undefined, docs, deps, override)
  return cachedSessionInference(deps.cacheKey, sessionId, () => inferenceOn(store, sessionId, undefined, docs, deps, {}))
}

/** The session's setup as it resolves on `engine` (that engine's workspace preset under its folders and its own non-engine fields); nothing is saved. */
export function engineInference(store: ImageSessionStore, sessionId: string, engine: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: SetupDeps): Promise<ActiveImageInference> {
  return inferenceOn(store, sessionId, engine, docs, deps, {})
}

/** What the session's newest finished generation on `engine` was made with (model, LoRA tree and the sampling it recorded); null when it made none there. */
export async function lastSetupOn(store: ImageSessionStore, sessionId: string, engine: string): Promise<Partial<ResolvedScopeConfig> | null> {
  const newest = (await store.catalog(sessionId))
    .filter((image) => image.status === 'complete' && image.operation === 'generate' && image.engine === engine)
    .map((image) => image.id)
    .reduce<string | null>((best, id) => best === null || id > best ? id : best, null)
  if (!newest) return null
  const meta = await store.metadata(sessionId, newest)
  if (!meta) return null
  const parameters = meta.parameters as Record<string, unknown>
  const text = (key: string) => typeof parameters[key] === 'string' ? parameters[key] as string : undefined
  const number = (key: string) => typeof parameters[key] === 'number' && Number.isFinite(parameters[key]) ? parameters[key] as number : undefined
  const model = text('model') || text('model_gguf') || ''
  const out: Partial<ResolvedScopeConfig> = { model, loras: structuredClone(meta.loraTree ?? []) }
  const steps = number('steps'), cfg = number('cfg')
  const sampler = text('sampler'), scheduler = text('scheduler'), negative = text('negative'), vae = text('vae'), textEncoder = text('text_encoder')
  if (steps !== undefined) out.steps = steps
  if (sampler !== undefined) out.sampler = sampler
  if (scheduler !== undefined) out.scheduler = scheduler
  if (cfg !== undefined) out.cfg = cfg
  if (negative !== undefined) out.negative = negative
  if (vae !== undefined) out.vae = vae
  if (textEncoder !== undefined) out.textEncoder = textEncoder
  return out
}

/** The size a session's runs use: its effective size (its own, else its folders' and the workspace's); null for Auto. */
export async function sessionSize(store: ImageSessionStore, sessionId: string): Promise<{ width: number; height: number } | null> {
  if (!await store.get(sessionId)) return null
  return (await scopeView(store, { kind: 'session', id: sessionId })).setup.effective.size
}

/**
 * The size a session's runs use when one asks for none, resolved as they resolve it (`resolveImageSize`: its effective size,
 * else the model's native size); null when none is known yet, which the agent's guide then leaves out.
 */
export async function sessionRunSize(store: ImageSessionStore, sessionId: string, inference: ActiveImageInference, policies: AppPolicies): Promise<{ width: number; height: number } | null> {
  const size = await sessionSize(store, sessionId)
  try { return resolveImageSize(null, size, generationSizes(inference), policies.images.dimensions, inference.model.title ?? inference.model.name ?? inference.definition.label) } catch { return null }
}
