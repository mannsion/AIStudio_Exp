import { configurationRevision, type ManifestStages, type WeightroomConfiguration } from '../../lib/engines/weightroom'
import { subscribe } from '../events/bus'
import { processSingleton } from '../process-singleton'
import { allSessions, onSessionAttachment } from '../workspaces/sessions'
import type { WeightroomClient } from './client'

/**
 * Pushes what the app supports to Weightroom (`PUT api/configure`, src/lib/engines/weightroom.ts), so
 * its search/vocabulary/taxonomy/targets/library/downloads scope always matches the app's engines and
 * the current NSFW ceiling. Pushed only while Weightroom is reachable: the relay
 * (`../events/weightroom.ts`) calls `setWeightroomReachable(true)` each time Weightroom's own event stream
 * connects (a restarted Weightroom may have lost its configuration, so that push always goes through) and
 * `false` when the library leaves; while reachable, every input change pushes again: `app/catalog`/
 * `app/plugins` settings, a workspace opening/closing, or an open workspace's NSFW setting changing. Nothing is
 * attempted (or logged) while Weightroom is unreachable — the next connection brings it up to date. A push is
 * skipped when its revision equals the last one accepted. Failures never throw into a caller; they are logged
 * at most once a minute.
 *
 * The listeners start once per process and outlive the module they came from (a dev server's reload replaces the code, not the
 * subscriptions), so a push reads the catalog, the engines, the NSFW ceiling and the client through imports made at push time:
 * an old listener pushes with today's catalog contracts, never with the ones the server started with (a plugin tool added since
 * failed every push against the stale contracts, and Weightroom kept hiding NSFW models).
 */

type State = {
  started: boolean
  /** Weightroom's event stream is connected (set by the relay): pushes are attempted only then. */
  reachable: boolean
  /** The revision last accepted by Weightroom in this process; null forces the next push through. */
  lastRevision: string | null
  /** Per open workspace: unsubscribe from its settings events. */
  watchedWorkspaces: Map<string, () => void>
  /** Unsubscribe from global catalog/plugin settings events, once started. */
  unwatchGlobal: (() => void) | null
  /** Unsubscribe from workspace attach/detach, once started. */
  unwatchAttachment: (() => void) | null
  lastFailureLoggedAt: number
}

const state = processSingleton<State>('weightroom.configure', () => ({
  started: false,
  reachable: false,
  lastRevision: null,
  watchedWorkspaces: new Map(),
  unwatchGlobal: null,
  unwatchAttachment: null,
  lastFailureLoggedAt: 0,
}))

function openStoreIds(): Set<string> {
  return new Set(allSessions().filter((session) => session.storeId).map((session) => session.storeId as string))
}

function logFailure(error: unknown) {
  const now = Date.now()
  if (now - state.lastFailureLoggedAt < 60_000) return
  state.lastFailureLoggedAt = now
  console.error(`[weightroom] pushing the app's configuration failed: ${error instanceof Error ? error.message : String(error)}`)
}

async function defaultConfiguration(): Promise<WeightroomConfiguration> {
  const [{ readCatalog }, { engineRegistry }, { weightroomConfiguration }, { nsfwCeiling }, { readJson, repositoryGatePaths }, { ANTI_BURN }, { KANDINSKY_IMAGESR_STAGE, MING_LAYER_STAGE, UPSCALER_FILES }] = await Promise.all([
    import('../catalog/store'), import('../../lib/engines'), import('../../lib/engines/weightroom'), import('../models-policy/policy'),
    import('../models-gate/requirements'), import('../../lib/h3/loras'), import('../../lib/image-inference/refine'),
  ])
  const registry = engineRegistry(await readCatalog())
  const manifest = await readJson(repositoryGatePaths().comfyModels) as { stages?: ManifestStages }
  if (!manifest?.stages || typeof manifest.stages !== 'object') throw new Error('models/comfyui.json has no stages.')
  // files the app reads by name outside an engine declaration
  const extras = [
    { by: 'AIStudio · MiniMax H3 (anti-burn LoRA)', stage: ANTI_BURN.stage, names: [ANTI_BURN.name] },
    { by: 'AIStudio · Image Edit (upscaler)', names: Object.values(UPSCALER_FILES) },
    { by: 'AIStudio · Image Edit (Kandinsky ImageSR 2.0)', stage: KANDINSKY_IMAGESR_STAGE },
    { by: 'AIStudio · Image Edit (Ming-Image 0.2 Layer)', stage: MING_LAYER_STAGE },
  ]
  return weightroomConfiguration(registry, { allowed: await nsfwCeiling() }, { stages: manifest.stages, extras })
}

export type PushDeps = {
  /** Builds the configuration to push; defaults to the registry + NSFW-ceiling computation above. */
  configuration: () => Promise<WeightroomConfiguration>
  /** The Weightroom client to push through; defaults to the app's shared client. Test seam only — never
   * stored in the process singleton (see the module doc). */
  client: WeightroomClient
}

/** Builds the current configuration and pushes it unless its revision already matches the last accepted one. */
export async function pushWeightroomConfiguration(deps: Partial<PushDeps> = {}): Promise<void> {
  if (!state.reachable) return
  const configurationOf = deps.configuration ?? defaultConfiguration
  try {
    const client = deps.client ?? (await import('./client')).weightroom()
    const configuration = await configurationOf()
    const revision = configurationRevision(configuration)
    if (revision === state.lastRevision) return
    await client.configure(configuration)
    state.lastRevision = revision
  } catch (error) {
    logFailure(error)
  }
}

/** Forgets the last accepted revision so the next push goes through regardless (a reconnect: Weightroom may be new). */
export function resetPushedRevision(): void {
  state.lastRevision = null
}

/**
 * Whether Weightroom can be reached (its event stream connected). Becoming reachable pushes at once, never skipped
 * as already accepted (it may be a restarted Weightroom); becoming unreachable stops attempts until the next one.
 */
export function setWeightroomReachable(reachable: boolean, deps: Partial<PushDeps> = {}): Promise<void> {
  state.reachable = reachable
  if (!reachable) return Promise.resolve()
  state.lastRevision = null
  return pushWeightroomConfiguration(deps)
}

function watchWorkspace(storeId: string, deps: Partial<PushDeps>) {
  if (state.watchedWorkspaces.has(storeId)) return
  const { unsubscribe } = subscribe(`workspace:${storeId}`, undefined, (event) => {
    if (event.topic !== 'settings.changed') return
    const ids = (event.payload as { ids?: string[] }).ids ?? []
    if (ids.includes('workspace/settings')) void pushWeightroomConfiguration(deps)
  })
  state.watchedWorkspaces.set(storeId, unsubscribe)
}

function unwatchWorkspace(storeId: string) {
  state.watchedWorkspaces.get(storeId)?.()
  state.watchedWorkspaces.delete(storeId)
}

function syncWatchedWorkspaces(deps: Partial<PushDeps> = {}) {
  const open = openStoreIds()
  for (const storeId of open) watchWorkspace(storeId, deps)
  for (const storeId of [...state.watchedWorkspaces.keys()]) if (!open.has(storeId)) unwatchWorkspace(storeId)
}

/** Starts following the inputs this process can see on its own (global settings, workspace attach/detach, each
 * open workspace's settings); the storage-ready and Weightroom-health/reconnect triggers are the caller's
 * job (`./events/weightroom.ts`), since only it knows when Weightroom is reachable. Safe to call repeatedly. */
export function startWeightroomConfigurePush(deps: Partial<PushDeps> = {}): void {
  if (state.started) return
  state.started = true

  state.unwatchGlobal = subscribe('global', undefined, (event) => {
    if (event.topic !== 'settings.changed') return
    const ids = (event.payload as { ids?: string[] }).ids ?? []
    if (ids.includes('app/catalog') || ids.includes('app/plugins')) void pushWeightroomConfiguration(deps)
  }).unsubscribe

  state.unwatchAttachment = onSessionAttachment(() => {
    syncWatchedWorkspaces(deps)
    void pushWeightroomConfiguration(deps)
  })

  syncWatchedWorkspaces(deps)
}

/** Test-only. */
export function resetWeightroomConfigurePushForTests(): void {
  state.unwatchGlobal?.()
  state.unwatchAttachment?.()
  for (const unsubscribe of state.watchedWorkspaces.values()) unsubscribe()
  Object.assign(state, { started: false, reachable: false, lastRevision: null, watchedWorkspaces: new Map(), unwatchGlobal: null, unwatchAttachment: null, lastFailureLoggedAt: 0 })
}
