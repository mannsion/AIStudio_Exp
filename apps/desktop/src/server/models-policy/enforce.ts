import type { EventScope, HubEvent } from '../../lib/events/contract'
import { engineRegistry } from '../../lib/engines'
import { HIDDEN_BY_NSFW_REASON } from '../../lib/models-policy/policy'
import { publish, subscribe } from '~/server/events/bus'
import { readCatalog } from '../catalog/store'
import { engineModelCatalog } from '../image-inference/catalog'
import { processSingleton } from '../process-singleton'
import { runWithSession, sessionsOn } from '../workspaces/sessions'

/**
 * Enforces the image-model NSFW policy (src/lib/models-policy/policy.ts) beyond hiding: image runs
 * naming a hidden checkpoint/LoRA/VAE are refused at admission, and when a workspace's
 * `workspace/settings` changes (NSFW turned off) its running image runs on now-hidden models are
 * cancelled with the recorded reason. `library.changed` is published on the workspace scope whenever
 * its allowed set changes. Chat/LLM models never pass through here.
 */

/** Why a run naming these loader names is refused, or null when every name is allowed. */
export type BlockedCheck = (models: readonly string[]) => string | null

/** Cancels a workspace's running image runs that `blocked` refuses (registered by each run owner). */
export type BlockedRunHandler = (workspaceId: string, blocked: BlockedCheck) => Promise<unknown>

export type EnforcerDeps = {
  /** Loader names of every installed image model/LoRA/VAE the open workspace's policy hides. */
  hiddenNames: () => Promise<Set<string>>
  /** Runs `fn` as the workspace `storeId` (its settings decide what is hidden); null when no tab has it open. */
  inWorkspace: <T>(storeId: string, fn: () => Promise<T>) => Promise<T | null>
  publish: typeof publish
  subscribe: typeof subscribe
}

/** Loader names of every installed image or video model, LoRA and VAE the open workspace's NSFW setting hides (none when it shows them). */
export async function hiddenModelNames(): Promise<Set<string>> {
  const catalog = await readCatalog()
  const catalogs = await Promise.all([...engineRegistry(catalog).image, ...engineRegistry(catalog).video].map((engine) => engineModelCatalog(engine.id)))
  return new Set(catalogs.flatMap((entry) => (entry.blocked ?? []).map((option) => option.name)))
}

export function checkFor(hidden: Set<string>): BlockedCheck {
  return (models) => {
    const name = models.find((model) => hidden.has(model))
    return name ? `${HIDDEN_BY_NSFW_REASON}: ${name.split('/').pop() ?? name}` : null
  }
}

export function createModelPolicyEnforcer(deps: EnforcerDeps) {
  const watched = new Map<string, () => void>()
  const handlers = new Map<string, BlockedRunHandler>()
  const signatures = new Map<string, string>()

  async function current(storeId: string) {
    const hidden = await deps.hiddenNames()
    const signature = [...hidden].sort().join('\n')
    const previous = signatures.get(storeId)
    signatures.set(storeId, signature)
    if (previous !== undefined && previous !== signature) deps.publish(`workspace:${storeId}`, 'library.changed', { models: true })
    return hidden
  }

  // Settings events arrive outside any request, so the check runs as the workspace whose settings changed.
  async function settingsChanged(storeId: string) {
    const hidden = await deps.inWorkspace(storeId, () => current(storeId))
    if (!hidden) return
    const blocked = checkFor(hidden)
    await Promise.all([...handlers.values()].map((handler) => handler(storeId, blocked).catch(() => {})))
  }

  return {
    /** Follow a workspace's settings so a policy change re-checks its runs and announces the new allowed set. */
    watch(storeId: string) {
      if (watched.has(storeId)) return
      const scope: EventScope = `workspace:${storeId}`
      const { unsubscribe } = deps.subscribe(scope, undefined, (event: HubEvent) => {
        if (event.topic !== 'settings.changed') return
        const ids = (event.payload as { ids?: string[] }).ids ?? []
        if (ids.includes('workspace/settings')) void settingsChanged(storeId).catch(() => {})
      })
      watched.set(storeId, unsubscribe)
      // Record the starting allowed set so the first change is detected as one.
      void deps.inWorkspace(storeId, () => current(storeId)).catch(() => {})
    },
    /** Refusal reason for a run naming these loader names in the open workspace, or null. */
    async refusal(models: readonly string[]): Promise<string | null> {
      const names = models.filter(Boolean)
      if (!names.length) return null
      return checkFor(await deps.hiddenNames())(names)
    },
    /** Registers (or, after a hot reload, replaces) the run owner `key`'s cancel handler. */
    onBlocked(key: string, handler: BlockedRunHandler) {
      handlers.set(key, handler)
      return () => { handlers.delete(key) }
    },
    /** Test seam: run the settings-changed check directly. */
    settingsChanged,
    stop() {
      for (const unsubscribe of watched.values()) unsubscribe()
      watched.clear()
    },
  }
}

export type ModelPolicyEnforcer = ReturnType<typeof createModelPolicyEnforcer>

async function inWorkspace<T>(storeId: string, fn: () => Promise<T>): Promise<T | null> {
  const session = sessionsOn(storeId)[0]
  return session ? await runWithSession(session.id, fn) : null
}

// The enforcer keeps its watches and handlers across hot reloads, but reads its dependencies from this shared object,
// refreshed on every module load, so an edited catalog reader or policy takes effect (as the settings engine does).
const dependencies = processSingleton('models-policy.enforcer.dependencies', () => ({}) as EnforcerDeps)
Object.assign(dependencies, { hiddenNames: hiddenModelNames, inWorkspace, publish, subscribe } satisfies EnforcerDeps)

export const modelPolicyEnforcer = processSingleton('models-policy.enforcer', () => createModelPolicyEnforcer(dependencies))
