import { allowedModel, nsfwCeiling as nsfwCeilingOf } from '../../lib/models-policy/policy'
import type { WorkspaceSettings } from '../../lib/workspace'
import { allSessions, runWithSession, sessionsOn } from '../workspaces/sessions'
import { workspaceSettingsStore } from '../workspaces/settings'

export type ModelPolicy = {
  nsfwAllowed: boolean
  /** Image models (checkpoints, LoRAs, VAEs) only. */
  allowed: (model: { nsfw: boolean }) => boolean
}

export function modelPolicyFor(settings: Pick<WorkspaceSettings, 'nsfw'>): ModelPolicy {
  const nsfwAllowed = Boolean(settings.nsfw)
  return { nsfwAllowed, allowed: (model) => allowedModel(nsfwAllowed, model) }
}

/** The open workspace's current image-model policy, read from its effective `nsfw` setting. */
export async function modelPolicy(store: Pick<typeof workspaceSettingsStore, 'read'> = workspaceSettingsStore): Promise<ModelPolicy> {
  return modelPolicyFor(await store.read())
}

/** Every currently open workspace's effective settings (one per distinct unlocked store id). */
async function openWorkspaceSettings(): Promise<WorkspaceSettings[]> {
  const storeIds = [...new Set(allSessions().filter((session) => session.storeId).map((session) => session.storeId as string))]
  const settings = await Promise.all(storeIds.map(async (storeId) => {
    const session = sessionsOn(storeId)[0]
    if (!session) return null
    return await runWithSession(session.id, () => workspaceSettingsStore.read()).catch(() => null)
  }))
  return settings.filter((value): value is WorkspaceSettings => value !== null)
}

/**
 * Weightroom's shared NSFW ceiling (src/lib/models-policy/policy.ts `nsfwCeiling`): true when at least one
 * currently open workspace allows NSFW. Used only to build the pushed Weightroom configuration
 * (src/server/weightroom/configure.ts); per-workspace model hiding keeps using `modelPolicy`/`modelPolicyFor`.
 */
export async function nsfwCeiling(): Promise<boolean> {
  return nsfwCeilingOf(await openWorkspaceSettings())
}
