import type { WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import { engineRegistry, type EngineRegistry } from '~/lib/engines'
import type { AppPolicies } from '~/lib/policies/schema'

/**
 * What the model scout reads from the app (src/server/scout/): Weightroom's full client, the engines in effect, the open workspace's
 * NSFW setting and the limits. An agent's tools build it from their turn (`video-tools.ts`); a server function builds it from the
 * app's own modules (`serverScoutEnv`); tests hand in fakes. The scout keeps nothing of its own: Weightroom answers searches and pages
 * from its source cache and queues every call to Civitai and the Hub at its request gate.
 */
export type ScoutEnv = {
  /** Weightroom's client; `timeoutMs` replaces the usual deadline for calls that queue behind its request gate (a page read, a survey). */
  client(options?: { timeoutMs?: number }): Promise<NativeWeightroomClient>
  registry(): Promise<EngineRegistry>
  /** The open workspace allows adult content (its NSFW setting). */
  nsfw(): Promise<boolean>
  /** App policies: `images.scout` (results, sizes, waits), `models` and `validation`. */
  policies(): Promise<AppPolicies>
  /** Stops a running call (an agent's turn ending). */
  signal?: AbortSignal
}

/** The scout over the app's own modules, for the open workspace. */
export function serverScoutEnv(signal?: AbortSignal): ScoutEnv {
  return {
    client: async (options) => (await import('~/server/weightroom/client')).runtimeWeightroom(options),
    registry: async () => engineRegistry(await (await import('~/server/catalog/store')).readCatalog()),
    nsfw: async () => (await (await import('~/server/models-policy/policy')).modelPolicy()).nsfwAllowed,
    policies: async () => (await import('~/server/policies/store')).readPolicies(),
    ...(signal ? { signal } : {}),
  }
}
