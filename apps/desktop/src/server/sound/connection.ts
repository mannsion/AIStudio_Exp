/**
 * Listing and testing a sound provider's connection (ElevenLabs first). The model list is asked of the provider itself
 * through Conductor's relay, which attaches the stored credential, so a green tick means the key and the address both work.
 */

import { readSecret } from '~/lib/secrets-store'
import type { AppSettings } from '../../lib/app-settings'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { ListModelsResult } from '../../lib/providers'
import type { ProviderModel } from '../../lib/providers/types'

export type SoundTestResult = { ok: true; models: number; ms: number } | { ok: false; error: string }

/** How long a test waits before it gives up: long enough for a cold start, short enough that the button is not a hang. */
const TEST_TIMEOUT_MS = 20_000

type RawModel = { model_id?: string; name?: string; description?: string; can_do_text_to_speech?: boolean }

export function createSoundConnections(deps: {
  catalog: () => Promise<AppCatalog>
  settings: () => Promise<AppSettings>
  secret: (id: string) => Promise<string | null | undefined>
  /** GET `models` on the provider's lane through the relay. */
  fetchModels: (provider: string, timeoutMs: number) => Promise<unknown>
  now: () => number
}) {
  async function list(id: string): Promise<ListModelsResult> {
    const definition = ((await deps.catalog()).soundProviders ?? []).find((sound) => sound.id === id)
    if (!definition) return { ok: false, error: 'There is no such sound provider.' }
    try {
      const body = await deps.fetchModels(id, TEST_TIMEOUT_MS)
      if (!Array.isArray(body)) return { ok: false, error: `${definition.label} answered, but not with a model list.` }
      const models: ProviderModel[] = (body as RawModel[]).filter((model) => typeof model?.model_id === 'string').map((model) => ({
        id: model.model_id as string, label: model.name ?? (model.model_id as string),
        ...(model.description ? { detail: model.description } : {}),
      }))
      return { ok: true, models }
    } catch (cause) { return { ok: false, error: cause instanceof Error ? cause.message : 'Provider request failed.' } }
  }
  return {
    list,
    async test(id: string): Promise<SoundTestResult> {
      const [catalog, settings] = await Promise.all([deps.catalog(), deps.settings()])
      const definition = (catalog.soundProviders ?? []).find((sound) => sound.id === id)
      if (!definition) return { ok: false, error: 'There is no such sound provider.' }
      if (!settings.sound?.[id]?.enabled) return { ok: false, error: `Turn ${definition.label} on and save before testing it.` }
      if (!(await deps.secret(definition.secretId)) && definition.apiKey !== 'optional') return { ok: false, error: `${definition.label} needs an API key.` }
      const started = deps.now()
      const models = await list(id)
      return models.ok ? { ok: true, models: models.models.length, ms: deps.now() - started } : models
    },
  }
}

export const soundConnections = createSoundConnections({
  catalog: async () => (await import('../catalog/store')).readCatalog(),
  settings: async () => (await import('../settings-store')).readSettings(),
  secret: readSecret,
  fetchModels: async (provider, timeoutMs) => {
    const { aiProxy } = await import('../ai-proxy/client')
    const base = await aiProxy.providerBaseUrl(provider)
    const response = await fetch(`${base}/models`, { headers: { authorization: `Bearer ${aiProxy.token()}` }, signal: AbortSignal.timeout(timeoutMs) })
    if (!response.ok) throw new Error(`The provider answered ${response.status}.`)
    return await response.json()
  },
  now: Date.now,
})

export const listSoundModels = (id: string) => soundConnections.list(id)
export const testSoundConnection = (id: string) => soundConnections.test(id)
