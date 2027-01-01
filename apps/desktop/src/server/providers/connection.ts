import { concurrencyOf, contextWindowOf, describeModel, imageInputOf, llamaSwapMetaOf, maxOutputOf, reasoningInfoOf, toolsSupportOf } from '../../lib/openai-chat'
import { customProviderEntry, effectiveProvider, effectiveProviderSettings, type ListModelsResult, type TestResult } from '../../lib/providers'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppSettings } from '../../lib/app-settings'
import type { OpenAIChatModel } from '../../lib/openai-chat'
import { AiProxyRequestError } from '../ai-proxy/client'
import type { ProviderApiKey } from '../api-keys'
import type { ListedModelsResult } from './models'

export function createProviderConnections(deps: {
  catalog: () => Promise<AppCatalog>
  settings: () => Promise<AppSettings>
  credential: (provider: string) => Promise<ProviderApiKey>
  models: (provider: string, baseUrl?: string) => Promise<OpenAIChatModel[] | ListedModelsResult>
  probe?: (provider: string, baseUrl?: string) => Promise<OpenAIChatModel[] | ListedModelsResult>
}) {
  async function list(provider: string, baseUrl?: string): Promise<ListModelsResult> {
    const [catalog, settings] = await Promise.all([deps.catalog(), deps.settings()])
    if (!effectiveProvider(provider, catalog, settings)) return { ok: false, error: 'Unknown provider.' }
    try {
      const raw = await deps.models(provider, baseUrl?.trim() || undefined)
      const models = Array.isArray(raw) ? raw : raw.models
      const poolSize = Array.isArray(raw) ? undefined : raw.poolSize
      return {
        ok: true,
        ...(poolSize !== undefined ? { poolSize } : {}),
        models: models.map((model) => {
          const detail = describeModel(model)
          const contextWindow = contextWindowOf(model)
          const maxOutput = maxOutputOf(model)
          const maxParallel = concurrencyOf(model)
          const vision = imageInputOf(model)
          const tools = toolsSupportOf(model)
          const reasoning = reasoningInfoOf(model)?.thinks
          const ls = llamaSwapMetaOf(model)
          return {
            id: model.id,
            label: model.id,
            ...(detail ? { detail } : {}),
            ...(contextWindow !== undefined ? { contextWindow } : {}),
            ...(maxOutput !== undefined ? { maxOutput } : {}),
            ...(maxParallel !== undefined ? { maxParallel } : {}),
            ...(vision !== undefined ? { vision } : {}),
            ...(tools !== undefined ? { tools } : {}),
            ...(reasoning !== undefined ? { reasoning } : {}),
            ...(ls?.aliases?.length ? { aliases: ls.aliases } : {}),
            ...(ls?.group ? { group: ls.group } : {}),
          }
        }),
      }
    } catch (cause) { return { ok: false, error: cause instanceof Error ? cause.message : 'Provider request failed.' } }
  }
  return {
    list,
    async test(provider: string, baseUrl?: string): Promise<TestResult> {
      const [catalog, settings] = await Promise.all([deps.catalog(), deps.settings()])
      const definition = effectiveProvider(provider, catalog, settings)
      if (!definition) return { ok: false, error: 'Unknown provider.' }
      if (definition.signIn && effectiveProviderSettings(provider, settings)?.auth === 'sign-in') {
        const credential = await deps.credential(provider)
        if (!credential.ok) return credential
      }
      const custom = customProviderEntry(provider, settings)
      if (custom?.models === 'typed' && deps.probe) {
        try {
          const probed = await deps.probe(provider, baseUrl?.trim() || undefined)
          const live = Array.isArray(probed) ? probed : probed.models
          const poolSize = Array.isArray(probed) ? undefined : probed.poolSize
          return { ok: true, models: live.length || custom.modelIds.length, ...(poolSize !== undefined ? { poolSize } : {}) }
        } catch (cause) {
          // A server with no /models route answers 404/405: it is still reachable for its configured typed models.
          if (cause instanceof AiProxyRequestError && (cause.status === 404 || cause.status === 405)) {
            return { ok: true, models: custom.modelIds.length }
          }
          return { ok: false, error: cause instanceof Error ? cause.message : 'Provider request failed.' }
        }
      }
      const models = await list(provider, baseUrl)
      return models.ok ? { ok: true, models: models.models.length, ...(models.poolSize !== undefined ? { poolSize: models.poolSize } : {}) } : models
    },
  }
}

export const providerConnections = createProviderConnections({
  catalog: async () => (await import('../catalog/store')).readCatalog(),
  settings: async () => (await import('../settings-store')).readSettings(),
  credential: async (provider) => (await import('../api-keys')).getProviderApiKey(provider),
  models: async (provider, baseUrl) => {
    const [{ providerModelsWithMeta }, { readSettings }, { readCatalog }, { aiProxy }] = await Promise.all([import('./models'), import('../settings-store'), import('../catalog/store'), import('../ai-proxy/client')])
    return providerModelsWithMeta(provider, { settings: readSettings, catalog: readCatalog, proxy: aiProxy }, baseUrl)
  },
  probe: async (provider, baseUrl) => (await import('../ai-proxy/client')).aiProxy.listModelsWithMeta(provider, baseUrl),
})
