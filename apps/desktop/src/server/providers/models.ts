import type { AppSettings } from '../../lib/app-settings'
import { contextWindowOf, type OpenAIChatModel } from '../../lib/openai-chat'
import { customProviderEntry, effectiveProvider, effectiveProviderSettings, type ProviderSignIn } from '../../lib/providers'
import type { AiProxyClient } from '../ai-proxy/client'
import type { AppCatalog } from '../../lib/catalog/schema'

export type ListedModelsResult = { models: OpenAIChatModel[]; poolSize?: number }

/**
 * A provider's models plus any gateway pool metadata (`x-llm-gate-pool-size`): for a custom endpoint set to typed models,
 * the ids and context windows the user listed; for a sign-in whose endpoint has no listing (ChatGPT's Codex endpoint),
 * pi-ai's catalog for that sign-in; otherwise the provider's own listing through the AI proxy (enriched with any configured custom context windows).
 */
export async function providerModelsWithMeta(providerId: string, deps: { settings: () => Promise<AppSettings>; catalog: () => Promise<AppCatalog>; proxy: AiProxyClient }, baseUrl?: string): Promise<ListedModelsResult> {
  const [catalog, settings] = await Promise.all([deps.catalog(), deps.settings()])
  const custom = customProviderEntry(providerId, settings)
  if (custom?.models === 'typed') {
    return {
      models: custom.modelIds.map((id): OpenAIChatModel => ({
        id, ...(custom.modelContexts?.[id] ? { context_length: custom.modelContexts[id] } : {}),
      })),
    }
  }
  const signIn = effectiveProvider(providerId, catalog, settings)?.signIn
  if (signIn?.models === 'catalog' && effectiveProviderSettings(providerId, settings)?.auth === 'sign-in') return { models: await catalogModels(signIn.flow) }
  const fetched = typeof deps.proxy.listModelsWithMeta === 'function'
    ? await deps.proxy.listModelsWithMeta(providerId, baseUrl)
    : { models: await deps.proxy.listModels(providerId, baseUrl) }
  const listed = !custom?.modelContexts
    ? fetched.models
    : fetched.models.map((model) => !contextWindowOf(model) && custom.modelContexts?.[model.id]
      ? { ...model, context_length: custom.modelContexts[model.id] }
      : model)
  return { models: listed, ...(fetched.poolSize !== undefined ? { poolSize: fetched.poolSize } : {}) }
}

/**
 * A provider's models: for a custom endpoint set to typed models, the ids and context windows the user listed;
 * for a sign-in whose endpoint has no listing (ChatGPT's Codex endpoint), pi-ai's catalog for that sign-in;
 * otherwise the provider's own listing through the AI proxy (enriched with any configured custom context windows).
 * Pickers also accept any typed model ID.
 */
export async function providerModels(providerId: string, deps: { settings: () => Promise<AppSettings>; catalog: () => Promise<AppCatalog>; proxy: AiProxyClient }, baseUrl?: string): Promise<OpenAIChatModel[]> {
  return (await providerModelsWithMeta(providerId, deps, baseUrl)).models
}

async function catalogModels(flow: ProviderSignIn['flow']): Promise<OpenAIChatModel[]> {
  const catalog: Record<string, { id: string; name: string; contextWindow: number; maxTokens?: number; input?: string[] }> = flow === 'openai-codex'
    ? (await import('@earendil-works/pi-ai/providers/openai-codex.models')).OPENAI_CODEX_MODELS
    : (await import('@earendil-works/pi-ai/providers/xai.models')).XAI_MODELS
  return Object.values(catalog).map((model) => ({
    id: model.id, context_length: model.contextWindow, ...(model.maxTokens ? { max_output_tokens: model.maxTokens } : {}), model_spec: { name: model.name },
    ...(model.input ? { input_modalities: model.input } : {}),
  }))
}

/** pi-ai's built-in model catalogs, by the `app/catalog` provider's `modelCatalog` name (literal import paths; see pi-ai's `providers/<name>.models`). */
type CatalogEntry = { input: string[]; reasoning: boolean; thinkingLevelMap?: Partial<Record<string, string | null>>; contextWindow: number; maxTokens: number }
const MODEL_CATALOGS: Record<string, () => Promise<Record<string, CatalogEntry>>> = {
  openai: async () => (await import('@earendil-works/pi-ai/providers/openai.models')).OPENAI_MODELS,
  'openai-codex': async () => (await import('@earendil-works/pi-ai/providers/openai-codex.models')).OPENAI_CODEX_MODELS,
  xai: async () => (await import('@earendil-works/pi-ai/providers/xai.models')).XAI_MODELS,
  openrouter: async () => (await import('@earendil-works/pi-ai/providers/openrouter.models')).OPENROUTER_MODELS,
  deepseek: async () => (await import('@earendil-works/pi-ai/providers/deepseek.models')).DEEPSEEK_MODELS,
  cerebras: async () => (await import('@earendil-works/pi-ai/providers/cerebras.models')).CEREBRAS_MODELS,
  meta: async () => (await import('@earendil-works/pi-ai/providers/meta.models')).META_MODELS,
  google: async () => (await import('@earendil-works/pi-ai/providers/google.models')).GOOGLE_MODELS,
}

/**
 * Whether a provider's declared `modelCatalog` (pi-ai's built-in catalog) reports image input for an exact
 * model id. `undefined` when the provider has no catalog, the catalog name is unknown, or the id isn't in it;
 * callers use this only as a fallback for a model listing that stays silent (`imageInputOf`).
 */
export async function catalogImageInput(modelCatalog: string | undefined, modelId: string): Promise<boolean | undefined> {
  const model = await catalogModel(modelCatalog, modelId)
  return model ? model.input.includes('image') : undefined
}

/** A model's entry in pi-ai's built-in catalog (`openai`, `openai-codex`, `xai`…): its think levels, limits and inputs; undefined when unknown. */
export async function catalogModel(modelCatalog: string | undefined, modelId: string): Promise<CatalogEntry | undefined> {
  const load = modelCatalog ? MODEL_CATALOGS[modelCatalog] : undefined
  return load ? (await load())[modelId] : undefined
}
