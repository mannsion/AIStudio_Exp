import { customProviderEntry, effectiveProvider, effectiveProviderSettings, providerApi, type ProviderApi, type ProviderDefinition } from '../../lib/providers'
import { contextWindowOf, findListedModel, maxOutputOf, imageInputOf } from '../../lib/openai-chat'
import type { AgentModelStatus } from '../../lib/agents/types'
import type { AgentTuning } from '../../lib/agents/tuning'
import { modelTuning, sentTuning, type ModelTuning } from './tuning'
import { effectiveAgentModel, type AppSettings } from '../../lib/app-settings'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import { aiProxy, type AiProxyClient } from '../ai-proxy/client'
import { providerModelsWithMeta, catalogImageInput, type ListedModelsResult } from '../providers/models'
import { readSettings } from '../settings-store'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'

/**
 * Which model an agent runs on: its choice in Settings › Agents. Model
 * listings go through the AI proxy like every other model call.
 */
export type AgentModelChoice = { provider: string; model: string } & AgentTuning
/** `api`: the request shape for the provider as it is set up now (API key or sign-in). */
/** `maxOutput`: the provider's reported limit for one answer, or null when it reports none (then no limit is sent). */
export type AgentModel = AgentModelChoice & { tuning: ModelTuning; chosen: AgentTuning; contextWindow: number; maxOutput: number | null; images: boolean; api: ProviderApi; definition: ProviderDefinition }

/** Where model resolution reads settings and lists models; the app's own by default, temporary ones in tests. */
export type ModelDeps = { settings: () => Promise<AppSettings>; proxy: AiProxyClient; catalog: () => Promise<AppCatalog>; policies: () => Promise<AppPolicies> }
const appDeps: ModelDeps = { settings: readSettings, proxy: aiProxy, catalog: readCatalog, policies: readPolicies }
const SETTINGS = 'Settings › Agents'
const windows = new Map<string, { value: { contextWindow: number; maxOutput: number | null; images: boolean }; at: number }>()

/** The model's context window, output limit and whether it takes pictures, as its server reports them
 * (a server reports the size it was started with). Pictures: the provider's `images` setting when it says yes or no;
 * else the listing; when that stays silent, the provider's declared `modelCatalog` (pi-ai's built-in catalog) for the
 * exact model id; otherwise false. */
async function limitsFor(provider: string, model: string, deps: ModelDeps, prefetched?: { ok: true; value: ListedModelsResult } | { ok: false }): Promise<{ contextWindow: number; maxOutput: number | null; images: boolean }> {
  const [policies, catalog, settings] = await Promise.all([deps.policies(), deps.catalog(), deps.settings()])
  const definition = effectiveProvider(provider, catalog, settings)
  const providerSettings = effectiveProviderSettings(provider, settings)
  const custom = customProviderEntry(provider, settings)
  const key = JSON.stringify({ provider, model, definition, settings: providerSettings, customContext: custom?.modelContexts?.[model] ?? null, fallback: policies.agents.contextWindowFallback })
  const cached = windows.get(key)
  if (cached && Date.now() - cached.at < policies.models.contextCacheMs) return cached.value
  const configuredContext = custom?.modelContexts?.[model]
  let value = { contextWindow: configuredContext ?? policies.agents.contextWindowFallback, maxOutput: null as number | null, images: false }
  try {
    // the user's word wins: an OpenAI-compatible server's listing rarely says whether its model takes pictures
    const declared = providerSettings?.images
    const fixed = declared === 'yes' ? true : declared === 'no' ? false : null
    let listed: ListedModelsResult['models'] = []
    if (prefetched) {
      if (prefetched.ok) listed = prefetched.value.models
      else if (fixed === null) throw new Error('Listing unavailable')
    } else {
      try { listed = (await providerModelsWithMeta(provider, deps)).models } catch (error) { if (fixed === null) throw error }
    }
    // a server serving one model answers for it under any name; with several, match exact id or llama-swap alias
    const item = findListedModel(listed, model) ?? (listed.length === 1 ? listed[0] : { id: model })
    const images = fixed ?? imageInputOf(item) ?? await catalogImageInput(definition?.modelCatalog, model) ?? false
    value = { contextWindow: contextWindowOf(item) ?? configuredContext ?? policies.agents.contextWindowFallback, maxOutput: maxOutputOf(item) ?? null, images }
  } catch {
    // unknown: keep the defaults
  }
  windows.set(key, { value, at: Date.now() })
  return value
}

async function choose(chosen: AgentModelChoice, agent: string, deps: ModelDeps): Promise<AgentModelChoice> {
  const settings = await deps.settings()
  const catalog = await deps.catalog()
  const effective = effectiveAgentModel(chosen, settings)
  if (effective.provider) {
    if (!effectiveProvider(effective.provider, catalog, settings)) throw new Error(`The ${agent} provider in ${SETTINGS} is not registered.`)
    if (!effectiveProviderSettings(effective.provider, settings)?.enabled) throw new Error(`Enable the ${agent} provider in Settings › AI Providers.`)
    if (!effective.model) throw new Error(`Choose a model for the ${agent} in ${SETTINGS}.`)
    return {
      provider: effective.provider,
      model: effective.model,
      ...(effective.effort ? { effort: effective.effort } : {}),
      ...(effective.speed ? { speed: effective.speed } : {}),
    }
  }
  throw new Error(`Choose a provider and model for the ${agent} in ${SETTINGS}, or set a default in Settings › AI Providers.`)
}

/** The configured model with its context window; throws a readable reason when none can run. */
export async function resolveAgentModel(chosen: AgentModelChoice, agent: string, deps: ModelDeps = appDeps): Promise<AgentModel> {
  const model = await choose(chosen, agent, deps)
  const [catalog, settings] = await Promise.all([deps.catalog(), deps.settings()])
  const definition = effectiveProvider(model.provider, catalog, settings)!
  const api = providerApi(definition, effectiveProviderSettings(model.provider, settings))
  // Share one listing fetch between tuning and limits so we don't query `/v1/models` twice per turn.
  let listed: { ok: true; value: ListedModelsResult } | { ok: false }
  try { listed = { ok: true, value: await providerModelsWithMeta(model.provider, deps) } } catch { listed = { ok: false } }
  // the think level fitted to the model's own levels (else the policy's), a speed only where the provider has one
  const tuning = await modelTuning(model.provider, model.model, { ...deps, ...(listed.ok ? { models: () => Promise.resolve(listed.value) } : {}) })
  const set: AgentTuning = { ...(model.effort ? { effort: model.effort } : {}), ...(model.speed ? { speed: model.speed } : {}) }
  return { provider: model.provider, model: model.model, ...sentTuning(tuning, set), tuning, chosen: set, ...await limitsFor(model.provider, model.model, deps, listed), definition, api }
}

export async function agentModelStatus(chosen: AgentModelChoice, agent: string, deps: ModelDeps = appDeps): Promise<AgentModelStatus> {
  try {
    const model = await resolveAgentModel(chosen, agent, deps)
    return {
      ok: true, provider: model.provider, model: model.model, contextWindow: model.contextWindow, images: model.images,
      thinks: model.tuning.thinks, speeds: model.tuning.speeds.length > 0, effort: model.effort ?? null, speed: model.speed ?? null, chosen: model.chosen,
    }
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) }
  }
}
