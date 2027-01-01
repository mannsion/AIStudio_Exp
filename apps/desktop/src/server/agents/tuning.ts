/**
 * What a provider's model can be told (`ModelTuningInfo`, src/lib/agents/tuning.ts): its think levels and their names at the
 * provider, from pi-ai's model catalog for the provider as it is set up now (the ChatGPT sign-in reads the Codex catalog), its
 * speeds (`serviceTiers` in app/catalog) and its context window and output limit.
 */
import { customProviderEntry, effectiveProvider, effectiveProviderSettings, providerApi } from '../../lib/providers'
import { AGENT_EFFORTS, catalogLevels, clampEffort, UNKNOWN_MODEL_LEVELS, type AgentEffort, type AgentTuning, type ModelTuningInfo } from '../../lib/agents/tuning'
import { concurrencyOf, contextWindowOf, findListedModel, imageInputOf, llamaSwapMetaOf, maxOutputOf, reasoningInfoOf, toolsSupportOf, type OpenAIChatModel } from '../../lib/openai-chat'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import type { AppSettings } from '../../lib/app-settings'
import { catalogModel, type ListedModelsResult } from '../providers/models'

export type TuningDeps = {
  settings: () => Promise<AppSettings>
  catalog: () => Promise<AppCatalog>
  policies: () => Promise<AppPolicies>
  models?: (provider: string) => Promise<OpenAIChatModel[] | ListedModelsResult>
}

export type ModelTuning = ModelTuningInfo & { thinkingLevelMap: Record<string, string | null> | null }

export async function modelTuning(providerId: string, modelId: string, deps: TuningDeps): Promise<ModelTuning> {
  const [catalog, settings, policies] = await Promise.all([deps.catalog(), deps.settings(), deps.policies()])
  const definition = effectiveProvider(providerId, catalog, settings)
  const providerSettings = effectiveProviderSettings(providerId, settings)
  const api = definition ? providerApi(definition, providerSettings) : null
  const customContext = customProviderEntry(providerId, settings)?.modelContexts?.[modelId] ?? null
  const catalogName = api === 'openai-codex-responses' ? 'openai-codex' : definition?.modelCatalog
  const entry = modelId ? await catalogModel(catalogName, modelId) : undefined

  let live: OpenAIChatModel | undefined
  let poolSize: number | undefined
  if (deps.models && providerId && modelId) {
    try {
      const raw = await deps.models(providerId)
      const listed = Array.isArray(raw) ? raw : raw.models
      poolSize = Array.isArray(raw) ? undefined : raw.poolSize
      live = findListedModel(listed, modelId) ?? (listed.length === 1 ? listed[0] : undefined)
    } catch {
      // Unreachable listing: fall back to catalog/pattern metadata.
    }
  }

  const liveReasoning = live ? reasoningInfoOf(live) : undefined
  const liveEfforts = liveReasoning?.efforts
    ? AGENT_EFFORTS.filter((level) => liveReasoning.efforts!.includes(level))
    : undefined

  let levels: AgentEffort[]
  let known = Boolean(entry)
  if (liveEfforts?.length) {
    levels = [...liveEfforts]
    known = true
  } else if (liveReasoning?.thinks === true) {
    levels = ['off', ...UNKNOWN_MODEL_LEVELS]
    known = true
  } else if (liveReasoning?.thinks === false) {
    levels = []
    known = true
  } else {
    const pattern = definition?.reasoningModelPattern
    const thinks = entry ? entry.reasoning : Boolean(pattern && modelId && new RegExp(pattern).test(modelId))
    levels = entry ? catalogLevels(entry) : thinks ? [...UNKNOWN_MODEL_LEVELS] : []
  }

  const map = entry?.thinkingLevelMap ?? null
  const names: ModelTuningInfo['names'] = {}
  for (const level of levels) {
    const named = map?.[level] ?? (level === 'off' && api !== 'openai-completions' ? 'none' : undefined)
    if (named && named !== level) names[level] = named
  }

  const declaredImages = providerSettings?.images
  const vision = declaredImages === 'yes'
    ? true
    : declaredImages === 'no'
      ? false
      : (live ? imageInputOf(live) : undefined) ?? (entry ? entry.input.includes('image') : null)
  const tools = live ? (toolsSupportOf(live) ?? null) : null
  const ls = live ? llamaSwapMetaOf(live) : undefined
  const perBox = live ? concurrencyOf(live) : undefined
  const boxes = poolSize !== undefined ? Math.max(1, poolSize) : undefined
  const maxParallel = perBox !== undefined
    ? perBox * (boxes ?? 1)
    : definition?.concurrency.mode === 'model' && boxes !== undefined
      ? boxes
      : null
  const fallback = policies.agents.turnReasoning
  return {
    thinks: levels.length > 0,
    levels,
    names,
    known,
    defaultEffort: fallback ? clampEffort(levels, fallback) : null,
    speeds: [...(definition?.serviceTiers ?? [])],
    contextWindow: (live ? contextWindowOf(live) : undefined) ?? entry?.contextWindow ?? customContext,
    maxOutput: (live ? maxOutputOf(live) : undefined) ?? entry?.maxTokens ?? null,
    ...(maxParallel !== null ? { maxParallel } : {}),
    vision,
    tools,
    ...(ls?.aliases?.length ? { aliases: ls.aliases } : {}),
    ...(ls?.group ? { group: ls.group } : {}),
    thinkingLevelMap: map as Record<string, string | null> | null,
  }
}

/** The tuning a turn sends: the chosen level moved to the nearest the model has (else the default), a speed only where the provider has it. */
export function sentTuning(tuning: ModelTuning, chosen: AgentTuning): AgentTuning {
  const effort: AgentEffort | null = chosen.effort ? clampEffort(tuning.levels, chosen.effort) : tuning.defaultEffort
  return { ...(effort ? { effort } : {}), ...(chosen.speed && tuning.speeds.includes(chosen.speed) ? { speed: chosen.speed } : {}) }
}
