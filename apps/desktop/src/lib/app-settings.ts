import { AGENT_EFFORTS, AGENT_SPEEDS } from './agents/tuning'
import { resources } from '~/lib/events/resources'
import { type TabSettings } from './tabs/settings'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import type { AppCatalog } from './catalog/schema'
import type { AppPolicies } from './policies/schema'
import * as v from 'valibot'
import { APP_SCOPE } from '~/lib/query-scope'

export type ProviderSettingsEntry = {
  enabled: boolean
  baseUrl: string
  /** Let the AI proxy send several requests at once (ignored when the provider fixes it). */
  parallel: boolean
  /** At most this many at once when parallel. */
  maxParallel: number
  /** Providers with an account sign-in: use it ('sign-in') or the API key ('api-key'). */
  auth: 'api-key' | 'sign-in'
  /**
   * Whether its models take pictures: 'auto' (missing) asks the model listing, then the provider's declared catalog;
   * 'yes'/'no' decide it, for a custom or OpenAI-compatible server whose listing does not say (vLLM, LM Studio, llama.cpp).
   */
  images?: 'auto' | 'yes' | 'no'
}

export type AgentModelSetting = { provider: string; model: string } & import('./agents/tuning').AgentTuning

/** One agent (src/lib/agents/catalog.ts): its model and optional toolsets. */
export type AgentSettings = AgentModelSetting & { toolsets: Record<string, boolean> }

export type AppSettings = {
  /** Default provider & model inherited by every agent and proxy agent whose own provider is empty. */
  defaultModel?: AgentModelSetting | null
  /** keyed by agent profile id */
  agents: Record<string, AgentSettings>
  /** Agents that run inside the AI proxy, keyed by agent id: model and proxy toolsets. */
  proxyAgents: Record<string, AgentSettings>
  /** keyed by provider id; entries follow the provider registry */
  providers: Record<string, ProviderSettingsEntry>
  /** the center's tabs; a workspace can override these (src/lib/tabs/settings.ts) */
  tabs: TabSettings
  /** The picture judge's model (src/server/judging/picture.ts): a model that sees pictures; null: no judge. */
  judge: AgentModelSetting | null
  /**
   * Decision providers (judges that answer typed questions, `catalog.decisionProviders`), keyed by their id: whether each is on,
   * the server it talks to and the model it asks. Absent in a document written before they existed.
   */
  judges?: Record<string, JudgeSettingsEntry>
  /**
   * Sound providers (`catalog.soundProviders`), keyed by id: whether each is on, its address and default model. Absent in a
   * document written before they existed.
   */
  sound?: Record<string, SoundSettingsEntry>
  /**
   * Endpoints the user added (Settings › AI Providers › Add an endpoint): any server speaking the OpenAI or Anthropic API.
   * The user owns both the definition and its settings, so one entry holds both; `effectiveProviders` turns them into ordinary providers.
   */
  customProviders?: CustomProviderEntry[]
}

/** A custom OpenAI- or Anthropic-compatible endpoint: its definition and its settings in one entry, because the user owns both. */
export type CustomProviderEntry = {
  /** `custom-<slug>`; its key lives at `providers.<id>.apiKey` like any other. */
  id: string
  label: string
  baseUrl: string
  runtimeApi: 'openai-completions' | 'openai-responses' | 'anthropic-messages'
  apiKey: 'required' | 'optional'
  /** `listing` asks the server for its models; `typed` uses `modelIds` (a server with no /models route, or pinned IDs). */
  models: 'listing' | 'typed'
  modelIds: string[]
  /** Optional context window per model id (in tokens), used when models are typed or the server's listing does not report one. */
  modelContexts?: Record<string, number>
  /** Whether models on this endpoint support reasoning / think-level controls. */
  reasoning?: boolean
  images?: 'auto' | 'yes' | 'no'
  enabled: boolean
  parallel: boolean
  maxParallel: number
}

/** One decision provider's settings: off until the user turns it on and gives it a key. */
export type JudgeSettingsEntry = {
  enabled: boolean
  /** Empty: the provider's own default; a server of the user's own for a custom endpoint. */
  baseUrl: string
  /** Empty: the provider's first fallback model id (`jev-latest`). */
  model: string
  parallel: boolean
  maxParallel: number
}

/** One sound provider's settings: off until the user turns it on and gives it a key. */
export type SoundSettingsEntry = {
  enabled: boolean
  baseUrl: string
  /** the default speech model id; empty: the provider's first fallback */
  model: string
  parallel: boolean
  maxParallel: number
}

/**
 * The effective provider/model choice for an agent or proxy agent: when it has no provider of its own,
 * it inherits `settings.defaultModel` (keeping any explicit effort/speed override).
 */
export function effectiveAgentModel(
  choice: AgentModelSetting | undefined,
  settings: Pick<AppSettings, 'defaultModel'>,
): AgentModelSetting & { fromDefault: boolean } {
  if (!choice?.provider && settings.defaultModel?.provider && settings.defaultModel.model) {
    const def = settings.defaultModel
    const effort = choice?.effort ?? def.effort
    const speed = choice?.speed ?? def.speed
    return {
      provider: def.provider,
      model: def.model,
      ...(effort ? { effort } : {}),
      ...(speed ? { speed } : {}),
      fromDefault: true,
    }
  }
  return {
    provider: choice?.provider ?? '',
    model: choice?.model ?? '',
    ...(choice?.effort ? { effort: choice.effort } : {}),
    ...(choice?.speed ? { speed: choice.speed } : {}),
    fromDefault: false,
  }
}

/**
 * Resets every agent and proxy agent to inherit `settings.defaultModel` (dropping per-agent provider/model/effort/speed
 * overrides while keeping toolset switches intact). Optionally sets the picture judge to the same provider/model.
 */
export function applyDefaultModelToAll(settings: AppSettings, options: { includeJudge?: boolean } = {}): AppSettings {
  if (!settings.defaultModel?.provider || !settings.defaultModel.model) return settings
  const resetMap = (map: Record<string, AgentSettings>): Record<string, AgentSettings> =>
    Object.fromEntries(Object.entries(map).map(([id, entry]) => [id, { provider: '', model: '', toolsets: entry.toolsets }]))
  return {
    ...settings,
    agents: resetMap(settings.agents),
    proxyAgents: resetMap(settings.proxyAgents),
    ...(options.includeJudge ? { judge: { provider: settings.defaultModel.provider, model: settings.defaultModel.model } } : {}),
  }
}

/** The ids of the custom endpoints a stored value names, read before the schema is built so agents may point at them. */
export function customProviderIds(value: unknown): string[] {
  const list = (value && typeof value === 'object' ? (value as { customProviders?: unknown }).customProviders : undefined)
  if (!Array.isArray(list)) return []
  return list.map((entry) => entry && typeof entry === 'object' ? (entry as { id?: unknown }).id : null).filter((id): id is string => typeof id === 'string' && CUSTOM_PROVIDER_ID.test(id))
}

export function parseAppSettings(value: unknown, catalog: AppCatalog, policies: AppPolicies): AppSettings {
  return v.parse(createAppSettingsSchema(catalog, policies, customProviderIds(value)), value)
}

/** A custom endpoint's id: `custom-` and a slug, so it can never collide with a shipped provider's. */
export const CUSTOM_PROVIDER_ID = /^custom-[a-z0-9][a-z0-9-]{0,38}$/

/**
 * The `app/settings` document's schema for the current catalog and policies. `customIds` are the custom endpoints the value
 * itself declares: an agent, the picture judge or a judge may name one, so they join the provider picklists.
 */
export function createAppSettingsSchema(catalog: AppCatalog, policies: AppPolicies, customIds: readonly string[] = []) {
const text = v.pipe(v.string(), v.maxLength(policies.validation.settingsTextChars))
const everyProviderId = [...catalog.providers.map((provider) => provider.id), ...customIds]
const providerId = v.union([v.literal(''), v.picklist(everyProviderId)])
const agentSchema = (optional: readonly { id: string }[]) => v.strictObject({
  provider: providerId, model: text,
  // think level and speed (src/lib/agents/tuning.ts); Settings › Agents offers them for profile agents
  effort: v.optional(v.picklist(AGENT_EFFORTS)), speed: v.optional(v.picklist(AGENT_SPEEDS)),
  toolsets: v.strictObject(Object.fromEntries(optional.map(({ id }) => [id, v.boolean()]))),
})
const appSettingsSchema = v.strictObject({
  defaultModel: v.optional(v.nullable(v.strictObject({
    provider: v.picklist(everyProviderId),
    model: v.pipe(text, v.minLength(1)),
    effort: v.optional(v.picklist(AGENT_EFFORTS)),
    speed: v.optional(v.picklist(AGENT_SPEEDS)),
  }))),
  agents: v.strictObject(Object.fromEntries(catalog.agentProfiles.map((profile) => [profile.id, agentSchema(profile.optional)]))),
  proxyAgents: v.strictObject(Object.fromEntries(catalog.proxyAgents.map((profile) => [profile.id, agentSchema(profile.optional)]))),
  providers: v.strictObject(Object.fromEntries(catalog.providers.map((provider) => [provider.id, v.strictObject({
    enabled: v.boolean(), baseUrl: text,
    parallel: provider.concurrency.locked ? v.literal(provider.concurrency.parallel) : v.boolean(),
    maxParallel: provider.concurrency.locked ? v.literal(provider.concurrency.maxParallel) : v.pipe(v.number(), v.integer(), v.minValue(policies.validation.providerParallel.min), v.maxValue(policies.validation.providerParallel.max)),
    auth: provider.signIn ? v.picklist(['api-key', 'sign-in']) : v.literal('api-key'),
    images: v.optional(v.picklist(['auto', 'yes', 'no'])),
  })]))),
  tabs: v.strictObject({ preview: v.boolean(), limit: v.pipe(v.number(), v.integer(), v.minValue(policies.validation.tabLimit.min), v.maxValue(policies.validation.tabLimit.max)) }),
  judge: v.nullable(v.strictObject({ provider: v.picklist(everyProviderId), model: v.pipe(text, v.minLength(1)) })),
  /** Endpoints the user added: a server speaking the OpenAI or Anthropic API, its own definition and settings in one entry. */
  customProviders: v.optional(v.pipe(v.array(v.strictObject({
    id: v.pipe(v.string(), v.regex(CUSTOM_PROVIDER_ID)),
    label: v.pipe(text, v.minLength(1)),
    baseUrl: text,
    runtimeApi: v.picklist(['openai-completions', 'openai-responses', 'anthropic-messages']),
    apiKey: v.picklist(['required', 'optional']),
    models: v.picklist(['listing', 'typed']),
    modelIds: v.array(v.pipe(text, v.minLength(1))),
    modelContexts: v.optional(v.record(v.pipe(text, v.minLength(1)), v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER)))),
    reasoning: v.optional(v.boolean()),
    images: v.optional(v.picklist(['auto', 'yes', 'no'])),
    enabled: v.boolean(),
    parallel: v.boolean(),
    maxParallel: v.pipe(v.number(), v.integer(), v.minValue(policies.validation.providerParallel.min), v.maxValue(policies.validation.providerParallel.max)),
  })), v.check((entries) => new Set(entries.map((entry) => entry.id)).size === entries.length, 'Custom provider ids must be unique.'))),
  judges: v.optional(v.strictObject(Object.fromEntries(catalog.decisionProviders.map((judge) => [judge.id, v.strictObject({
    enabled: v.boolean(), baseUrl: text, model: text,
    parallel: judge.concurrency.locked ? v.literal(judge.concurrency.parallel) : v.boolean(),
    maxParallel: judge.concurrency.locked ? v.literal(judge.concurrency.maxParallel) : v.pipe(v.number(), v.integer(), v.minValue(policies.validation.providerParallel.min), v.maxValue(policies.validation.providerParallel.max)),
  })])))),
  sound: v.optional(v.strictObject(Object.fromEntries(catalog.soundProviders.map((sound) => [sound.id, v.strictObject({
    enabled: v.boolean(), baseUrl: text, model: text,
    parallel: sound.concurrency.locked ? v.literal(sound.concurrency.parallel) : v.boolean(),
    maxParallel: sound.concurrency.locked ? v.literal(sound.concurrency.maxParallel) : v.pipe(v.number(), v.integer(), v.minValue(policies.validation.providerParallel.min), v.maxValue(policies.validation.providerParallel.max)),
  })])))),
})
return appSettingsSchema
}

export const getAppSettings = createServerFn({ method: 'GET' }).handler(
  async (): Promise<AppSettings> => {
    const { readSettings } = await import('~/server/settings-store')
    return readSettings()
  },
)

export const saveAppSettings = createServerFn({ method: 'POST' })
  .validator((data: { settings: AppSettings; baseline: AppSettings }) => {
    if (!data?.settings || !data?.baseline) throw new Error('A settings save requires its loaded baseline.')
    return data
  })
  .handler(async ({ data }) => {
    const { writeSettings } = await import('~/server/settings-store')
    const settings = await writeSettings(data.settings, data.baseline)
    return { ok: true as const, settings }
  })

export const appSettingsQuery = queryOptions({
  queryKey: ['app-settings'], meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/settings')] },
  queryFn: () => getAppSettings(),
})
