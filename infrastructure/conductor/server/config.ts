import { PROXY_TOOLSETS } from './agents/toolsets/index.ts'
import { parseConductorPolicy } from '../contracts/policy.ts'
import type { BrowserServiceConfig, ProviderApi, ProviderConfig, ProxyAgentConfig, ProxyConfig, PublicProviderConfig, PublicProxyConfig } from './types.ts'

/** Thrown for any invalid PUT /config body; the handler maps it to 400 bad_request. */
export class ConfigError extends Error {}

const ID_PATTERN = /^[a-z0-9][a-z0-9-]*$/
/** The provider APIs this build relays (its health reply lists them, so an app can tell an older build). */
export const PROVIDER_APIS: ProviderApi[] = ['openai-completions', 'openai-responses', 'openai-codex-responses', 'anthropic-messages', 'google-generative-ai', 'elevenlabs', 'systemone', 'openai-decisions']

function object(value: unknown, field: string): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new ConfigError(`${field} must be an object.`)
  return value as Record<string, unknown>
}

function string(value: unknown, field: string): string {
  if (typeof value !== 'string') throw new ConfigError(`${field} must be a string.`)
  return value
}

function nonEmpty(value: unknown, field: string): string {
  const text = string(value, field)
  if (!text.trim()) throw new ConfigError(`${field} must not be empty.`)
  return text
}

function boolean(value: unknown, field: string): boolean {
  if (typeof value !== 'boolean') throw new ConfigError(`${field} must be a boolean.`)
  return value
}

/** http/https only: the proxy fetches this itself, so file:/data: URLs would be a local-read vector. */
function httpUrl(value: unknown, field: string): string {
  const text = nonEmpty(value, field)
  let parsed: URL
  try {
    parsed = new URL(text)
  } catch {
    throw new ConfigError(`${field} must be a valid URL.`)
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ConfigError(`${field} must be an http or https URL.`)
  return text
}

function parseProvider(value: unknown, index: number): ProviderConfig {
  const input = object(value, `providers[${index}]`)
  const id = nonEmpty(input.id, `providers[${index}].id`)
  if (!ID_PATTERN.test(id)) throw new ConfigError(`providers[${index}].id "${id}" must match ${ID_PATTERN}.`)
  const label = nonEmpty(input.label, `providers[${index}].label`)
  const baseUrl = httpUrl(input.baseUrl, `providers[${index}].baseUrl`)
  const apiKey = input.apiKey === null || input.apiKey === undefined ? null : nonEmpty(input.apiKey, `providers[${index}].apiKey`)
  const api = nonEmpty(input.api, `providers[${index}].api`) as ProviderApi
  if (!PROVIDER_APIS.includes(api)) throw new ConfigError(`providers[${index}].api must be one of ${PROVIDER_APIS.join(', ')}.`)
  const parallel = boolean(input.parallel, `providers[${index}].parallel`)
  const maxParallel = input.maxParallel
  if (typeof maxParallel !== 'number' || !Number.isSafeInteger(maxParallel) || maxParallel < 1) {
    throw new ConfigError(`providers[${index}].maxParallel must be a positive integer.`)
  }
  const enabled = boolean(input.enabled, `providers[${index}].enabled`)
  const provider: ProviderConfig = { id, label, baseUrl, apiKey, api, parallel, maxParallel, enabled }
  if (input.plugin !== undefined && input.plugin !== null) {
    const plugin = nonEmpty(input.plugin, `providers[${index}].plugin`)
    if (!ID_PATTERN.test(plugin)) throw new ConfigError(`providers[${index}].plugin must match ${ID_PATTERN}.`)
    provider.plugin = plugin
  }
  return provider
}

/** Strict validation of a pushed PUT /config body. Throws ConfigError on anything unexpected. */
export function parseConfig(value: unknown): ProxyConfig {
  const input = object(value, 'body')
  const revision = nonEmpty(input.revision, 'revision')
  if (!Array.isArray(input.providers)) throw new ConfigError('providers must be an array.')
  const providers = input.providers.map((item, index) => parseProvider(item, index))
  const seen = new Set<string>()
  for (const provider of providers) {
    if (seen.has(provider.id)) throw new ConfigError(`Duplicate provider id "${provider.id}".`)
    seen.add(provider.id)
  }
  let policy: ProxyConfig['policy']
  try { policy = parseConductorPolicy(input.policy) } catch (error) { throw new ConfigError(error instanceof Error ? error.message : 'Invalid Conductor policy.') }
  const toolsets: ProxyConfig['toolsets'] = Object.create(null)
  for (const [id, value] of Object.entries(object(input.toolsets, 'toolsets'))) {
    if (!ID_PATTERN.test(id) || !PROXY_TOOLSETS[id]) throw new ConfigError('Unknown executable Conductor toolset.')
    const entry = object(value, `toolsets.${id}`)
    toolsets[id] = { tools: Object.fromEntries(Object.entries(object(entry.tools, `toolsets.${id}.tools`)).map(([name, enabled]) => [name, boolean(enabled, `toolsets.${id}.tools.${name}`)])) }
  }
  const agentsInput = object(input.agents, 'agents')
  const agents: ProxyConfig['agents'] = {}
  for (const [name, entryValue] of Object.entries(agentsInput)) {
    const entry = object(entryValue, `agents.${name}`)
    let model: ProxyAgentConfig['model'] = null
    if (entry.model !== null) {
      const choice = object(entry.model, `agents.${name}.model`)
      model = { provider: nonEmpty(choice.provider, `agents.${name}.model.provider`), model: nonEmpty(choice.model, `agents.${name}.model.model`) }
    }
    if (!Array.isArray(entry.toolsets)) throw new ConfigError(`agents.${name}.toolsets must be an array.`)
    const toolsets = entry.toolsets.map((item, index) => nonEmpty(item, `agents.${name}.toolsets[${index}]`))
    agents[name] = { model, toolsets }
  }
  let browser: BrowserServiceConfig | null = null
  if (input.browser !== null && input.browser !== undefined) {
    const entry = object(input.browser, 'browser')
    browser = { baseUrl: httpUrl(entry.baseUrl, 'browser.baseUrl'), token: nonEmpty(entry.token, 'browser.token') }
  }
  return { revision, providers, agents, browser, policy, toolsets }
}

/** Drops provider API keys and the browser token for GET /config. */
export function toPublicConfig(config: ProxyConfig): PublicProxyConfig {
  return {
    revision: config.revision,
    policy: config.policy,
    toolsets: config.toolsets,
    agents: config.agents,
    browser: config.browser ? { baseUrl: config.browser.baseUrl, hasToken: true } : null,
    providers: config.providers.map((provider): PublicProviderConfig => {
      const { apiKey, ...rest } = provider
      return { ...rest, hasKey: apiKey !== null }
    }),
  }
}

export type ConfigStore = {
  get(): ProxyConfig | null
  set(config: ProxyConfig): void
  clear(): void
  epoch(): number
  lockSignal(): AbortSignal
  provider(id: string): ProviderConfig | null
}

/** RAM-only holder: nothing here ever touches disk, so a restart forgets provider keys. */
export function createConfigStore(): ConfigStore {
  let current: ProxyConfig | null = null
  let epoch = 0
  let lock = new AbortController()
  return {
    get() {
      return current
    },
    set(config) {
      current = config
    },
    clear() { current = null; epoch++; lock.abort(); lock = new AbortController() },
    epoch: () => epoch,
    lockSignal: () => lock.signal,
    provider(id) {
      return current?.providers.find((provider) => provider.id === id) ?? null
    },
  }
}
