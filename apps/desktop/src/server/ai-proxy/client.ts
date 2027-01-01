import { createHash } from 'node:crypto'
import type { SettingsDocument } from '../../lib/settings-engine/types'
import { listingPage, type OpenAIChatModel } from '../../lib/openai-chat'
import { activeToolsets } from '../../lib/agents/catalog'
import { effectiveProviderSettings, effectiveProviders, providerConcurrency } from '../../lib/providers'
import { catalogFromDocuments } from '../../lib/catalog/schema'
import { policiesFromDocuments, type AppPolicies } from '../../lib/policies/schema'
import { effectiveAgentModel, parseAppSettings } from '../../lib/app-settings'
import { parseConductorPolicy } from '../../../../../infrastructure/conductor/contracts/policy'
import { settingsEngine } from '../settings-engine/service'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'
import type {
  AgentRunRequest, AgentRunResult, ProviderConfig, ProxyConfig, ProxyError, ProxyHealth, QueueSnapshot, SessionUpdate,
} from '../../../../../infrastructure/conductor/server/types'
import { getProviderApiKey } from '../api-keys'
import { getProviderAccess } from '../providers/config'
import { conductorServiceConfig, localServiceConfig, stackGatewayUrl, type LocalServiceConfig } from '../services/local-service'
import { readSettings } from '../settings-store'
import { readSecret } from '../../lib/secrets-store'
import { storage } from '../storage/service'

/**
 * The app's model-routing client for Conductor (infrastructure/conductor). Every model API
 * call goes through the proxy: it holds the provider settings the app pushes
 * here (keys stay in its RAM), queues requests per provider according to each
 * provider's concurrency settings, and shows them in the AI queue. Before
 * each use the client checks that the proxy has the app's current settings and
 * pushes them when it does not (a restarted proxy starts empty).
 */
export class AiProxyUnavailableError extends Error {
  constructor(message = "Conductor isn't running. Start AIStudio with 'bun run up'.") {
    super(message)
    this.name = 'AiProxyUnavailableError'
  }
}

export class AiProxyRequestError extends Error {
  constructor(readonly status: number, readonly code: string, message: string) {
    super(message)
    this.name = 'AiProxyRequestError'
  }
}

export function aiProxyConfig(env: Record<string, string | undefined> = process.env): LocalServiceConfig {
  return conductorServiceConfig(env)
}

/**
 * The browser service (infrastructure/browser) as the proxy reaches it: through the Traefik
 * gateway's `/browser`, same as the app. No token means it has never started; the proxy then
 * offers no browser tools.
 */
export function browserServiceConfig(env: Record<string, string | undefined> = process.env): LocalServiceConfig {
  return localServiceConfig({ folder: 'browser', gatewayPath: 'browser', urlEnv: 'AISTUDIO_BROWSER_URL', tokenEnv: 'AISTUDIO_BROWSER_TOKEN', gateway: stackGatewayUrl() }, env)
}

/** The provider settings the proxy should run with, from Settings › AI Providers and the resolved keys. */
export async function buildProxyConfig(deps: { documents(): Promise<SettingsDocument[]>; access: (id: string) => Promise<Pick<Awaited<ReturnType<typeof getProviderAccess>>, 'baseUrl' | 'enabled' | 'api'>>; credential: typeof getProviderApiKey; secret?: (id: string) => Promise<string | undefined>; browser: typeof browserServiceConfig } = { documents: () => settingsEngine.snapshot('global'), access: getProviderAccess, credential: getProviderApiKey, secret: readSecret, browser: browserServiceConfig }): Promise<ProxyConfig> {
  const documents = await deps.documents()
  const catalog = catalogFromDocuments(documents)
  const policies = policiesFromDocuments(documents)
  const settings = parseAppSettings(documents.find((item) => item.id === 'app/settings')?.value, catalog, policies)
  const policy = parseConductorPolicy(documents.find((item) => item.id === 'app/conductor')?.value)
  const providers: ProviderConfig[] = []
  // the endpoints the user added are providers like any other, so the proxy runs them the same way
  for (const def of effectiveProviders(catalog, settings)) {
    const entry = effectiveProviderSettings(def.id, settings)
    let access: Awaited<ReturnType<typeof deps.access>>
    try { access = await deps.access(def.id) } catch { continue }
    if (!access.baseUrl) continue
    // Only providers in use need a credential (a sign-in may refresh its token here).
    const key = entry?.enabled && access.enabled ? await deps.credential(def.id) : { ok: false as const }
    providers.push({
      id: def.id, label: def.label, baseUrl: access.baseUrl, apiKey: key.ok ? key.apiKey : null,
      api: access.api, ...providerConcurrency(def, entry, policies), enabled: Boolean(entry?.enabled && access.enabled && key.ok),
    })
  }
  // sound providers (ElevenLabs) relay through Conductor like chat providers, but are not chat models
  for (const def of catalog.soundProviders ?? []) {
    const entry = settings.sound?.[def.id]
    const baseUrl = (entry?.baseUrl || def.defaultBaseUrl).trim()
    if (!baseUrl) continue
    const key = entry?.enabled ? await (deps.secret ?? readSecret)(def.secretId) : undefined
    const credentialed = def.apiKey === 'optional' || Boolean(key)
    providers.push({
      id: def.id, label: def.label, baseUrl, apiKey: key ?? null,
      api: 'elevenlabs', ...providerConcurrency(def as unknown as Parameters<typeof providerConcurrency>[0], entry, policies), enabled: Boolean(entry?.enabled && credentialed),
    })
  }
  // decision providers relay through Conductor the same way; the app posts `systemone` (Jev) or `decisions` (OpenAI) to them
  for (const def of catalog.decisionProviders ?? []) {
    const entry = settings.judges?.[def.id]
    const baseUrl = (entry?.baseUrl || def.defaultBaseUrl).trim().replace(/\/+$/, '').replace(/\/(systemone|decisions)$/, '')
    if (!baseUrl) continue
    const key = entry?.enabled ? await (deps.secret ?? readSecret)(def.secretId) : undefined
    const credentialed = def.apiKey === 'optional' || Boolean(key)
    providers.push({
      id: def.id, label: def.label, baseUrl, apiKey: key ?? null,
      api: def.runtimeApi, ...providerConcurrency(def as unknown as Parameters<typeof providerConcurrency>[0], entry, policies), enabled: Boolean(entry?.enabled && credentialed),
    })
  }
  const activeProviders = new Set(providers.filter((provider) => provider.enabled).map((provider) => provider.id))
  const agents = Object.fromEntries(catalog.proxyAgents.map((agent) => {
    const choice = settings.proxyAgents[agent.id]
    const effective = effectiveAgentModel(choice, settings)
    return [agent.id, {
      model: effective.provider && effective.model && activeProviders.has(effective.provider) ? { provider: effective.provider, model: effective.model } : null,
      toolsets: activeToolsets(agent, choice?.toolsets),
    }]
  }))
  const service = deps.browser()
  const browser = service.token ? service : null
  const toolsets = Object.fromEntries(catalog.proxyToolsets.map((toolset) => [toolset.id, { tools: toolset.tools }]))
  return withRevision({ providers, agents, browser, policy, toolsets })
}

/** A config body with its revision (a hash of the body), as Conductor keeps and reports it. */
function withRevision(body: Omit<ProxyConfig, 'revision'>): ProxyConfig {
  return { revision: createHash('sha256').update(JSON.stringify(body)).digest('hex').slice(0, 32), ...body }
}

/** Whether a Conductor build relays a provider API: its health lists them; a build that lists none predates both decision relays. */
const relays = (status: ProxyHealth, api: ProviderConfig['api']) => status.apis ? status.apis.includes(api) : api !== 'systemone' && api !== 'openai-decisions'

/** The global store's own revision when it has one, else a signature of its files: it covers settings sources and the
 *  private secrets file together, so it changes exactly when either input to `desired()` does. */
async function globalConfigRevision(): Promise<string> {
  const store = storage.globalStore()
  const value = await store.revision?.()
  if (value !== undefined) return String(value)
  const files = [...await store.list('settings'), ...await store.list('private')]
  return files.map((file) => `${file.path}:${file.size}:${file.mtime}`).sort().join('|')
}

export function createAiProxyClient(config: () => LocalServiceConfig = aiProxyConfig, desired: () => Promise<ProxyConfig> = buildProxyConfig, policies: () => Promise<AppPolicies> = readPolicies, revision: () => Promise<string> = globalConfigRevision, now: () => number = Date.now) {
  let checked: { at: number; revision: string } | null = null
  // Credentials can expire without a settings revision. Re-resolve at least twice inside
  // the provider's early-refresh window, while sharing any build already in flight.
  let desiredCache: { key: string; value: Promise<ProxyConfig>; at: number | null } | null = null

  async function resolveDesired(force = false, policiesSnapshot?: AppPolicies): Promise<ProxyConfig> {
    let key: string | null = null
    if (!force) { try { key = await revision() } catch { key = null } }
    const current = policiesSnapshot ?? await policies()
    const ttl = current.requests.providerRefreshEarlyMs / 2
    const cached = desiredCache
    if (key !== null && cached?.key === key && (cached.at === null || (now() >= cached.at && now() - cached.at < ttl))) return cached.value
    const value = Promise.resolve().then(desired)
    const entry = key !== null ? { key, value, at: null as number | null } : null
    desiredCache = entry
    try {
      const result = await value
      if (entry && desiredCache === entry) entry.at = now()
      return result
    } catch (error) {
      if (desiredCache === entry) desiredCache = null
      throw error
    }
  }

  async function request(path: string, init: RequestInit & { timeoutMs?: number } = {}, policiesSnapshot?: AppPolicies): Promise<Response> {
    const { baseUrl, token } = config()
    if (!token) throw new AiProxyUnavailableError("Conductor has not been started yet. Start AIStudio with 'bun run up'.")
    const { timeoutMs = (policiesSnapshot ?? await policies()).requests.aiProxyMs, ...rest } = init
    let response: Response
    try {
      response = await fetch(`${baseUrl}${path}`, {
        ...rest,
        signal: rest.signal ? AbortSignal.any([rest.signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs),
        headers: { authorization: `Bearer ${token}`, ...(rest.headers ?? {}) },
      })
    } catch (error) {
      if (rest.signal?.aborted) throw error
      throw new AiProxyUnavailableError()
    }
    if (response.ok) return response
    const body = await response.json().catch(() => null) as ProxyError | null
    throw new AiProxyRequestError(response.status, body?.error.code ?? 'error', body?.error.message ?? `Conductor request failed (${response.status}).`)
  }

  const json = async <T,>(path: string, init: RequestInit & { timeoutMs?: number } = {}, policiesSnapshot?: AppPolicies) => await (await request(path, init, policiesSnapshot)).json() as T
  const send = <T,>(method: string, path: string, body?: unknown, init: RequestInit & { timeoutMs?: number } = {}, policiesSnapshot?: AppPolicies) =>
    json<T>(path, { ...init, method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, policiesSnapshot)

  async function health(policiesSnapshot?: AppPolicies): Promise<ProxyHealth | null> {
    try {
      const current = policiesSnapshot ?? await policies()
      const response = await fetch(`${config().baseUrl}/health`, { signal: AbortSignal.timeout(current.requests.aiProxyMs) })
      return response.ok ? await response.json() as ProxyHealth : null
    } catch {
      return null
    }
  }

  // Providers whose API the running Conductor does not relay (a build older than the app) stay out of what it is sent, so
  // they never cost the rest their configuration; asking one for its address says why it cannot be reached.
  let unrelayed = new Set<string>()
  function relayable(wanted: ProxyConfig, status: ProxyHealth): ProxyConfig {
    const kept = wanted.providers.filter((provider) => relays(status, provider.api))
    unrelayed = new Set(wanted.providers.filter((provider) => !kept.includes(provider)).map((provider) => provider.id))
    if (!unrelayed.size) return wanted
    const { revision: _revision, ...body } = wanted
    return withRevision({ ...body, providers: kept })
  }

  /** Make sure the proxy runs with the app's current settings (checked at most every two seconds). */
  async function ensureConfigured(force = false, policiesSnapshot?: AppPolicies): Promise<void> {
    const current = policiesSnapshot ?? await policies()
    const wanted = await resolveDesired(force, current)
    if (!force && checked && checked.revision === wanted.revision && Date.now() - checked.at < current.requests.conductorSyncMs) return
    const status = await health(current)
    if (!status) throw new AiProxyUnavailableError()
    const sent = relayable(wanted, status)
    if (force || status.revision !== sent.revision) await send('PUT', '/config', sent, {}, current)
    checked = { at: Date.now(), revision: wanted.revision }
  }

  async function providerBaseUrl(provider: string, sessionId?: string | null, policiesSnapshot?: AppPolicies): Promise<string> {
    if (!(await resolveDesired()).providers.some((entry) => entry.id === provider)) throw new Error(`Unknown provider "${provider}".`)
    await ensureConfigured(false, policiesSnapshot)
    if (unrelayed.has(provider)) throw new Error(`Conductor runs an older build that cannot reach "${provider}": rebuild and restart Conductor to use it.`)
    const scope = sessionId ? `/s/${encodeURIComponent(sessionId)}` : ''
    return `${config().baseUrl}${scope}/p/${encodeURIComponent(provider)}/v1`
  }

  return {
    health: () => health(),
    /** Drops Conductor's in-memory credentials and cancels configured work when storage becomes unavailable. */
    lock: async () => { checked = null; desiredCache = null; await send('DELETE', '/config') },
    ensureConfigured,
    /** Push the settings now (after the user changes providers or keys). */
    sync: () => ensureConfigured(true),
    /** The token model clients send to the proxy instead of a provider key. */
    token: () => config().token,
    /**
     * The provider credential the proxy holds for a provider (API key or signed-in token, renewed when due).
     * Only for clients that must carry it themselves: the ChatGPT sign-in's Codex client reads its account from it.
     */
    async credential(provider: string): Promise<string> {
      const key = (await resolveDesired()).providers.find((item) => item.id === provider)?.apiKey
      if (!key) throw new Error(`${provider} has no usable credential. Check Settings › AI Providers.`)
      return key
    },
    providerBaseUrl,
    /** The provider's models through the proxy, plus optional gateway metadata (`x-llm-gate-pool-size`); `baseUrl` tries an unsaved address (settings "Test"). Google's listing comes in pages. */
    async listModelsWithMeta(provider: string, baseUrl?: string): Promise<{ models: OpenAIChatModel[]; poolSize?: number }> {
      const current = await policies()
      const base = await providerBaseUrl(provider, undefined, current)
      const models: OpenAIChatModel[] = []
      let poolSize: number | undefined
      let query = ''
      do {
        const response = await request(base.slice(config().baseUrl.length) + '/models' + query, { headers: baseUrl ? { 'x-aistudio-base-url': baseUrl } : {}, timeoutMs: current.requests.modelListingMs }, current)
        const rawPool = response.headers.get('x-llm-gate-pool-size')?.trim()
        if (rawPool && /^\d+$/.test(rawPool)) {
          const parsed = Number(rawPool)
          if (Number.isSafeInteger(parsed) && parsed >= 0) poolSize = parsed
        }
        const page = listingPage(await response.json())
        models.push(...page.models)
        query = page.next ? `?pageSize=1000&pageToken=${encodeURIComponent(page.next)}` : ''
      } while (query && models.length < current.models.listLimit)
      return { models, ...(poolSize !== undefined ? { poolSize } : {}) }
    },
    /** The provider's models through the proxy; `baseUrl` tries an unsaved address (settings "Test"). Google's listing comes in pages. */
    async listModels(provider: string, baseUrl?: string): Promise<OpenAIChatModel[]> {
      return (await this.listModelsWithMeta(provider, baseUrl)).models
    },
    /** The live queue; configures the proxy first so its lanes show before the first model call. */
    async queue(): Promise<QueueSnapshot> {
      const current = await policies()
      await ensureConfigured(false, current)
      return await json<QueueSnapshot>('/queue', {}, current)
    },
    updateSession: (id: string, update: SessionUpdate) => send<unknown>('PUT', `/sessions/${encodeURIComponent(id)}`, update),
    cancelSession: (id: string) => send<unknown>('POST', `/sessions/${encodeURIComponent(id)}/cancel`, {}),
    forgetSession: (id: string) => send<unknown>('DELETE', `/sessions/${encodeURIComponent(id)}`),
    cancelRequest: (id: string) => send<unknown>('POST', `/requests/${encodeURIComponent(id)}/cancel`, {}),
    removeRequest: (id: string) => send<unknown>('DELETE', `/requests/${encodeURIComponent(id)}`),
    flush: (scope: { provider?: string; sessionId?: string } = {}) => send<{ dropped: number }>('POST', '/queue/flush', scope),
    clearFinished: () => send<unknown>('POST', '/queue/clear', {}),
    /** Run an agent that lives in the proxy; aborting `signal` cancels it there. */
    async runAgent(name: string, input: AgentRunRequest, signal?: AbortSignal): Promise<AgentRunResult> {
      const current = await policies()
      await ensureConfigured(false, current)
      return await send<AgentRunResult>('POST', `/agents/${encodeURIComponent(name)}/runs`, input, { signal, timeoutMs: current.requests.proxyAgentMs }, current)
    },
  }
}

export type AiProxyClient = ReturnType<typeof createAiProxyClient>

export const aiProxy = createAiProxyClient()
