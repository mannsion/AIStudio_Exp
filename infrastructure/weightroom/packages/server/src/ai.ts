import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { HttpError } from '../../http/mod.ts'
import { loadAssistantLimits } from '../../assistant/mod.ts'
import type { AssistantConfig } from '../../assistant/mod.ts'
import type { AssistantBounds } from '../../core/src/ports.ts'
import type {
  AiAuth, AiKind, AiKindInfo, AiModels, AiProvider, AiProviderInput, AiProviderPatch, AiSettings, AiTestResult, AssistantSettings, AssistantSettingsInput,
} from './contract.ts'
import { accountOf, createSignIns, hasSignIn, type OAuthCredential } from './ai-signin.ts'

/** A refused input (unknown provider, invalid bound, …): the API answers 400 with the message. */
export class AiInputError extends Error {}
/** A provider id that does not exist: the API answers 404. */
export class AiNotFound extends Error {}

/**
 * The AI providers and the model assistant's settings, Weightroom's own (docs/design.md §11):
 *
 *   `<home>/state/ai.json`          providers (kind, label, base URL, auth, enabled) and the assistant's settings; no secrets
 *   `<home>/state/ai-secrets.json`  API keys and sign-in tokens by provider id, mode 0600; never returned by the API, never logged
 *
 * Both are state, not views or caches: nothing exports them, and the secrets file is read by this module only.
 */
export const AI_KINDS: AiKindInfo[] = [
  { kind: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', account: true, keyRequired: true },
  { kind: 'xai', label: 'xAI Grok', baseUrl: 'https://api.x.ai/v1', account: true, keyRequired: true },
  { kind: 'meta', label: 'Meta Llama', baseUrl: 'https://api.llama.com/compat/v1', account: false, keyRequired: true },
  { kind: 'deepseek', label: 'DeepSeek', baseUrl: 'https://api.deepseek.com', account: false, keyRequired: true },
  { kind: 'custom', label: 'Custom (OpenAI-compatible)', baseUrl: null, account: false, keyRequired: false },
]

/** The ChatGPT account speaks the Codex Responses API at this origin; its models are pi-ai's `openai-codex` catalog (a typed id is allowed too). */
export const CODEX_BASE_URL = 'https://chatgpt.com/backend-api'
export const CODEX_MODELS = ['gpt-5.3-codex-spark', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'gpt-6-luna', 'gpt-6-sol']

const kindInfo = (kind: string): AiKindInfo => {
  const found = AI_KINDS.find((item) => item.kind === kind)
  if (!found) throw new AiInputError(`Unknown provider kind "${kind}".`)
  return found
}

type StoredProvider = { id: string; kind: AiKind; label: string; enabled: boolean; baseUrl: string; auth: AiAuth }
type StoredSettings = {
  schema: 1
  assistant: { enabled: boolean; providerId: string | null; model: string; bounds: AssistantBounds }
  providers: StoredProvider[]
}
type Secrets = Record<string, { apiKey?: string; oauth?: OAuthCredential }>

const EMPTY: StoredSettings = { schema: 1, assistant: { enabled: false, providerId: null, model: '', bounds: {} }, providers: [] }

/** A private file written whole through a temporary file and a rename, mode 0600. */
async function writePrivate(path: string, value: unknown): Promise<void> {
  const temporary = `${path}.${crypto.randomUUID()}.tmp`
  await writeFile(temporary, `${JSON.stringify(value, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
  await rename(temporary, path)
}

async function readJson<T>(path: string, fallback: T): Promise<T> {
  try {
    return JSON.parse(await readFile(path, 'utf8')) as T
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return fallback
    throw new Error(`${path} could not be read: ${error instanceof Error ? error.message : String(error)}`)
  }
}

function httpUrl(raw: string | undefined, what: string): string {
  const value = (raw ?? '').trim()
  let url: URL
  try {
    url = new URL(value)
  } catch {
    throw new AiInputError(`${what} must be an http(s) URL.`)
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') throw new AiInputError(`${what} must be an http(s) URL.`)
  url.username = ''
  url.password = ''
  return url.href.replace(/\/+$/, '')
}

/** Error text with every secret this module holds blanked, in case a server echoes its request. */
function scrub(message: string, secrets: Iterable<string>): string {
  let out = message
  for (const secret of secrets) if (secret.length >= 8) out = out.split(secret).join('***')
  return out
}

export type AiService = Awaited<ReturnType<typeof openAi>>

export async function openAi(stateDir: string, deps: { fetch?: typeof fetch; changed: () => void; log?: (message: string) => void }) {
  await mkdir(stateDir, { recursive: true, mode: 0o700 })
  const settingsPath = join(stateDir, 'ai.json')
  const secretsPath = join(stateDir, 'ai-secrets.json')
  const fetchImpl: typeof fetch = deps.fetch ?? ((input, init) => globalThis.fetch(input, init))
  let settings: StoredSettings = { ...EMPTY, ...(await readJson<Partial<StoredSettings>>(settingsPath, {})) }
  settings = { ...settings, assistant: { ...EMPTY.assistant, ...settings.assistant }, providers: settings.providers ?? [] }
  let secrets = await readJson<Secrets>(secretsPath, {})
  // every built-in kind is always present (no add step): a provider is configured once it holds a key or a sign-in
  for (const info of AI_KINDS) {
    if (info.kind === 'custom' || settings.providers.some((item) => item.kind === info.kind)) continue
    settings = { ...settings, providers: [...settings.providers, { id: info.kind, kind: info.kind, label: info.label, enabled: true, baseUrl: info.baseUrl!, auth: info.account ? 'account' : 'key' }] }
  }
  // writes are serialized so two requests never interleave a read-modify-write of either file
  let queue: Promise<unknown> = Promise.resolve()
  const serial = <T>(task: () => Promise<T>): Promise<T> => {
    const run = queue.then(task, task)
    queue = run.catch(() => {})
    return run
  }
  const saveSettings = () => writePrivate(settingsPath, settings)
  const saveSecrets = () => writePrivate(secretsPath, secrets)

  const signIns = createSignIns({
    fetch: fetchImpl,
    changed: deps.changed,
    credentials: {
      read: (id) => secrets[id]?.oauth ?? null,
      write: (id, credential) => serial(async () => {
        secrets = { ...secrets, [id]: { ...secrets[id], oauth: credential } }
        await saveSecrets()
      }),
      clear: (id) => serial(async () => {
        if (!secrets[id]?.oauth) return
        const { oauth: _gone, ...rest } = secrets[id]
        secrets = { ...secrets, [id]: rest }
        await saveSecrets()
      }),
    },
  })

  function provider(id: string): StoredProvider {
    const found = settings.providers.find((item) => item.id === id)
    if (!found) throw new AiNotFound(`No AI provider "${id}".`)
    return found
  }

  /** The credential in force: the preferred one when it exists, else the other one; null when neither does. A keyless custom server uses `key`. */
  function usingOf(item: StoredProvider): AiAuth | null {
    const info = kindInfo(item.kind)
    const account = info.account && Boolean(secrets[item.id]?.oauth)
    const key = Boolean(secrets[item.id]?.apiKey) || (!info.keyRequired && item.kind === 'custom')
    if (item.auth === 'account' && account) return 'account'
    if (key) return 'key'
    return account ? 'account' : null
  }

  function view(item: StoredProvider): AiProvider {
    const account = hasSignIn(item.kind)
      ? (() => {
        const credential = secrets[item.id]?.oauth
        return { signedIn: Boolean(credential), email: credential ? accountOf(credential.access) : null, expiresAt: credential?.expires ?? null, login: signIns.loginOf(item.id) }
      })()
      : null
    return { id: item.id, kind: item.kind, label: item.label, enabled: item.enabled, baseUrl: item.baseUrl, auth: item.auth, builtin: item.kind !== 'custom', configured: usingOf(item) !== null, using: usingOf(item), keySet: Boolean(secrets[item.id]?.apiKey), account }
  }

  /** Why a provider cannot serve requests right now, null when it can (sync: no token refresh). */
  function problemOf(item: StoredProvider): string | null {
    if (!item.enabled) return `${item.label} is switched off.`
    if (usingOf(item) === null) return `${item.label} has no API key or sign-in.`
    return null
  }

  function assistantView(): AssistantSettings {
    const { enabled, providerId, model, bounds } = settings.assistant
    let problem: string | null = null
    if (enabled) {
      const item = settings.providers.find((candidate) => candidate.id === providerId)
      if (!item) problem = 'No AI provider is picked.'
      else if (!model.trim()) problem = 'No model is picked.'
      else problem = problemOf(item)
    }
    return { enabled, providerId, model, bounds, ready: enabled && problem === null, problem }
  }

  /** The bearer credential of a provider (an API key, or a refreshed account token); null for a keyless server. */
  async function bearer(item: StoredProvider): Promise<string | null> {
    if (usingOf(item) === 'account') {
      if (!hasSignIn(item.kind)) throw new AiInputError(`${item.label} has no account sign-in.`)
      return await signIns.accessToken(item.id, item.kind)
    }
    return secrets[item.id]?.apiKey ?? null
  }

  function secretValues(item: StoredProvider): string[] {
    const held = secrets[item.id]
    return [held?.apiKey, held?.oauth?.access, held?.oauth?.refresh].filter((value): value is string => Boolean(value))
  }

  /** `GET <base>/models` with the provider's credential, sent to its own origin only. */
  async function fetchModels(item: StoredProvider, signal?: AbortSignal): Promise<string[]> {
    if (usingOf(item) === 'account' && item.kind === 'openai') return CODEX_MODELS
    const base = new URL(item.baseUrl.endsWith('/') ? item.baseUrl : `${item.baseUrl}/`)
    const url = new URL('models', base)
    const headers = new Headers({ accept: 'application/json' })
    let token: string | null
    try {
      token = await bearer(item)
    } catch (error) {
      throw new Error(scrub(error instanceof Error ? error.message : String(error), secretValues(item)))
    }
    if (token && url.origin === base.origin) headers.set('authorization', `Bearer ${token}`)
    const timeout = AbortSignal.timeout(20_000)
    const response = await fetchImpl(url.toString(), { headers, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
    if (!response.ok) {
      const body = await response.text().catch(() => '')
      throw new HttpError(response.status, url.toString(), body.slice(0, 300))
    }
    const body = await response.json().catch(() => null) as { data?: unknown } | unknown[] | null
    const entries = Array.isArray(body) ? body : Array.isArray(body?.data) ? body.data : []
    const ids = entries.map((entry) => (typeof entry === 'string' ? entry : (entry as { id?: unknown } | null)?.id)).filter((id): id is string => typeof id === 'string' && id.length > 0)
    return [...new Set(ids)].sort((a, b) => a.localeCompare(b))
  }

  function newId(kind: string): string {
    return `${kind}-${crypto.randomUUID().slice(0, 6)}`
  }

  const snapshot = (): AiSettings => ({ assistant: assistantView(), providers: settings.providers.map(view), kinds: AI_KINDS })

  return {
    settings: snapshot,

    /** Sync: the assistant is switched on and its provider, model and credential are in place (learn jobs may run). */
    assistantReady(): boolean {
      return assistantView().ready
    },

    /** The provider, model and credential for one assistant call, or null while the assistant is off or not usable. A sign-in token is refreshed here. */
    async assistantConfig(): Promise<{ config: AssistantConfig; bounds: AssistantBounds } | null> {
      const current = assistantView()
      if (!current.ready || !current.providerId) return null
      const item = provider(current.providerId)
      const token = await bearer(item)
      // a ChatGPT account speaks the Codex Responses API at chatgpt.com, not chat-completions at api.openai.com
      if (item.kind === 'openai' && usingOf(item) === 'account') {
        return { config: { baseUrl: CODEX_BASE_URL, model: current.model, apiKey: token ?? '', wire: 'codex', accountId: secrets[item.id]?.oauth?.accountId }, bounds: current.bounds }
      }
      return { config: { baseUrl: item.baseUrl, model: current.model, apiKey: token ?? '' }, bounds: current.bounds }
    },

    async updateAssistant(input: AssistantSettingsInput): Promise<AiSettings> {
      await serial(async () => {
        const next = { ...settings.assistant }
        if (input.providerId !== undefined) {
          if (input.providerId !== null) provider(input.providerId)
          next.providerId = input.providerId
        }
        if (input.model !== undefined) {
          if (typeof input.model !== 'string') throw new AiInputError('model must be a string.')
          next.model = input.model.trim()
        }
        if (input.bounds !== undefined) {
          if (!input.bounds || typeof input.bounds !== 'object' || Array.isArray(input.bounds)) throw new AiInputError('bounds must be an object.')
          try {
            loadAssistantLimits(input.bounds)
          } catch (error) {
            throw new AiInputError(error instanceof Error ? error.message : String(error))
          }
          next.bounds = input.bounds
        }
        if (input.enabled !== undefined) {
          if (typeof input.enabled !== 'boolean') throw new AiInputError('enabled must be true or false.')
          if (input.enabled && (!next.providerId || !next.model)) throw new AiInputError('Pick a provider and a model before turning the assistant on.')
          next.enabled = input.enabled
        }
        settings = { ...settings, assistant: next }
        await saveSettings()
      })
      deps.changed()
      return snapshot()
    },

    async addProvider(input: AiProviderInput): Promise<AiProvider> {
      const info = kindInfo(input.kind)
      if (info.kind !== 'custom') throw new AiInputError(`${info.label} is already listed; set its key or sign in. Only custom servers are added.`)
      const baseUrl = info.baseUrl ?? httpUrl(input.baseUrl, 'The base URL')
      const auth: AiAuth = 'key'
      const item: StoredProvider = {
        id: newId(info.kind), kind: info.kind, label: (input.label ?? '').trim() || info.label, enabled: input.enabled ?? true, baseUrl, auth,
      }
      await serial(async () => {
        settings = { ...settings, providers: [...settings.providers, item] }
        if (typeof input.apiKey === 'string' && input.apiKey.trim()) {
          secrets = { ...secrets, [item.id]: { apiKey: input.apiKey.trim() } }
          await saveSecrets()
        }
        await saveSettings()
      })
      deps.changed()
      return view(item)
    },

    async updateProvider(id: string, patch: AiProviderPatch): Promise<AiProvider> {
      const updated = await serial(async () => {
        const current = provider(id)
        const info = kindInfo(current.kind)
        const next = { ...current }
        if (patch.label !== undefined) next.label = String(patch.label).trim() || info.label
        if (patch.enabled !== undefined) next.enabled = Boolean(patch.enabled)
        if (patch.baseUrl !== undefined) {
          if (info.baseUrl !== null) throw new AiInputError(`${info.label} has a fixed endpoint.`)
          next.baseUrl = httpUrl(patch.baseUrl, 'The base URL')
        }
        if (patch.auth !== undefined) {
          if (patch.auth !== 'key' && patch.auth !== 'account') throw new AiInputError('auth must be "key" or "account".')
          if (patch.auth === 'account' && !info.account) throw new AiInputError(`${info.label} has no account sign-in.`)
          next.auth = patch.auth
        }
        if (patch.apiKey !== undefined) {
          const held = { ...secrets[id] }
          if (patch.apiKey === null || !String(patch.apiKey).trim()) delete held.apiKey
          else held.apiKey = String(patch.apiKey).trim()
          secrets = { ...secrets, [id]: held }
          await saveSecrets()
        }
        settings = { ...settings, providers: settings.providers.map((item) => (item.id === id ? next : item)) }
        await saveSettings()
        return next
      })
      deps.changed()
      return view(updated)
    },

    async removeProvider(id: string): Promise<void> {
      if (provider(id).kind !== 'custom') throw new AiInputError('A built-in provider stays listed; clear its key and sign out instead.')
      await signIns.forget(id)
      await serial(async () => {
        const { [id]: _gone, ...rest } = secrets
        secrets = rest
        await saveSecrets()
        const assistant = settings.assistant.providerId === id ? { ...settings.assistant, providerId: null, enabled: false } : settings.assistant
        settings = { ...settings, assistant, providers: settings.providers.filter((item) => item.id !== id) }
        await saveSettings()
      })
      deps.changed()
    },

    async models(id: string, signal?: AbortSignal): Promise<AiModels> {
      const item = provider(id)
      const models = await fetchModels(item, signal)
      return usingOf(item) === 'account' && item.kind === 'openai' ? { models, catalog: 'codex' } : { models }
    },

    /** Never throws for a provider's own failure: `ok: false` with the reason (secrets blanked). */
    async test(id: string, signal?: AbortSignal): Promise<AiTestResult> {
      const item = provider(id)
      try {
        const models = await fetchModels(item, signal)
        return { ok: true, models: models.length }
      } catch (error) {
        if (error instanceof AiInputError && usingOf(item) === 'account') {
          // an account token that refreshes is as much of a test as this provider allows
          try {
            await bearer(item)
            return { ok: true }
          } catch (inner) {
            return { ok: false, error: scrub(inner instanceof Error ? inner.message : String(inner), secretValues(item)) }
          }
        }
        return { ok: false, error: scrub(error instanceof Error ? error.message : String(error), secretValues(item)) }
      }
    },

    async startSignIn(id: string): Promise<AiProvider> {
      const item = provider(id)
      if (!hasSignIn(item.kind)) throw new AiInputError(`${kindInfo(item.kind).label} has no account sign-in.`)
      signIns.start(id, item.kind)
      return view(item)
    },

    /** Cancels a running sign-in, else signs out. */
    async endSignIn(id: string): Promise<AiProvider> {
      const item = provider(id)
      if (!signIns.cancel(id)) await signIns.signOut(id)
      return view(item)
    },
  }
}
