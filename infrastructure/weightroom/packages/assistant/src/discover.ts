import { HttpError } from '../../http/mod.ts'
import type { AssistantBounds, AssistantLimits } from '../../core/mod.ts'
import { loadAssistantLimits } from './config.ts'
import type { AssistantConfig, DiscoveredLimits } from './config.ts'

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const positive = (value: unknown): number | undefined => typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : undefined

/** The context window a `/models` entry reports (the field names AIStudio reads, plus the other common ones). */
function contextOf(entry: Record<string, unknown>): number | undefined {
  const meta = isRecord(entry.meta) ? entry.meta : {}
  return positive(meta.n_ctx) ?? positive(entry.context_length) ?? positive(entry.context_window) ?? positive(entry.max_context_length) ?? positive(entry.max_model_len)
}

/** The most one answer may hold, when the entry says. */
function outputOf(entry: Record<string, unknown>): number | undefined {
  const top = isRecord(entry.top_provider) ? entry.top_provider : {}
  return positive(top.max_completion_tokens) ?? positive(entry.max_completion_tokens) ?? positive(entry.max_output_tokens)
}

/**
 * Asks the OpenAI-compatible server for its model list (`GET <base>/models`, the same bearer key when there is one, sent to its own origin only)
 * and reads the configured model's context window and answer limit. The entry whose `id` is the model; a server that lists
 * exactly one model answers for any name. Throws when the request fails (the caller decides whether to ask again);
 * an unlisted model or an entry without the fields gives `{}`.
 */
export async function discoverModelLimits(config: AssistantConfig, fetchImpl: typeof fetch = fetch, signal?: AbortSignal): Promise<DiscoveredLimits> {
  if (config.wire === 'codex') return {} // the Codex backend lists no models
  const base = new URL(config.baseUrl.endsWith('/') ? config.baseUrl : `${config.baseUrl}/`)
  const url = new URL('models', base)
  const headers = new Headers({ accept: 'application/json' })
  if (config.apiKey && url.origin === base.origin) headers.set('authorization', `Bearer ${config.apiKey}`)
  const timeout = AbortSignal.timeout(15_000)
  const response = await fetchImpl(url.toString(), { headers, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
  if (!response.ok) {
    const body = await response.text().catch(() => '')
    throw new HttpError(response.status, url.toString(), body.slice(0, 200))
  }
  const body = await response.json().catch(() => null)
  const entries = (isRecord(body) && Array.isArray(body.data) ? body.data : Array.isArray(body) ? body : []).filter(isRecord)
  const entry = entries.find((item) => item.id === config.model) ?? (entries.length === 1 ? entries[0] : undefined)
  if (!entry) return {}
  return { contextTokens: contextOf(entry), answerTokens: outputOf(entry) }
}

/**
 * The assistant's limits with discovery: asked lazily on the first `resolve()`, cached for the process once the server has
 * answered, asked again next time after a failure. A failed discovery falls back to the settings and the defaults, is logged
 * once, and never fails learning.
 */
export function createLimitsResolver(options: {
  config: AssistantConfig
  /** the settings' bounds: an explicit one beats what the server reports */
  bounds: AssistantBounds
  fetch?: typeof fetch
  log?: (message: string) => void
}) {
  let cached: AssistantLimits | null = null
  let logged = false
  return {
    async resolve(signal?: AbortSignal): Promise<AssistantLimits> {
      if (cached) return cached
      try {
        cached = loadAssistantLimits(options.bounds, await discoverModelLimits(options.config, options.fetch, signal))
        return cached
      } catch (error) {
        if (signal?.aborted) throw signal.reason ?? error
        if (!logged) {
          logged = true
          options.log?.(`[weightroom] assistant: could not read the model's limits from ${new URL(options.config.baseUrl).origin} (${error instanceof Error ? error.message : String(error)}); using the settings and defaults`)
        }
        return loadAssistantLimits(options.bounds)
      }
    },
  }
}
