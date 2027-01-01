import type { AssistantBounds, AssistantLimits } from '../../core/mod.ts'

/**
 * The assistant's provider, model and credential for one call, resolved by the server from its AI settings
 * (`state/ai.json` and the private `state/ai-secrets.json`): never logged, returned or put in fixtures. `apiKey` is
 * empty for a keyless server (a local llama.cpp).
 */
export type AssistantConfig = {
  baseUrl: string
  model: string
  apiKey: string
  /** `chat` (default): OpenAI chat-completions at `<base>/chat/completions`; `codex`: the ChatGPT account's Codex Responses API at `<base>/codex/responses` (`apiKey` is the account's access token) */
  wire?: 'chat' | 'codex'
  /** the ChatGPT account id for the `codex` wire; read from the access token when absent */
  accountId?: string
}

/** What the model server reports about the configured model (`discoverModelLimits`); a field the server does not report is absent. */
export type DiscoveredLimits = { contextTokens?: number; answerTokens?: number }

/** Defaults for a local model: a long timeout (reasoning models take minutes), one request at a time. */
export const DEFAULT_LIMITS: AssistantLimits = {
  contextTokens: 32_768,
  answerTokens: 8_192,
  inputChars: 120_000,
  timeoutMs: 600_000,
  attempts: 3,
  backoffMs: [5_000, 30_000, 120_000],
  concurrency: 1,
}

function whole(value: number | undefined, name: string, min: number, fallback: number): number {
  if (value === undefined || value === null) return fallback
  if (!Number.isInteger(value) || value < min) throw new Error(`${name} must be a whole number of at least ${min}, not "${value}".`)
  return value
}

/**
 * The assistant's bounds from its settings (all optional), else what the model server reports, else the default:
 * `contextTokens` (the model's context window, default 32768), `answerTokens` (kept free for the answer, 8192),
 * `inputChars` (most characters of page text it reads in one run, 120000; never more than the context leaves room for),
 * `timeoutSeconds` (one model call, 600), `attempts` (3), `backoffSeconds` (waits between attempts, 5, 30, 120) and
 * `concurrency` (1). An invalid value throws with the field named.
 */
export function loadAssistantLimits(bounds: AssistantBounds = {}, discovered: DiscoveredLimits | null = null): AssistantLimits {
  // an explicit setting beats what the model server reports (`discover.ts`), which beats the default
  const contextTokens = whole(bounds.contextTokens, 'contextTokens', 2_048, discovered?.contextTokens ?? DEFAULT_LIMITS.contextTokens)
  // a reported output limit is clamped to half the window: some servers report the window itself
  const answerFallback = Math.min(discovered?.answerTokens ?? DEFAULT_LIMITS.answerTokens, Math.floor(contextTokens / 2))
  const answerTokens = whole(bounds.answerTokens, 'answerTokens', 256, Math.max(256, answerFallback))
  if (answerTokens >= contextTokens) throw new Error('answerTokens must be smaller than contextTokens.')
  let backoffMs = DEFAULT_LIMITS.backoffMs
  if (bounds.backoffSeconds !== undefined) {
    if (!Array.isArray(bounds.backoffSeconds) || bounds.backoffSeconds.length === 0 || bounds.backoffSeconds.some((value) => !Number.isFinite(value) || value < 0)) {
      throw new Error('backoffSeconds must be a list of seconds, each zero or more.')
    }
    backoffMs = bounds.backoffSeconds.map((value) => Math.round(value * 1000))
  }
  return {
    contextTokens,
    answerTokens,
    inputChars: whole(bounds.inputChars, 'inputChars', 2_000, DEFAULT_LIMITS.inputChars ?? 120_000),
    timeoutMs: whole(bounds.timeoutSeconds, 'timeoutSeconds', 1, DEFAULT_LIMITS.timeoutMs / 1000) * 1000,
    attempts: whole(bounds.attempts, 'attempts', 1, DEFAULT_LIMITS.attempts),
    backoffMs,
    concurrency: whole(bounds.concurrency, 'concurrency', 1, DEFAULT_LIMITS.concurrency),
  }
}

/** Characters per token used to turn the context window into a character budget (conservative: tags, JSON and non-English text run denser than prose). */
export const CHARS_PER_TOKEN = 3
/** What the system prompt, tool schemas and the turns' own text take out of the window. */
const PROMPT_OVERHEAD_CHARS = 12_000
const MIN_INPUT_CHARS = 6_000

/** The most characters of tool output one learn run may put in front of the model: the configured `inputChars`, but never more than the context leaves room for after the answer. */
export function inputBudgetChars(limits: AssistantLimits): number {
  const fits = Math.max(MIN_INPUT_CHARS, (limits.contextTokens - limits.answerTokens) * CHARS_PER_TOKEN - PROMPT_OVERHEAD_CHARS)
  return limits.inputChars ? Math.max(MIN_INPUT_CHARS, Math.min(limits.inputChars, fits)) : fits
}
