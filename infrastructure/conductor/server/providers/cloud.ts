import type { ProviderAuth, ProviderDialect, ProviderPlugin } from '../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../contracts/plugins.ts'

/**
 * Built-in cloud provider plugins. Conductor relays each provider's HTTP
 * byte-for-byte (`relay.ts`); what differs is the request dialect, how the
 * credential is attached and whether a sign-in can supply it. Cloud lanes take
 * capacity from the pushed provider configuration.
 */

function cloudProvider(id: string, dialect: ProviderDialect, auth: ProviderAuth, signIn: boolean): ProviderPlugin {
  return { contractVersion: PLUGIN_CONTRACT_VERSION, id, version: '1.0.0', kind: 'provider', capabilities: { dialect, auth, signIn, local: false } }
}

/** OpenAI-compatible Chat Completions (OpenAI, Venice and most other providers). */
export const openAiCompatibleProvider = cloudProvider('openai-compatible', 'openai-completions', 'bearer', false)

/**
 * Home lab LLM Gate (Rust gateway over pooled llama-swap backends): speaks OpenAI Chat Completions with bearer API key auth
 * and runs cold model swaps that may pause for minutes, so `fixedSlots` keeps the adaptive headroom limiter from narrowing it.
 * Multi-backend pooling and cross-model turns live inside llm-gate (`oneModel` stays off), while per-model concurrent request
 * limits come from `/v1/models` metadata scaled by `x-llm-gate-pool-size` (`modelConcurrency: true`).
 */
export const llmGateProvider: ProviderPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'llm-gate',
  version: '1.0.0',
  kind: 'provider',
  capabilities: { dialect: 'openai-completions', auth: 'bearer', signIn: false, local: false, fixedSlots: true, modelConcurrency: true },
}

/** OpenAI's Responses API. */
export const openAiResponsesProvider = cloudProvider('openai-responses', 'openai-responses', 'bearer', false)

/** The ChatGPT sign-in's Codex endpoint: Responses shape, credential from the sign-in token. */
export const openAiCodexProvider = cloudProvider('openai-codex', 'openai-codex-responses', 'bearer', true)

/** xAI: OpenAI-compatible, with an API key or the SuperGrok/X Premium sign-in token. */
export const xaiProvider = cloudProvider('xai', 'openai-completions', 'bearer', true)

/** Anthropic Messages API: the key travels in `x-api-key` (callers add `anthropic-version`). */
export const anthropicProvider = cloudProvider('anthropic', 'anthropic-messages', 'x-api-key', false)

/** Google's Gemini API (`generateContent`, `streamGenerateContent`): the key travels in `x-goog-api-key`. Gemini 3's thought
 * signatures survive only its own API, so agents call it through pi-ai's Google adapter rather than the OpenAI-compatible endpoint. */
export const googleProvider = cloudProvider('google', 'google-generative-ai', 'x-goog-api-key', false)

/** ElevenLabs' own REST API (voices): the key travels in the `xi-api-key` header. */
export const elevenLabsProvider = cloudProvider('elevenlabs', 'elevenlabs', 'elevenlabs-key', false)

/** TypeSafe's System One (Jev): typed decisions at `POST systemone`, a bearer key; the body passes through and `usage` is counted. */
export const systemOneProvider = cloudProvider('systemone', 'systemone', 'bearer', false)

/** OpenAI's Decisions API (GPT-6 Luna): typed decisions at `POST decisions`, a bearer key; the body passes through and `usage` is counted. */
export const openAiDecisionsProvider = cloudProvider('openai-decisions', 'openai-decisions', 'bearer', false)

export const CLOUD_PROVIDERS: ProviderPlugin[] = [openAiCompatibleProvider, llmGateProvider, openAiResponsesProvider, openAiCodexProvider, xaiProvider, anthropicProvider, googleProvider, elevenLabsProvider, systemOneProvider, openAiDecisionsProvider]
