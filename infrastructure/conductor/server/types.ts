/**
 * The AI proxy's HTTP API contract. This file is the one definition: the
 * desktop app imports these types (type-only) from here.
 *
 * Every model API call in AIStudio goes through the proxy. It holds the
 * provider settings the app pushes (keys stay in RAM), routes OpenAI- and
 * Anthropic-compatible requests to the provider, and runs them through a
 * per-provider queue lane: one at a time for providers that are not parallel,
 * up to `maxParallel` for the others. Everything (queue, history, sessions,
 * keys) lives in memory only.
 *
 * Routes (all but /health need `Authorization: Bearer <data/api.token>`, or the token in `x-aistudio-proxy-token`):
 *   GET    /health                          ProxyHealth
 *   GET    /control/status                  ControlStatus (Docker Engine and native service health)
 *   POST   /control/start                   StartServicesRequest → ControlStatus (allowlisted Compose services only)
 *   GET    /setup/status                    SetupStatus (validated configuration and readiness)
 *   POST   /setup/configure                 ConfigureServiceRequest → SetupStatus
 *   GET    /setup/gpus                      SetupGpuStatus
 *   POST   /setup/gpus                      {prepare?,refresh?} → SetupGpuStatus
 *   POST   /setup/complete                  {fingerprint} → SetupStatus
 *   GET    /config                          PublicProxyConfig
 *   PUT    /config                          ProxyConfig → { revision }
 *   *      /p/:provider/v1/<path>            model API, no session
 *   *      /s/:session/p/:provider/v1/<path> model API on behalf of a session (session id URL-encoded)
 *          Callers name themselves with `x-aistudio-source-kind` and `x-aistudio-source-label` (URL-encoded, short plain words,
 *          no names or prompts); a request without them is shown as "Unlabeled · <route>".
 *          POST is queued; GET/HEAD (model listings) pass straight through. A GET may carry
 *          `x-aistudio-base-url` to try an unsaved base URL (settings "Test").
 *   GET    /queue                           QueueSnapshot
 *   GET    /queue/events                    SSE: `snapshot` events (QueueSnapshot JSON) on every change
 *   POST   /queue/flush                     { provider?, sessionId? } → { dropped } (queued requests only)
 *   POST   /queue/clear                     forget finished requests, runs and closed idle sessions
 *   POST   /requests/:id/cancel             cancel a queued or running request
 *   DELETE /requests/:id                    forget a finished request
 *   PUT    /sessions/:id                    SessionUpdate (label, meta, current turn)
 *   POST   /sessions/:id/cancel             cancel the session's active requests and agent runs
 *   DELETE /sessions/:id                    cancel, then forget the session
 *   POST   /agents/:name/runs               AgentRunRequest → AgentRunResult (proxy-side Flue agents)
 * Errors are `ProxyError` JSON with a matching HTTP status.
 */

export type { ControlPlane, ControlStatus, ControlService, ServiceState, StartServicesRequest } from './control/types.ts'
export type { SetupStatus, SetupGpuStatus, SetupWorkflow } from '../contracts/setup-status.ts'

/** pi-ai API ids; 'openai-codex-responses' is the Codex endpoint a ChatGPT sign-in reaches, 'anthropic-messages' the Anthropic Messages API, 'google-generative-ai' Google's own Gemini API. */
/** ... 'elevenlabs' is ElevenLabs' own REST API, 'systemone' TypeSafe's decision API (Jev) and 'openai-decisions' OpenAI's
 *  Decisions API (`POST decisions`, GPT-6 Luna); none is a chat shape agents can call. */
export type ProviderApi = 'openai-completions' | 'openai-responses' | 'openai-codex-responses' | 'anthropic-messages' | 'google-generative-ai' | 'elevenlabs' | 'systemone' | 'openai-decisions'

/** A provider as the app configures it. */
export type ProviderConfig = {
  /** The app's provider id: 'llm-gate', 'openai', 'venice', 'custom-local', … */
  id: string
  label: string
  /** Upstream base URL, e.g. https://api.openai.com/v1 or http://10.0.0.5:8000 (reachable from the proxy). */
  baseUrl: string
  apiKey: string | null
  /** Which API shape the provider's models speak (for proxy-side agents). */
  api: ProviderApi
  /** false: one request at a time. true: up to `maxParallel` at once. */
  parallel: boolean
  maxParallel: number
  enabled: boolean
  /** Provider plugin id (server/providers/); omitted: a plugin named like the provider, else the one for `api`. */
  plugin?: string
}

/** One proxy-side agent's settings from the app (Settings › Agents › Proxy agent). */
export type ProxyAgentConfig = {
  /** Default model (null: the agent needs a model in each run). */
  model: { provider: string; model: string } | null
  /** Toolsets switched on for it (server/agents/toolsets/), e.g. ['browser']. */
  toolsets: string[]
}

/** Where the browser service (infrastructure/browser) listens, as the proxy reaches it. */
export type BrowserServiceConfig = { baseUrl: string; token: string }

export type ProxyConfig = {
  /** Opaque value from the app; it compares it with /health to know whether the proxy has its latest settings. */
  revision: string
  policy: import('../contracts/policy.ts').ConductorPolicy
  /** Tool availability comes from the app catalog, separately from model/toolset selections. */
  toolsets: Record<string, { tools: Record<string, boolean> }>
  providers: ProviderConfig[]
  /** Proxy-side agents' settings, by agent name. */
  agents: Record<string, ProxyAgentConfig>
  /** null: no browser service; agents get no browser tools. */
  browser: BrowserServiceConfig | null
}

export type PublicProviderConfig = Omit<ProviderConfig, 'apiKey'> & { hasKey: boolean }
export type PublicProxyConfig = Omit<ProxyConfig, 'providers' | 'browser'> & {
  providers: PublicProviderConfig[]
  browser: { baseUrl: string; hasToken: boolean } | null
}

/** `apis`: the provider APIs the build relays (absent on builds older than the `systemone` relay). */
export type ProxyHealth = { service: 'conductor'; ok: true; configured: boolean; revision: string | null; version: string; apis?: ProviderApi[] }

export type RequestState = 'queued' | 'running' | 'streaming' | 'done' | 'failed' | 'cancelled' | 'dropped'

export type RequestOrigin = { kind: 'app' } | { kind: 'agent'; runId: string; agent: string }

/**
 * What issued a model request, in short plain words (never a prompt, payload, or user-written name): `kind` is a
 * stable id ('agent', 'judge', 'unlabeled', ...), `label` the line the AI queue shows.
 */
export type RequestSource = { kind: string; label: string }

export type ProxyRequest = {
  id: string
  sessionId: string | null
  /** The session's turn when the request arrived (set by the app with PUT /sessions/:id). */
  turnId: string | null
  provider: string
  /** `model` from the request body, when it has one. */
  model: string | null
  /** Path after the provider's base URL, e.g. 'chat/completions'. */
  endpoint: string
  stream: boolean
  state: RequestState
  /** Queued requests: place in their lane, 1 = next. */
  position: number | null
  queuedAt: number
  startedAt: number | null
  /** First response byte from the provider. */
  firstByteAt: number | null
  finishedAt: number | null
  /** Upstream HTTP status, once known. */
  status: number | null
  error: string | null
  /** Token counts when the provider reported them. */
  usage: { input: number | null; output: number | null } | null
  /** Response bytes relayed so far. */
  bytes: number
  origin: RequestOrigin
  /** Who issued the request (the `x-aistudio-source-kind` / `x-aistudio-source-label` headers, or Conductor's own default); never blank. */
  source: RequestSource
}

export type ProxySession = {
  /** Chosen by the app, e.g. 'hero-designer:<hero id>'. */
  id: string
  label: string
  /** Free-form tags the app sets: profile, subject, route, … */
  meta: Record<string, string>
  turnId: string | null
  createdAt: number
  lastActivityAt: number
  closed: boolean
}

export type SessionUpdate = { label?: string; meta?: Record<string, string>; turnId?: string | null }

export type ProxyLane = {
  provider: string
  label: string
  parallel: boolean
  /** Requests the lane runs at once (1 when not parallel or a local engine). */
  limit: number
  /** The adaptive headroom limiter's current concurrency (≤ limit). */
  effectiveLimit: number
  /** Milliseconds admission is held by 429 backoff (0 when open). */
  heldMs: number
  running: number
  queued: number
  enabled: boolean
  /** True when concurrency is enforced per model from `/v1/models` metadata instead of one provider-wide limit. */
  modelConcurrency?: boolean
  /** Last healthy backend count reported by `x-llm-gate-pool-size`, when known. */
  poolSize?: number | null
}

export type AgentRunState = 'running' | 'done' | 'failed' | 'cancelled'

/** A proxy-side agent run (its model calls appear as requests with origin.kind 'agent'). */
export type ProxyAgentRun = {
  id: string
  agent: string
  sessionId: string
  /** provider/model */
  model: string
  state: AgentRunState
  /** What it is doing right now, e.g. "Reading developer.mozilla.org/…" (null when idle or finished). */
  activity: string | null
  startedAt: number
  finishedAt: number | null
  error: string | null
}

export type QueueSnapshot = {
  at: number
  /** Increments on every change. */
  revision: number
  lanes: ProxyLane[]
  sessions: ProxySession[]
  /** Active requests (oldest first), then finished ones (newest first). */
  requests: ProxyRequest[]
  runs: ProxyAgentRun[]
  /** In-memory usage counters per provider (never per workspace here: that is each workspace's own job view). */
  usage: { providers: Record<string, import('../contracts/jobs.ts').UsageCounters> }
}

export type AgentRunRequest = {
  sessionId: string
  message: string
  /** Defaults to the agent's model in ProxyConfig.agents; `contextWindow` in tokens when the caller knows it. */
  /** maxOutput: the provider's limit for one answer when known; none is sent otherwise */
  model?: { provider: string; model: string; contextWindow?: number; maxOutput?: number }
  /** Extra background the caller wants the agent to know. */
  context?: string
}
export type AgentRunResult = { runId: string; text: string; model: string }

export type ProxyErrorCode =
  | 'unauthorized' | 'not_configured' | 'unknown_provider' | 'provider_disabled' | 'cancelled' | 'dropped'
  | 'upstream_unreachable' | 'bad_request' | 'not_found' | 'agent_failed'
export type ProxyError = { error: { message: string; code: ProxyErrorCode } }
