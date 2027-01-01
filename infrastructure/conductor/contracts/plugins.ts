import type { AgentActivity, JsonValue } from './agents.ts'
import { JOB_LANES, type JobLane, type JobOutputFile, type JobPayload, type JobProgress } from './jobs.ts'
import type { MediaProbe } from '../../media/contracts/api.ts'

/**
 * Conductor's plugin ABI. Plugins are registered from code only (no dynamic
 * remote loading): this contract gives built-in provider and middleware
 * implementations one validated shape and a versioned lifecycle instead of
 * ad-hoc objects wired directly into `queue.ts`/`jobs/store.ts`.
 *
 * `contractVersion` is the ABI version a plugin was written against. The
 * host rejects a manifest whose `contractVersion` it does not recognize, so a
 * future breaking change fails loudly at registration instead of misbehaving.
 *
 * Kinds: `provider` (a cloud dialect or a local execution engine),
 * `middleware` (lane hooks: 429 backoff, adaptive headroom, retry policy,
 * usage accounting), `agent` (AI-only toolsets that agent turns run inside
 * Conductor; workspace content tools stay in the app behind the tool provider RPC).
 */

export const PLUGIN_CONTRACT_VERSION = 1

export type PluginKind = 'provider' | 'middleware' | 'agent'

export type PluginManifest = {
  /** The ABI version this plugin targets; must equal PLUGIN_CONTRACT_VERSION. */
  contractVersion: number
  /** Stable id, e.g. 'openai-compatible', 'comfyui', 'backoff'. Unique across kinds. */
  id: string
  /** The plugin's own version string (diagnostics only). */
  version: string
  kind: PluginKind
}

export type PluginLifecycle = {
  /** Called once when the host registers the plugin. Throwing aborts registration. */
  init?(): void | Promise<void>
  /** Called when the host shuts down or re-registers the same id. Never throws into the host. */
  dispose?(): void | Promise<void>
}

/** The HTTP request shape a provider's relayed requests use. */
export type ProviderDialect = 'openai-completions' | 'openai-responses' | 'openai-codex-responses' | 'anthropic-messages' | 'google-generative-ai' | 'elevenlabs' | 'systemone' | 'openai-decisions'

/** How the provider credential reaches the upstream: `Authorization: Bearer`, Anthropic's `x-api-key`, ElevenLabs' `xi-api-key` header (`elevenlabs-key`), Google's `x-goog-api-key`, or none. */
export type ProviderAuth = 'bearer' | 'x-api-key' | 'elevenlabs-key' | 'x-goog-api-key' | 'none'

export type ProviderCapabilities = {
  /** The relayed request shape, or null for an engine that only runs jobs (ComfyUI). */
  dialect: ProviderDialect | null
  auth: ProviderAuth
  /** True when a sign-in (not only a static API key) can supply the credential. */
  signIn: boolean
  /** Local engines serve one request well at a time: their lane capacity is always 1. */
  local: boolean
  /** Engines that execute Conductor jobs name their job lane; relayed requests to the same engine share it. */
  jobLane?: JobLane
  /** The request field the server reads as the most tokens one request may think (when declared by a provider plugin). */
  thinkingCapField?: string
  /**
   * A server the user runs with a fixed number of parallel slots: its lane runs the configured
   * number of requests at once and the headroom limiter never narrows it, since requests side by side are each slower by design.
   */
  fixedSlots?: boolean
  /**
   * The server keeps one model loaded at a time: requests run side by side only for the same model, and
   * one for another model waits until the lane is empty, since a model swap would interrupt requests still running.
   */
  oneModel?: boolean
  /**
   * Concurrency is tracked per model from `/v1/models` metadata (and `x-llm-gate-pool-size` when reported)
   * rather than one provider-wide `maxParallel` ceiling.
   */
  modelConcurrency?: boolean
}

/** One live preview of a running job: a picture of its work so far (a sampling step), base64 in `data`. */
export type PreviewFrame = { at: number; mime: 'image/jpeg' | 'image/png'; data: string }

export type JobExecutionInput = {
  /** The Conductor job's id (engines that submit under it, like the media service, use it as theirs). */
  jobId: string
  payload: JobPayload
  /** Where a ComfyUI job runs: the address of the worker the pool gave it (server/jobs/pool.ts). */
  target?: string
  /** Free the worker's memory before running: the pool's first video on a card other work ran on. */
  clear?: boolean
  /** An engine job's card (its GPU id, none for a CPU job) and the ComfyUI workers on it, to free before it starts. */
  card?: { id: string; free: string[] } | null
  signal: AbortSignal
  onPromptId?: (id: string) => void
  onProgress?: (progress: JobProgress) => void
  /** Live previews of the job's sampling (ComfyUI's binary frames); they are never part of its state. */
  onPreview?: (frame: PreviewFrame) => void
}

/** One fetched output of a job: its descriptor, bytes (empty for a `files` descriptor) and optional companion JSON. */
export type JobExecutionOutput = { file: JobOutputFile; mime: string; bytes: Uint8Array; companion?: { filename: string; bytes: Uint8Array } }

export type JobExecutionOutcome = {
  /** The first output's bytes (the single-output path); empty for a `files` job. */
  bytes: Uint8Array
  /** Every output in order; absent for engines with one raw result. */
  outputs?: JobExecutionOutput[]
  usage?: { input: number | null; output: number | null } | null
  /** A media `probe` job's result. */
  probe?: MediaProbe
}

/** An engine provider's job executor (the lane it owns runs these, FCFS, capacity 1). */
export type JobEngine = {
  execute(input: JobExecutionInput): Promise<JobExecutionOutcome>
  /** Best-effort engine-side cancel of a running job, given the handle `onPromptId` reported and the job's `target`. */
  cancel?(payload: JobPayload, handle: unknown, target?: string): Promise<void>
  /** True when a failure is the engine rejecting the work (not retryable), not a transport fault. */
  rejected?(error: unknown): boolean
}

export type ProviderPlugin = PluginManifest & PluginLifecycle & {
  kind: 'provider'
  capabilities: ProviderCapabilities
  /** Required when `capabilities.jobLane` is set. */
  engine?: JobEngine
  /**
   * One plain line on what the provider's server is doing with its requests right now (prompt progress,
   * tokens written, queue and memory), for a turn's log while a request has nothing back yet; null when it cannot say.
   */
  live?(input: { baseUrl: string; apiKey: string | null; model: string; signal: AbortSignal }): Promise<string | null>
}

/** What a lane hook sees about the lane: its derived settings (from plugins plus pushed provider config). */
export type LaneInfo = {
  id: string
  /** Configured concurrency ceiling (1 for local engines and serial providers). */
  capacity: number
  /** True when the adaptive headroom limiter may narrow concurrency below `capacity`. */
  adaptive: boolean
  local: boolean
  /** Requests run side by side only for one model at a time (`ProviderCapabilities.oneModel`). */
  oneModel?: boolean
  /** Per-model concurrency driven by server metadata (`ProviderCapabilities.modelConcurrency`). */
  modelConcurrency?: boolean
  /** Per-group concurrency ceiling when `modelConcurrency` is active; replaces the single lane-wide `capacity` check. */
  groupLimit?: (group: string | undefined) => number
  /** Normalizes a ticket's group key (e.g. mapping a llama-swap model alias to its canonical model id). */
  normalizeGroup?: (group: string | undefined) => string | undefined
}

/** One finished attempt (or a throttled intermediate attempt when `final` is false). */
export type LaneOutcome = {
  kind: 'request' | 'job'
  /** Provider id for requests; the engine id ('comfyui') for jobs. */
  provider: string
  workspaceId: string | null
  final: boolean
  ok: boolean
  /** Upstream HTTP status when known. */
  status: number | null
  /** Parsed Retry-After, when the upstream sent one. */
  retryAfterMs: number | null
  /** Time to first byte (or to completion) for a successful attempt; the headroom limiter's sample. */
  latencyMs: number | null
  usage: { input: number | null; output: number | null } | null
  /** Cost in USD when the provider's usage reported one. */
  costUsd: number | null
}

export type LaneHooks = {
  /** Milliseconds to hold admission into this lane (429 backoff); 0 admits now. */
  delay?(lane: LaneInfo, now: number): number
  /** Narrows the lane's effective concurrency; the lane takes the minimum across middleware. */
  limit?(lane: LaneInfo, current: number): number
  onAdmit?(lane: LaneInfo, now: number): void
  onSettle?(lane: LaneInfo, outcome: LaneOutcome, now: number): void
}

export type MiddlewareCapabilities = {
  /** What it instruments: relayed requests, jobs, or both (lanes may be shared by both). */
  scope: 'requests' | 'jobs' | 'both'
}

export type MiddlewarePlugin = PluginManifest & PluginLifecycle & {
  kind: 'middleware'
  capabilities: MiddlewareCapabilities
  hooks: LaneHooks
}

/** What an agent plugin's tool sees of the turn it runs in. Never workspace content or vault access. */
export type AgentToolContext = {
  turnId: string
  sessionId: string
  workspaceId: string
  signal: AbortSignal
  /** The tool's description from the workspace's agent docs (as sent with the turn plan). */
  description(tool: string): string
  /** Visible activity on the turn; returns its id. */
  record(activity: Omit<AgentActivity, 'id' | 'at'>): string
  update(id: string, patch: Partial<AgentActivity>): void
  /** Run a configured Conductor agent (e.g. research) under the turn's session and cancellation. */
  runAgent(name: string, input: { message: string; context?: string }): Promise<{ text: string; model: string }>
}

export type AgentPluginTool = {
  /** Model-facing tool name; unique across every toolset a turn is offered. */
  name: string
  /** JSON schema of the arguments. */
  parameters: Record<string, unknown>
  /** Returns what the model reads; throwing reports the error to the model unless the turn was cancelled. */
  run(context: AgentToolContext, input: JsonValue): Promise<JsonValue>
}

export type AgentPluginToolset = { id: string; tools: AgentPluginTool[] }

export type AgentCapabilities = { toolsets: AgentPluginToolset[] }

export type AgentPlugin = PluginManifest & PluginLifecycle & {
  kind: 'agent'
  capabilities: AgentCapabilities
}

export type AnyPlugin = ProviderPlugin | MiddlewarePlugin | AgentPlugin

const ID_PATTERN = /^[a-z0-9][a-z0-9-]*$/
const TOOL_PATTERN = /^[a-z][a-z0-9_]*$/
const DIALECTS: ProviderDialect[] = ['openai-completions', 'openai-responses', 'openai-codex-responses', 'anthropic-messages', 'google-generative-ai', 'elevenlabs', 'systemone', 'openai-decisions']
const AUTHS: ProviderAuth[] = ['bearer', 'x-api-key', 'elevenlabs-key', 'x-goog-api-key', 'none']

export class PluginValidationError extends Error {}

/** Structural validation shared by every plugin kind, run before the host accepts registration. */
export function validatePluginManifest(plugin: AnyPlugin): void {
  const candidate = plugin as unknown as { id?: unknown; contractVersion?: unknown; version?: unknown; kind?: unknown }
  if (!candidate || typeof candidate !== 'object') throw new PluginValidationError('A plugin must be an object.')
  if (typeof candidate.id !== 'string' || !ID_PATTERN.test(candidate.id)) throw new PluginValidationError(`Plugin id "${candidate.id}" must match ${ID_PATTERN}.`)
  if (candidate.contractVersion !== PLUGIN_CONTRACT_VERSION) {
    throw new PluginValidationError(`Plugin "${candidate.id}" targets contract version ${candidate.contractVersion}, host supports ${PLUGIN_CONTRACT_VERSION}.`)
  }
  if (typeof candidate.version !== 'string' || !candidate.version.trim()) throw new PluginValidationError(`Plugin "${candidate.id}" must declare a version.`)
  if (candidate.kind === 'provider') {
    const provider = plugin as ProviderPlugin
    const capabilities = provider.capabilities
    if (!capabilities || typeof capabilities !== 'object') throw new PluginValidationError(`Provider plugin "${provider.id}" must declare capabilities.`)
    if (capabilities.dialect !== null && !DIALECTS.includes(capabilities.dialect)) throw new PluginValidationError(`Provider plugin "${provider.id}" has an unknown dialect "${capabilities.dialect}".`)
    if (!AUTHS.includes(capabilities.auth)) throw new PluginValidationError(`Provider plugin "${provider.id}" has an unknown auth scheme.`)
    if (typeof capabilities.signIn !== 'boolean' || typeof capabilities.local !== 'boolean') throw new PluginValidationError(`Provider plugin "${provider.id}" must declare signIn and local.`)
    if (capabilities.jobLane !== undefined) {
      if (!(JOB_LANES as readonly string[]).includes(capabilities.jobLane)) throw new PluginValidationError(`Provider plugin "${provider.id}" names an unknown job lane.`)
      if (!capabilities.local) throw new PluginValidationError(`Provider plugin "${provider.id}" owns a job lane but is not a local engine.`)
      if (typeof provider.engine?.execute !== 'function') throw new PluginValidationError(`Engine provider plugin "${provider.id}" must supply an executor for its job lane.`)
    }
    if (capabilities.thinkingCapField !== undefined && (typeof capabilities.thinkingCapField !== 'string' || !/^[a-z][a-z0-9_]*$/.test(capabilities.thinkingCapField))) throw new PluginValidationError(`Provider plugin "${provider.id}" names an invalid thinking cap field.`)
    if (capabilities.dialect === null && capabilities.jobLane === undefined) throw new PluginValidationError(`Provider plugin "${provider.id}" neither relays requests nor runs jobs.`)
  } else if (candidate.kind === 'middleware') {
    const middleware = plugin as MiddlewarePlugin
    if (!['requests', 'jobs', 'both'].includes(middleware.capabilities?.scope)) throw new PluginValidationError(`Middleware plugin "${middleware.id}" has an unknown scope.`)
    if (!middleware.hooks || typeof middleware.hooks !== 'object') throw new PluginValidationError(`Middleware plugin "${middleware.id}" must declare its lane hooks.`)
  } else if (candidate.kind === 'agent') {
    const agent = plugin as AgentPlugin
    if (!Array.isArray(agent.capabilities?.toolsets)) throw new PluginValidationError(`Agent plugin "${agent.id}" must declare its toolsets.`)
    const names = new Set<string>()
    for (const toolset of agent.capabilities.toolsets) {
      if (typeof toolset?.id !== 'string' || !ID_PATTERN.test(toolset.id)) throw new PluginValidationError(`Agent plugin "${agent.id}" has an invalid toolset id.`)
      if (!Array.isArray(toolset.tools) || !toolset.tools.length) throw new PluginValidationError(`Agent toolset "${toolset.id}" must declare tools.`)
      for (const tool of toolset.tools) {
        if (typeof tool?.name !== 'string' || !TOOL_PATTERN.test(tool.name) || names.has(tool.name)) throw new PluginValidationError(`Agent toolset "${toolset.id}" has an invalid or duplicate tool name.`)
        if (!tool.parameters || typeof tool.parameters !== 'object' || typeof tool.run !== 'function') throw new PluginValidationError(`Agent tool "${tool.name}" must declare parameters and run().`)
        names.add(tool.name)
      }
    }
  } else {
    throw new PluginValidationError(`Unsupported plugin kind "${String(candidate.kind)}".`)
  }
}
