import type { ConfigStore } from './config.ts'
import type { ProviderAuth } from '../contracts/plugins.ts'
import { createBuiltinPlugins, type BuiltinPlugins } from './plugins/builtins.ts'
import { createLaneRegistry, type Lane, type LaneRegistry } from './plugins/lanes.ts'
import { deriveLaneSettings, ENGINE_LANE_SETTINGS, laneIdFor, MEDIA_LANE_SETTINGS, resolveProviderPlugin } from './providers/index.ts'
import { canonicalModelId, effectiveModelLimit, parseModelsMetadata, parsePoolSize, type ProviderModelMeta } from './providers/model-meta.ts'
import type {
  ProxyAgentRun,
  ProxyLane,
  ProxyRequest,
  ProxySession,
  QueueSnapshot,
  RequestOrigin,
  RequestSource,
  RequestState,
} from './types.ts'

/**
 * The proxy's queue: request bookkeeping, sessions and retention over the
 * shared FCFS lanes in `plugins/lanes.ts`. Each provider's lane is derived
 * from its provider plugin plus the pushed provider config (capacity, rate
 * limit); local engines use their engine lane, capacity 1, shared
 * with that engine's jobs. Middleware (429 backoff, adaptive headroom,
 * accounting) observes every settled request. No HTTP here; `handler.ts`
 * drives it and `relay.ts` reports progress into it while streaming.
 */

/** The proxy-side agent host the integrator wires in (see `main.ts`); undefined until then. */
export type AgentHost = {
  run(name: string, request: import('./types.ts').AgentRunRequest, signal: AbortSignal): Promise<import('./types.ts').AgentRunResult>
  list(): ProxyAgentRun[]
  cancelSession(sessionId: string): number
  onChange(listener: () => void): () => void
}

export type CreateRequestInput = {
  provider: string
  sessionId: string | null
  endpoint: string
  model: string | null
  stream: boolean
  origin: RequestOrigin
  /** Who issued it; unset shows as "Unlabeled". */
  source?: RequestSource
  /** Owning workspace, when the caller named one (accounting only; never shown in the shared snapshot). */
  workspaceId?: string | null
  /** The caller's own key for this request (`x-aistudio-request`): Conductor's agent code cancels by it when its signal aborts. Never shown. */
  key?: string | null
}

export type WaitOutcome = { kind: 'run' } | { kind: 'cancelled' } | { kind: 'dropped' }

export type FinishInput = {
  state: 'done' | 'failed' | 'cancelled'
  status: number | null
  error: string | null
  usage?: { input: number | null; output: number | null } | null
  /** Parsed Retry-After of the final response, when it sent one (feeds lane backoff). */
  retryAfterMs?: number | null
  costUsd?: number | null
}

export type CancelBy = 'operator' | 'client'
export type CancelOutcome = 'queued' | 'active' | 'not_found'

const TERMINAL: ReadonlySet<RequestState> = new Set(['done', 'failed', 'cancelled', 'dropped'])

type Internal = {
  record: ProxyRequest
  controller: AbortController
  cancelledBy: CancelBy | null
  resolveWait: ((outcome: WaitOutcome) => void) | null
  lane: Lane
  workspaceId: string | null
  key: string | null
}

/** Cancelled keys no request has used yet (the abort came before the handler created its record): the newest this many are kept. */
export const EARLY_KEYS = 256

/** How long a `modelConcurrency` provider's `/v1/models` metadata stays fresh before a queued request refreshes it. */
export const MODEL_META_TTL_MS = 60_000

const ticketOf = (id: string) => `req:${id}`

export type Queue = ReturnType<typeof createQueue>

export function createQueue(options: { config: ConfigStore; now?: () => number; plugins?: BuiltinPlugins; lanes?: LaneRegistry; schedule?: (callback: () => void, ms: number) => () => void }) {
  const now = options.now ?? (() => Date.now())
  const plugins = options.plugins ?? createBuiltinPlugins()
  const registry = options.lanes ?? createLaneRegistry({ middleware: () => plugins.host.middleware(), now, schedule: options.schedule })
  const requests = new Map<string, Internal>()
  const sessions = new Map<string, ProxySession>()
  const listeners = new Set<() => void>()
  const earlyKeys = new Set<string>()
  const modelMeta = new Map<string, ProviderModelMeta & { fetchedAt: number }>()
  let revision = 0

  function bump() {
    revision++
    for (const listener of listeners) {
      try {
        listener()
      } catch {
        // a broken subscriber should not break the queue
      }
    }
  }

  function usesModelConcurrency(provider: string): boolean {
    const config = options.config.provider(provider)
    return Boolean(config && resolveProviderPlugin(config, plugins.host).capabilities.modelConcurrency)
  }

  /** The lane a provider's requests run in; unknown providers get a capacity-0 lane until configured. */
  function laneFor(provider: string): Lane {
    const config = options.config.provider(provider)
    const id = config ? laneIdFor(config, resolveProviderPlugin(config, plugins.host)) : `provider:${provider}`
    return registry.ensure(id, () => {
      const current = options.config.provider(provider)
      if (current) {
        const plugin = resolveProviderPlugin(current, plugins.host)
        const derived = deriveLaneSettings(current, plugin)
        if (!derived.modelConcurrency) return derived
        return {
          ...derived,
          normalizeGroup: (model) => canonicalModelId(model, modelMeta.get(provider)),
          groupLimit: (model) => effectiveModelLimit({ model, meta: modelMeta.get(provider), fallback: 1 }),
        }
      }
      return id === 'engine:media' ? MEDIA_LANE_SETTINGS : id.startsWith('engine:') ? ENGINE_LANE_SETTINGS : null
    })
  }

  function recomputePositions() {
    const seen = new Set<Lane>()
    for (const internal of requests.values()) {
      if (internal.record.state !== 'queued' || seen.has(internal.lane)) continue
      seen.add(internal.lane)
      let position = 0
      for (const ticket of internal.lane.waiting()) {
        if (!ticket.startsWith('req:')) { position++; continue }
        const waiting = requests.get(ticket.slice(4))
        if (waiting) waiting.record.position = ++position
      }
    }
  }

  function admit(internal: Internal) {
    internal.record.state = 'running'
    internal.record.position = null
    internal.record.startedAt = now()
    const resolve = internal.resolveWait
    internal.resolveWait = null
    resolve?.({ kind: 'run' })
  }

  function hasActiveRequests(sessionId: string): boolean {
    for (const internal of requests.values()) {
      if (internal.record.sessionId === sessionId && !TERMINAL.has(internal.record.state)) return true
    }
    return false
  }

  function touchSession(sessionId: string): ProxySession {
    const existing = sessions.get(sessionId)
    if (existing) {
      existing.lastActivityAt = now()
      return existing
    }
    const session: ProxySession = { id: sessionId, label: sessionId, meta: {}, turnId: null, createdAt: now(), lastActivityAt: now(), closed: false }
    sessions.set(sessionId, session)
    return session
  }

  function prune() {
    const policy = options.config.get()?.policy.queue
    if (!policy) return
    const cutoff = now() - policy.retentionMs
    for (const [id, internal] of requests) {
      if (TERMINAL.has(internal.record.state) && internal.record.finishedAt !== null && internal.record.finishedAt < cutoff) requests.delete(id)
    }
    const finished = [...requests.values()].filter((internal) => TERMINAL.has(internal.record.state))
      .sort((a, b) => (a.record.finishedAt ?? 0) - (b.record.finishedAt ?? 0))
    while (finished.length > policy.maxFinished) requests.delete(finished.shift()!.record.id)
    for (const [id, session] of sessions) {
      if (session.lastActivityAt < cutoff && !hasActiveRequests(id)) sessions.delete(id)
    }
  }

  /** Cancels a queued or active request. `by` distinguishes the operator endpoint from a client disconnect. */
  function cancelRequest(id: string, by: CancelBy = 'operator'): CancelOutcome {
    const internal = requests.get(id)
    if (!internal) return 'not_found'
    if (TERMINAL.has(internal.record.state)) return 'not_found'
    if (internal.record.state === 'queued') {
      internal.lane.withdraw(ticketOf(id))
      internal.cancelledBy = by
      internal.record.state = 'cancelled'
      internal.record.error = by === 'client' ? 'The app stopped waiting' : 'Cancelled in the AI queue'
      internal.record.finishedAt = now()
      const resolve = internal.resolveWait
      internal.resolveWait = null
      resolve?.({ kind: 'cancelled' })
      recomputePositions()
      prune()
      bump()
      return 'queued'
    }
    // running or streaming: let relay observe the abort and call finish() itself,
    // since only it knows whether bytes already reached the client.
    internal.cancelledBy = by
    internal.controller.abort()
    bump()
    return 'active'
  }

  /**
   * Cancels the request that carries `key`, as a client disconnect does. A key no request has yet is remembered, and ends
   * that request the moment it is created; a finished request is left as it is.
   */
  function cancelKey(key: string): CancelOutcome {
    for (const internal of requests.values()) {
      if (internal.key === key) return cancelRequest(internal.record.id, 'client')
    }
    earlyKeys.add(key)
    if (earlyKeys.size > EARLY_KEYS) earlyKeys.delete(earlyKeys.values().next().value as string)
    return 'not_found'
  }

  /** Cancels every active request in a session. Returns how many it touched. */
  function cancelSession(sessionId: string): number {
    let count = 0
    for (const internal of requests.values()) {
      if (internal.record.sessionId !== sessionId || TERMINAL.has(internal.record.state)) continue
      if (cancelRequest(internal.record.id, 'operator') !== 'not_found') count++
    }
    return count
  }

  registry.onChange(() => { recomputePositions(); bump() })

  return {
    /** The shared plugin set and lane registry (the job store is created over the same ones). */
    plugins,
    lanes: registry,

    /** How the provider's credential is attached upstream, from its provider plugin. */
    auth(provider: string): ProviderAuth {
      const config = options.config.provider(provider)
      return config ? resolveProviderPlugin(config, plugins.host).capabilities.auth : 'bearer'
    },

    /** Whether this provider schedules concurrency per model from `/v1/models` metadata + gateway pool headers. */
    usesModelConcurrency,

    /** True when a `modelConcurrency` provider has no fresh `/v1/models` metadata cached yet. */
    needsModelMeta(provider: string): boolean {
      if (!usesModelConcurrency(provider)) return false
      const entry = modelMeta.get(provider)
      return !entry || entry.fetchedAt === 0 || now() - entry.fetchedAt >= MODEL_META_TTL_MS
    },

    /** Updates per-model concurrency limits, aliases and pool size from a `/v1/models` response. */
    observeModels(provider: string, body: string | unknown, headers?: Headers): void {
      if (!usesModelConcurrency(provider)) return
      const parsed = parseModelsMetadata(body)
      const prev = modelMeta.get(provider)
      const pool = headers ? parsePoolSize(headers) : null
      modelMeta.set(provider, {
        concurrency: parsed.concurrency,
        aliases: parsed.aliases,
        poolSize: pool ?? prev?.poolSize ?? null,
        fetchedAt: now(),
      })
      laneFor(provider).pump()
      bump()
    },

    /** Updates live gateway pool size from `x-llm-gate-pool-size` on any `/v1/*` response. */
    observeHeaders(provider: string, headers: Headers): void {
      if (!usesModelConcurrency(provider)) return
      const pool = parsePoolSize(headers)
      if (pool === null) return
      const prev = modelMeta.get(provider)
      if (prev && prev.poolSize === pool) return
      modelMeta.set(provider, {
        concurrency: prev?.concurrency ?? new Map(),
        aliases: prev?.aliases ?? new Map(),
        poolSize: pool,
        fetchedAt: prev?.fetchedAt ?? 0,
      })
      laneFor(provider).pump()
      bump()
    },

    /** Drops cached model metadata (for one provider when its address changes, or all on runtime lock). */
    resetMeta(provider?: string): void {
      if (provider) modelMeta.delete(provider)
      else modelMeta.clear()
    },

    /** Effective concurrency limit for a model on a `modelConcurrency` provider (diagnostics/tests). */
    modelLimit(provider: string, model: string | undefined): number | null {
      if (!usesModelConcurrency(provider)) return null
      return effectiveModelLimit({ model, meta: modelMeta.get(provider), fallback: 1 })
    },

    onChange(listener: () => void) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },

    /** Queues a new model request and returns its record plus a promise that settles when it is this request's turn (or it is cancelled/dropped first). */
    create(input: CreateRequestInput): { record: ProxyRequest; wait: Promise<WaitOutcome>; signal: AbortSignal } {
      const id = crypto.randomUUID()
      const session = input.sessionId ? touchSession(input.sessionId) : null
      const record: ProxyRequest = {
        id,
        sessionId: input.sessionId,
        turnId: session?.turnId ?? null,
        provider: input.provider,
        model: input.model,
        endpoint: input.endpoint,
        stream: input.stream,
        state: 'queued',
        position: null,
        queuedAt: now(),
        startedAt: null,
        firstByteAt: null,
        finishedAt: null,
        status: null,
        error: null,
        usage: null,
        bytes: 0,
        origin: input.origin,
        source: input.source ?? { kind: 'unlabeled', label: 'Unlabeled' },
      }
      const controller = new AbortController()
      const internal: Internal = { record, controller, cancelledBy: null, resolveWait: null, lane: laneFor(input.provider), workspaceId: input.workspaceId ?? null, key: input.key || null }
      requests.set(id, internal)
      const wait = new Promise<WaitOutcome>((resolve) => {
        internal.resolveWait = resolve
      })
      internal.lane.enqueue(ticketOf(id), () => admit(internal), input.model ?? undefined)
      recomputePositions()
      bump()
      if (internal.key && earlyKeys.delete(internal.key)) cancelRequest(id, 'client')
      return { record, wait, signal: controller.signal }
    },

    get(id: string): ProxyRequest | undefined {
      return requests.get(id)?.record
    },

    cancelReason(id: string): CancelBy | null {
      return requests.get(id)?.cancelledBy ?? null
    },

    /** Marks the upstream fetch as started (headers not necessarily in yet). */
    markRunning(id: string) {
      const internal = requests.get(id)
      if (!internal) return
      internal.record.state = 'running'
      if (internal.record.startedAt === null) internal.record.startedAt = now()
      bump()
    },

    markStreaming(id: string) {
      const internal = requests.get(id)
      if (!internal) return
      internal.record.state = 'streaming'
      internal.record.firstByteAt = now()
      bump()
    },

    addBytes(id: string, count: number) {
      const internal = requests.get(id)
      if (!internal) return
      internal.record.bytes += count
    },

    setUsage(id: string, usage: { input: number | null; output: number | null } | null) {
      const internal = requests.get(id)
      if (!internal || !usage) return
      internal.record.usage = usage
    },

    /** A throttled/failed attempt the relay is about to retry: lane middleware backs off, the slot stays held. */
    attemptFailed(id: string, input: { status: number | null; retryAfterMs: number | null }) {
      const internal = requests.get(id)
      if (!internal) return
      internal.lane.report({
        kind: 'request', provider: internal.record.provider, workspaceId: internal.workspaceId, final: false, ok: false,
        status: input.status, retryAfterMs: input.retryAfterMs, latencyMs: null, usage: null, costUsd: null,
      })
    },

    /** Terminal transition for a request that was running or streaming. */
    finish(id: string, input: FinishInput) {
      const internal = requests.get(id)
      if (!internal) return
      internal.record.state = input.state
      internal.record.status = input.status
      internal.record.error = input.error
      if (input.usage !== undefined && input.usage !== null) internal.record.usage = input.usage
      internal.record.finishedAt = now()
      const started = internal.record.startedAt
      const latencyMs = started === null ? null : (internal.record.firstByteAt ?? internal.record.finishedAt) - started
      internal.lane.settle(ticketOf(id), {
        kind: 'request', provider: internal.record.provider, workspaceId: internal.workspaceId, final: true,
        ok: input.state === 'done', status: input.status, retryAfterMs: input.retryAfterMs ?? null,
        latencyMs: input.state === 'done' ? latencyMs : null, usage: internal.record.usage, costUsd: input.costUsd ?? null,
      })
      prune()
      bump()
    },

    cancelRequest,
    cancelKey,
    cancelSession,

    /** Drops every queued request matching the filter; their waiting clients get 503 dropped. */
    flush(filter: { provider?: string; sessionId?: string }): number {
      let dropped = 0
      for (const internal of requests.values()) {
        if (internal.record.state !== 'queued') continue
        if (filter.provider && internal.record.provider !== filter.provider) continue
        if (filter.sessionId && internal.record.sessionId !== filter.sessionId) continue
        internal.lane.withdraw(ticketOf(internal.record.id))
        internal.record.state = 'dropped'
        internal.record.error = 'Dropped from the AI queue'
        internal.record.finishedAt = now()
        const resolve = internal.resolveWait
        internal.resolveWait = null
        resolve?.({ kind: 'dropped' })
        dropped++
      }
      if (dropped) {
        recomputePositions()
        prune()
        bump()
      }
      return dropped
    },

    /** Forgets a finished request. Returns false if it does not exist, 'active' if it cannot be forgotten yet. */
    forgetRequest(id: string): 'ok' | 'active' | 'not_found' {
      const internal = requests.get(id)
      if (!internal) return 'not_found'
      if (!TERMINAL.has(internal.record.state)) return 'active'
      requests.delete(id)
      bump()
      return 'ok'
    },

    /** Forgets finished requests, and closed sessions with nothing active (no age/count limit: an explicit clear). */
    clear() {
      for (const [id, internal] of [...requests]) {
        if (TERMINAL.has(internal.record.state)) requests.delete(id)
      }
      for (const [id] of [...sessions]) {
        if (!hasActiveRequests(id)) sessions.delete(id)
      }
      bump()
    },

    session(id: string): ProxySession | undefined {
      return sessions.get(id)
    },

    upsertSession(id: string, update: { label?: string; meta?: Record<string, string>; turnId?: string | null }): ProxySession {
      const session = touchSession(id)
      if (update.label !== undefined) session.label = update.label
      if (update.meta !== undefined) session.meta = update.meta
      if (update.turnId !== undefined) session.turnId = update.turnId
      bump()
      return session
    },

    /** Unconditional: DELETE /sessions/:id cancels first, then forgets regardless of in-flight cleanup. */
    forgetSession(id: string): 'ok' | 'not_found' {
      if (!sessions.has(id)) return 'not_found'
      sessions.delete(id)
      bump()
      return 'ok'
    },

    snapshot(runs: ProxyAgentRun[] = []): QueueSnapshot {
      prune()
      const config = options.config.get()
      const lanes: ProxyLane[] = (config?.providers ?? []).map((provider) => {
        const view = laneFor(provider.id).view()
        const meta = modelMeta.get(provider.id)
        return {
          provider: provider.id,
          label: provider.label,
          parallel: provider.parallel,
          limit: view.capacity,
          effectiveLimit: view.limit,
          heldMs: view.heldMs,
          running: view.running,
          queued: view.queued,
          enabled: provider.enabled,
          ...(view.modelConcurrency ? { modelConcurrency: true, poolSize: meta?.poolSize ?? null } : {}),
        }
      })
      const all = [...requests.values()].map((internal) => internal.record)
      const active = all.filter((request) => !TERMINAL.has(request.state)).sort((a, b) => a.queuedAt - b.queuedAt)
      const finished = all.filter((request) => TERMINAL.has(request.state)).sort((a, b) => (b.finishedAt ?? 0) - (a.finishedAt ?? 0))
      const sessionList = [...sessions.values()].map((session) => ({ ...session, closed: !hasActiveRequests(session.id) }))
      return { at: now(), revision, lanes, sessions: sessionList, requests: [...active, ...finished], runs, usage: { providers: plugins.accounting.providers() } }
    },
  }
}
