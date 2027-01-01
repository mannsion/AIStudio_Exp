import type { ConfigStore } from './config.ts'
import { ConfigError, parseConfig, PROVIDER_APIS, toPublicConfig } from './config.ts'
import type { AgentHost, Queue } from './queue.ts'
import { buildUpstreamHeaders, buildUpstreamUrl, forwardQueued, passthrough, requestBody } from './relay.ts'
import type { AgentRunRequest, ProxyError, ProxyErrorCode, ProxyHealth, RequestOrigin, RequestSource, SessionUpdate } from './types.ts'
import type { ControlPlane, StartServicesRequest } from './control/types.ts'
import { ControlRequestError } from './control/service.ts'
import type { SetupWorkflow } from '../contracts/setup-status.ts'
import { lockConfiguredRuntime } from './lifecycle/lock.ts'
import type { ConfigureServiceRequest } from '../contracts/setup.ts'
import { GpuConfigurationError } from '../contracts/gpu.ts'
import { ConfigurationUnavailableError } from './setup/repository.ts'
import { conductorBootstrapPolicy } from './policy.ts'
import type { JobStore } from './jobs/store.ts'
import type { TurnHost } from './agents/turns.ts'
import { handleTurnRoute } from './agents/routes.ts'
import { parseJobSubmitRequest } from '../contracts/jobs.ts'

const VERSION = '0.1.0'

const MODEL_ROUTE = /^\/p\/([^/]+)\/v1\/(.+)$/
const SESSION_MODEL_ROUTE = /^\/s\/([^/]+)\/p\/([^/]+)\/v1\/(.+)$/

function json(value: unknown, status = 200): Response {
  return new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } })
}

function errorResponse(status: number, code: ProxyErrorCode, message: string): Response {
  const body: ProxyError = { error: { message, code } }
  return json(body, status)
}

/** Constant-time: a 401 must not leak how many leading bytes of the token were right. */
function constantTimeEqual(a: string, b: string): boolean {
  const left = new TextEncoder().encode(a)
  const right = new TextEncoder().encode(b)
  if (left.length !== right.length) return false
  let diff = 0
  for (let index = 0; index < left.length; index++) diff |= left[index] ^ right[index]
  return diff === 0
}

class BodyLimitError extends Error {}

async function readBytes(request: Request, maxBytes: number): Promise<Uint8Array<ArrayBuffer>> {
  if (!request.body) return new Uint8Array(0)
  const reader = request.body.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      size += value.byteLength
      if (size > maxBytes) { await reader.cancel(); throw new BodyLimitError('Request body exceeds the configured limit.') }
      chunks.push(value)
    }
  } finally { reader.releaseLock() }
  const bytes = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length }
  return bytes
}

async function readText(request: Request, maxBytes: number): Promise<string> {
  return new TextDecoder().decode(await readBytes(request, maxBytes))
}

/** A multipart model request (System One with pictures) carries its JSON in the `request` part; its files pass byte for byte. */
async function readJson(request: Request, maxBytes = conductorBootstrapPolicy.http.jsonRequestBytes): Promise<unknown> {
  const text = await readText(request, maxBytes)
  try { return JSON.parse(text) } catch { throw new ConfigError('Expected a JSON body.') }
}

function originOf(request: Request): RequestOrigin {
  const runId = request.headers.get('x-aistudio-agent-run')
  const agent = request.headers.get('x-aistudio-agent')
  return runId && agent ? { kind: 'agent', runId, agent } : { kind: 'app' }
}

const SOURCE_LABEL_CHARS = 120

/**
 * Who issued a model request: the caller's `x-aistudio-source-*` headers, else the proxy agent
 * that made it, else "Unlabeled · <route>" (the route kind only: never a session's own name). Nothing here reads the body.
 */
function sourceOf(request: Request, input: { origin: RequestOrigin; provider: string; path: string; sessionId: string | null }): RequestSource {
  const decode = (value: string | null) => { try { return value ? decodeURIComponent(value).trim().slice(0, SOURCE_LABEL_CHARS) : '' } catch { return '' } }
  const label = decode(request.headers.get('x-aistudio-source-label'))
  if (label) return { kind: decode(request.headers.get('x-aistudio-source-kind')) || 'app', label }
  if (input.origin.kind === 'agent') return { kind: 'agent', label: `Proxy agent (${input.origin.agent})` }
  const scope = input.sessionId ? `session ${input.sessionId.split(':')[0].slice(0, 24)}` : `/p/${input.provider}/${input.path}`
  return { kind: 'unlabeled', label: `Unlabeled · ${scope}` }
}

export type HandlerOptions = {
  token: string
  config: ConfigStore
  queue: Queue
  agents?: AgentHost
  control?: ControlPlane
  setup?: SetupWorkflow
  authorize?: (requiresSetup: boolean) => Promise<void>
  jobs?: JobStore
  /** AIStudio agent turns (server/agents/turns.ts). */
  turns?: TurnHost
  shutdown?: () => Promise<void>
  /** Docker disk use and cleanup (server/control/disk.ts). */
  disk?: ReturnType<typeof import('./control/disk.ts').createDiskControl>
}

/** Anthropic clients append `/v1/messages` to baseUrl while listings hit `/models`: normalize both against `<origin>/v1/<rest>`. */
function upstreamTarget(api: string, baseUrl: string, path: string, search: string): string {
  if (api !== 'anthropic-messages') return buildUpstreamUrl(baseUrl, path, search)
  const root = baseUrl.replace(/\/+$/, '').replace(/\/v1$/, '')
  const normalized = path.startsWith('v1/') ? path : `v1/${path}`
  return buildUpstreamUrl(root, normalized, search)
}

export function createHandler(options: HandlerOptions) {
  const { token, config, queue, agents, control, setup, jobs } = options
  const warmingModels = new Map<string, Promise<void>>()

  /** Best-effort coalesced `/models` fetch so a `modelConcurrency` gateway knows per-model slots before queueing cold-start requests. */
  async function warmModelMeta(provider: string, providerConfig: { api: string; baseUrl: string; apiKey: string | null }, epoch: number): Promise<void> {
    if (!queue.needsModelMeta(provider)) return
    const existing = warmingModels.get(provider)
    if (existing) { await existing; return }
    const task = (async () => {
      try {
        const upstreamUrl = upstreamTarget(providerConfig.api, providerConfig.baseUrl, 'models', '')
        const headers = buildUpstreamHeaders(new Headers(), providerConfig.apiKey, queue.auth(provider))
        if (providerConfig.api === 'anthropic-messages' && !headers.has('anthropic-version')) headers.set('anthropic-version', '2023-06-01')
        const response = await fetch(upstreamUrl, { method: 'GET', headers, signal: AbortSignal.any([config.lockSignal(), AbortSignal.timeout(5000)]) })
        if (config.epoch() !== epoch) { await response.body?.cancel().catch(() => {}); return }
        queue.observeHeaders(provider, response.headers)
        if (response.ok) queue.observeModels(provider, await response.text(), response.headers)
        else await response.body?.cancel().catch(() => {})
      } catch {
        // unreachable or slow listing: proceed with safe fallback concurrency
      }
    })().finally(() => {
      if (warmingModels.get(provider) === task) warmingModels.delete(provider)
    })
    warmingModels.set(provider, task)
    await task
  }
  // Full authorization (readiness + lock check) happens once per request, at admission. Every later
  // checkpoint in the same request (after a slow upstream read, or after waiting in the queue) only
  // needs the cheap epoch comparison to detect a lock that happened meanwhile; it must not re-authorize.
  function checkEpoch(epoch: number) {
    if (config.epoch() !== epoch) throw new ConfigurationUnavailableError(423, 'AIStudio cleared its runtime configuration. Start the request again.')
  }
  async function admit(requiresSetup: boolean, epoch: number) {
    await options.authorize?.(requiresSetup)
    checkEpoch(epoch)
  }

  async function handleModelRoute(request: Request, url: URL, provider: string, path: string, sessionId: string | null): Promise<Response> {
    const epoch = config.epoch()
    await admit(!['GET', 'HEAD'].includes(request.method), epoch)
    const current = config.get()
    if (!current) return errorResponse(503, 'not_configured', 'Conductor has not been configured yet.')
    const providerConfig = config.provider(provider)
    if (!providerConfig) return errorResponse(404, 'unknown_provider', `Unknown provider "${provider}".`)
    if (!providerConfig.enabled) return errorResponse(403, 'provider_disabled', `Provider "${provider}" is disabled.`)

    const method = request.method
    if (method === 'GET' || method === 'HEAD') {
      let baseUrl = providerConfig.baseUrl
      const override = request.headers.get('x-aistudio-base-url')
      if (override) {
        try {
          const parsed = new URL(override)
          if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new Error('bad protocol')
        } catch {
          return errorResponse(400, 'bad_request', 'x-aistudio-base-url must be an http or https URL.')
        }
        baseUrl = override
      }
      const upstreamUrl = upstreamTarget(providerConfig.api, baseUrl, path, url.search)
      const headers = buildUpstreamHeaders(request.headers, providerConfig.apiKey, queue.auth(provider))
      if (providerConfig.api === 'anthropic-messages' && !headers.has('anthropic-version')) headers.set('anthropic-version', '2023-06-01')
      const response = await passthrough({ url: upstreamUrl, method, headers, signal: AbortSignal.any([request.signal, config.lockSignal()]), policy: current.policy.relay })
      try { checkEpoch(epoch) } catch (error) { await response.body?.cancel().catch(() => {}); throw error }
      if (!override && queue.usesModelConcurrency(provider)) {
        queue.observeHeaders(provider, response.headers)
        if (method === 'GET' && response.ok && (path === 'models' || path === 'models/')) {
          const text = await response.text()
          checkEpoch(epoch)
          queue.observeModels(provider, text, response.headers)
          return new Response(text, { status: response.status, headers: response.headers })
        }
      }
      return response
    }

    // Every other verb is a queued request: buffer the body to inspect model/stream, then wait for a lane slot.
    // A multipart or content-encoded body is forwarded as its exact bytes (`requestBody`).
    const bodyBytes = await readBytes(request, conductorBootstrapPolicy.http.modelRequestBytes)
    const { body: forwarded, json } = await requestBody(bodyBytes, request.headers.get('content-type') ?? '', request.headers.get('content-encoding') ?? '')
    checkEpoch(epoch)
    if (queue.needsModelMeta(provider)) {
      await warmModelMeta(provider, providerConfig, epoch)
      checkEpoch(epoch)
    }
    let model: string | null = null
    let stream = false
    try {
      const parsed = JSON.parse(json)
      if (parsed && typeof parsed === 'object') {
        if (typeof (parsed as Record<string, unknown>).model === 'string') model = (parsed as Record<string, unknown>).model as string
        if (typeof (parsed as Record<string, unknown>).stream === 'boolean') stream = (parsed as Record<string, unknown>).stream as boolean
      }
    } catch {
      // not JSON: forward as-is, with no model/stream metadata
    }
    // Google's own API names the model and the streaming in the path (`models/<id>:streamGenerateContent`), not in the body
    const googleRoute = /^models\/([^/:]+):(\w+)$/.exec(path)
    if (googleRoute) { model ??= decodeURIComponent(googleRoute[1]); stream ||= googleRoute[2] === 'streamGenerateContent' }

    const origin = originOf(request)
    const { record, wait, signal } = queue.create({
      provider,
      sessionId,
      endpoint: path,
      model,
      stream,
      origin,
      source: sourceOf(request, { origin, provider, path, sessionId }),
      workspaceId: request.headers.get('x-aistudio-workspace'),
      key: request.headers.get('x-aistudio-request'),
    })
    // Left attached for the life of this request's signal: a no-op once the
    // request reaches a terminal state (cancelRequest ignores finished ids).
    // Covers disconnects while queued or before upstream headers arrive; the
    // response stream's own `cancel()` (relay.ts) covers one mid-stream.
    request.signal.addEventListener('abort', () => queue.cancelRequest(record.id, 'client'))

    const outcome = await wait
    if (outcome.kind === 'cancelled') return errorResponse(409, 'cancelled', 'Cancelled in the AI queue.')
    if (outcome.kind === 'dropped') return errorResponse(503, 'dropped', 'Dropped from the AI queue.')
    try { checkEpoch(epoch) } catch (error) {
      queue.cancelRequest(record.id)
      queue.finish(record.id, { state: 'cancelled', status: 423, error: 'AIStudio cleared its runtime configuration.', usage: null })
      throw error
    }

    const upstreamUrl = upstreamTarget(providerConfig.api, providerConfig.baseUrl, path, url.search)
    const headers = buildUpstreamHeaders(request.headers, providerConfig.apiKey, queue.auth(provider))
    return await forwardQueued({
      queue, id: record.id, url: upstreamUrl, method, headers, body: forwarded, signal, policy: current.policy.relay,
      onHeaders: (respHeaders) => queue.observeHeaders(provider, respHeaders),
    })
  }

  function snapshotEvents(request: Request): Response {
    const epoch = config.epoch()
    const policy = config.get()?.policy.queue
    if (!policy) return errorResponse(503, 'not_configured', 'Conductor has not been configured yet.')
    const encoder = new TextEncoder()
    let unsubscribeQueue = () => {}
    let unsubscribeAgents = () => {}
    let debounce: ReturnType<typeof setTimeout> | undefined
    let keepAlive: ReturnType<typeof setInterval> | undefined

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const send = () => {
          try {
            if (config.epoch() !== epoch) { cleanup(); controller.close(); return }
            const snapshot = queue.snapshot(agents?.list() ?? [])
            controller.enqueue(encoder.encode(`event: snapshot\ndata: ${JSON.stringify(snapshot)}\n\n`))
          } catch {
            cleanup()
          }
        }
        const scheduleSend = () => {
          if (debounce !== undefined) return
          debounce = setTimeout(() => {
            debounce = undefined
            send()
          }, policy.snapshotDebounceMs)
        }
        function cleanup() {
          unsubscribeQueue()
          unsubscribeAgents()
          if (debounce !== undefined) clearTimeout(debounce)
          if (keepAlive !== undefined) clearInterval(keepAlive)
        }
        send()
        unsubscribeQueue = queue.onChange(scheduleSend)
        unsubscribeAgents = agents?.onChange(scheduleSend) ?? (() => {})
        keepAlive = setInterval(() => {
          try {
            if (config.epoch() !== epoch) { cleanup(); controller.close(); return }
            controller.enqueue(encoder.encode(': ping\n\n'))
          } catch {
            cleanup()
          }
        }, policy.sseHeartbeatMs)
        request.signal.addEventListener('abort', cleanup)
      },
      cancel() {
        unsubscribeQueue()
        unsubscribeAgents()
        if (debounce !== undefined) clearTimeout(debounce)
        if (keepAlive !== undefined) clearInterval(keepAlive)
      },
    })
    return new Response(stream, { headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' } })
  }

  /** GET /jobs/events?workspace= — mirrors snapshotEvents but scoped to one workspace's job view. */
  function jobEvents(request: Request, workspaceId: string): Response {
    if (!jobs) return errorResponse(503, 'not_configured', 'Job lanes are unavailable.')
    const policy = config.get()?.policy.queue
    const heartbeatMs = policy?.sseHeartbeatMs ?? 15_000
    const debounceMs = policy?.snapshotDebounceMs ?? 50
    const encoder = new TextEncoder()
    let unsubscribe = () => {}
    let debounce: ReturnType<typeof setTimeout> | undefined
    let keepAlive: ReturnType<typeof setInterval> | undefined
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const send = () => {
          try { controller.enqueue(encoder.encode(`event: jobs\ndata: ${JSON.stringify(jobs.view(workspaceId))}\n\n`)) } catch { cleanup() }
        }
        const scheduleSend = () => {
          if (debounce !== undefined) return
          debounce = setTimeout(() => { debounce = undefined; send() }, debounceMs)
        }
        function cleanup() {
          unsubscribe()
          if (debounce !== undefined) clearTimeout(debounce)
          if (keepAlive !== undefined) clearInterval(keepAlive)
        }
        send()
        unsubscribe = jobs.onChange(scheduleSend)
        keepAlive = setInterval(() => { try { controller.enqueue(encoder.encode(': ping\n\n')) } catch { cleanup() } }, heartbeatMs)
        request.signal.addEventListener('abort', cleanup)
      },
      cancel() {
        unsubscribe()
        if (debounce !== undefined) clearTimeout(debounce)
        if (keepAlive !== undefined) clearInterval(keepAlive)
      },
    })
    return new Response(stream, { headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' } })
  }

  return async function handle(request: Request): Promise<Response> {
    const url = new URL(request.url)

    if (request.method === 'GET' && url.pathname === '/health') {
      const current = config.get()
      const health: ProxyHealth = { service: 'conductor', ok: true, configured: current !== null, revision: current?.revision ?? null, version: VERSION, apis: PROVIDER_APIS }
      return json(health)
    }

    // The token comes as the bearer, or in x-aistudio-proxy-token when the client's bearer must be the
    // provider credential itself (the ChatGPT sign-in's Codex client reads its account from it).
    const proxyToken = request.headers.get('x-aistudio-proxy-token')
    const bearer = request.headers.get('authorization') ?? ''
    if (!(proxyToken !== null ? constantTimeEqual(proxyToken, token) : constantTimeEqual(bearer, `Bearer ${token}`))) {
      return errorResponse(401, 'unauthorized', 'Missing or invalid bearer token.')
    }

    // HTTP and SSE only: a WebSocket upgrade (pi-ai's Codex client tries one first) is refused here, at once,
    // so the client falls back to SSE without a wasted round trip to the provider.
    if (request.headers.get('upgrade')?.toLowerCase() === 'websocket') {
      return errorResponse(400, 'bad_request', 'Conductor relays HTTP and SSE, not WebSockets.')
    }

    try {
      if (url.pathname === '/control/status' && request.method === 'GET') {
        if (!control) return errorResponse(503, 'not_configured', 'Stack control is unavailable.')
        return json(await control.status())
      }
      if (url.pathname.startsWith('/control/disk')) {
        if (!options.disk) return errorResponse(503, 'not_configured', 'Stack control is unavailable.')
        if (url.pathname === '/control/disk' && request.method === 'GET') return json(await options.disk.disk())
        if (url.pathname === '/control/disk/images/remove' && request.method === 'POST') return json(await options.disk.remove(await readJson(request) as import('../contracts/docker-images.ts').DockerImageRemoval))
        if (url.pathname === '/control/disk/build-cache/prune' && request.method === 'POST') return json(await options.disk.pruneBuildCache())
      }
      if (url.pathname === '/control/shutdown' && request.method === 'POST') {
        if (!options.shutdown) return errorResponse(503, 'not_configured', 'Stack control is unavailable.')
        // Answer first: stopping the stack also stops Conductor itself.
        setTimeout(() => { void options.shutdown!().catch(() => {}) }, 0)
        return json({ ok: true })
      }
      if (url.pathname === '/control/start' && request.method === 'POST') {
        if (!control) return errorResponse(503, 'not_configured', 'Stack control is unavailable.')
        return json(await control.start(await readJson(request) as StartServicesRequest))
      }
      if (url.pathname.startsWith('/setup/')) {
        if (!setup) return errorResponse(503, 'not_configured', 'Setup is unavailable.')
        if (url.pathname === '/setup/weightroom/access' && request.method === 'GET') return json(await setup.weightroomAccess())
        if (url.pathname === '/setup/weightroom/configure' && request.method === 'POST') return json(await setup.configureWeightroom(await readJson(request) as import('../contracts/runtime-setup.ts').ConfigureWeightroomRequest))
        if (url.pathname === '/setup/weightroom/start' && request.method === 'POST') return json(await setup.startWeightroom())
        if (url.pathname === '/setup/services' && request.method === 'POST') return json(await setup.configureServices(await readJson(request) as import('../contracts/runtime-setup.ts').ConfigureRuntimeServicesRequest))
        if (url.pathname === '/setup/status' && request.method === 'GET') return json(await setup.status())
        if (url.pathname === '/setup/access' && request.method === 'GET') return json(await setup.access())
        if (url.pathname === '/setup/install' && request.method === 'POST') return json(await setup.install())
        if (url.pathname === '/setup/configure' && request.method === 'POST') return json(await setup.configure(await readJson(request) as ConfigureServiceRequest))
        if (url.pathname === '/setup/complete' && request.method === 'POST') {
          const body = await readJson(request) as { fingerprint?: unknown }
          if (!body || typeof body.fingerprint !== 'string' || Object.keys(body).join() !== 'fingerprint') throw new ControlRequestError('The setup confirmation is invalid.')
          return json(await setup.complete(body.fingerprint))
        }
        if (url.pathname === '/setup/gpus' && request.method === 'GET') return json(setup.gpus())
        if (url.pathname === '/setup/gpus' && request.method === 'POST') {
          const body = await readJson(request) as { prepare?: unknown; refresh?: unknown }
          if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).some((key) => key !== 'prepare' && key !== 'refresh') || (body.prepare !== undefined && typeof body.prepare !== 'boolean') || (body.refresh !== undefined && typeof body.refresh !== 'boolean')) throw new ControlRequestError('The device discovery request is invalid.')
          return json(setup.gpus(body.prepare === true, body.refresh === true))
        }
      }
      const sessionModel = url.pathname.match(SESSION_MODEL_ROUTE)
      if (sessionModel) return await handleModelRoute(request, url, sessionModel[2], sessionModel[3], decodeURIComponent(sessionModel[1]))
      const plainModel = url.pathname.match(MODEL_ROUTE)
      if (plainModel) return await handleModelRoute(request, url, plainModel[1], plainModel[2], null)

      if (url.pathname === '/config') {
        if (request.method === 'DELETE') {
          setup?.invalidate()
          const cleanup = control?.invalidate()
          lockConfiguredRuntime(config, queue, agents)
          options.turns?.cancelAll()
          await cleanup
          return json({ ok: true })
        }
        const epoch = config.epoch()
        await admit(false, epoch)
        if (request.method === 'GET') {
          const current = config.get()
          if (!current) return errorResponse(503, 'not_configured', 'Conductor has not been configured yet.')
          return json(toPublicConfig(current))
        }
        if (request.method === 'PUT') {
          const body = await readJson(request)
          const parsed = parseConfig(body)
          await admit(false, epoch)
          const previous = config.get()
          const nextUrls = new Map(parsed.providers.map((item) => [item.id, item.baseUrl]))
          for (const prev of previous?.providers ?? []) {
            if (nextUrls.get(prev.id) !== prev.baseUrl) queue.resetMeta(prev.id)
          }
          config.set(parsed)
          queue.lanes.pumpAll()
          return json({ revision: parsed.revision })
        }
      }

      if (url.pathname === '/queue' && request.method === 'GET') { await admit(false, config.epoch()); return json(queue.snapshot(agents?.list() ?? [])) }
      if (url.pathname === '/queue/events' && request.method === 'GET') { await admit(false, config.epoch()); return snapshotEvents(request) }
      if (url.pathname === '/queue/flush' && request.method === 'POST') {
        const body = (await readJson(request)) as { provider?: string; sessionId?: string }
        return json({ dropped: queue.flush({ provider: body.provider, sessionId: body.sessionId }) })
      }
      if (url.pathname === '/queue/clear' && request.method === 'POST') {
        queue.clear()
        return json({ ok: true })
      }

      // Execution-job lanes (ComfyUI). See contracts/jobs.ts for the full route/event-shape doc.
      if (url.pathname === '/jobs/events' && request.method === 'GET') {
        const workspaceId = url.searchParams.get('workspace')
        if (!workspaceId) return errorResponse(400, 'bad_request', 'workspace is required.')
        return jobEvents(request, workspaceId)
      }
      if (jobs) {
        if (url.pathname === '/jobs' && request.method === 'POST') {
          // a job carries its pictures base64 (a compose board's base and references: 2K PNGs of 5 MB each), as model requests do
          const submitted = jobs.submit(parseJobSubmitRequest(await readJson(request, conductorBootstrapPolicy.http.modelRequestBytes)))
          return json(submitted)
        }
        if (url.pathname === '/jobs' && request.method === 'GET') {
          const workspaceId = url.searchParams.get('workspace')
          if (!workspaceId) return errorResponse(400, 'bad_request', 'workspace is required.')
          return json(jobs.view(workspaceId))
        }
        const jobParts = url.pathname.split('/').filter(Boolean)
        if (jobParts[0] === 'jobs' && jobParts.length === 2 && request.method === 'GET') {
          const workspaceId = url.searchParams.get('workspace')
          const found = jobs.get(decodeURIComponent(jobParts[1]))
          if (!found || !workspaceId || found.workspaceId !== workspaceId) return errorResponse(404, 'not_found', 'Job not found.')
          return json(found)
        }
        if (jobParts[0] === 'jobs' && jobParts.length === 3 && jobParts[2] === 'cancel' && request.method === 'POST') {
          const body = (await readJson(request)) as { workspaceId?: string }
          const found = jobs.get(decodeURIComponent(jobParts[1]))
          if (!found || found.workspaceId !== body.workspaceId) return errorResponse(404, 'not_found', 'Job not found.')
          return json(jobs.cancel(decodeURIComponent(jobParts[1])))
        }
        if (jobParts[0] === 'jobs' && jobParts.length === 3 && jobParts[2] === 'output' && request.method === 'GET') {
          const workspaceId = url.searchParams.get('workspace')
          const found = jobs.get(decodeURIComponent(jobParts[1]))
          if (!found || !workspaceId || found.workspaceId !== workspaceId) return errorResponse(404, 'not_found', 'Job not found.')
          const index = Number(url.searchParams.get('index') ?? 0)
          const part = url.searchParams.get('part')
          if (!Number.isInteger(index) || index < 0 || (part !== null && part !== 'companion')) return errorResponse(400, 'bad_request', 'index must be a whole number and part must be "companion".')
          const item = jobs.outputItem(decodeURIComponent(jobParts[1]), index, part === 'companion' ? 'companion' : undefined)
          if (!item) return errorResponse(404, 'not_found', 'This job has no retained output.')
          return new Response(item.bytes as Uint8Array<ArrayBuffer>, { headers: { 'content-type': item.mime } })
        }
        if (jobParts[0] === 'workspaces' && jobParts.length === 3 && jobParts[2] === 'seal' && request.method === 'POST') {
          return json({ cancelled: jobs.cancelWorkspace(decodeURIComponent(jobParts[1])) })
        }
      }

      const parts = url.pathname.split('/').filter(Boolean)

      if (parts[0] === 'requests' && parts.length === 3 && parts[2] === 'cancel' && request.method === 'POST') {
        const outcome = queue.cancelRequest(parts[1])
        if (outcome === 'not_found') return errorResponse(404, 'not_found', 'Request not found.')
        return json({ ok: true })
      }
      if (parts[0] === 'requests' && parts.length === 2 && request.method === 'DELETE') {
        const outcome = queue.forgetRequest(parts[1])
        if (outcome === 'not_found') return errorResponse(404, 'not_found', 'Request not found.')
        if (outcome === 'active') return errorResponse(409, 'bad_request', 'The request is still active.')
        return json({ ok: true })
      }

      if (parts[0] === 'sessions' && parts.length === 2 && request.method === 'PUT') {
        const epoch = config.epoch()
        await admit(false, epoch)
        const body = (await readJson(request)) as SessionUpdate
        if (typeof body !== 'object' || body === null) return errorResponse(400, 'bad_request', 'Expected a JSON object.')
        await admit(false, epoch)
        return json(queue.upsertSession(decodeURIComponent(parts[1]), body))
      }
      if (parts[0] === 'sessions' && parts.length === 3 && parts[2] === 'cancel' && request.method === 'POST') {
        const id = decodeURIComponent(parts[1])
        const cancelled = queue.cancelSession(id) + (agents?.cancelSession(id) ?? 0)
        return json({ cancelled })
      }
      if (parts[0] === 'sessions' && parts.length === 2 && request.method === 'DELETE') {
        const id = decodeURIComponent(parts[1])
        queue.cancelSession(id)
        agents?.cancelSession(id)
        queue.forgetSession(id)
        return json({ ok: true })
      }

      if (options.turns && parts[0] === 'agents' && ['turns', 'sessions', 'compact', 'ask'].includes(parts[1] ?? '')) {
        await admit(true, config.epoch())
        const routed = await handleTurnRoute(options.turns, request, url)
        if (routed) return routed
      }

      if (parts[0] === 'agents' && parts.length === 3 && parts[2] === 'runs' && request.method === 'POST') {
        const epoch = config.epoch()
        await admit(true, epoch)
        if (!agents) return errorResponse(404, 'not_found', 'No proxy-side agents are configured.')
        const body = (await readJson(request)) as AgentRunRequest
        if (!body || typeof body.sessionId !== 'string' || !body.sessionId || typeof body.message !== 'string' || !body.message.trim()) {
          return errorResponse(400, 'bad_request', 'An agent run needs a sessionId and a message.')
        }
        await admit(true, epoch)
        try {
          return json(await agents.run(decodeURIComponent(parts[1]), body, request.signal))
        } catch (error) {
          // Agent hosts report request problems with a status (unknown agent, no model, cancelled …).
          const status = (error as { status?: unknown }).status
          const message = String(error instanceof Error ? error.message : error)
          if (status === 400) return errorResponse(400, 'bad_request', message)
          if (status === 403) return errorResponse(403, 'provider_disabled', message)
          if (status === 404) return errorResponse(404, 'not_found', message)
          if (status === 409) return errorResponse(409, 'cancelled', message)
          if (status === 503) return errorResponse(503, 'not_configured', message)
          return errorResponse(502, 'agent_failed', message)
        }
      }

      return errorResponse(404, 'not_found', 'Not found.')
    } catch (error) {
      if (error instanceof ControlRequestError) return errorResponse(error.status, 'bad_request', error.message)
      if (error instanceof GpuConfigurationError) return errorResponse(400, 'bad_request', error.message)
      if (error instanceof ConfigurationUnavailableError) return errorResponse(error.status, 'not_configured', error.message)
      if (error instanceof BodyLimitError) return errorResponse(413, 'bad_request', error.message)
      if (error instanceof ConfigError) return errorResponse(400, 'bad_request', error.message)
      console.error('[conductor] request failed:', error instanceof Error ? `${error.name}: ${error.message}` : 'UnknownError', request.method, new URL(request.url).pathname)
      return errorResponse(500, 'bad_request', 'Conductor failed to handle the request.')
    }
  }
}
