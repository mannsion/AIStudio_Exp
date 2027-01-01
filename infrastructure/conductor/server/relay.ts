import type { ConductorPolicy } from '../contracts/policy.ts'
import type { ProviderAuth } from '../contracts/plugins.ts'
import type { Queue } from './queue.ts'
import { parseRetryAfter, retryDecision, sleep } from './plugins/middleware/retry.ts'

/**
 * Upstream fetch plus the streaming relay back to the caller: header
 * filtering, the byte-for-byte body pump, incremental usage parsing and the
 * cancel/error behavior the queue's request record needs to see. Attempts the
 * upstream refused before doing any work (unreachable, 429/502/503/504) are
 * retried with backoff per the retry middleware, inside the request's lane
 * slot; each refused attempt is reported so the lane backs off. Nothing is
 * retried after a response byte reached the caller.
 */

export type FetchLike = typeof fetch

const HOP_BY_HOP_REQUEST_HEADERS = new Set(['host', 'authorization', 'content-length', 'connection', 'accept-encoding'])
/** A client's own credential headers never reach the provider (Google's client sends a placeholder key): the relay attaches the provider's. */
const CREDENTIAL_REQUEST_HEADERS = new Set(['x-api-key', 'xi-api-key', 'x-goog-api-key'])
const CANCEL_SSE_FRAME = 'data: {"error":{"message":"Cancelled in the AI queue","code":"cancelled"}}\n\n'

/** Drops headers the proxy owns or that would otherwise be forwarded stale, then attaches the provider's key per its plugin's auth scheme. */
export function buildUpstreamHeaders(input: Headers, apiKey: string | null, auth: ProviderAuth = 'bearer'): Headers {
  const headers = new Headers()
  for (const [key, value] of input) {
    const lower = key.toLowerCase()
    if (HOP_BY_HOP_REQUEST_HEADERS.has(lower) || CREDENTIAL_REQUEST_HEADERS.has(lower) || lower.startsWith('x-aistudio-')) continue
    headers.set(key, value)
  }
  if (apiKey && auth === 'bearer') headers.set('authorization', `Bearer ${apiKey}`)
  if (apiKey && auth === 'x-api-key') headers.set('x-api-key', apiKey)
  if (apiKey && auth === 'elevenlabs-key') headers.set('xi-api-key', apiKey)
  if (apiKey && auth === 'x-goog-api-key') headers.set('x-goog-api-key', apiKey)
  return headers
}

/**
 * A queued request's body as the relay forwards it, and the JSON text it carries for the queue's metadata (model, stream).
 * Plain JSON is forwarded as its text. A multipart body (System One's pictures) and a content-encoded one (pi-ai's Codex
 * client sends zstd, as the official client does) are forwarded as their exact bytes: decoding them as text would corrupt
 * them, and the provider would refuse the whole request. An encoded body is decompressed only to read its metadata.
 */
export async function requestBody(bytes: Uint8Array<ArrayBuffer>, contentType: string, contentEncoding: string): Promise<{ body: string | Uint8Array<ArrayBuffer>; json: string }> {
  if (contentType.toLowerCase().startsWith('multipart/form-data')) return { body: bytes, json: await multipartRequestJson(bytes, contentType) }
  const encoding = contentEncoding.trim().toLowerCase()
  if (encoding && encoding !== 'identity') return { body: bytes, json: await decodedText(bytes, encoding) }
  const text = new TextDecoder().decode(bytes)
  return { body: text, json: text }
}

async function multipartRequestJson(bytes: Uint8Array<ArrayBuffer>, contentType: string): Promise<string> {
  try {
    const part = (await new Response(bytes, { headers: { 'content-type': contentType } }).formData()).get('request')
    return typeof part === 'string' ? part : part ? await part.text() : ''
  } catch {
    return ''
  }
}

/** The text of a content-encoded body, or '' when its encoding is unknown or it does not decode (the body still goes as it came). */
async function decodedText(bytes: Uint8Array<ArrayBuffer>, encoding: string): Promise<string> {
  try {
    const zlib = await import('node:zlib')
    // Bun's runtime has zstd; the Node types it ships do not declare it yet
    const zstd = (zlib as unknown as { zstdDecompressSync?: (bytes: Uint8Array) => Uint8Array }).zstdDecompressSync
    const plain = encoding === 'zstd' ? zstd?.(bytes) ?? null : encoding === 'gzip' ? zlib.gunzipSync(bytes)
      : encoding === 'deflate' ? zlib.inflateSync(bytes) : encoding === 'br' ? zlib.brotliDecompressSync(bytes) : null
    return plain ? new TextDecoder().decode(plain) : ''
  } catch {
    return ''
  }
}

/** provider.baseUrl (trailing slash trimmed) + '/' + path + the original query string. */
export function buildUpstreamUrl(baseUrl: string, path: string, search: string): string {
  return `${baseUrl.replace(/\/+$/, '')}/${path}${search}`
}

/** fetch() already decompressed the body, so these response headers would be wrong if forwarded. */
function downstreamHeaders(input: Headers): Headers {
  const headers = new Headers(input)
  headers.delete('content-encoding')
  headers.delete('content-length')
  return headers
}

function isEventStream(headers: Headers): boolean {
  return (headers.get('content-type') ?? '').includes('text/event-stream')
}

type Usage = { input: number | null; output: number | null }
type Metered = { usage: Usage; costUsd: number | null }

/** Chat-completions, Responses-API and Anthropic usage shapes, at the top level, under `response` or under `message`; Google's
 *  `usageMetadata` (its output counts the thinking, as Google bills it); plus a reported `cost` when present. */
function extractUsage(value: unknown): Metered | null {
  if (typeof value !== 'object' || value === null) return null
  const record = value as Record<string, unknown>
  const metadata = record.usageMetadata as Record<string, unknown> | undefined
  if (metadata && typeof metadata === 'object') {
    const input = typeof metadata.promptTokenCount === 'number' ? metadata.promptTokenCount : null
    const counts = [metadata.candidatesTokenCount, metadata.thoughtsTokenCount].filter((count): count is number => typeof count === 'number')
    const output = counts.length ? counts.reduce((sum, count) => sum + count, 0) : null
    return input === null && output === null ? null : { usage: { input, output }, costUsd: null }
  }
  const usage = (record.usage ?? (record.response as Record<string, unknown> | undefined)?.usage ?? (record.message as Record<string, unknown> | undefined)?.usage) as Record<string, unknown> | undefined
  if (!usage || typeof usage !== 'object') return null
  const input = usage.prompt_tokens ?? usage.input_tokens
  const output = usage.completion_tokens ?? usage.output_tokens
  if (typeof input !== 'number' && typeof output !== 'number') return null
  return { usage: { input: typeof input === 'number' ? input : null, output: typeof output === 'number' ? output : null }, costUsd: typeof usage.cost === 'number' ? usage.cost : null }
}

/** Incrementally pulls `usage` out of SSE `data:` lines as they arrive. */
function createSseUsageScanner(maxChars: number) {
  let buffer = ''
  let usage: Metered | null = null
  let dropping = false
  return {
    push(text: string) {
      for (const chunk of text.split(/(?<=\n)/)) {
        const endsLine = chunk.endsWith('\n')
        if (!dropping) {
          if (buffer.length + chunk.length > maxChars) { buffer = ''; dropping = true }
          else buffer += chunk
        }
        if (!endsLine) continue
        if (!dropping) {
          const line = buffer.trimEnd()
          const data = line.startsWith('data:') ? line.slice(5).trim() : null
          if (data && data !== '[DONE]') {
            try { const found = extractUsage(JSON.parse(data)); if (found) usage = found } catch { /* non-JSON event */ }
          }
        }
        buffer = ''; dropping = false
      }
    },
    usage() {
      return usage
    },
  }
}

export type ForwardInput = {
  queue: Queue
  id: string
  url: string
  method: string
  headers: Headers
  /** Text for JSON requests; the exact bytes of a multipart one (pictures), forwarded with its own Content-Type. */
  body: string | Uint8Array<ArrayBuffer> | null
  signal: AbortSignal
  policy: ConductorPolicy['relay']
  fetchImpl?: FetchLike
  /** Overrides the retry backoff wait (tests). */
  sleepImpl?: (ms: number, signal: AbortSignal) => Promise<void>
  /** Observed whenever upstream response headers arrive (e.g. `x-llm-gate-pool-size`). */
  onHeaders?: (headers: Headers) => void
}

function errorBody(message: string, code: string) {
  return JSON.stringify({ error: { message, code } })
}

/**
 * Runs a queued model request: fetch, then stream the response back while
 * reporting progress into the queue. Always resolves to a Response — callers
 * never need to catch, every outcome (including cancellation and an
 * unreachable upstream) is represented as one.
 */
export async function forwardQueued(input: ForwardInput): Promise<Response> {
  const fetchImpl = input.fetchImpl ?? fetch
  const signal = input.policy.upstreamTimeoutMs > 0 ? AbortSignal.any([input.signal, AbortSignal.timeout(input.policy.upstreamTimeoutMs)]) : input.signal
  const { queue, id } = input
  queue.markRunning(id)

  const wait = input.sleepImpl ?? sleep
  const cancelledResponse = () => {
    const by = queue.cancelReason(id) ?? 'operator'
    queue.finish(id, { state: 'cancelled', status: null, error: by === 'client' ? 'The app stopped waiting' : 'Cancelled in the AI queue' })
    return new Response(errorBody('Cancelled in the AI queue', 'cancelled'), { status: 409, headers: { 'content-type': 'application/json' } })
  }
  let response: Response
  let retryAfterMs: number | null = null
  for (let attempt = 1; ; attempt++) {
    try {
      response = await fetchImpl(input.url, { method: input.method, headers: input.headers, body: input.body, signal })
    } catch (error) {
      if (input.signal.aborted) return cancelledResponse()
      const decision = retryDecision({ attempt, status: null, unreachable: !signal.aborted, replayable: true, retryAfterMs: null })
      if (decision.retry) {
        queue.attemptFailed(id, { status: null, retryAfterMs: null })
        try { await wait(decision.delayMs, input.signal) } catch { return cancelledResponse() }
        continue
      }
      queue.finish(id, { state: 'failed', status: null, error: String(error instanceof Error ? error.message : error) })
      return new Response(errorBody('The upstream server could not be reached.', 'upstream_unreachable'), { status: 502, headers: { 'content-type': 'application/json' } })
    }
    input.onHeaders?.(response.headers)
    retryAfterMs = parseRetryAfter(response.headers.get('retry-after'))
    const decision = retryDecision({ attempt, status: response.status, unreachable: false, replayable: true, retryAfterMs })
    if (!decision.retry) break
    await response.body?.cancel().catch(() => {})
    queue.attemptFailed(id, { status: response.status, retryAfterMs })
    try { await wait(decision.delayMs, input.signal) } catch { return cancelledResponse() }
  }

  const sse = isEventStream(response.headers)
  const headers = downstreamHeaders(response.headers)
  const upstreamBody = response.body

  if (!upstreamBody) {
    // No body to relay (e.g. a 204): finalize immediately from what we know.
    const ok = response.status >= 200 && response.status < 300
    queue.finish(id, { state: ok ? 'done' : 'failed', status: response.status, error: null, retryAfterMs })
    return new Response(null, { status: response.status, headers })
  }

  const decoder = new TextDecoder()
  const sseScanner = sse ? createSseUsageScanner(input.policy.sseLineChars) : null
  let jsonBuffer = sse ? null : ''
  let snippet = ''
  let sawFirstByte = false

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const reader = upstreamBody.getReader()
      try {
        while (true) {
          if (input.signal.aborted) {
            await handleCancel()
            return
          }
          const { value, done } = await reader.read()
          if (done) break
          if (!sawFirstByte) {
            sawFirstByte = true
            queue.markStreaming(id)
          }
          queue.addBytes(id, value.length)
          controller.enqueue(value)
          const text = decoder.decode(value, { stream: true })
          if (snippet.length < input.policy.errorSnippetChars) snippet += text.slice(0, input.policy.errorSnippetChars - snippet.length)
          if (sseScanner) sseScanner.push(text)
          else if (jsonBuffer !== null) jsonBuffer = jsonBuffer.length + text.length <= input.policy.jsonUsageChars ? jsonBuffer + text : null
        }
      } catch (error) {
        if (input.signal.aborted) {
          await handleCancel()
          return
        }
        try {
          controller.error(error)
        } catch {
          // already closed
        }
        queue.finish(id, { state: 'failed', status: response.status, error: String(error instanceof Error ? error.message : error) })
        return
      }
      try {
        controller.close()
      } catch {
        // already closed
      }
      const metered = sseScanner ? sseScanner.usage() : parseJsonUsage(jsonBuffer)
      const ok = response.status >= 200 && response.status < 300
      queue.finish(id, { state: ok ? 'done' : 'failed', status: response.status, error: ok ? null : snippet, usage: metered?.usage ?? null, costUsd: metered?.costUsd ?? null, retryAfterMs })

      async function handleCancel() {
        const by = queue.cancelReason(id) ?? 'operator'
        if (by === 'operator' && sse && sawFirstByte) {
          try {
            controller.enqueue(new TextEncoder().encode(CANCEL_SSE_FRAME))
          } catch {
            // already closed
          }
          try {
            controller.close()
          } catch {
            // already closed
          }
        } else {
          try {
            controller.error(new Error('Cancelled in the AI queue'))
          } catch {
            // already closed
          }
        }
        try {
          await reader.cancel()
        } catch {
          // upstream connection already gone
        }
        queue.finish(id, {
          state: 'cancelled',
          status: response.status,
          error: by === 'client' ? 'The app stopped waiting' : 'Cancelled in the AI queue',
        })
      }
    },
    cancel() {
      // the client went away while we were still writing to it: run the same
      // cancellation path a disconnect takes before headers were sent.
      queue.cancelRequest(id, 'client')
    },
  })

  return new Response(stream, { status: response.status, headers })
}

function parseJsonUsage(buffer: string | null): Metered | null {
  if (!buffer) return null
  try {
    return extractUsage(JSON.parse(buffer))
  } catch {
    return null
  }
}

export type PassthroughInput = {
  url: string
  method: string
  headers: Headers
  signal: AbortSignal
  policy: ConductorPolicy['relay']
  fetchImpl?: FetchLike
}

/** GET/HEAD model listings: a direct relay, no queue and no usage parsing. */
export async function passthrough(input: PassthroughInput): Promise<Response> {
  const fetchImpl = input.fetchImpl ?? fetch
  const signal = input.policy.upstreamTimeoutMs > 0 ? AbortSignal.any([input.signal, AbortSignal.timeout(input.policy.upstreamTimeoutMs)]) : input.signal
  try {
    const response = await fetchImpl(input.url, { method: input.method, headers: input.headers, signal })
    return new Response(response.body, { status: response.status, headers: downstreamHeaders(response.headers) })
  } catch {
    if (input.signal.aborted) return new Response(null, { status: 499 })
    return new Response(errorBody('The upstream server could not be reached.', 'upstream_unreachable'), { status: 502, headers: { 'content-type': 'application/json' } })
  }
}
