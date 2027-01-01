import { HttpError, snippet } from './errors.ts'
import { HostLimiter } from './limiter.ts'
import { JsonCache } from './cache.ts'
import { withIdleTimeout } from './idle-timeout.ts'
import { backoffDelay, isRetryableError, isRetryableStatus, parseRetryAfter, sleep, TimeoutAbort } from './retry.ts'

export type AuthRule = { origin: string; header: string; value: string }

export type HttpOptions = {
  /** Sent as `User-Agent` on every request. */
  userAgent?: string
  /** A header attached only when the request's current origin (post-redirect) equals one of these. */
  auth?: AuthRule[]
  /** Concurrent in-flight requests per host. Default 4. */
  maxPerHost?: number
  /**
   * Hosts with their own gate (`limiter.ts`): requests in flight at once and the least time between two starts, e.g. a
   * source's API host. Every host also pauses its whole queue when it answers 429 or 503 (for its Retry-After).
   */
  hosts?: Record<string, { maxConcurrent?: number; minIntervalMs?: number }>
  /** Retry attempts for retryable statuses/errors, beyond the first try. Default 3. */
  retries?: number
}

export type RequestOptions = RequestInit & {
  /** Set false to disable the retry loop for this call (default true). */
  retry?: boolean
  /** Idle (between-chunks) and connect (time-to-headers) timeout, ms. Default 30000. */
  timeoutMs?: number
  /** Hears each wait before a retry: the status that caused it (null for a network error or timeout), the reason and the delay. */
  onRetry?: (retry: { status: number | null; reason: string; delayMs: number; host: string }) => void
}

export type Http = {
  request(url: string, init?: RequestOptions): Promise<Response>
  json<T>(url: string, init?: RequestOptions, cache?: { ttlMs: number }): Promise<T>
}

const DEFAULT_TIMEOUT_MS = 30_000
const DEFAULT_RETRIES = 3
const DEFAULT_MAX_PER_HOST = 4
const MAX_REDIRECTS = 10
const MAX_JSON_BYTES = 64 * 1024 * 1024
const REDIRECT_STATUS = new Set([301, 302, 303, 307, 308])

function hostOf(url: string): string {
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

function originOf(url: string | URL): string {
  return (url instanceof URL ? url : new URL(url)).origin
}

export function createHttp(options: HttpOptions = {}): Http {
  const authRules = options.auth ?? []
  const retries = Math.max(0, options.retries ?? DEFAULT_RETRIES)
  const limiter = new HostLimiter({ maxConcurrent: options.maxPerHost ?? DEFAULT_MAX_PER_HOST, minIntervalMs: 0 }, options.hosts ?? {})
  const userAgent = options.userAgent ?? 'weightroom/0.1 (+https://github.com)'
  const cache = new JsonCache()
  const authOrigins = authRules.map((rule) => {
    try {
      return originOf(rule.origin)
    } catch {
      return rule.origin
    }
  })

  function authFor(url: URL): AuthRule | undefined {
    const origin = url.origin
    const index = authOrigins.indexOf(origin)
    return index === -1 ? undefined : authRules[index]
  }

  function hasAuthFor(url: string): boolean {
    try {
      return authFor(new URL(url)) !== undefined
    } catch {
      return false
    }
  }

  function buildHeaders(url: URL, init: RequestOptions | undefined): Headers {
    const headers = new Headers(init?.headers)
    if (!headers.has('user-agent')) headers.set('user-agent', userAgent)
    const rule = authFor(url)
    if (rule) headers.set(rule.header, rule.value)
    if (headers.has('range') && !headers.has('accept-encoding')) headers.set('accept-encoding', 'identity')
    return headers
  }

  /** One physical fetch: connect timeout to first byte, then an idle timeout across the body. */
  async function fetchOnce(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
    const controller = new AbortController()
    const outerSignal = init.signal ?? undefined
    const onOuterAbort = () => controller.abort(outerSignal?.reason)
    if (outerSignal) {
      if (outerSignal.aborted) controller.abort(outerSignal.reason)
      else outerSignal.addEventListener('abort', onOuterAbort, { once: true })
    }
    const timeoutError = new TimeoutAbort(`connect timeout after ${timeoutMs}ms`)
    const connectTimer = timeoutMs > 0 ? setTimeout(() => controller.abort(timeoutError), timeoutMs) : undefined
    try {
      const response = await fetch(url, { ...init, signal: controller.signal })
      return withIdleTimeout(response, timeoutMs)
    } catch (error) {
      if (controller.signal.aborted && controller.signal.reason === timeoutError) throw timeoutError
      throw error
    } finally {
      if (connectTimer !== undefined) clearTimeout(connectTimer)
      outerSignal?.removeEventListener('abort', onOuterAbort)
    }
  }

  /** Follows redirects manually (never via fetch's own `redirect: 'follow'`) so auth is origin-scoped. */
  async function followRedirects(url: string, init: RequestOptions | undefined, timeoutMs: number): Promise<Response> {
    let currentUrl = url
    let method = (init?.method ?? 'GET').toUpperCase()
    let body = init?.body
    for (let hop = 0; ; hop++) {
      const target = new URL(currentUrl)
      const headers = buildHeaders(target, init)
      // the host's gate: a caller that stops while it waits for its turn leaves the queue
      const response = await limiter.run(target.host, () =>
        fetchOnce(currentUrl, { ...init, method, body, headers, redirect: 'manual' }, timeoutMs), init?.signal ?? undefined)
      if (REDIRECT_STATUS.has(response.status) && hop < MAX_REDIRECTS) {
        const location = response.headers.get('location')
        if (!location) return response
        await response.body?.cancel().catch(() => {})
        const next = new URL(location, currentUrl)
        if (response.status === 303 || ((response.status === 301 || response.status === 302) && (method === 'POST'))) {
          method = 'GET'
          body = undefined
        }
        currentUrl = next.toString()
        continue
      }
      return response
    }
  }

  async function request(url: string, init?: RequestOptions): Promise<Response> {
    const timeoutMs = init?.timeoutMs ?? DEFAULT_TIMEOUT_MS
    const allowRetry = init?.retry !== false
    const maxAttempts = allowRetry ? retries + 1 : 1
    const callerSignal = init?.signal ?? undefined
    let lastError: unknown
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (callerSignal?.aborted) throw callerSignal.reason ?? new DOMException('Aborted', 'AbortError')
      try {
        const response = await followRedirects(url, init, timeoutMs)
        const throttled = response.status === 429 || response.status === 503
        const delay = throttled || (attempt < maxAttempts - 1 && isRetryableStatus(response.status))
          ? parseRetryAfter(response.headers.get('retry-after')) ?? backoffDelay(attempt)
          : 0
        // a host that says "slow down" pauses everything waiting for it, not just this request
        if (throttled) limiter.coolDown(new URL(response.url || url).host, Date.now() + delay)
        if (attempt < maxAttempts - 1 && isRetryableStatus(response.status)) {
          await response.body?.cancel().catch(() => {})
          init?.onRetry?.({ status: response.status, reason: `HTTP ${response.status}${throttled ? ' (rate limit)' : ''}`, delayMs: delay, host: hostOf(response.url || url) })
          await sleep(delay, callerSignal)
          continue
        }
        return response
      } catch (error) {
        lastError = error
        if (attempt < maxAttempts - 1 && isRetryableError(error)) {
          const delay = backoffDelay(attempt)
          init?.onRetry?.({ status: null, reason: error instanceof Error ? error.message : String(error), delayMs: delay, host: hostOf(url) })
          await sleep(delay, callerSignal)
          continue
        }
        throw error
      }
    }
    throw lastError
  }

  async function readBounded(response: Response, maxBytes: number): Promise<string> {
    const len = response.headers.get('content-length')
    if (len && Number(len) > maxBytes) throw new Error(`response body exceeds ${maxBytes} byte limit`)
    if (!response.body) return await response.text()
    const reader = response.body.getReader()
    const chunks: Uint8Array[] = []
    let total = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.byteLength
      if (total > maxBytes) {
        await reader.cancel().catch(() => {})
        throw new Error(`response body exceeds ${maxBytes} byte limit`)
      }
      chunks.push(value)
    }
    const buf = new Uint8Array(total)
    let offset = 0
    for (const chunk of chunks) {
      buf.set(chunk, offset)
      offset += chunk.byteLength
    }
    return new TextDecoder().decode(buf)
  }

  async function json<T>(url: string, init?: RequestOptions, cacheOpt?: { ttlMs: number }): Promise<T> {
    const authed = hasAuthFor(url)
    const key = cacheOpt ? cache.key(url, authed) : null
    const now = Date.now()
    if (key) {
      const entry = cache.get<T>(key)
      if (entry && cache.isFresh(entry, now)) return entry.body
    }
    const headers = new Headers(init?.headers)
    if (key) {
      const entry = cache.get<T>(key)
      if (entry?.etag) headers.set('if-none-match', entry.etag)
    }
    const response = await request(url, { ...init, headers })
    if (response.status === 304 && key) {
      const entry = cache.get<T>(key)
      if (entry) {
        cache.revalidate(key, cacheOpt!.ttlMs, now)
        return entry.body
      }
    }
    if (!response.ok) {
      const text = await snippet(response)
      throw new HttpError(response.status, url, text)
    }
    const text = await readBounded(response, MAX_JSON_BYTES)
    const body = (text.length === 0 ? undefined : JSON.parse(text)) as T
    if (key && cacheOpt) cache.set(key, body, cacheOpt.ttlMs, response.headers.get('etag'), now)
    return body
  }

  return { request, json }
}
