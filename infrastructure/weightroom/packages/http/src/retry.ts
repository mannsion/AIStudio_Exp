/** Status codes retried with backoff (transient: timeouts, rate limiting, server trouble). */
const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504])

export function isRetryableStatus(status: number): boolean {
  return RETRYABLE_STATUS.has(status)
}

/** A thrown error worth retrying (network failure, abort from our own idle/connect timeout). */
export function isRetryableError(error: unknown): boolean {
  if (error instanceof DOMException && error.name === 'AbortError') return false // caller-initiated, never retried
  if (error instanceof TimeoutAbort) return true
  if (error instanceof TypeError) return true // fetch's generic "network error"
  return false
}

/** Distinguishes our own idle/connect timeout abort from the caller's own AbortSignal. */
export class TimeoutAbort extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'TimeoutAbort'
  }
}

const MAX_RETRY_AFTER_MS = 60_000
const MAX_BACKOFF_MS = 30_000

/** Parses `Retry-After` (seconds or an HTTP-date), capped so a misbehaving server can't stall us forever. */
export function parseRetryAfter(value: string | null, now = Date.now()): number | null {
  if (!value) return null
  const seconds = Number(value)
  if (Number.isFinite(seconds)) return Math.min(Math.max(0, seconds * 1000), MAX_RETRY_AFTER_MS)
  const when = Date.parse(value)
  if (Number.isNaN(when)) return null
  return Math.min(Math.max(0, when - now), MAX_RETRY_AFTER_MS)
}

/** Exponential backoff with jitter, used when the response gave no `Retry-After`. */
export function backoffDelay(attempt: number): number {
  const base = Math.min(MAX_BACKOFF_MS, 250 * 2 ** attempt)
  return Math.floor(base / 2 + Math.random() * (base / 2))
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    function onAbort() {
      clearTimeout(timer)
      reject(signal?.reason ?? new DOMException('Aborted', 'AbortError'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}
