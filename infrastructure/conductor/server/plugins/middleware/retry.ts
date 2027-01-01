import type { MiddlewarePlugin } from '../../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../../contracts/plugins.ts'

/**
 * Retry with backoff for failures that are safe to repeat: the upstream
 * refused the attempt before doing the work (429, 503) or could not be
 * reached at all, and the request body can be replayed. Nothing is retried
 * after a response byte reached the caller. Retry-After is honored up to
 * `maxDelayMs`; otherwise exponential backoff with jitter.
 */

export const RETRY_POLICY = { maxAttempts: 3, baseDelayMs: 500, maxDelayMs: 30_000 }

const RETRYABLE_STATUS = new Set([429, 502, 503, 504])

export type RetryDecision = { retry: false } | { retry: true; delayMs: number }

export function retryDecision(input: { attempt: number; status: number | null; unreachable: boolean; replayable: boolean; retryAfterMs: number | null; random?: () => number }): RetryDecision {
  if (!input.replayable || input.attempt >= RETRY_POLICY.maxAttempts) return { retry: false }
  if (!input.unreachable && (input.status === null || !RETRYABLE_STATUS.has(input.status))) return { retry: false }
  if (input.retryAfterMs !== null) {
    if (input.retryAfterMs > RETRY_POLICY.maxDelayMs) return { retry: false }
    return { retry: true, delayMs: input.retryAfterMs }
  }
  const exponential = RETRY_POLICY.baseDelayMs * 2 ** (input.attempt - 1)
  const jitter = 0.5 + (input.random ?? Math.random)() * 0.5
  return { retry: true, delayMs: Math.min(RETRY_POLICY.maxDelayMs, Math.round(exponential * jitter)) }
}

/** Retry-After as delay-seconds or an HTTP date; null when absent or unparseable. */
export function parseRetryAfter(value: string | null, now = Date.now()): number | null {
  if (!value) return null
  const trimmed = value.trim()
  if (/^\d+(\.\d+)?$/.test(trimmed)) return Math.round(Number(trimmed) * 1000)
  const at = Date.parse(trimmed)
  return Number.isNaN(at) ? null : Math.max(0, at - now)
}

/** Resolves after `ms`, or rejects as soon as `signal` aborts. */
export function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason ?? new Error('Aborted')); return }
    const timer = setTimeout(() => { signal.removeEventListener('abort', onAbort); resolve() }, ms)
    function onAbort() { clearTimeout(timer); reject(signal.reason ?? new Error('Aborted')) }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/** Registered so the retry policy is a declared, versioned capability; its decisions are applied by
 * the relay and the engine executors (lanes themselves keep the slot while an attempt is retried). */
export const retryMiddleware: MiddlewarePlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'retry',
  version: '1.0.0',
  kind: 'middleware',
  capabilities: { scope: 'both' },
  hooks: {},
}
