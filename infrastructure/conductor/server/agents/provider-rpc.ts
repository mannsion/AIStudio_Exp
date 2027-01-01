import type { ToolProviderRequest } from '../../contracts/agents.ts'

/**
 * Conductor → app tool provider RPC (contracts/agents.ts). Every call carries the turn's capability token,
 * which the app checks against the workspace and owner subject it minted it for. Control calls (prepare,
 * state, finish, cancel, compacted) are bounded by `timeoutMs`; tool calls run until the tool finishes or the turn
 * is cancelled (an image run can take minutes).
 *
 * A call rides out a short outage of the app (the dev server recompiling, the app restarting) for `retryMs`, waiting
 * 0.5 s growing to 5 s between tries, but only when the app provably did not get the request or getting it twice is
 * harmless: a 502 or 503 (the gateway could not hand it over, or the app was not ready) is tried again for every op; a
 * transport failure, a timeout or a 504 only for the control ops, which are idempotent. A `tool` call may have started
 * work (a render) by then, so after those it fails at once. Every wait ends with `signal`.
 */
export class ToolProviderError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'ToolProviderError'
  }
}

/** How long a call keeps trying while AIStudio does not answer. */
export const PROVIDER_RETRY_MS = 90_000
const RETRY_FIRST_MS = 500
const RETRY_MAX_MS = 5_000

export type ToolProviderCallOptions = {
  /** How long to keep trying (default: the client's `retryMs`). */
  retryMs?: number
}

export type ToolProviderClient = { call<T>(request: ToolProviderRequest, signal?: AbortSignal, options?: ToolProviderCallOptions): Promise<T> }

/** The wait before try `attempt + 1` (attempt counts from 1): 0.5 s growing to 5 s. */
export const retryDelay = (attempt: number) => Math.min(RETRY_MAX_MS, Math.round(RETRY_FIRST_MS * 1.6 ** Math.max(0, attempt - 1)))

/** Waits `ms`, ending early with the signal's reason. */
export function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason)
    const done = () => { signal?.removeEventListener('abort', stop); resolve() }
    const timer = setTimeout(done, ms)
    const stop = () => { clearTimeout(timer); reject(signal?.reason) }
    signal?.addEventListener('abort', stop, { once: true })
  })
}

/** Whether a failed call may be sent again: the app was provably not reached, or the op is idempotent. */
export function retryable(op: ToolProviderRequest['op'], error: ToolProviderError): boolean {
  if (error.status === 502 || error.status === 503) return true
  return op !== 'tool' && (error.status === 0 || error.status === 504)
}

export function createToolProviderClient(input: {
  url: string
  token: string
  timeoutMs: number
  fetch?: typeof fetch
  retryMs?: number
  now?: () => number
  /** Told when a call starts waiting for AIStudio to answer again (true) and when that wait ends (false). */
  onWait?: (waiting: boolean) => void
}): ToolProviderClient {
  const send = input.fetch ?? fetch
  const now = input.now ?? (() => Date.now())

  async function once<T>(request: ToolProviderRequest, signal?: AbortSignal): Promise<T> {
    const bounded = request.op === 'tool' ? signal : signal ? AbortSignal.any([signal, AbortSignal.timeout(input.timeoutMs)]) : AbortSignal.timeout(input.timeoutMs)
    let response: Response
    try {
      response = await send(input.url, {
        method: 'POST', signal: bounded,
        headers: { authorization: `Bearer ${input.token}`, 'content-type': 'application/json' },
        body: JSON.stringify(request),
      })
    } catch (error) {
      if (signal?.aborted) throw signal.reason ?? error
      // status 0: no answer at all (refused, reset, timed out); the app may or may not have the request
      throw new ToolProviderError(0, 'AIStudio could not be reached to run the agent\'s tools.')
    }
    const body = await response.json().catch(() => null) as { error?: { message?: string } } | null
    if (!response.ok) throw new ToolProviderError(response.status, body?.error?.message ?? `The tool provider refused the request (${response.status}).`)
    return body as T
  }

  return {
    async call<T>(request: ToolProviderRequest, signal?: AbortSignal, options: ToolProviderCallOptions = {}): Promise<T> {
      const until = now() + (options.retryMs ?? input.retryMs ?? PROVIDER_RETRY_MS)
      let waiting = false
      try {
        for (let attempt = 1; ; attempt++) {
          try {
            return await once<T>(request, signal)
          } catch (error) {
            if (!(error instanceof ToolProviderError)) throw error
            const delay = retryDelay(attempt)
            if (!retryable(request.op, error) || now() + delay > until) throw error.status === 0 ? new ToolProviderError(503, error.message) : error
            if (!waiting) { waiting = true; input.onWait?.(true) }
            await pause(delay, signal)
          }
        }
      } finally {
        if (waiting) input.onWait?.(false)
      }
    },
  }
}
