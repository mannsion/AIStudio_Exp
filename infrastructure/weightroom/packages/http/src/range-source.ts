import type { Http } from './http.ts'
import { HttpError, snippet } from './errors.ts'
import { parseRetryAfter } from './retry.ts'

/** Matches `packages/core/src/ports.ts` `ByteSource`, restated here to avoid a hard core import cycle. */
export type ByteSource = {
  name: string
  size: number | null
  sha256: string | null
  gitOid?: string
  get(range: { start: number; end: number } | null, signal: AbortSignal, onWait?: (wait: TransferWait) => void): Promise<Response>
  maxConcurrentRanges?: number
  rangeSize?: number
}

/** Matches `packages/core/src/ports.ts` `TransferWait`. */
export type TransferWait = { reason: string; untilMs: number | null }

export type RangedFile = {
  name: string
  size: number | null
  sha256: string | null
  gitOid?: string
  /** Resolves the current download URL; called again once if a signed link has expired. */
  url: () => Promise<string> | string
}

/**
 * A `ByteSource` over an HTTP file, ranged by `Range` header. Implements design.md §2's signed-URL
 * rule: a redirect to a different origin (API host → signed storage) can expire between resolving
 * the reference and reading a range; a 401/403 *after* such a redirect is treated as an expired
 * link and the URL is re-resolved once via `url()`. A 401/403 with no cross-origin redirect is a
 * real auth denial and is not retried.
 */
export function rangedByteSource(http: Http, file: RangedFile): ByteSource {
  async function getOnce(range: { start: number; end: number } | null, signal: AbortSignal, onWait?: (wait: TransferWait) => void): Promise<{ response: Response; requestedOrigin: string | null }> {
    const url = await file.url()
    const headers = new Headers()
    if (range) headers.set('range', `bytes=${range.start}-${range.end}`)
    const onRetry = onWait
      ? (retry: { reason: string; delayMs: number; host: string }) => onWait({ reason: `${retry.host}: ${retry.reason}`, untilMs: Date.now() + retry.delayMs })
      : undefined
    const response = await http.request(url, { headers, signal, retry: true, onRetry })
    let requestedOrigin: string | null = null
    try {
      requestedOrigin = new URL(url).origin
    } catch {
      // unparsable URL means the cross-origin check below just won't fire
    }
    return { response, requestedOrigin }
  }

  /** True when the response ended up at a different origin than the one we requested (a redirect happened). */
  function redirectedCrossOrigin(result: { response: Response; requestedOrigin: string | null }): boolean {
    if (!result.requestedOrigin || !result.response.url) return false
    try {
      return new URL(result.response.url).origin !== result.requestedOrigin
    } catch {
      return false
    }
  }

  return {
    name: file.name,
    size: file.size,
    sha256: file.sha256,
    gitOid: file.gitOid,
    async get(range, signal, onWait) {
      let result = await getOnce(range, signal, onWait)
      if ((result.response.status === 401 || result.response.status === 403) && redirectedCrossOrigin(result)) {
        await result.response.body?.cancel().catch(() => {})
        result = await getOnce(range, signal, onWait) // one fresh-link retry, per design.md §2
      }
      if (!result.response.ok) {
        const error = new HttpError(result.response.status, result.response.url || file.name, await snippet(result.response))
        // what the server asked for, so the transfer waits that long before its own next attempt
        error.retryAfterMs = parseRetryAfter(result.response.headers.get('retry-after'))
        throw error
      }
      return result.response
    },
  }
}
