import { TimeoutAbort } from './retry.ts'

/**
 * Wraps a response body so the read fails if no bytes arrive for `idleMs` — an *idle* timeout
 * (reset on every chunk), not a total-duration one, so large ranged downloads aren't punished for
 * taking a while as long as data keeps flowing. Pull-based: it reads only when the consumer asks,
 * so a slow disk applies backpressure instead of buffering the download in memory, and the timer
 * only runs while waiting on the network.
 */
export function withIdleTimeout(response: Response, idleMs: number): Response {
  if (!response.body || !Number.isFinite(idleMs) || idleMs <= 0) return response
  const reader = response.body.getReader()
  let timer: ReturnType<typeof setTimeout> | undefined
  const clear = () => {
    if (timer !== undefined) clearTimeout(timer)
    timer = undefined
  }
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      const idle = new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new TimeoutAbort(`idle timeout after ${idleMs}ms`)), idleMs)
      })
      try {
        const { done, value } = await Promise.race([reader.read(), idle])
        if (done) controller.close()
        else controller.enqueue(value)
      } catch (error) {
        reader.cancel(error).catch(() => {})
        controller.error(error)
      } finally {
        clear()
      }
    },
    cancel(reason) {
      clear()
      return reader.cancel(reason)
    },
  })
  const wrapped = new Response(stream, {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  })
  // `Response.url` is normally set internally by fetch; a manually constructed Response has none.
  // Shadow it with an own property so callers (redirect/origin checks) still see the real URL.
  Object.defineProperty(wrapped, 'url', { value: response.url, enumerable: true, configurable: true })
  return wrapped
}
