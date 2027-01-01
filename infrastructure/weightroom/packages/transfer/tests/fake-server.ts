import type { ByteSource } from '../../core/mod.ts'

/** A small controllable fake HTTP range server for transfer tests. */
export type FakeServerOptions = {
  /** Ignore Range headers and always answer 200 with the full body. */
  ignoreRange?: boolean
  /** Send a wrong Content-Range header on 206 responses. */
  wrongContentRange?: boolean
  /** Fail (abort the connection) after this many bytes have been sent across all requests combined, once. */
  failAfterBytes?: number
  /** Return this status for every request (e.g. 500, 429) `failCount` times before succeeding. */
  flaky?: { status: number; failCount: number }
}

export type FakeServer = {
  url: string
  byteSource(sha256: string | null, gitOid?: string): ByteSource
  requests: { range: string | null; status: number }[]
  stop(): Promise<void>
}

export function startFakeServer(payload: Uint8Array, options: FakeServerOptions = {}): FakeServer {
  let bytesSentTotal = 0
  let failedOnce = false
  let flakyRemaining = options.flaky?.failCount ?? 0
  const requests: { range: string | null; status: number }[] = []

  const listener = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    fetch: (req) => {
      const rangeHeader = req.headers.get('range')

      if (options.flaky && flakyRemaining > 0) {
        flakyRemaining--
        requests.push({ range: rangeHeader, status: options.flaky.status })
        return new Response('flaky', { status: options.flaky.status })
      }

      let start = 0
      let end = payload.length - 1
      let status = 200
      const headers = new Headers({ 'content-type': 'application/octet-stream', 'accept-ranges': 'bytes' })

      if (rangeHeader && !options.ignoreRange) {
        const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
        if (m) {
          start = Number(m[1])
          end = Math.min(Number(m[2]), payload.length - 1)
          status = 206
          if (options.wrongContentRange) {
            headers.set('content-range', `bytes 0-0/${payload.length}`)
          } else {
            headers.set('content-range', `bytes ${start}-${end}/${payload.length}`)
          }
        }
      }

      const slice = payload.subarray(start, end + 1)
      headers.set('content-length', String(slice.length))
      requests.push({ range: rangeHeader, status })

      const limit = options.failAfterBytes
      if (limit !== undefined && !failedOnce) {
        const remainingBudget = limit - bytesSentTotal
        if (remainingBudget <= 0) {
          failedOnce = true
          return new Response('nope', { status: 500 })
        }
        if (remainingBudget < slice.length) {
          failedOnce = true
          const truncated = slice.subarray(0, remainingBudget)
          bytesSentTotal += truncated.length
          // Simulate a dropped connection: stream a readable that errors before completing.
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(truncated)
              controller.error(new Error('simulated drop'))
            },
          })
          return new Response(stream, { status, headers })
        }
      }
      bytesSentTotal += slice.length

      return new Response(new Uint8Array(slice), { status, headers })
    },
  })

  const port = listener.port!
  const url = `http://127.0.0.1:${port}/file`

  return {
    url,
    requests,
    byteSource(sha256: string | null, gitOid?: string): ByteSource {
      return {
        name: 'file',
        size: payload.length,
        sha256,
        gitOid,
        async get(range, signal) {
          const headers: Record<string, string> = {}
          if (range) headers['range'] = `bytes=${range.start}-${range.end}`
          return await fetch(url, { headers, signal })
        },
      }
    },
    async stop() {
      await listener.stop(true)
    },
  }
}
