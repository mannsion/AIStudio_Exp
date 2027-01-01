import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { createHttp } from '../mod.ts'
import { withIdleTimeout } from '../src/idle-timeout.ts'
import { startServer } from './test-server.ts'

test('auth header is sent only to the configured origin, and dropped on a cross-origin redirect', async () => {
  const storage = startServer((req) => {
    if (req.headers.has('authorization')) return new Response('leaked auth to storage', { status: 400 })
    return new Response('storage ok', { status: 200 })
  })
  const api = startServer((req) => {
    const url = new URL(req.url)
    if (url.pathname === '/need-auth') {
      return req.headers.get('authorization') === 'Bearer secret'
        ? new Response('api ok', { status: 200 })
        : new Response('missing auth', { status: 401 })
    }
    if (url.pathname === '/redirect-to-storage') {
      return new Response(null, { status: 302, headers: { location: `${storage.origin}/signed` } })
    }
    return new Response('not found', { status: 404 })
  })
  try {
    const http = createHttp({ auth: [{ origin: api.origin, header: 'Authorization', value: 'Bearer secret' }] })

    const direct = await http.request(`${api.origin}/need-auth`)
    assertEquals(direct.status, 200)
    assertEquals(await direct.text(), 'api ok')

    const redirected = await http.request(`${api.origin}/redirect-to-storage`)
    assertEquals(redirected.status, 200)
    assertEquals(await redirected.text(), 'storage ok')
    // the final response's URL should reflect the storage origin, not the api origin
    assert(redirected.url.startsWith(storage.origin))
  } finally {
    await api.close()
    await storage.close()
  }
})

test('retries 429 honoring Retry-After, then succeeds', async () => {
  let attempts = 0
  const server = startServer(() => {
    attempts++
    if (attempts < 3) return new Response('slow down', { status: 429, headers: { 'retry-after': '0' } })
    return new Response('ok', { status: 200 })
  })
  try {
    const http = createHttp({ retries: 3 })
    const response = await http.request(`${server.origin}/flaky`)
    assertEquals(response.status, 200)
    assertEquals(attempts, 3)
  } finally {
    await server.close()
  }
})

test('retries 503 with no Retry-After using backoff, then gives up after the configured attempts', async () => {
  let attempts = 0
  const server = startServer(() => {
    attempts++
    return new Response('down', { status: 503 })
  })
  try {
    const http = createHttp({ retries: 2 })
    const response = await http.request(`${server.origin}/down`)
    assertEquals(response.status, 503)
    assertEquals(attempts, 3) // first try + 2 retries
  } finally {
    await server.close()
  }
})

test('retry: false disables the retry loop', async () => {
  let attempts = 0
  const server = startServer(() => {
    attempts++
    return new Response('down', { status: 503 })
  })
  try {
    const http = createHttp({ retries: 3 })
    const response = await http.request(`${server.origin}/down`, { retry: false })
    assertEquals(response.status, 503)
    assertEquals(attempts, 1)
  } finally {
    await server.close()
  }
})

test('per-host concurrency limiter caps simultaneous in-flight requests', async () => {
  let active = 0
  let maxActive = 0
  const server = startServer(async () => {
    active++
    maxActive = Math.max(maxActive, active)
    await new Promise((resolve) => setTimeout(resolve, 60))
    active--
    return new Response('ok')
  })
  try {
    const http = createHttp({ maxPerHost: 2 })
    await Promise.all(Array.from({ length: 6 }, () => http.request(`${server.origin}/slow`)))
    assertEquals(maxActive <= 2, true)
  } finally {
    await server.close()
  }
})

test('idle timeout errors a body read that stalls after headers arrive', async () => {
  const server = startServer(() => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('partial'))
        // never enqueue again and never close — simulates a stalled connection
      },
    })
    return new Response(stream, { status: 200 })
  })
  try {
    const http = createHttp({ retries: 0 })
    const response = await http.request(`${server.origin}/stall`, { timeoutMs: 100 })
    assertEquals(response.status, 200)
    let threw = false
    try {
      await response.text()
    } catch {
      threw = true
    }
    assertEquals(threw, true)
  } finally {
    await server.close()
  }
})

test('json(): in-memory TTL cache avoids a second request', async () => {
  let hits = 0
  const server = startServer(() => {
    hits++
    return Response.json({ hits })
  })
  try {
    const http = createHttp()
    const first = await http.json<{ hits: number }>(`${server.origin}/data`, undefined, { ttlMs: 5000 })
    const second = await http.json<{ hits: number }>(`${server.origin}/data`, undefined, { ttlMs: 5000 })
    assertEquals(first.hits, 1)
    assertEquals(second.hits, 1)
    assertEquals(hits, 1)
  } finally {
    await server.close()
  }
})

test('json(): ETag revalidation keeps the cached body on a 304', async () => {
  let hits = 0
  const server = startServer((req) => {
    if (req.headers.get('if-none-match') === '"v1"') return new Response(null, { status: 304 })
    hits++
    return new Response(JSON.stringify({ hits }), { status: 200, headers: { etag: '"v1"', 'content-type': 'application/json' } })
  })
  try {
    const http = createHttp()
    const first = await http.json<{ hits: number }>(`${server.origin}/data`, undefined, { ttlMs: 1 })
    await new Promise((resolve) => setTimeout(resolve, 10)) // let the 1ms TTL expire
    const second = await http.json<{ hits: number }>(`${server.origin}/data`, undefined, { ttlMs: 1 })
    assertEquals(first.hits, 1)
    assertEquals(second.hits, 1) // revalidated, not refetched — still the first body
    assertEquals(hits, 1)
  } finally {
    await server.close()
  }
})

test('json(): throws HttpError with the query string stripped on a non-OK response', async () => {
  const server = startServer(() => new Response('nope', { status: 404 }))
  try {
    const http = createHttp()
    let caught: unknown
    try {
      await http.json(`${server.origin}/missing?token=shh`)
    } catch (error) {
      caught = error
    }
    assert(caught instanceof Error)
    const err = caught as { status?: number; url?: string }
    assertEquals(err.status, 404)
    assertEquals((err.url ?? '').includes('token'), false)
  } finally {
    await server.close()
  }
})

test('Range header triggers Accept-Encoding: identity', async () => {
  let seenAcceptEncoding: string | null = null
  const server = startServer((req) => {
    seenAcceptEncoding = req.headers.get('accept-encoding')
    return new Response('bytes', { status: 206, headers: { 'content-range': 'bytes 0-4/5' } })
  })
  try {
    const http = createHttp()
    await http.request(`${server.origin}/file`, { headers: { range: 'bytes=0-4' } })
    assertEquals(seenAcceptEncoding, 'identity')
  } finally {
    await server.close()
  }
})

test('withIdleTimeout: a consumer can cancel the body (pausing a download) and reads stay on demand', async () => {
  let pulled = 0
  let cancelled: unknown = null
  const source = new ReadableStream<Uint8Array>({
    pull(controller) {
      pulled++
      controller.enqueue(new Uint8Array(1024))
    },
    cancel(reason) {
      cancelled = reason
    },
  }, { highWaterMark: 0 })
  const wrapped = withIdleTimeout(new Response(source), 1000)
  const reader = wrapped.body!.getReader()
  await reader.read()
  await new Promise((done) => setTimeout(done, 20))
  assert(pulled <= 3, `read ahead ${pulled} chunks without being asked`)
  await reader.cancel('paused')
  assertEquals(cancelled, 'paused')
})

test('HttpError: the message ends with the reason a JSON error body gives; an HTML page adds nothing', async () => {
  const server = startServer((request) => new URL(request.url).pathname === '/models'
    ? Response.json({ message: 'Invalid cursor: expected 3 value(s) for this sort, received 1' }, { status: 400 })
    : new Response('<html><body>Bad gateway</body></html>', { status: 502, headers: { 'content-type': 'text/html' } }))
  try {
    const http = createHttp({ retries: 0 })
    const message = (path: string) => http.json(`${server.origin}${path}?cursor=24&token=shh`).then(() => '', (error: Error) => error.message)
    assertEquals(await message('/models'), `HTTP 400 for ${server.origin}/models: Invalid cursor: expected 3 value(s) for this sort, received 1`)
    assertEquals(await message('/other'), `HTTP 502 for ${server.origin}/other`)
  } finally {
    await server.close()
  }
})
