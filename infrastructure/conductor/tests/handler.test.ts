import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { runtimeConfig } from './test-helpers.ts'
import { createServer } from '../server/main.ts'
import type { ProxyConfig } from '../server/types.ts'
import { assert, deferred, serve, waitFor } from './test-helpers.ts'

/** A controllable fake upstream: each request carries `{ marker }` in its JSON body, and the
 * test holds a script for that marker (gate to release, SSE chunks, a plain JSON body, or a
 * non-2xx status). Requests with no matching script get a quick default JSON reply. */
type Script = {
  gate?: Promise<void>
  status?: number
  sse?: string[]
  /** Resolves once the fake upstream's body stream was cancelled (the proxy aborted it). */
  onUpstreamCancel?: () => void
  json?: unknown
  headers?: Record<string, string>
}

function fakeUpstream() {
  const scripts = new Map<string, Script>()
  const { url, close } = serve(async (request) => {
    let marker: string | null = null
    let bodyText = ''
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      bodyText = await request.text()
      try {
        marker = JSON.parse(bodyText)?.marker ?? null
      } catch {
        // not JSON
      }
    }
    if (request.headers.get('x-marker')) marker = request.headers.get('x-marker')
    const script = marker ? scripts.get(marker) : undefined
    if (script?.gate) await script.gate

    if (request.method === 'GET' || request.method === 'HEAD') {
      return new Response(JSON.stringify({ data: [{ id: 'gpt-x' }] }), { status: 200, headers: { 'content-type': 'application/json' } })
    }

    if (script?.sse) {
      const chunks = script.sse
      const stream = new ReadableStream<Uint8Array>({
        async start(controller) {
          const encoder = new TextEncoder()
          for (const chunk of chunks) {
            controller.enqueue(encoder.encode(chunk))
            await new Promise((resolve) => setTimeout(resolve, 20))
          }
          try {
            controller.close()
          } catch {
            // already closed by a cancel race
          }
        },
        cancel() {
          script.onUpstreamCancel?.()
        },
      })
      return new Response(stream, { status: script.status ?? 200, headers: { 'content-type': 'text/event-stream', ...script.headers } })
    }

    if (script?.json !== undefined) {
      return new Response(JSON.stringify(script.json), { status: script.status ?? 200, headers: { 'content-type': 'application/json', ...script.headers } })
    }
    return new Response(JSON.stringify({ ok: true, echo: bodyText }), { status: script?.status ?? 200, headers: { 'content-type': 'application/json' } })
  })
  return {
    url,
    close,
    set(marker: string, script: Script) {
      scripts.set(marker, script)
    },
  }
}

async function withProxy(run: (ctx: {
  baseUrl: string
  token: string
  fetchProxy: (path: string, init?: RequestInit) => Promise<Response>
  setConfig: (config: Omit<ProxyConfig, 'revision' | 'browser' | 'policy' | 'toolsets'> & { revision?: string; browser?: ProxyConfig['browser'] }) => Promise<Response>
}) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-ai-proxy-test-'))
  try {
    let self = ''
    const { token, handler } = await createServer(dir, () => self)
    const http = serve(handler)
    self = http.url
    try {
      const fetchProxy = (path: string, init: RequestInit = {}) =>
        fetch(`${http.url}${path}`, { ...init, headers: { authorization: `Bearer ${token}`, ...(init.headers ?? {}) } })
      const setConfig = (config: Omit<ProxyConfig, 'revision' | 'browser' | 'policy' | 'toolsets'> & { revision?: string; browser?: ProxyConfig['browser'] }) =>
        fetchProxy('/config', { method: 'PUT', body: JSON.stringify({ ...runtimeConfig(), revision: 'rev-1', browser: null, ...config }) })
      await run({ baseUrl: http.url, token, fetchProxy, setConfig })
    } finally {
      await http.close()
    }
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

function provider(upstreamUrl: string, overrides: Partial<ProxyConfig['providers'][number]> = {}): ProxyConfig['providers'][number] {
  return {
    id: 'openai',
    label: 'OpenAI',
    baseUrl: `${upstreamUrl}/v1`,
    apiKey: 'sk-test',
    api: 'openai-completions',
    parallel: true,
    maxParallel: 4,
    enabled: true,
    ...overrides,
  }
}

test('GET /health needs no auth and reports configured state', async () => {
  await withProxy(async ({ baseUrl, setConfig, fetchProxy }) => {
    const beforeConfig = await (await fetch(`${baseUrl}/health`)).json()
    assert(beforeConfig.ok === true && beforeConfig.configured === false && beforeConfig.revision === null && typeof beforeConfig.version === 'string')

    const upstream = fakeUpstream()
    try {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const afterConfig = await (await fetch(`${baseUrl}/health`)).json()
      assert(afterConfig.configured === true && afterConfig.revision === 'rev-1')
    } finally {
      await upstream.close()
    }
    void fetchProxy
  })
})

test('every other route requires the bearer token', async () => {
  await withProxy(async ({ baseUrl }) => {
    const res = await fetch(`${baseUrl}/queue`)
    assert(res.status === 401)
    const body = await res.json()
    assert(body.error.code === 'unauthorized')
  })
})

test('the token also works in x-aistudio-proxy-token, which never reaches the provider', async () => {
  const seen: { authorization: string | null; proxyToken: string | null; account: string | null }[] = []
  const upstream = serve((request) => {
    seen.push({ authorization: request.headers.get('authorization'), proxyToken: request.headers.get('x-aistudio-proxy-token'), account: request.headers.get('chatgpt-account-id') })
    return Response.json({ choices: [] })
  })
  try {
    await withProxy(async ({ baseUrl, token, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url, { apiKey: 'signed-in-access-token', api: 'openai-codex-responses' })], agents: {} })
      // A Codex-style client: its bearer is the provider credential, the proxy token rides in its own header.
      const ok = await fetch(`${baseUrl}/p/openai/v1/codex/responses`, {
        method: 'POST', body: '{}',
        headers: { authorization: 'Bearer some-client-side-token', 'x-aistudio-proxy-token': token, 'chatgpt-account-id': 'acct-1' },
      })
      assert(ok.status === 200, `${ok.status}`)
      const wrong = await fetch(`${baseUrl}/p/openai/v1/codex/responses`, { method: 'POST', body: '{}', headers: { authorization: `Bearer ${token}`, 'x-aistudio-proxy-token': 'nope' } })
      assert(wrong.status === 401, 'a wrong header token is refused even with a right bearer')
      assert(seen.length === 1 && seen[0].authorization === 'Bearer signed-in-access-token' && seen[0].proxyToken === null && seen[0].account === 'acct-1', JSON.stringify(seen))
    })
  } finally {
    await upstream.close()
  }
})

test('model routes answer 503 not_configured until PUT /config', async () => {
  await withProxy(async ({ fetchProxy }) => {
    const res = await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: '{}' })
    assert(res.status === 503)
    assert((await res.json()).error.code === 'not_configured')
  })
})

test('unknown and disabled providers are rejected', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url, { enabled: false })], agents: {} })
      const disabled = await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: '{}' })
      assert(disabled.status === 403 && (await disabled.json()).error.code === 'provider_disabled')

      const unknown = await fetchProxy('/p/nope/v1/chat/completions', { method: 'POST', body: '{}' })
      assert(unknown.status === 404 && (await unknown.json()).error.code === 'unknown_provider')
    })
  } finally {
    await upstream.close()
  }
})

test('GET model listing passes straight through, and x-aistudio-base-url overrides it', async () => {
  const upstream = fakeUpstream()
  const other = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const direct = await fetchProxy('/p/openai/v1/models')
      assert(direct.status === 200)
      assert((await direct.json()).data[0].id === 'gpt-x')

      const overridden = await fetchProxy('/p/openai/v1/models', { headers: { 'x-aistudio-base-url': `${other.url}/v1` } })
      assert(overridden.status === 200, 'the override base URL is used instead of the configured one')

      const bad = await fetchProxy('/p/openai/v1/models', { headers: { 'x-aistudio-base-url': 'not-a-url' } })
      assert(bad.status === 400 && (await bad.json()).error.code === 'bad_request')
    })
  } finally {
    await upstream.close()
    await other.close()
  }
})

test('SSE streaming relay is byte-for-byte and usage is parsed from the final chunk', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const chunks = [
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
        'data: {"usage":{"prompt_tokens":11,"completion_tokens":2}}\n\n',
        'data: [DONE]\n\n',
      ]
      upstream.set('sse-1', { sse: chunks })
      const res = await fetchProxy('/p/openai/v1/chat/completions', {
        method: 'POST',
        body: JSON.stringify({ model: 'gpt-x', stream: true, marker: 'sse-1' }),
      })
      assert(res.status === 200)
      const text = await res.text()
      assert(text === chunks.join(''), 'the relayed body must match byte-for-byte')

      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { model: string }) => item.model === 'gpt-x')
      assert(request.state === 'done', `expected done, got ${request.state}`)
      assert(request.usage.input === 11 && request.usage.output === 2)
      assert(request.bytes === new TextEncoder().encode(chunks.join('')).length)
    })
  } finally {
    await upstream.close()
  }
})

test('a request that finishes normally stays done (request.signal must not fire on a clean finish)', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      upstream.set('finish-1', { json: { ok: true } })
      const res = await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'finish-1' }) })
      assert(res.status === 200)
      await res.text()
      // Give any (legacy) spurious abort from completing the response a chance to land before asserting.
      await new Promise((resolve) => setTimeout(resolve, 100))
      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { model: string }) => item.model === 'm')
      assert(request.state === 'done', `expected done, got ${request.state}`)
      assert(request.error === null)
    })
  } finally {
    await upstream.close()
  }
})

test('a non-streaming JSON response reports usage from the top-level field', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      upstream.set('json-1', { json: { choices: [{ message: { content: 'hi' } }], usage: { prompt_tokens: 7, completion_tokens: 3 } } })
      const res = await fetchProxy('/p/openai/v1/chat/completions', {
        method: 'POST',
        body: JSON.stringify({ model: 'gpt-x', marker: 'json-1' }),
      })
      assert(res.status === 200)
      const body = await res.json()
      assert(body.usage.prompt_tokens === 7)
      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { endpoint: string }) => item.endpoint === 'chat/completions')
      assert(request.usage.input === 7 && request.usage.output === 3)
    })
  } finally {
    await upstream.close()
  }
})

test('every queued request carries a source: the caller\'s headers, else Unlabeled with the route', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      upstream.set('src-1', { json: { choices: [{ message: { content: 'hi' } }] } })
      upstream.set('src-2', { json: { choices: [{ message: { content: 'hi' } }] } })
      await fetchProxy('/p/openai/v1/chat/completions', {
        method: 'POST', body: JSON.stringify({ model: 'm', marker: 'src-1' }),
        headers: { 'x-aistudio-source-kind': 'judge', 'x-aistudio-source-label': encodeURIComponent('Picture judge · Image import') },
      })
      await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'src-2' }) })
      const snapshot = await (await fetchProxy('/queue')).json()
      const sources = snapshot.requests.map((item: { source: { kind: string; label: string } }) => item.source)
      assert(sources.some((item: { label: string }) => item.label === 'Picture judge · Image import'), 'the header names the source')
      assert(sources.some((item: { kind: string; label: string }) => item.kind === 'unlabeled' && item.label === 'Unlabeled · /p/openai/chat/completions'), 'no header: Unlabeled with the route')
    })
  } finally {
    await upstream.close()
  }
})

test('a non-2xx upstream response relays the body and records the failure', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      upstream.set('bad-1', { json: { error: 'nope' }, status: 400 })
      const res = await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'gpt-x', marker: 'bad-1' }) })
      assert(res.status === 400, 'the upstream status is relayed to the client')
      const body = await res.json()
      assert(body.error === 'nope')
      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { endpoint: string }) => item.endpoint === 'chat/completions')
      assert(request.state === 'failed')
      assert(typeof request.error === 'string' && request.error.includes('nope'))
    })
  } finally {
    await upstream.close()
  }
})

test('an unreachable upstream answers 502 upstream_unreachable', async () => {
  const dead = await (async () => {
    const server = serve(() => new Response('ok'))
    await server.close()
    return server.url
  })()
  await withProxy(async ({ fetchProxy, setConfig }) => {
    await setConfig({ providers: [provider(dead)], agents: {} })
    const res = await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'gpt-x' }) })
    assert(res.status === 502)
    assert((await res.json()).error.code === 'upstream_unreachable')
  })
})

test('cancelling a queued request answers the waiting client 409', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url, { parallel: false, maxParallel: 1 })], agents: {} })
      const gate = deferred<void>()
      upstream.set('block-1', { gate: gate.promise, json: { ok: true } })

      const first = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'block-1' }) })
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        return snap.requests.some((item: { state: string }) => item.state === 'running' || item.state === 'streaming')
      })

      const secondPromise = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm' }) })
      let queuedId = ''
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const queued = snap.requests.find((item: { state: string }) => item.state === 'queued')
        if (queued) queuedId = queued.id
        return Boolean(queued)
      })

      const cancel = await fetchProxy(`/requests/${queuedId}/cancel`, { method: 'POST' })
      assert(cancel.status === 200)

      const second = await secondPromise
      assert(second.status === 409, `expected 409, got ${second.status}`)
      assert((await second.json()).error.code === 'cancelled')

      gate.resolve()
      await first
    })
  } finally {
    await upstream.close()
  }
})

test('cancelling a streaming request sends the SSE cancel frame and the upstream sees the abort', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const upstreamCancelled = deferred<void>()
      upstream.set('stream-cancel', {
        sse: ['data: {"choices":[{"delta":{"content":"a"}}]}\n\n', 'data: {"choices":[{"delta":{"content":"b"}}]}\n\n', 'data: {"choices":[{"delta":{"content":"c"}}]}\n\n'],
        onUpstreamCancel: () => upstreamCancelled.resolve(),
      })

      const res = await fetchProxy('/p/openai/v1/chat/completions', {
        method: 'POST',
        body: JSON.stringify({ model: 'm', stream: true, marker: 'stream-cancel' }),
      })
      assert(res.status === 200)
      const reader = res.body!.getReader()
      const first = await reader.read()
      assert(!first.done, 'got the first chunk before cancelling')

      let requestId = ''
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const request = snap.requests.find((item: { state: string }) => item.state === 'streaming')
        if (request) requestId = request.id
        return Boolean(request)
      })

      const cancel = await fetchProxy(`/requests/${requestId}/cancel`, { method: 'POST' })
      assert(cancel.status === 200)

      let all = new TextDecoder().decode(first.value)
      while (true) {
        const next = await reader.read()
        if (next.done) break
        all += new TextDecoder().decode(next.value)
      }
      assert(all.includes('"code":"cancelled"'), `expected the cancel frame in the stream, got: ${all}`)

      await upstreamCancelled.promise

      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { id: string }) => item.id === requestId)
      assert(request.state === 'cancelled', `expected cancelled, got ${request.state}`)
    })
  } finally {
    await upstream.close()
  }
})

test('a client disconnect while queued cancels the request with its own message', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url, { parallel: false, maxParallel: 1 })], agents: {} })
      const gate = deferred<void>()
      upstream.set('hold-1', { gate: gate.promise })
      const busy = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'hold-1' }) })
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        return snap.requests.some((item: { state: string }) => item.state === 'running')
      })

      const controller = new AbortController()
      const disconnecting = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm' }), signal: controller.signal }).catch(() => null)
      let queuedId = ''
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const queued = snap.requests.find((item: { state: string }) => item.state === 'queued')
        if (queued) queuedId = queued.id
        return Boolean(queued)
      })
      controller.abort()
      await disconnecting

      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const request = snap.requests.find((item: { id: string }) => item.id === queuedId)
        return request?.state === 'cancelled'
      })
      const snapshot = await (await fetchProxy('/queue')).json()
      const request = snapshot.requests.find((item: { id: string }) => item.id === queuedId)
      assert(request.error === 'The app stopped waiting', `got: ${request.error}`)

      gate.resolve()
      await busy
    })
  } finally {
    await upstream.close()
  }
})

test('a client disconnect while streaming aborts the upstream fetch', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const upstreamCancelled = deferred<void>()
      const longStream = Array.from({ length: 50 }, (_, index) => `data: {"choices":[{"delta":{"content":"${index}"}}]}\n\n`)
      upstream.set('disconnect-1', { sse: longStream, onUpstreamCancel: () => upstreamCancelled.resolve() })

      const controller = new AbortController()
      const res = await fetchProxy('/p/openai/v1/chat/completions', {
        method: 'POST',
        body: JSON.stringify({ model: 'm', stream: true, marker: 'disconnect-1' }),
        signal: controller.signal,
      })
      const reader = res.body!.getReader()
      await reader.read()
      controller.abort()

      await upstreamCancelled.promise

      let requestId = ''
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const request = snap.requests.find((item: { model: string; state: string }) => item.model === 'm' && (item.state === 'cancelled'))
        if (request) requestId = request.id
        return Boolean(request)
      })
      assert(requestId.length > 0)
    })
  } finally {
    await upstream.close()
  }
})

test('queue/flush drops queued requests with 503 dropped', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url, { parallel: false, maxParallel: 1 })], agents: {} })
      const gate = deferred<void>()
      upstream.set('hold-flush', { gate: gate.promise })
      const busy = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'hold-flush' }) })
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        return snap.requests.some((item: { state: string }) => item.state === 'running')
      })

      const queuedPromise = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm' }) })
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        return snap.requests.some((item: { state: string }) => item.state === 'queued')
      })

      const flush = await (await fetchProxy('/queue/flush', { method: 'POST', body: JSON.stringify({ provider: 'openai' }) })).json()
      assert(flush.dropped === 1)

      const queued = await queuedPromise
      assert(queued.status === 503)
      assert((await queued.json()).error.code === 'dropped')

      gate.resolve()
      await busy
    })
  } finally {
    await upstream.close()
  }
})

test('DELETE /requests on an active request answers 409, and succeeds once finished', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const gate = deferred<void>()
      upstream.set('del-1', { gate: gate.promise })
      const inFlight = fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'del-1' }) })
      let requestId = ''
      await waitFor(async () => {
        const snap = await (await fetchProxy('/queue')).json()
        const request = snap.requests.find((item: { state: string }) => item.state === 'running')
        if (request) requestId = request.id
        return Boolean(request)
      })
      const whileActive = await fetchProxy(`/requests/${requestId}`, { method: 'DELETE' })
      assert(whileActive.status === 409)

      gate.resolve()
      await inFlight
      const afterDone = await fetchProxy(`/requests/${requestId}`, { method: 'DELETE' })
      assert(afterDone.status === 200)
    })
  } finally {
    await upstream.close()
  }
})

test('GET /queue/events delivers a snapshot event immediately, then another after a change', async () => {
  const upstream = fakeUpstream()
  try {
    await withProxy(async ({ fetchProxy, setConfig, token, baseUrl }) => {
      await setConfig({ providers: [provider(upstream.url)], agents: {} })
      const res = await fetch(`${baseUrl}/queue/events`, { headers: { authorization: `Bearer ${token}` } })
      assert(res.status === 200)
      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      async function nextEvent(): Promise<string> {
        while (!buffer.includes('\n\n')) {
          const { value, done } = await reader.read()
          if (done) throw new Error('stream ended early')
          buffer += decoder.decode(value, { stream: true })
        }
        const index = buffer.indexOf('\n\n')
        const event = buffer.slice(0, index)
        buffer = buffer.slice(index + 2)
        return event
      }

      const first = await nextEvent()
      assert(first.includes('event: snapshot'), `expected a snapshot event, got: ${first}`)

      upstream.set('event-1', { json: { ok: true } })
      await fetchProxy('/p/openai/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'm', marker: 'event-1' }) })

      let sawChange = false
      for (let i = 0; i < 10 && !sawChange; i++) {
        const event = await nextEvent()
        if (event.includes('event: snapshot') && event.includes('"model":"m"')) sawChange = true
      }
      assert(sawChange, 'expected a follow-up snapshot event after the request completed')
      await reader.cancel()
    })
  } finally {
    await upstream.close()
  }
})
