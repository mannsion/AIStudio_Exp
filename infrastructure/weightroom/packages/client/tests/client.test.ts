import { test } from 'bun:test'
import { assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { createClient } from '../src/client.ts'
import { WeightroomError } from '../src/errors.ts'

function fakeFetch(handler: (url: string, init?: RequestInit) => Response | Promise<Response>): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => handler(String(input), init)) as typeof fetch
}

test('createClient builds GET requests with a query string', async () => {
  let seenUrl = ''
  const client = createClient({
    baseUrl: 'http://127.0.0.1:8793',
    fetch: fakeFetch((url) => {
      seenUrl = url
      return new Response(JSON.stringify({ hits: [], next: null }), { status: 200 })
    }),
  })
  await client.search({ source: 'civitai', q: 'ink wash', types: ['LORA', 'LoCon'] })
  assertEquals(seenUrl, 'http://127.0.0.1:8793/api/search?source=civitai&q=ink+wash&types=LORA&types=LoCon')
})

test('createClient sends a Bearer token when given one', async () => {
  let seenAuth: string | null = null
  const client = createClient({
    baseUrl: 'http://127.0.0.1:8793',
    token: 'secret-token',
    fetch: fakeFetch((_url, init) => {
      seenAuth = (init?.headers as Record<string, string>)?.['authorization'] ?? null
      return new Response(JSON.stringify({ ok: true, version: '0', api: 1, home: '/', keys: { hf: false, civitai: false }, models: 0, jobs: { running: 0, queued: 0 } }), { status: 200 })
    }),
  })
  await client.health()
  assertEquals(seenAuth, 'Bearer secret-token')
})

test('createClient maps a JSON error body to a WeightroomError', async () => {
  const client = createClient({
    baseUrl: 'http://127.0.0.1:8793',
    fetch: fakeFetch(() =>
      new Response(JSON.stringify({ error: { code: 'not_found', message: 'No such job' } }), { status: 404 })
    ),
  })
  const error = await assertRejects(() => client.job('missing'), WeightroomError)
  assertEquals(error.code, 'not_found')
  assertEquals(error.status, 404)
  assertEquals(error.message, 'No such job')
})

test('createClient falls back to the status text when the error body is not JSON', async () => {
  const client = createClient({
    baseUrl: 'http://127.0.0.1:8793',
    fetch: fakeFetch(() => new Response('upstream exploded', { status: 502, statusText: 'Bad Gateway' })),
  })
  const error = await assertRejects(() => client.targets(), WeightroomError)
  assertEquals(error.status, 502)
  assertEquals(error.code, 'http_502')
})

test('createClient issues PATCH/DELETE with bodies and query flags', async () => {
  const seen: { method?: string; url: string; body?: string }[] = []
  const client = createClient({
    baseUrl: '',
    fetch: fakeFetch((url, init) => {
      seen.push({ method: init?.method, url, body: init?.body as string | undefined })
      return new Response(JSON.stringify({ ok: true }), { status: 200 })
    }),
  })
  await client.removeModel('01J', { files: true })
  assertEquals(seen[0], { method: 'DELETE', url: 'api/models/01J?files=true', body: undefined })
})

test('createClient posts ensure manifests and reads the per-item states back', async () => {
  const seen: { method?: string; url: string; body?: string }[] = []
  const client = createClient({
    baseUrl: '',
    fetch: fakeFetch((url, init) => {
      seen.push({ method: init?.method, url, body: init?.body as string | undefined })
      return new Response(
        JSON.stringify({ items: [{ ref: 'hf:x/y', link: { view: 'comfyui', folder: 'vae', name: 'y.safetensors' }, state: 'queued', jobId: 'j1' }] }),
        { status: 200 },
      )
    }),
  })
  const result = await client.ensure({ models: [{ ref: 'hf:x/y', link: { view: 'comfyui', folder: 'vae', name: 'y.safetensors' } }] })
  assertEquals(seen[0].method, 'POST')
  assertEquals(seen[0].url, 'api/ensure')
  assertEquals(JSON.parse(seen[0].body!).models[0].ref, 'hf:x/y')
  assertEquals(result.items[0].state, 'queued')
  assertEquals(result.items[0].jobId, 'j1')
})

test('createClient.setViewMode issues a PUT with the mode body', async () => {
  const seen: { method?: string; url: string; body?: string }[] = []
  const client = createClient({
    baseUrl: '',
    fetch: fakeFetch((url, init) => {
      seen.push({ method: init?.method, url, body: init?.body as string | undefined })
      return new Response(JSON.stringify([{ view: 'comfyui', created: 0, removed: 0, unchanged: 3, errors: [] }]), { status: 200 })
    }),
  })
  const results = await client.setViewMode('comfyui', 'hardlink')
  assertEquals(seen[0], { method: 'PUT', url: 'api/views/comfyui', body: JSON.stringify({ mode: 'hardlink' }) })
  assertEquals(results[0].view, 'comfyui')
})

test('the default fetch is called unbound from the client, as browsers require', async () => {
  const original = globalThis.fetch
  globalThis.fetch = function (this: unknown) {
    if (this !== globalThis && this !== undefined) throw new TypeError('Illegal invocation')
    return Promise.resolve(new Response(JSON.stringify({ hits: [], next: null }), { status: 200 }))
  } as typeof fetch
  try {
    assertEquals(await createClient().search({ source: 'civitai' }), { hits: [], next: null })
  } finally {
    globalThis.fetch = original
  }
})
