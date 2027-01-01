import { test } from 'bun:test'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { createBuiltinPlugins } from '../server/plugins/builtins.ts'
import { resolveProviderPlugin } from '../server/providers/index.ts'
import { buildUpstreamHeaders, buildUpstreamUrl, forwardQueued, requestBody } from '../server/relay.ts'
import { assert, assertEquals, runtimeConfig } from './test-helpers.ts'

test('a systemone provider relays POST systemone with the bearer key, the body untouched, and counts usage', async () => {
  const { host } = createBuiltinPlugins()
  const runtime = runtimeConfig()
  const provider = { id: 'typesafe', label: 'TypeSafe (Jev)', baseUrl: 'https://api.typesafe.test/v1', api: 'systemone' as const, apiKey: 'jev-key', parallel: true, maxParallel: 8, enabled: true }
  const config = createConfigStore()
  config.set({ ...runtime, revision: 'test', providers: [provider], agents: {}, browser: null })
  const plugin = resolveProviderPlugin(provider, host)
  assertEquals([plugin.id, plugin.capabilities.auth], ['systemone', 'bearer'])

  const queue = createQueue({ config })
  const { record, signal } = queue.create({ provider: 'typesafe', sessionId: null, endpoint: 'systemone', model: 'jev-1', stream: false, origin: { kind: 'app' }, source: { kind: 'judge', label: 'Character check' } })
  assertEquals(queue.get(record.id)?.source, { kind: 'judge', label: 'Character check' })
  const body = JSON.stringify({ model: 'jev-1', state: 'A woman holds an umbrella.', questions: { umbrella: { type: 'noul', instructions: 'Is it open?' } } })
  let seen: { url: string; headers: Headers; body: unknown } | null = null
  const reply = JSON.stringify({ model: 'jev-1', answers: { umbrella: { type: 'noul', noul: 0.9 } }, usage: { input_tokens: 12, output_tokens: 3 } })
  const response = await forwardQueued({
    queue, id: record.id, signal, method: 'POST', body, policy: runtime.policy.relay,
    url: buildUpstreamUrl(provider.baseUrl, 'systemone', ''),
    headers: buildUpstreamHeaders(new Headers({ authorization: 'Bearer app', 'content-type': 'application/json', 'x-aistudio-source-label': 'x' }), provider.apiKey, plugin.capabilities.auth),
    fetchImpl: (url, init) => { seen = { url: String(url), headers: new Headers(init?.headers), body: init?.body }; return Promise.resolve(new Response(reply, { headers: { 'content-type': 'application/json' } })) },
  })
  assertEquals(await response.text(), reply)
  assert(seen !== null)
  const upstream = seen as { url: string; headers: Headers; body: unknown }
  assertEquals(upstream.url, 'https://api.typesafe.test/v1/systemone')
  assertEquals(upstream.headers.get('authorization'), 'Bearer jev-key')
  assert(!upstream.headers.has('x-aistudio-source-label'))
  assertEquals(upstream.body, body)
  assertEquals(queue.get(record.id)?.usage, { input: 12, output: 3 })
})

test('a System One request with pictures passes as its exact multipart bytes, with its content type and the images header', async () => {
  const { host } = createBuiltinPlugins()
  const runtime = runtimeConfig()
  const provider = { id: 'typesafe', label: 'TypeSafe (Jev)', baseUrl: 'https://api.typesafe.test/v1', api: 'systemone' as const, apiKey: 'jev-key', parallel: true, maxParallel: 8, enabled: true }
  const config = createConfigStore()
  config.set({ ...runtime, revision: 'test', providers: [provider], agents: {}, browser: null })
  const plugin = resolveProviderPlugin(provider, host)
  const queue = createQueue({ config })
  const { record, signal } = queue.create({ provider: 'typesafe', sessionId: null, endpoint: 'systemone', model: 'jev-1.14.0', stream: false, origin: { kind: 'app' }, source: { kind: 'judge', label: 'Box' } })
  const encoder = new TextEncoder()
  // binary that is not valid UTF-8 must arrive unchanged
  const picture = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0xff, 0xfe, 0x00, 0xc3])
  const head = encoder.encode('--b\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n{"model":"jev-1.14.0"}\r\n--b\r\nContent-Disposition: form-data; name="image-1"; filename="image-1.png"\r\nContent-Type: image/png\r\n\r\n')
  const tail = encoder.encode('\r\n--b--\r\n')
  const body = new Uint8Array(head.length + picture.length + tail.length)
  body.set(head); body.set(picture, head.length); body.set(tail, head.length + picture.length)
  let seen: { headers: Headers; body: unknown } | null = null
  const reply = JSON.stringify({ model: 'jev-1.14.0', answers: { where: { type: 'box', box: { top: 0.1, bottom: 0.9, left: 0.2, right: 0.4 }, confidence: 0.8 } }, usage: { input_tokens: 300, output_tokens: 20 } })
  const response = await forwardQueued({
    queue, id: record.id, signal, method: 'POST', body, policy: runtime.policy.relay,
    url: buildUpstreamUrl(provider.baseUrl, 'systemone', ''),
    headers: buildUpstreamHeaders(new Headers({ authorization: 'Bearer app', 'content-type': 'multipart/form-data; boundary=b', 'typesafe-danger-zone-images': 'true' }), provider.apiKey, plugin.capabilities.auth),
    fetchImpl: (_url, init) => { seen = { headers: new Headers(init?.headers), body: init?.body }; return Promise.resolve(new Response(reply, { headers: { 'content-type': 'application/json' } })) },
  })
  // usage is counted as the answer streams through, so the caller reads it
  assertEquals(await response.text(), reply)
  assert(seen !== null)
  const upstream = seen as { headers: Headers; body: unknown }
  assertEquals(upstream.headers.get('content-type'), 'multipart/form-data; boundary=b')
  assertEquals(upstream.headers.get('typesafe-danger-zone-images'), 'true')
  assertEquals(upstream.headers.get('authorization'), 'Bearer jev-key')
  assert(upstream.body instanceof Uint8Array)
  assertEquals([...upstream.body as Uint8Array], [...body])
  assertEquals(queue.get(record.id)?.usage, { input: 300, output: 20 })
})

test('a content-encoded body (the Codex client sends zstd) goes upstream as its exact bytes and still names its model and streaming', async () => {
  const zlib = await import('node:zlib')
  const json = JSON.stringify({ model: 'gpt-6.1-sol', stream: true, instructions: 'Ünïcödé — and more' })
  const compress = (zlib as unknown as { zstdCompressSync: (bytes: Uint8Array) => Uint8Array }).zstdCompressSync
  const zstd = new Uint8Array(compress(new TextEncoder().encode(json)))
  const sent = await requestBody(zstd, 'application/json', 'zstd')
  assert(sent.body instanceof Uint8Array)
  assertEquals([...sent.body as Uint8Array], [...zstd])
  assertEquals(JSON.parse(sent.json), JSON.parse(json))
  const gzip = new Uint8Array(zlib.gzipSync(new TextEncoder().encode(json)))
  assertEquals(JSON.parse((await requestBody(gzip, 'application/json', 'gzip')).json).model, 'gpt-6.1-sol')
  // an encoding nothing decodes still goes as it came, with no metadata
  const odd = await requestBody(zstd, 'application/json', 'x-unknown')
  assertEquals([[...odd.body as Uint8Array].length, odd.json], [zstd.length, ''])
  // plain JSON stays text
  assertEquals(await requestBody(new TextEncoder().encode(json), 'application/json', ''), { body: json, json })
  // and the upstream request keeps the encoding header
  assertEquals(buildUpstreamHeaders(new Headers({ 'content-type': 'application/json', 'content-encoding': 'zstd' }), 'token').get('content-encoding'), 'zstd')
})
