import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { ProviderStreams } from '@earendil-works/pi-ai'
import { googleStreams } from '../server/agents/loop.ts'
import { PROVIDER_APIS } from '../server/config.ts'
import { createServer } from '../server/main.ts'
import { createBuiltinPlugins } from '../server/plugins/builtins.ts'
import { resolveProviderPlugin } from '../server/providers/index.ts'
import { buildUpstreamHeaders } from '../server/relay.ts'
import { assert, assertEquals, runtimeConfig, serve } from './test-helpers.ts'

const GOOGLE = { id: 'google', label: 'Google Gemini', baseUrl: 'https://gemini.test/v1beta', api: 'google-generative-ai' as const, apiKey: 'gemini-key', parallel: true, maxParallel: 4, enabled: true }

test('a google provider is served by the google plugin, by its id or by its api', () => {
  assert(PROVIDER_APIS.includes('google-generative-ai'), 'health lists the api')
  const { host } = createBuiltinPlugins()
  const plugin = resolveProviderPlugin(GOOGLE, host)
  assertEquals([plugin.id, plugin.capabilities.auth, plugin.capabilities.dialect], ['google', 'x-goog-api-key', 'google-generative-ai'])
  assertEquals(resolveProviderPlugin({ ...GOOGLE, id: 'gemini' }, host).id, 'google')
})

test('a Gemini call relays to models/<id>:streamGenerateContent with the provider key, names its model and counts usageMetadata', async () => {
  const frames = [
    { candidates: [{ content: { role: 'model', parts: [{ text: 'Hel' }] } }], usageMetadata: { promptTokenCount: 12 } },
    { candidates: [{ content: { role: 'model', parts: [{ text: 'lo' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 12, candidatesTokenCount: 3, thoughtsTokenCount: 40, totalTokenCount: 55 } },
  ].map((frame) => `data: ${JSON.stringify(frame)}\r\n\r\n`).join('')
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-google-relay-test-'))
  let self = ''
  const { token, handler } = await createServer(dir, () => self)
  const http = serve(handler)
  self = http.url
  let seen: { path: string; key: string | null; token: boolean } | null = null
  const upstream = serve(async (request) => {
    const url = new URL(request.url)
    seen = { path: url.pathname + url.search, key: request.headers.get('x-goog-api-key'), token: [...request.headers.values()].some((value) => value.includes(token)) }
    await request.text()
    return new Response(frames, { headers: { 'content-type': 'text/event-stream' } })
  })
  try {
    const put = await fetch(`${http.url}/config`, { method: 'PUT', headers: { authorization: `Bearer ${token}` }, body: JSON.stringify({ ...runtimeConfig(), revision: 'rev-1', browser: null, providers: [{ ...GOOGLE, baseUrl: `${upstream.url}/v1beta` }], agents: {} }) })
    assert(put.ok, await put.text())
    // what pi-ai's Google client sends: a placeholder key, the proxy token in its own header
    const response = await fetch(`${http.url}/p/google/v1/models/gemini-3.8-flash:streamGenerateContent?alt=sse`, {
      method: 'POST', headers: { 'x-aistudio-proxy-token': token, 'x-goog-api-key': 'relay', 'content-type': 'application/json' },
      body: JSON.stringify({ contents: [{ role: 'user', parts: [{ text: 'Hi' }] }] }),
    })
    assertEquals(await response.text(), frames)
    assertEquals(seen, { path: '/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse', key: 'gemini-key', token: false })
    const snapshot = await (await fetch(`${http.url}/queue`, { headers: { authorization: `Bearer ${token}` } })).json()
    const request = snapshot.requests.find((item: { provider: string }) => item.provider === 'google')
    assertEquals([request.model, request.stream, request.usage], ['gemini-3.8-flash', true, { input: 12, output: 43 }])
  } finally {
    await upstream.close()
    await http.close()
    await rm(dir, { recursive: true, force: true })
  }
})

test('a client credential header never reaches the provider, with or without a provider key', () => {
  const sent = new Headers({ 'x-goog-api-key': 'conductor-token', 'x-api-key': 'conductor-token', 'xi-api-key': 'conductor-token', authorization: 'Bearer conductor-token', 'content-type': 'application/json' })
  for (const auth of ['bearer', 'x-api-key', 'elevenlabs-key', 'x-goog-api-key', 'none'] as const) {
    const headers = buildUpstreamHeaders(sent, null, auth)
    assert(![...headers.values()].some((value) => value.includes('conductor-token')), `${auth} forwarded a client credential`)
    assertEquals(headers.get('content-type'), 'application/json')
  }
  assertEquals(buildUpstreamHeaders(sent, 'k', 'x-goog-api-key').get('x-goog-api-key'), 'k')
})

test('googleStreams sends no answer limit when none is known, after the turn\'s own payload change, and keeps a known one', async () => {
  const payloads: unknown[] = []
  const payload = () => ({ model: 'gemini-3.8-flash', contents: [], config: { maxOutputTokens: 0, temperature: 1 } })
  const fake = {
    stream: () => { throw new Error('unused') },
    streamSimple: (model: unknown, _context: unknown, options?: { onPayload?: (payload: unknown, model: unknown) => unknown }) => {
      payloads.push(options?.onPayload ? options.onPayload(payload(), model) : payload())
      return null as never
    },
  } as unknown as ProviderStreams
  const streams = googleStreams(fake)
  const model = (maxTokens: number) => ({ id: 'gemini-3.8-flash', maxTokens }) as never
  streams.streamSimple(model(0), {} as never, { onPayload: (sent) => ({ ...(sent as object), extra: true }) })
  streams.streamSimple(model(65536), {} as never, {})
  assertEquals(await payloads[0], { model: 'gemini-3.8-flash', contents: [], config: { temperature: 1 }, extra: true })
  assertEquals(payloads[1], payload())
})
