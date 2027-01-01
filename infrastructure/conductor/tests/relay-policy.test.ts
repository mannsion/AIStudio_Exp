import { test } from 'bun:test'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { forwardQueued } from '../server/relay.ts'
import { assert, assertEquals, runtimeConfig } from './test-helpers.ts'

function fixture() {
  const config = createConfigStore()
  const runtime = runtimeConfig()
  runtime.policy.relay.errorSnippetChars = 7
  runtime.policy.relay.jsonUsageChars = 64
  runtime.policy.relay.sseLineChars = 80
  config.set({ ...runtime, revision: 'test', providers: [{ id: 'p', label: 'P', baseUrl: 'https://fixture.test', api: 'openai-completions', apiKey: null, parallel: false, maxParallel: 1, enabled: true }], agents: {}, browser: null })
  const queue = createQueue({ config })
  const { record, signal } = queue.create({ provider: 'p', sessionId: null, endpoint: 'test', model: null, stream: true, origin: { kind: 'app' } })
  return { queue, id: record.id, signal, url: 'https://fixture.test/test', method: 'POST', headers: new Headers(), body: null, policy: runtime.policy.relay }
}

test('configured relay bounds do not truncate payloads and recover usage after oversized SSE lines', async () => {
  const input = fixture()
  const body = `data: ${'x'.repeat(200)}\n\ndata: {"usage":{"input_tokens":3,"output_tokens":4}}\n\n`
  const response = await forwardQueued({ ...input, fetchImpl: () => Promise.resolve(new Response(body, { headers: { 'content-type': 'text/event-stream' } })) })
  assertEquals(await response.text(), body)
  assertEquals(input.queue.get(input.id)?.usage, { input: 3, output: 4 })
})

test('configured JSON usage and error snippets stay bounded while responses pass through', async () => {
  const input = fixture()
  const body = JSON.stringify({ error: 'x'.repeat(100), usage: { input_tokens: 1, output_tokens: 2 } })
  const response = await forwardQueued({ ...input, fetchImpl: () => Promise.resolve(new Response(body, { status: 400 })) })
  assertEquals(await response.text(), body)
  assertEquals(input.queue.get(input.id)?.usage, null)
  assertEquals(input.queue.get(input.id)?.error, body.slice(0, 7))
})

test('configured upstream deadlines end stalled requests as failures', async () => {
  const input = fixture()
  input.policy.upstreamTimeoutMs = 5
  const response = await forwardQueued({ ...input, fetchImpl: (_url, options) => new Promise((_resolve, reject) => {
    options?.signal?.addEventListener('abort', () => reject(new Error('Fixture timeout')), { once: true })
  }) })
  assert(response.status === 502)
  assert(input.queue.get(input.id)?.state === 'failed')
})
