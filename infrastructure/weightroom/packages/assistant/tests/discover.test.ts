import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createLimitsResolver, DEFAULT_LIMITS, discoverModelLimits, loadAssistantLimits } from '../mod.ts'
import { startServer } from './test-fixtures.ts'

function modelsServer(data: unknown[], seen: { auth?: string | null; calls: number }) {
  return startServer((req) => {
    seen.calls++
    seen.auth = req.headers.get('authorization')
    return new URL(req.url).pathname === '/v1/models' ? Response.json({ data }) : new Response('no', { status: 404 })
  })
}

test('discoverModelLimits: reads the context window and answer limit of the configured model with the bearer key', async () => {
  const seen = { calls: 0, auth: null as string | null | undefined }
  const server = modelsServer([{ id: 'other', context_length: 4096 }, { id: 'qwen', meta: { n_ctx: 262144 }, max_output_tokens: 32768 }], seen)
  try {
    const found = await discoverModelLimits({ baseUrl: `${server.origin}/v1`, model: 'qwen', apiKey: 'sk-secret' })
    assertEquals(found, { contextTokens: 262144, answerTokens: 32768 })
    assertEquals(seen.auth, 'Bearer sk-secret')
  } finally {
    await server.close()
  }
})

test('discoverModelLimits: a single listed model answers for any name; several without a match give nothing', async () => {
  const one = modelsServer([{ id: 'whatever', max_model_len: 131072 }], { calls: 0 })
  const many = modelsServer([{ id: 'a', context_window: 1 }, { id: 'b', context_window: 2 }], { calls: 0 })
  try {
    assertEquals(await discoverModelLimits({ baseUrl: `${one.origin}/v1`, model: 'qwen', apiKey: 'k' }), { contextTokens: 131072, answerTokens: undefined })
    assertEquals(await discoverModelLimits({ baseUrl: `${many.origin}/v1`, model: 'qwen', apiKey: 'k' }), {})
  } finally {
    await one.close()
    await many.close()
  }
})

test('loadAssistantLimits: an explicit setting beats the discovered value, which beats the default; a huge reported output is clamped', () => {
  assertEquals(loadAssistantLimits({}, { contextTokens: 262144, answerTokens: 16384 }).contextTokens, 262144)
  assertEquals(loadAssistantLimits({ contextTokens: 65536 }, { contextTokens: 262144 }).contextTokens, 65536)
  assertEquals(loadAssistantLimits({}, null).contextTokens, DEFAULT_LIMITS.contextTokens)
  assertEquals(loadAssistantLimits({}, { contextTokens: 8192, answerTokens: 8192 }).answerTokens, 4096)
  assertEquals(loadAssistantLimits({ answerTokens: 1000 }, { contextTokens: 262144, answerTokens: 16384 }).answerTokens, 1000)
})

test('createLimitsResolver: discovers once and caches; a failure falls back, logs once and asks again next time', async () => {
  const seen = { calls: 0, auth: null as string | null | undefined }
  let up = false
  const server = startServer((req) => {
    seen.calls++
    return up ? Response.json({ data: [{ id: 'qwen', context_length: 262144 }] }) : new Response('down', { status: 503 })
  })
  const logs: string[] = []
  try {
    const resolver = createLimitsResolver({ config: { baseUrl: `${server.origin}/v1`, model: 'qwen', apiKey: 'k' }, bounds: {}, log: (m) => logs.push(m) })
    assertEquals((await resolver.resolve()).contextTokens, DEFAULT_LIMITS.contextTokens)
    assertEquals((await resolver.resolve()).contextTokens, DEFAULT_LIMITS.contextTokens)
    assertEquals(logs.length, 1)
    up = true
    assertEquals((await resolver.resolve()).contextTokens, 262144)
    const calls = seen.calls
    await resolver.resolve()
    assertEquals(seen.calls, calls)
  } finally {
    await server.close()
  }
})
