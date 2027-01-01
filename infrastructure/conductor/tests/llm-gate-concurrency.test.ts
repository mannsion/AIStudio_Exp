import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createConfigStore } from '../server/config.ts'
import { createServer } from '../server/main.ts'
import { createQueue } from '../server/queue.ts'
import { canonicalModelId, effectiveModelLimit, modelConcurrencyOf, parseModelsMetadata, parsePoolSize } from '../server/providers/model-meta.ts'
import type { ProviderConfig, ProxyConfig } from '../server/types.ts'
import { assert, assertEquals, deferred, runtimeConfig, serve, waitFor } from './test-helpers.ts'

function gateProvider(baseUrl = 'http://upstream.test/v1', overrides: Partial<ProviderConfig> = {}): ProviderConfig {
  return {
    id: 'llm-gate',
    label: 'LLM Gate',
    baseUrl,
    apiKey: 'gate-secret',
    api: 'openai-completions',
    parallel: true,
    maxParallel: 4,
    enabled: true,
    ...overrides,
  }
}

function makeQueue(providers: ProviderConfig[]) {
  const config = createConfigStore()
  config.set({ ...runtimeConfig(), revision: 'r1', providers, agents: {}, browser: null })
  return createQueue({ config })
}

test('model-meta parses per-model concurrency, llama-swap aliases, and x-llm-gate-pool-size', () => {
  assertEquals(modelConcurrencyOf({ id: 'a', meta: { llamaswap: { concurrencyLimit: 2 } } }), 2)
  assertEquals(modelConcurrencyOf({ id: 'b', meta: { llamaswap: { slots: 3 } } }), 3)
  assertEquals(modelConcurrencyOf({ id: 'c', meta: { llamaswap: { parallel: false } } }), 1)
  assertEquals(modelConcurrencyOf({ id: 'd', limits: { max_concurrent_requests: 5 } }), 5)
  assertEquals(modelConcurrencyOf({ id: 'e', capabilities: { n_parallel: 4 } }), 4)
  assertEquals(modelConcurrencyOf({ id: 'f', meta: { llamaswap: { concurrencyLimit: 0 } } }), undefined)

  const parsed = parseModelsMetadata(JSON.stringify({
    data: [
      { id: 'heavy-70b', meta: { llamaswap: { concurrencyLimit: 1, aliases: ['heavy', 'big'] } } },
      { id: 'fast-8b', meta: { llamaswap: { slots: 3 } }, aliases: ['fast'] },
      { id: 'no-limit' },
    ],
  }))
  assertEquals(parsed.concurrency.get('heavy-70b'), 1)
  assertEquals(parsed.concurrency.get('fast-8b'), 3)
  assertEquals(parsed.concurrency.has('no-limit'), false)
  assertEquals(canonicalModelId('heavy', parsed), 'heavy-70b')
  assertEquals(canonicalModelId('fast', parsed), 'fast-8b')
  assertEquals(canonicalModelId('unknown', parsed), 'unknown')

  assertEquals(parsePoolSize(new Headers({ 'x-llm-gate-pool-size': '3' })), 3)
  assertEquals(parsePoolSize(new Headers({ 'x-llm-gate-pool-size': '0' })), 0)
  assertEquals(parsePoolSize(new Headers({ 'x-llm-gate-pool-size': 'invalid' })), null)
  assertEquals(parsePoolSize(new Headers()), null)

  // Effective limit scales per-box concurrency by healthy pool size; undeclared models fall back to poolSize then fallback.
  const meta2 = { ...parsed, poolSize: 2 }
  assertEquals(effectiveModelLimit({ model: 'heavy', meta: meta2, fallback: 1 }), 2)
  assertEquals(effectiveModelLimit({ model: 'fast-8b', meta: meta2, fallback: 1 }), 6)
  assertEquals(effectiveModelLimit({ model: 'no-limit', meta: meta2, fallback: 1 }), 2)
  assertEquals(effectiveModelLimit({ model: 'heavy-70b', meta: { ...parsed, poolSize: 0 }, fallback: 1 }), 1)
  assertEquals(effectiveModelLimit({ model: 'no-limit', meta: { ...parsed, poolSize: null }, fallback: 1 }), 1)
})

test('llm-gate lane enforces per-model concurrency, merges aliases, avoids head-of-line blocking, and pumps when pool size grows', async () => {
  const queue = makeQueue([gateProvider()])
  queue.observeModels('llm-gate', JSON.stringify({
    data: [
      { id: 'deepseek-v4.1-flash-1214-unc', meta: { llamaswap: { concurrencyLimit: 1, aliases: ['ds'] } } },
      { id: 'fast-8b', meta: { llamaswap: { slots: 3 } } },
    ],
  }), new Headers({ 'x-llm-gate-pool-size': '1' }))

  // Model A (limit 1): first starts, second (using alias 'ds') queues behind it.
  const a1 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'deepseek-v4.1-flash-1214-unc', stream: false, origin: { kind: 'app' } })
  const a2 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'ds', stream: false, origin: { kind: 'app' } })
  assertEquals((await a1.wait).kind, 'run')
  assertEquals(a2.record.state, 'queued', 'alias shares slots with canonical model id')

  // Model B (limit 3): 3 concurrent requests start immediately without waiting on Model A.
  const b1 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'fast-8b', stream: false, origin: { kind: 'app' } })
  const b2 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'fast-8b', stream: false, origin: { kind: 'app' } })
  const b3 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'fast-8b', stream: false, origin: { kind: 'app' } })
  const b4 = queue.create({ provider: 'llm-gate', sessionId: null, endpoint: 'chat/completions', model: 'fast-8b', stream: false, origin: { kind: 'app' } })
  assertEquals((await b1.wait).kind, 'run')
  assertEquals((await b2.wait).kind, 'run')
  assertEquals((await b3.wait).kind, 'run')
  assertEquals(b4.record.state, 'queued', '4th request for fast-8b waits for a slot')

  // Snapshot reports modelConcurrency + poolSize.
  const snap1 = queue.snapshot().lanes.find((l) => l.provider === 'llm-gate')!
  assertEquals(snap1.modelConcurrency, true)
  assertEquals(snap1.poolSize, 1)
  assertEquals(snap1.running, 4)
  assertEquals(snap1.queued, 2)

  // When a second healthy backend joins (x-llm-gate-pool-size: 2), limits double and both queued requests admit immediately.
  queue.observeHeaders('llm-gate', new Headers({ 'x-llm-gate-pool-size': '2' }))
  assertEquals((await a2.wait).kind, 'run')
  assertEquals((await b4.wait).kind, 'run')
  const snap2 = queue.snapshot().lanes.find((l) => l.provider === 'llm-gate')!
  assertEquals(snap2.poolSize, 2)
  assertEquals(snap2.running, 6)
  assertEquals(snap2.queued, 0)

  for (const r of [a1, a2, b1, b2, b3, b4]) queue.finish(r.record.id, { state: 'done', status: 200, error: null })
})

test('Conductor handler warms llm-gate /models on cold start, enforces per-model limits over HTTP, observes headers, and resets metadata on baseUrl change', async () => {
  let poolSize = 1
  let modelsHits = 0
  let inFlightHeavy = 0
  let maxInFlightHeavy = 0
  let inFlightFast = 0
  const gateHeavy = deferred<void>()
  const heavyStarted = deferred<void>()
  const fastStarted = deferred<void>()

  const upstream = serve(async (request) => {
    const path = new URL(request.url).pathname
    const headers = { 'content-type': 'application/json', 'x-llm-gate-pool-size': String(poolSize) }
    if (request.method === 'GET' && path === '/v1/models') {
      modelsHits++
      return new Response(JSON.stringify({
        object: 'list',
        data: [
          { id: 'heavy-model', meta: { llamaswap: { concurrencyLimit: 1, aliases: ['hv'] } } },
          { id: 'fast-model', meta: { llamaswap: { concurrencyLimit: 2 } } },
        ],
      }), { status: 200, headers })
    }
    const body = await request.json() as { model?: string }
    if (body.model === 'heavy-model' || body.model === 'hv') {
      inFlightHeavy++
      maxInFlightHeavy = Math.max(maxInFlightHeavy, inFlightHeavy)
      heavyStarted.resolve()
      await gateHeavy.promise
      inFlightHeavy--
      return new Response(JSON.stringify({ id: 'ok', model: body.model }), { status: 200, headers })
    }
    inFlightFast++
    fastStarted.resolve()
    inFlightFast--
    return new Response(JSON.stringify({ id: 'fast-ok', model: body.model }), { status: 200, headers })
  })

  const dir = await mkdtemp(join(tmpdir(), 'aistudio-llmgate-handler-test-'))
  try {
    let self = ''
    const { token, handler } = await createServer(dir, () => self)
    const http = serve(handler)
    self = http.url
    try {
      const fetchProxy = (path: string, init: RequestInit = {}) =>
        fetch(`${http.url}${path}`, { ...init, headers: { authorization: `Bearer ${token}`, ...(init.headers ?? {}) } })
      const putConfig = (config: Omit<ProxyConfig, 'revision' | 'browser' | 'policy' | 'toolsets'> & { revision?: string }) =>
        fetchProxy('/config', { method: 'PUT', body: JSON.stringify({ ...runtimeConfig(), revision: config.revision ?? 'rev-1', browser: null, ...config }) })

      const cfgRes = await putConfig({ providers: [gateProvider(`${upstream.url}/v1`)], agents: {} })
      assertEquals(cfgRes.status, 200)
      await cfgRes.text()

      // Cold start POST: warms /v1/models automatically and enforces concurrencyLimit=1 on heavy-model (even with alias 'hv').
      const p1 = fetchProxy('/p/llm-gate/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'heavy-model', messages: [] }) })
      await heavyStarted.promise
      const p2 = fetchProxy('/p/llm-gate/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'hv', messages: [] }) })

      // Meanwhile a request for fast-model passes immediately without waiting on heavy-model.
      const pFast = await fetchProxy('/p/llm-gate/v1/chat/completions', { method: 'POST', body: JSON.stringify({ model: 'fast-model', messages: [] }) })
      assertEquals(pFast.status, 200)
      await pFast.json()
      await fastStarted.promise
      assertEquals(inFlightHeavy, 1, 'second heavy-model (alias) request stays queued behind the first')

      // Check live queue snapshot reports modelConcurrency and poolSize=1, with p2 queued.
      await waitFor(async () => {
        const state = await (await fetchProxy('/queue')).json()
        const lane = state.lanes.find((l: { provider: string }) => l.provider === 'llm-gate')
        return lane?.modelConcurrency === true && lane?.poolSize === 1 && lane?.queued === 1
      })

      // Update poolSize to 2 on upstream; GET /v1/models observes header passively and updates snapshot.
      poolSize = 2
      const modelsRes = await fetchProxy('/p/llm-gate/v1/models')
      assertEquals(modelsRes.status, 200)
      assertEquals(modelsRes.headers.get('x-llm-gate-pool-size'), '2')
      const modelsJson = await modelsRes.json()
      assertEquals(modelsJson.data.length, 2)

      // Release heavy gate so both heavy requests finish cleanly.
      gateHeavy.resolve()
      const [r1, r2] = await Promise.all([p1, p2])
      assertEquals(r1.status, 200)
      assertEquals(r2.status, 200)
      await Promise.all([r1.json(), r2.json()])
      assert(modelsHits >= 2, `expected cold-start warm + explicit GET /models (got ${modelsHits})`)
      assert(maxInFlightHeavy <= 2, `never exceeded live pool-scaled limit (got ${maxInFlightHeavy})`)

      // Changing baseUrl via PUT /config resets cached poolSize until next upstream response.
      const cfg2 = await putConfig({ revision: 'rev-2', providers: [gateProvider(`${upstream.url}/v1/`)], agents: {} })
      assertEquals(cfg2.status, 200)
      await cfg2.text()
      const stateAfterReset = await (await fetchProxy('/queue')).json()
      const laneAfterReset = stateAfterReset.lanes.find((l: { provider: string }) => l.provider === 'llm-gate')
      assertEquals(laneAfterReset.poolSize, null)
    } finally {
      gateHeavy.resolve()
      await http.close()
    }
  } finally {
    await upstream.close()
    await rm(dir, { recursive: true, force: true })
  }
})
