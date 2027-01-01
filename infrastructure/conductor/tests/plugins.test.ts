import { test } from 'bun:test'
import { createConfigStore, type ConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { createJobStore } from '../server/jobs/store.ts'
import { createPluginHost } from '../server/plugins/host.ts'
import { createBuiltinPlugins } from '../server/plugins/builtins.ts'
import { createLaneRegistry } from '../server/plugins/lanes.ts'
import { createHeadroomMiddleware } from '../server/plugins/middleware/headroom.ts'
import { parseRetryAfter, retryDecision } from '../server/plugins/middleware/retry.ts'
import { deriveLaneSettings, laneIdFor, resolveProviderPlugin } from '../server/providers/index.ts'
import { buildUpstreamHeaders, forwardQueued } from '../server/relay.ts'
import { PLUGIN_CONTRACT_VERSION, type LaneInfo, type LaneOutcome, type ProviderPlugin } from '../contracts/plugins.ts'
import type { ProviderConfig } from '../server/types.ts'
import { assert, assertEquals, rejects, runtimeConfig, serve, waitFor } from './test-helpers.ts'

/**
 * Plugin host, lane derivation and middleware: registration/validation, lanes
 * derived from plugins plus pushed provider config, 429 backoff, the adaptive
 * headroom limiter, accounting.
 */

function provider(overrides: Partial<ProviderConfig> = {}): ProviderConfig {
  return { id: 'p', label: 'P', baseUrl: 'http://upstream.test/v1', apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true, ...overrides }
}

function configStore(providers: ProviderConfig[]): ConfigStore {
  const store = createConfigStore()
  store.set({ ...runtimeConfig(), revision: 'r1', providers, agents: {}, browser: null })
  return store
}

function clock(start = 1_000_000) {
  let now = start
  return { now: () => now, advance: (ms: number) => (now += ms) }
}

/** Collects scheduled lane timers so tests fire them by hand (no real timers leak). */
function manualSchedule() {
  const timers: { callback: () => void; ms: number }[] = []
  return {
    schedule: (callback: () => void, ms: number) => { const entry = { callback, ms }; timers.push(entry); return () => { const i = timers.indexOf(entry); if (i >= 0) timers.splice(i, 1) } },
    timers,
    fire() { for (const entry of timers.splice(0)) entry.callback() },
  }
}

const OK: LaneOutcome = { kind: 'request', provider: 'p', workspaceId: null, final: true, ok: true, status: 200, retryAfterMs: null, latencyMs: 100, usage: null, costUsd: null }

test('plugin host validates manifests and runs lifecycle', async () => {
  const host = createPluginHost()
  const events: string[] = []
  const plugin: ProviderPlugin = {
    contractVersion: PLUGIN_CONTRACT_VERSION, id: 'demo', version: '1.0.0', kind: 'provider',
    capabilities: { dialect: 'openai-completions', auth: 'bearer', signIn: false, local: false },
    init: () => { events.push('init') }, dispose: () => { events.push('dispose') },
  }
  await host.register(plugin)
  assert(host.provider('demo') === plugin)
  await host.register({ ...plugin })
  assertEquals(events, ['init', 'dispose', 'init'])
  await rejects(() => host.register({ ...plugin, id: 'v2', contractVersion: 99 }), 'contract version')
  await rejects(() => host.register({ ...plugin, id: 'Bad Id' }), 'must match')
  await rejects(() => host.register({ ...plugin, id: 'engine', capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane: 'comfyui' } }), 'executor')
  await rejects(() => host.register({ ...plugin, id: 'remote-engine', capabilities: { dialect: null, auth: 'none', signIn: false, local: false, jobLane: 'comfyui' }, engine: { execute: () => Promise.resolve({ bytes: new Uint8Array() }) } }), 'not a local engine')
  await rejects(() => host.register({ ...plugin, id: 'agent', kind: 'agent' } as unknown as ProviderPlugin), 'toolsets')
  const tool = { name: 'look_up', parameters: { type: 'object' }, run: () => Promise.resolve('ok') }
  await host.register({ contractVersion: PLUGIN_CONTRACT_VERSION, id: 'agent-tools', version: '1', kind: 'agent', capabilities: { toolsets: [{ id: 'lookup', tools: [tool] }] } })
  assert(host.agentToolset('lookup')?.tools[0].name === 'look_up' && host.agents().length === 1)
  await rejects(() => host.register({ contractVersion: PLUGIN_CONTRACT_VERSION, id: 'dupe', version: '1', kind: 'agent', capabilities: { toolsets: [{ id: 'x', tools: [tool, tool] }] } }), 'duplicate')
  await rejects(() => host.register({ ...plugin, id: 'broken', init: () => { throw new Error('boom') } }), 'failed to initialize')
  assert(!host.get('broken'))
  await host.disposeAll()
  assertEquals(host.list().length, 0)
})

test('built-ins register providers for every dialect plus the engine and middleware', () => {
  const { host } = createBuiltinPlugins()
  for (const id of ['openai-compatible', 'llm-gate', 'openai-responses', 'openai-codex', 'xai', 'anthropic', 'google', 'comfyui']) assert(host.provider(id), `missing ${id}`)
  const gate = host.provider('llm-gate')!
  assertEquals(gate.capabilities.dialect, 'openai-completions')
  assertEquals(gate.capabilities.auth, 'bearer')
  assertEquals(gate.capabilities.fixedSlots, true)
  assertEquals(gate.capabilities.modelConcurrency, true)
  assertEquals(gate.capabilities.local, false)
  assert(!gate.capabilities.oneModel, 'llm-gate pools multiple llama-swap backends')
  assertEquals(host.middleware().map((plugin) => plugin.id), ['backoff', 'headroom', 'retry', 'accounting'])
  assert(host.provider('openai-codex')!.capabilities.signIn && host.provider('xai')!.capabilities.signIn)
})

test('lanes derive from the provider plugin and pushed config', async () => {
  const { host } = createBuiltinPlugins()
  const cloud = provider({ id: 'openai', parallel: true, maxParallel: 4 })
  const cloudPlugin = resolveProviderPlugin(cloud, host)
  assertEquals(cloudPlugin.id, 'openai-compatible')
  assertEquals(laneIdFor(cloud, cloudPlugin), 'provider:openai')
  assertEquals(deriveLaneSettings(cloud, cloudPlugin), { capacity: 4, adaptive: true, local: false })
  const llmGate = provider({ id: 'llm-gate', parallel: true, maxParallel: 4 })
  const llmGatePlugin = resolveProviderPlugin(llmGate, host)
  assertEquals(llmGatePlugin.id, 'llm-gate')
  assertEquals(laneIdFor(llmGate, llmGatePlugin), 'provider:llm-gate')
  assertEquals(deriveLaneSettings(llmGate, llmGatePlugin), { capacity: 4, adaptive: false, local: false, modelConcurrency: true })
  // a local engine's lane is its job lane, capacity 1 whatever is pushed (ComfyUI relays nothing, so it is taken directly)
  const engine = provider({ id: 'comfyui', parallel: true, maxParallel: 8 })
  const enginePlugin = host.provider('comfyui')!
  assertEquals(laneIdFor(engine, enginePlugin), 'engine:comfyui')
  assertEquals(deriveLaneSettings(engine, enginePlugin).capacity, 1, 'local engines are capacity 1 whatever is pushed')
  assertEquals(resolveProviderPlugin(engine, host).id, 'openai-compatible', 'an engine without a dialect never serves relayed requests')
  // a custom provider resolves by its configured API dialect (OpenAI Chat Completions, Responses, or Anthropic Messages)
  const customOpenAi = provider({ id: 'custom-local', api: 'openai-completions', parallel: true, maxParallel: 2 })
  assertEquals(resolveProviderPlugin(customOpenAi, host).id, 'openai-compatible')
  const customAnthropic = provider({ id: 'custom-local-claude', api: 'anthropic-messages', parallel: true, maxParallel: 2 })
  assertEquals(resolveProviderPlugin(customAnthropic, host).id, 'anthropic')
  assertEquals(resolveProviderPlugin(customAnthropic, host).capabilities.auth, 'x-api-key')
  // a plugin declaring fixedSlots/oneModel/thinkingCapField gets a non-adaptive, one-model lane
  await host.register({
    contractVersion: PLUGIN_CONTRACT_VERSION, id: 'fixed-local', version: '1.0.0', kind: 'provider',
    capabilities: { dialect: 'openai-completions', auth: 'bearer', signIn: false, local: false, thinkingCapField: 'reasoning_budget_tokens', fixedSlots: true, oneModel: true },
  })
  const remote = provider({ id: 'fixed-local', parallel: false, maxParallel: 1 })
  const remotePlugin = resolveProviderPlugin(remote, host)
  assertEquals(remotePlugin.id, 'fixed-local')
  assertEquals(laneIdFor(remote, remotePlugin), 'provider:fixed-local')
  assertEquals(deriveLaneSettings(remote, remotePlugin), { capacity: 1, adaptive: false, local: false, oneModel: true })
  assertEquals(deriveLaneSettings(provider({ id: 'fixed-local', parallel: true, maxParallel: 2 }), remotePlugin), { capacity: 2, adaptive: false, local: false, oneModel: true }, 'fixed slots are never narrowed by latency')
  assertEquals([remotePlugin.capabilities.auth, remotePlugin.capabilities.thinkingCapField], ['bearer', 'reasoning_budget_tokens'])
  assertEquals(resolveProviderPlugin(provider({ id: 'chatgpt', api: 'openai-codex-responses' }), host).id, 'openai-codex')
  assertEquals(resolveProviderPlugin(provider({ id: 'claude', plugin: 'anthropic' }), host).capabilities.auth, 'x-api-key')
  const headers = buildUpstreamHeaders(new Headers({ authorization: 'Bearer app', 'x-aistudio-session': 's' }), 'k', 'x-api-key')
  assert(headers.get('x-api-key') === 'k' && !headers.has('authorization') && !headers.has('x-aistudio-session'))
  const keylessAnthropic = buildUpstreamHeaders(new Headers({ 'x-api-key': 'relay' }), null, 'x-api-key')
  assert(!keylessAnthropic.has('x-api-key'), 'a client placeholder x-api-key never leaks upstream when no key is configured')
  const xi = buildUpstreamHeaders(new Headers(), 'k', 'elevenlabs-key')
  assert(xi.get('xi-api-key') === 'k' && !xi.has('authorization'))
  const voices = resolveProviderPlugin(provider({ id: 'elevenlabs', api: 'elevenlabs' }), host)
  assertEquals([voices.id, voices.capabilities.dialect], ['elevenlabs', 'elevenlabs'])
})

test('a one-model lane runs requests side by side only for the same model; another model waits, and nothing passes it, until the lane is empty', () => {
  const { host } = createBuiltinPlugins()
  const registry = createLaneRegistry({ middleware: () => host.middleware(), schedule: manualSchedule().schedule })
  const lane = registry.ensure('provider:custom-local', () => ({ capacity: 2, adaptive: false, local: false, oneModel: true }))
  const started: string[] = []
  lane.enqueue('a', () => started.push('a'), 'qwen')
  lane.enqueue('b', () => started.push('b'), 'qwen')
  lane.enqueue('c', () => started.push('c'), 'other')
  lane.enqueue('d', () => started.push('d'), 'qwen')
  assertEquals(started, ['a', 'b'], 'two requests for the same model run at once')
  lane.settle('a', OK)
  assertEquals(started, ['a', 'b'], 'another model waits while the first still runs, and the same model behind it does not pass')
  lane.settle('b', OK)
  assertEquals(started, ['a', 'b', 'c'], 'the lane emptied: the other model loads')
  lane.enqueue('e', () => started.push('e'))
  assertEquals(started, ['a', 'b', 'c'], 'first come, first served: d is next')
  lane.settle('c', OK)
  assertEquals(started, ['a', 'b', 'c', 'd', 'e'], 'a request that names no model runs beside any')
  // a lane without the rule runs different models side by side
  const open = registry.ensure('provider:cloud', () => ({ capacity: 2, adaptive: false, local: false }))
  const both: string[] = []
  open.enqueue('x', () => both.push('x'), 'one')
  open.enqueue('y', () => both.push('y'), 'two')
  assertEquals(both, ['x', 'y'])
})

test('a 429 with Retry-After pauses the lane; the next request waits for the timer', async () => {
  const time = clock()
  const timers = manualSchedule()
  const queue = createQueue({ config: configStore([provider({ parallel: true, maxParallel: 2 })]), now: time.now, schedule: timers.schedule })
  const first = queue.create({ provider: 'p', sessionId: null, endpoint: 'chat/completions', model: null, stream: false, origin: { kind: 'app' } })
  assertEquals((await first.wait).kind, 'run')
  queue.finish(first.record.id, { state: 'failed', status: 429, error: 'slow down', retryAfterMs: 5_000 })
  const second = queue.create({ provider: 'p', sessionId: null, endpoint: 'chat/completions', model: null, stream: false, origin: { kind: 'app' } })
  assertEquals(second.record.state, 'queued')
  assertEquals(timers.timers[0]?.ms, 5_000)
  assert(queue.snapshot().lanes[0].heldMs === 5_000)
  time.advance(5_000)
  timers.fire()
  assertEquals((await second.wait).kind, 'run')
  assertEquals(queue.snapshot().usage.providers.p.throttled, 1)
})

test('429 without Retry-After backs off exponentially and resets on success', () => {
  const time = clock()
  const { host } = createBuiltinPlugins()
  const registry = createLaneRegistry({ middleware: () => host.middleware(), now: time.now, schedule: manualSchedule().schedule })
  const lane = registry.ensure('provider:p', () => ({ capacity: 1, adaptive: false, local: false }))
  lane.report({ ...OK, ok: false, status: 429, final: false })
  assertEquals(lane.view().heldMs, 1_000)
  time.advance(1_000)
  lane.report({ ...OK, ok: false, status: 429, final: false })
  assertEquals(lane.view().heldMs, 2_000)
  time.advance(2_000)
  lane.enqueue('a', () => {})
  lane.settle('a', OK)
  lane.report({ ...OK, ok: false, status: 429, final: false })
  assertEquals(lane.view().heldMs, 1_000, 'backoff resets after a success')
})

test('headroom limiter narrows on latency spikes and 429s, then recovers within capacity', () => {
  const headroom = createHeadroomMiddleware()
  const lane: LaneInfo = { id: 'provider:p', capacity: 8, adaptive: true, local: false }
  const limit = () => headroom.hooks.limit!(lane, lane.capacity)
  for (let i = 0; i < 20; i++) headroom.hooks.onSettle!(lane, { ...OK, latencyMs: 100 }, 0)
  assertEquals(limit(), 8)
  for (let i = 0; i < 10; i++) headroom.hooks.onSettle!(lane, { ...OK, latencyMs: 2_000 }, 0)
  const narrowed = limit()
  assert(narrowed < 8, `latency spike narrows the limit (got ${narrowed})`)
  headroom.hooks.onSettle!(lane, { ...OK, ok: false, status: 429 }, 0)
  assert(limit() <= Math.max(1, Math.floor(narrowed / 2) + 1), '429 halves the limit')
  for (let i = 0; i < 60; i++) headroom.hooks.onSettle!(lane, { ...OK, latencyMs: 100 }, 0)
  assertEquals(limit(), 8, 'recovers to capacity once latency settles')
  assertEquals(headroom.hooks.limit!({ ...lane, adaptive: false }, 3), 3, 'serial/local lanes are never narrowed')
})

test('retry policy: retryable statuses only, Retry-After honored and bounded', () => {
  assertEquals(retryDecision({ attempt: 1, status: 400, unreachable: false, replayable: true, retryAfterMs: null }).retry, false)
  assertEquals(retryDecision({ attempt: 1, status: 429, unreachable: false, replayable: true, retryAfterMs: 2_000 }), { retry: true, delayMs: 2_000 })
  assertEquals(retryDecision({ attempt: 1, status: 429, unreachable: false, replayable: true, retryAfterMs: 120_000 }).retry, false)
  assertEquals(retryDecision({ attempt: 3, status: 503, unreachable: false, replayable: true, retryAfterMs: null }).retry, false)
  assertEquals(retryDecision({ attempt: 1, status: null, unreachable: true, replayable: false, retryAfterMs: null }).retry, false)
  assertEquals(parseRetryAfter('3'), 3_000)
  assertEquals(parseRetryAfter(new Date(10_000).toUTCString(), 4_000), 6_000)
})

test('relay retries a 429 inside the slot and accounts usage per provider and workspace', async () => {
  let calls = 0
  const upstream = serve(() => {
    calls++
    if (calls === 1) return new Response('{}', { status: 429, headers: { 'retry-after': '0' } })
    return new Response(JSON.stringify({ usage: { prompt_tokens: 7, completion_tokens: 3, cost: 0.25 } }), { status: 200, headers: { 'content-type': 'application/json' } })
  })
  const config = configStore([provider({ baseUrl: upstream.url })])
  const queue = createQueue({ config, schedule: manualSchedule().schedule })
  const jobs = createJobStore({ plugins: queue.plugins, lanes: queue.lanes })
  const created = queue.create({ provider: 'p', sessionId: null, endpoint: 'chat/completions', model: null, stream: false, origin: { kind: 'app' }, workspaceId: 'w1' })
  await created.wait
  const response = await forwardQueued({ queue, id: created.record.id, url: `${upstream.url}/chat/completions`, method: 'POST', headers: new Headers(), body: '{}', signal: created.signal, policy: config.get()!.policy.relay, sleepImpl: () => Promise.resolve() })
  await response.text()
  await waitFor(() => queue.get(created.record.id)?.state === 'done')
  assertEquals(calls, 2)
  const usage = queue.snapshot().usage.providers.p
  assertEquals(usage, { requests: 1, failed: 0, throttled: 1, inputTokens: 7, outputTokens: 3, costUsd: 0.25 })
  assertEquals(jobs.view('w1').usage.inputTokens, 7)
  assertEquals(jobs.view('w2').usage.requests, 0, 'other workspaces never see these counters')
  await upstream.close()
})
