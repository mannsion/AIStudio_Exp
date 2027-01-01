import { test } from 'bun:test'
import { createConfigStore, PROVIDER_APIS } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { createBuiltinPlugins } from '../server/plugins/builtins.ts'
import { resolveProviderPlugin } from '../server/providers/index.ts'
import { buildUpstreamHeaders, buildUpstreamUrl, forwardQueued } from '../server/relay.ts'
import { assert, assertEquals, runtimeConfig } from './test-helpers.ts'

test('an openai-decisions provider relays POST decisions with the bearer key, the body untouched, and counts usage', async () => {
  assert(PROVIDER_APIS.includes('openai-decisions'), 'health lists the relay')
  const { host } = createBuiltinPlugins()
  const runtime = runtimeConfig()
  const provider = { id: 'openai-decisions', label: 'OpenAI Decisions (Luna)', baseUrl: 'https://api.openai.test/v1', api: 'openai-decisions' as const, apiKey: 'luna-key', parallel: true, maxParallel: 8, enabled: true }
  const config = createConfigStore()
  config.set({ ...runtime, revision: 'test', providers: [provider], agents: {}, browser: null })
  const plugin = resolveProviderPlugin(provider, host)
  assertEquals([plugin.id, plugin.capabilities.auth, plugin.capabilities.dialect], ['openai-decisions', 'bearer', 'openai-decisions'])
  // a judge under another id still resolves by its api
  assertEquals(resolveProviderPlugin({ ...provider, id: 'luna' }, host).id, 'openai-decisions')

  const queue = createQueue({ config })
  const { record, signal } = queue.create({ provider: 'openai-decisions', sessionId: null, endpoint: 'decisions', model: 'gpt-6-luna', stream: false, origin: { kind: 'app' }, source: { kind: 'judge', label: 'Testing' } })
  const body = JSON.stringify({ model: 'gpt-6-luna', input: 'The package arrived with a broken screen.', questions: [{ type: 'predicate', name: 'damaged', instructions: 'Is the item damaged?' }] })
  const reply = JSON.stringify({ model: 'gpt-6-luna', answers: [{ type: 'predicate', name: 'damaged', probability: 0.95 }], usage: { input_tokens: 42, input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 }, output_tokens: 0, total_tokens: 42 } })
  let seen: { url: string; headers: Headers; body: unknown } | null = null
  const response = await forwardQueued({
    queue, id: record.id, signal, method: 'POST', body, policy: runtime.policy.relay,
    url: buildUpstreamUrl(provider.baseUrl, 'decisions', ''),
    headers: buildUpstreamHeaders(new Headers({ authorization: 'Bearer app', 'content-type': 'application/json' }), provider.apiKey, plugin.capabilities.auth),
    fetchImpl: (url, init) => { seen = { url: String(url), headers: new Headers(init?.headers), body: init?.body }; return Promise.resolve(new Response(reply, { headers: { 'content-type': 'application/json' } })) },
  })
  assertEquals(await response.text(), reply)
  const upstream = seen as unknown as { url: string; headers: Headers; body: unknown }
  assertEquals(upstream.url, 'https://api.openai.test/v1/decisions')
  assertEquals(upstream.headers.get('authorization'), 'Bearer luna-key')
  assertEquals(upstream.body, body)
  assertEquals(queue.get(record.id)?.usage, { input: 42, output: 0 })
})
