import { test } from 'bun:test'
import { createProviderConnections } from '../../src/server/providers/connection.ts'
import { providerModels } from '../../src/server/providers/models.ts'
import { AiProxyRequestError, type AiProxyClient } from '../../src/server/ai-proxy/client.ts'
import { resolveProviderAccess } from '../../src/server/providers/config.ts'
import type { CustomProviderEntry } from '../../src/lib/app-settings.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

const LOCAL_OPENAI: CustomProviderEntry = {
  id: 'custom-local',
  label: 'Local Server',
  baseUrl: 'http://local.fixture:8000/v1',
  runtimeApi: 'openai-completions',
  apiKey: 'optional',
  models: 'typed',
  modelIds: ['local-model-a', 'local-model-b'],
  modelContexts: { 'local-model-a': 524288, 'local-model-b': 262144 },
  reasoning: true,
  images: 'yes',
  enabled: true,
  parallel: true,
  maxParallel: 2,
}

const LOCAL_ANTHROPIC: CustomProviderEntry = {
  id: 'custom-local-anthropic',
  label: 'Local Anthropic',
  baseUrl: 'http://local.fixture:8000',
  runtimeApi: 'anthropic-messages',
  apiKey: 'optional',
  models: 'listing',
  modelIds: [],
  modelContexts: { 'local-model-a': 524288 },
  reasoning: true,
  images: 'yes',
  enabled: true,
  parallel: true,
  maxParallel: 2,
}

test('providerModels returns configured typed models with context windows and enriches listed custom models', async () => {
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.customProviders = [LOCAL_OPENAI, LOCAL_ANTHROPIC]
  let proxyCalls = 0
  const proxy = {
    listModels: async () => {
      proxyCalls++
      return [{ id: 'local-model-a' }, { id: 'local-model-b', context_length: 262144 }]
    },
  } as unknown as AiProxyClient
  const deps = { settings: async () => settings, catalog: async () => TEST_CATALOG, proxy }

  const typed = await providerModels('custom-local', deps)
  assert(proxyCalls === 0, 'typed custom models return without hitting /models')
  assert(typed.length === 2 && typed[0]!.id === 'local-model-a' && typed[0]!.context_length === 524288)
  assert(typed[1]!.id === 'local-model-b' && typed[1]!.context_length === 262144)

  const listed = await providerModels('custom-local-anthropic', deps)
  assert(proxyCalls === 1, 'listing custom models query the server through Conductor')
  assert(listed[0]!.context_length === 524288, 'missing context window is filled from modelContexts')
  assert(listed[1]!.context_length === 262144, 'server-reported context window is preserved')
})

test('createProviderConnections tests typed custom endpoints against the live server and tolerates 404/405 without masking auth/network failures', async () => {
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.customProviders = [LOCAL_OPENAI]
  const baseDeps = {
    catalog: async () => TEST_CATALOG,
    settings: async () => settings,
    credential: async () => ({ ok: true as const, apiKey: null }),
    models: async () => LOCAL_OPENAI.modelIds.map((id) => ({ id, context_length: LOCAL_OPENAI.modelContexts?.[id] })),
  }

  // Reachable server with /models
  const okLive = await createProviderConnections({ ...baseDeps, probe: async () => [{ id: 'local-model-a' }] }).test('custom-local')
  assert(okLive.ok && okLive.models === 1)

  // Reachable server with no /models route (404 / 405) falls back to configured typed count
  for (const status of [404, 405]) {
    const okNoRoute = await createProviderConnections({
      ...baseDeps,
      probe: async () => { throw new AiProxyRequestError(status, 'http_error', 'Not found') },
    }).test('custom-local')
    assert(okNoRoute.ok && okNoRoute.models === 2, `status ${status}: ${JSON.stringify(okNoRoute)}`)
  }

  // Auth failure (401) and unreachable upstream (502 / Error) fail the test
  const badAuth = await createProviderConnections({
    ...baseDeps,
    probe: async () => { throw new AiProxyRequestError(401, 'http_error', 'Unauthorized') },
  }).test('custom-local')
  assert(!badAuth.ok && badAuth.error.includes('Unauthorized'))

  const unreachable = await createProviderConnections({
    ...baseDeps,
    probe: async () => { throw new Error('Connection refused') },
  }).test('custom-local')
  assert(!unreachable.ok && unreachable.error.includes('Connection refused'))
})

test('createProviderConnections surfaces per-model concurrency and llm-gate pool size on list and test', async () => {
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.providers['llm-gate'] = { ...settings.providers['llm-gate'], enabled: true }
  const connections = createProviderConnections({
    catalog: async () => TEST_CATALOG,
    settings: async () => settings,
    credential: async () => ({ ok: true as const, apiKey: 'gate-key' }),
    models: async () => ({
      poolSize: 2,
      models: [
        { id: 'heavy-model', meta: { llamaswap: { concurrencyLimit: 1, aliases: ['heavy'] } } },
        { id: 'fast-model', meta: { llamaswap: { slots: 4 } } },
      ],
    }),
  })
  const listed = await connections.list('llm-gate')
  assert(listed.ok && listed.poolSize === 2, JSON.stringify(listed))
  assert(listed.models[0]!.maxParallel === 1 && listed.models[0]!.aliases?.join() === 'heavy')
  assert(listed.models[1]!.maxParallel === 4)
  const tested = await connections.test('llm-gate')
  assert(tested.ok && tested.models === 2 && tested.poolSize === 2, JSON.stringify(tested))
})

test('resolveProviderAccess resolves OpenAI and Anthropic custom endpoints and rejects missing addresses', () => {
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.customProviders = [
    LOCAL_OPENAI,
    LOCAL_ANTHROPIC,
    { ...LOCAL_OPENAI, id: 'custom-empty', baseUrl: '' },
  ]

  const openai = resolveProviderAccess('custom-local', TEST_CATALOG, settings)
  assert(openai.baseUrl === 'http://local.fixture:8000/v1' && openai.api === 'openai-completions' && openai.enabled)

  const anthropic = resolveProviderAccess('custom-local-anthropic', TEST_CATALOG, settings)
  assert(anthropic.baseUrl === 'http://local.fixture:8000' && anthropic.api === 'anthropic-messages' && anthropic.enabled)

  let failed = false
  try { resolveProviderAccess('custom-empty', TEST_CATALOG, settings) } catch { failed = true }
  assert(failed, 'custom provider without baseUrl must reject')
})
