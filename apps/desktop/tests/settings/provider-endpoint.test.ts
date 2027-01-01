import { test } from 'bun:test'
import { resolveServiceEndpoint } from '../../src/server/services/connections.ts'
import { conductorServiceConfig, gatewayBaseUrl, gatewayPortFromEnv } from '../../src/server/services/local-service.ts'
import { parseServiceSettings, type ServiceConnection } from '../../src/lib/services/config.ts'
import { contextWindowOf, imageInputOf } from '../../src/lib/openai-chat.ts'
import { customProviderDefinition, effectiveProvider, effectiveProviderSettings, getProvider } from '../../src/lib/providers/index.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG } from '../support/settings.ts'
import shippedServices from '../../defaultSettings/app/services.json' with { type: 'json' }
import startup from '../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function connections(): Record<string, ServiceConnection> { return parseServiceSettings(structuredClone(shippedServices.value)).connections }
function rejects(run: () => unknown): void { let rejected = false; try { run() } catch { rejected = true }; assert(rejected) }

test('local endpoints use the central service routes and API base paths behind one gateway', () => {
  const settings = connections()
  // every service the seed sets up (the video engine ships disabled: video runs on the image engine until setup gives it a GPU)
  for (const service of startup.services.filter((definition) => settings[definition.id]?.mode !== 'disabled')) {
    assert(resolveServiceEndpoint(service.id, settings, 'http://gateway.fixture:3000/') === `http://gateway.fixture:3000${service.route.path}${service.route.apiBasePath}`)
  }
  assert(resolveServiceEndpoint('weightroom', settings, 'http://gateway.fixture:3000') === 'http://gateway.fixture:3000/weightroom/api')
})

test('remote mode and unknown or missing services cannot resolve a usable endpoint', () => {
  const settings = connections()
  for (const id of ['vault', 'weightroom', 'comfyui', 'app', 'conductor', 'browser']) {
    settings[id] = { ...settings[id], mode: 'remote', url: 'https://service.fixture', device: null, computeBackend: null }
    rejects(() => resolveServiceEndpoint(id, settings, 'http://gateway.fixture'))
  }
  delete settings.vault
  rejects(() => resolveServiceEndpoint('vault', settings, 'http://gateway.fixture'))
  rejects(() => resolveServiceEndpoint('invented', settings, 'http://gateway.fixture'))
})

test('gateway and Conductor bootstrap overrides stay explicit and do not discover published container ports', () => {
  assert(gatewayPortFromEnv('AISTUDIO_PORT="3001"\n') === '3001')
  assert(gatewayBaseUrl({ AISTUDIO_GATEWAY_URL: 'http://gateway.fixture:4321/' }) === 'http://gateway.fixture:4321')
  const conductor = conductorServiceConfig({ AISTUDIO_GATEWAY_URL: 'http://gateway.fixture:4321', AISTUDIO_CONDUCTOR_TOKEN: 'fixture-token' })
  assert(conductor.baseUrl === 'http://gateway.fixture:4321/conductor' && conductor.token === 'fixture-token')
})

test('LLM Gate ships as a provider; custom endpoints synthesize full provider definitions and fresh agent choices stay unconfigured', () => {
  const gate = getProvider('llm-gate', TEST_CATALOG)
  assert(gate && gate.apiKey !== 'optional' && gate.defaultBaseUrl === 'https://llm.mannsion.me/v1')
  assert(gate.concurrency.mode === 'model' && Boolean(gate.concurrency.locked))
  assert('llm-gate' in TEST_APP_SETTINGS.providers && TEST_APP_SETTINGS.defaultModel === null)
  assert(Array.isArray(TEST_APP_SETTINGS.customProviders) && TEST_APP_SETTINGS.customProviders.length === 0)
  assert(Object.values(TEST_APP_SETTINGS.agents).every((agent) => !agent.provider && !agent.model))
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.customProviders = [{
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1',
    runtimeApi: 'openai-completions', apiKey: 'optional', models: 'typed',
    modelIds: ['local-model-a', 'local-model-b'],
    modelContexts: { 'local-model-a': 524288, 'local-model-b': 262144 },
    reasoning: true, images: 'yes', enabled: true, parallel: true, maxParallel: 2,
  }]
  const def = effectiveProvider('custom-local', TEST_CATALOG, settings)!
  assert(def.label === 'Local Server' && def.apiKey === 'optional' && def.defaultBaseUrl === 'http://local.fixture:8000/v1')
  assert(def.fallbackModelIds.join() === 'local-model-a,local-model-b')
  assert(def.reasoningModelPattern === '.' && customProviderDefinition(settings.customProviders[0]!).secretId === 'providers.custom-local.apiKey')
  const entry = effectiveProviderSettings('custom-local', settings)!
  assert(entry.enabled && entry.baseUrl === 'http://local.fixture:8000/v1' && entry.images === 'yes' && entry.maxParallel === 2)
})

test('server-reported context windows are read from llama.cpp, vLLM and compatible listings', () => {
  assert(contextWindowOf({ id: 'local', meta: { n_ctx: 524288 } }) === 524288)
  assert(contextWindowOf({ id: 'router', context_length: 131072 }) === 131072)
  assert(contextWindowOf({ id: 'server-a', context_window: 262144 }) === 262144)
  assert(contextWindowOf({ id: 'vllm', max_model_len: 65536 }) === 65536)
  assert(contextWindowOf({ id: 'plain' }) === undefined)
  assert(imageInputOf({ id: 'vision-model', capabilities: { image: true } }) === true)
  assert(imageInputOf({ id: 'text-model', capabilities: { image: false } }) === false)
})
