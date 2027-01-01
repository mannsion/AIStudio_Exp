import { test } from 'bun:test'
import { assertEquals } from '../support/assert.ts'
import { applyDefaultModelToAll, effectiveAgentModel, type AppSettings } from '../../src/lib/app-settings.ts'
import { resolveAgentModel } from '../../src/server/agents/model.ts'
import { modelTuning } from '../../src/server/agents/tuning.ts'
import { buildProxyConfig } from '../../src/server/ai-proxy/client.ts'
import { evaluatePluginSetup } from '../../src/server/plugins/evidence.ts'
import { pluginManifests } from '../../src/plugins/registry/manifests.ts'
import { decodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import type { OpenAIChatModel } from '../../src/lib/openai-chat.ts'
import type { AiProxyClient } from '../../src/server/ai-proxy/client.ts'

function withDefault(): AppSettings {
  const settings = structuredClone(TEST_APP_SETTINGS)
  settings.providers['llm-gate'] = {
    enabled: true,
    baseUrl: 'https://llm.mannsion.me/v1',
    parallel: true,
    maxParallel: 4,
    auth: 'api-key',
  }
  settings.defaultModel = {
    provider: 'llm-gate',
    model: 'deepseek-v4.1-flash-1214-unc',
    effort: 'medium',
  }
  return settings
}

const LIVE_MODELS: OpenAIChatModel[] = [
  {
    id: 'deepseek-v4.1-flash-1214-unc',
    context_length: 1048576,
    max_tokens: 32768,
    capabilities: { vision: true, tools: true, reasoning: true, reasoning_efforts: ['low', 'medium', 'high'] },
    meta: { llamaswap: { aliases: ['ds'], group: 'gpu-1', concurrencyLimit: 2 } },
  },
  {
    id: 'plain-model',
    context_length: 131072,
  },
]

const fakeProxy = {
  listModels: () => Promise.resolve(LIVE_MODELS),
  listModelsWithMeta: () => Promise.resolve({ models: LIVE_MODELS, poolSize: 2 }),
} as unknown as AiProxyClient

test('effectiveAgentModel and applyDefaultModelToAll handle inheritance and optional judge reset', () => {
  const settings = withDefault()
  const inherited = effectiveAgentModel({ provider: '', model: '' }, settings)
  assertEquals(inherited, {
    provider: 'llm-gate',
    model: 'deepseek-v4.1-flash-1214-unc',
    effort: 'medium',
    fromDefault: true,
  })
  const inheritedEffortOverride = effectiveAgentModel({ provider: '', model: '', effort: 'high' }, settings)
  assertEquals(inheritedEffortOverride.effort, 'high')
  assertEquals(inheritedEffortOverride.fromDefault, true)

  const custom = effectiveAgentModel({ provider: 'openai', model: 'gpt-6-sol' }, settings)
  assertEquals(custom, { provider: 'openai', model: 'gpt-6-sol', fromDefault: false })

  settings.agents.characters = { ...settings.agents.characters, provider: 'openai', model: 'gpt-6-sol', effort: 'high' }
  settings.proxyAgents.research = { ...settings.proxyAgents.research, provider: 'openai', model: 'gpt-6-sol' }
  settings.judge = { provider: 'openai', model: 'gpt-6-sol' }

  const withoutJudge = applyDefaultModelToAll(settings)
  assertEquals(withoutJudge.agents.characters.provider, '')
  assertEquals(withoutJudge.agents.characters.model, '')
  assertEquals(withoutJudge.agents.characters.effort, undefined)
  assertEquals(withoutJudge.proxyAgents.research.provider, '')
  assertEquals(withoutJudge.judge, { provider: 'openai', model: 'gpt-6-sol' })

  const withJudge = applyDefaultModelToAll(settings, { includeJudge: true })
  assertEquals(withJudge.judge, { provider: 'llm-gate', model: 'deepseek-v4.1-flash-1214-unc' })
})

test('resolveAgentModel and modelTuning inherit defaultModel and read live llm-gate metadata', async () => {
  const settings = withDefault()
  const resolved = await resolveAgentModel({ provider: '', model: '' }, 'test agent', {
    settings: () => Promise.resolve(settings),
    catalog: () => Promise.resolve(TEST_CATALOG),
    policies: () => Promise.resolve(TEST_POLICIES),
    proxy: fakeProxy,
  })
  assertEquals(resolved.provider, 'llm-gate')
  assertEquals(resolved.model, 'deepseek-v4.1-flash-1214-unc')
  assertEquals(resolved.contextWindow, 1048576)
  assertEquals(resolved.maxOutput, 32768)
  assertEquals(resolved.images, true)
  assertEquals(resolved.effort, 'medium')

  const tuning = await modelTuning('llm-gate', 'deepseek-v4.1-flash-1214-unc', {
    settings: () => Promise.resolve(settings),
    catalog: () => Promise.resolve(TEST_CATALOG),
    policies: () => Promise.resolve(TEST_POLICIES),
    models: () => Promise.resolve({ models: LIVE_MODELS, poolSize: 2 }),
  })
  assertEquals(tuning.known, true)
  assertEquals(tuning.contextWindow, 1048576)
  assertEquals(tuning.maxOutput, 32768)
  assertEquals(tuning.vision, true)
  assertEquals(tuning.tools, true)
  assertEquals(tuning.levels, ['low', 'medium', 'high'])
  assertEquals(tuning.aliases, ['ds'])
  assertEquals(tuning.group, 'gpu-1')
  assertEquals(tuning.maxParallel, 4)

  // Resolving via llama-swap alias picks up canonical model metadata and pool-scaled concurrency.
  const aliasTuning = await modelTuning('llm-gate', 'ds', {
    settings: () => Promise.resolve(settings),
    catalog: () => Promise.resolve(TEST_CATALOG),
    policies: () => Promise.resolve(TEST_POLICIES),
    models: () => Promise.resolve({ models: LIVE_MODELS, poolSize: 3 }),
  })
  assertEquals(aliasTuning.contextWindow, 1048576)
  assertEquals(aliasTuning.maxParallel, 6)

  // Model without declared concurrency falls back to llm-gate pool size.
  const plainTuning = await modelTuning('llm-gate', 'plain-model', {
    settings: () => Promise.resolve(settings),
    catalog: () => Promise.resolve(TEST_CATALOG),
    policies: () => Promise.resolve(TEST_POLICIES),
    models: () => Promise.resolve({ models: LIVE_MODELS, poolSize: 2 }),
  })
  assertEquals(plainTuning.maxParallel, 2)

  // resolveAgentModel fetches live listing once and resolves llama-swap aliases.
  let metaCalls = 0
  const countingProxy = {
    listModels: () => { throw new Error('expected listModelsWithMeta') },
    listModelsWithMeta: () => { metaCalls++; return Promise.resolve({ models: LIVE_MODELS, poolSize: 2 }) },
  } as unknown as AiProxyClient
  const aliased = await resolveAgentModel({ provider: 'llm-gate', model: 'ds' }, 'test agent', {
    settings: () => Promise.resolve(settings),
    catalog: () => Promise.resolve(TEST_CATALOG),
    policies: () => Promise.resolve(TEST_POLICIES),
    proxy: countingProxy,
  })
  assertEquals(metaCalls, 1)
  assertEquals(aliased.contextWindow, 1048576)
  assertEquals(aliased.images, true)
})

test('buildProxyConfig and evaluatePluginSetup honor defaultModel for agents and proxyAgents', async () => {
  const settings = withDefault()
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const documents = Object.entries(shipped).map(([path, source]) => {
    const doc = decodeSettingsDocument(path, source)
    return doc.id === 'app/settings' ? { ...doc, value: settings } : doc
  })

  const proxyConfig = await buildProxyConfig({
    documents: () => Promise.resolve(documents),
    access: (id) => Promise.resolve({
      baseUrl: id === 'llm-gate' ? 'https://llm.mannsion.me/v1' : '',
      enabled: id === 'llm-gate',
      api: 'openai-completions',
    }),
    credential: () => Promise.resolve({ ok: true as const, apiKey: null }),
    browser: () => ({ baseUrl: 'http://browser:8792', token: 'tok' }),
  })
  assertEquals(proxyConfig.agents.research.model, { provider: 'llm-gate', model: 'deepseek-v4.1-flash-1214-unc' })

  const imageEdit = pluginManifests.find((m) => m.id === 'image-edit')!
  const missingKey = await evaluatePluginSetup(imageEdit, { documents, credentials: {} }, pluginManifests)
  assertEquals(missingKey.issues.some((i) => i.id === 'credential:llm-gate'), true)
  const status = await evaluatePluginSetup(imageEdit, { documents, credentials: { 'providers.llm-gate.apiKey': 'gate-fixture-key' } }, pluginManifests)
  const modelIssues = status.issues.filter((i) => i.id === 'image-scratchpad' || i.id === 'provider:llm-gate' || i.id === 'credential:llm-gate')
  assertEquals(modelIssues, [])
})
