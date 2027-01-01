import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'

type Value = Record<string, any>
function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('app/catalog 161 and app/settings 41 add llm-gate, remove retired providers, seed defaultModel, and preserve custom endpoints', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-llmgate-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }

  const catalogDoc = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const oldCatalog = structuredClone(catalogDoc.value) as Value
  oldCatalog.providers = [
    ...oldCatalog.providers.filter((p: Value) => p.id !== 'llm-gate'),
    {
      id: 'legacy-local', label: 'Legacy Local', description: 'Retired provider', secretId: 'providers.legacy-local.apiKey',
      defaultBaseUrl: 'http://legacy:8000/v1', fallbackModelIds: [], runtimeApi: 'openai-completions', apiKey: 'optional',
      concurrency: { parallel: false, maxParallel: 1 },
    },
  ]
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalogDoc, version: 160, value: oldCatalog })

  const settingsDoc = decodeSettingsDocument('app/settings.json', shipped['app/settings.json'])
  const oldSettings = structuredClone(settingsDoc.value) as Value
  delete oldSettings.providers['llm-gate']
  delete oldSettings.defaultModel
  oldSettings.providers['legacy-local'] = { enabled: false, baseUrl: 'http://legacy:8000/v1', parallel: false, maxParallel: 1, auth: 'api-key' }
  oldSettings.providers.openai = { ...oldSettings.providers.openai, enabled: false }
  oldSettings.customProviders = []
  legacy['app/settings.json'] = encodeSettingsDocument({ ...settingsDoc, version: 40, value: oldSettings })

  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store,
    workspace: () => null,
    defaults: async () => source,
    migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) },
    validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    await engine.update('global', 'app/settings', (value) => {
      const next = structuredClone(value) as Value
      next.providers['legacy-local'].enabled = true
      next.providers.openai.enabled = true
      next.customProviders = [{
        id: 'custom-lab', label: 'Custom Lab', baseUrl: 'http://10.0.0.5:8000/v1', runtimeApi: 'openai-completions',
        apiKey: 'optional', models: 'listing', modelIds: [], enabled: true, parallel: true, maxParallel: 2,
      }]
      next.agents['image-scratchpad'] = { ...next.agents['image-scratchpad'], provider: 'legacy-local', model: 'old-model' }
      next.agents.characters = { ...next.agents.characters, provider: 'openai', model: 'gpt-6-sol' }
      next.proxyAgents.research = { ...next.proxyAgents.research, provider: 'legacy-local', model: 'old-model' }
      next.judge = { provider: 'legacy-local', model: 'old-model' }
      return next
    })
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const list = await engine.list('global')
    const catalog = list.find((d) => d.id === 'app/catalog')!.value as Value
    const settings = list.find((d) => d.id === 'app/settings')!.value as Value

    assert(catalog.providers[0].id === 'llm-gate', 'llm-gate is inserted at the front of providers')
    assert(catalog.providers[0].apiKey !== 'optional', 'llm-gate requires an API key')
    assert(!catalog.providers.some((p: Value) => p.id === 'legacy-local'), 'retired provider dropped from catalog')
    assert('llm-gate' in settings.providers, 'llm-gate seeded in app/settings.providers')
    assert(!('legacy-local' in settings.providers), 'retired provider dropped from settings')
    assert(settings.defaultModel === null, 'defaultModel seeded as null')
    assert(settings.providers.openai.enabled === true, 'existing enabled provider preserved')
    assert(settings.customProviders.length === 1 && settings.customProviders[0].id === 'custom-lab', 'custom providers preserved')
    assert(settings.agents['image-scratchpad'].provider === '' && settings.agents['image-scratchpad'].model === '', 'agent pointing at retired provider cleared')
    assert(settings.agents.characters.provider === 'openai' && settings.agents.characters.model === 'gpt-6-sol', 'non-retired agent preserved')
    assert(settings.proxyAgents.research.provider === '' && settings.proxyAgents.research.model === '', 'proxyAgent pointing at retired provider cleared')
    assert(settings.judge === null, 'judge pointing at retired provider cleared')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

test('app/catalog 162 and app/settings 42 switch llm-gate to per-model concurrency and remove legacy custom-radiance endpoints', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-llmgate-v42-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }

  const catalogDoc = decodeSettingsDocument('app/catalog.json', shipped['app/catalog.json'])
  const oldCatalog = structuredClone(catalogDoc.value) as Value
  const oldGate = oldCatalog.providers.find((p: Value) => p.id === 'llm-gate')
  oldGate.concurrency = { parallel: true, maxParallel: 4 }
  legacy['app/catalog.json'] = encodeSettingsDocument({ ...catalogDoc, version: 161, value: oldCatalog })

  const settingsDoc = decodeSettingsDocument('app/settings.json', shipped['app/settings.json'])
  const oldSettings = structuredClone(settingsDoc.value) as Value
  legacy['app/settings.json'] = encodeSettingsDocument({ ...settingsDoc, version: 41, value: oldSettings })

  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({
    global: async () => store,
    workspace: () => null,
    defaults: async () => source,
    migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) },
    validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    await engine.update('global', 'app/settings', (value) => {
      const next = structuredClone(value) as Value
      next.providers['llm-gate'] = {
        enabled: true,
        baseUrl: 'https://custom-gate.example/v1',
        parallel: false,
        maxParallel: 2,
        auth: 'api-key',
      }
      next.customProviders = [
        {
          id: 'custom-radiance', label: 'Radiance', baseUrl: 'http://legacy.fixture:8000/v1', runtimeApi: 'openai-completions',
          apiKey: 'optional', models: 'typed', modelIds: ['legacy-model'], enabled: true, parallel: true, maxParallel: 2,
        },
        {
          id: 'custom-radiance-anthropic', label: 'Radiance Anthropic', baseUrl: 'http://legacy.fixture:8000', runtimeApi: 'anthropic-messages',
          apiKey: 'optional', models: 'listing', modelIds: [], enabled: true, parallel: true, maxParallel: 2,
        },
        {
          id: 'custom-other', label: 'Other Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
          apiKey: 'optional', models: 'listing', modelIds: [], enabled: true, parallel: true, maxParallel: 2,
        },
      ]
      next.defaultModel = { provider: 'custom-radiance', model: 'legacy-model' }
      next.agents['image-scratchpad'] = { ...next.agents['image-scratchpad'], provider: 'custom-radiance', model: 'legacy-model', effort: 'high' }
      next.agents.characters = { ...next.agents.characters, provider: 'custom-other', model: 'kept-model' }
      next.proxyAgents.research = { ...next.proxyAgents.research, provider: 'custom-radiance-anthropic', model: 'legacy-model' }
      next.judge = { provider: 'custom-radiance', model: 'legacy-model' }
      return next
    })
    source = shipped; validate = true
    await engine.synchronizeGlobal()

    const list = await engine.list('global')
    const catalog = list.find((d) => d.id === 'app/catalog')!.value as Value
    const settings = list.find((d) => d.id === 'app/settings')!.value as Value
    const gateCatalog = catalog.providers.find((p: Value) => p.id === 'llm-gate')

    assert(gateCatalog.concurrency.mode === 'model' && Boolean(gateCatalog.concurrency.locked), 'llm-gate catalog concurrency locked to model mode')
    assert(settings.providers['llm-gate'].enabled === true, 'llm-gate enabled flag preserved')
    assert(settings.providers['llm-gate'].baseUrl === 'https://custom-gate.example/v1', 'llm-gate custom baseUrl preserved')
    assert(settings.providers['llm-gate'].parallel === true && settings.providers['llm-gate'].maxParallel === 4, 'llm-gate concurrency normalized to locked catalog defaults')
    assert(settings.customProviders.length === 1 && settings.customProviders[0].id === 'custom-other', 'legacy custom-radiance entries removed and other custom providers preserved')
    assert(settings.defaultModel === null, 'defaultModel pointing at custom-radiance cleared')
    assert(settings.agents['image-scratchpad'].provider === '' && settings.agents['image-scratchpad'].model === '', 'agent pointing at custom-radiance cleared')
    assert(settings.agents.characters.provider === 'custom-other' && settings.agents.characters.model === 'kept-model', 'other custom provider agent preserved')
    assert(settings.proxyAgents.research.provider === '' && settings.proxyAgents.research.model === '', 'proxyAgent pointing at custom-radiance-anthropic cleared')
    assert(settings.judge === null, 'judge pointing at custom-radiance cleared')

    const beforeSecondSync = JSON.stringify(settings)
    await engine.synchronizeGlobal()
    const afterSecondSync = JSON.stringify((await engine.list('global')).find((d) => d.id === 'app/settings')!.value)
    assert(afterSecondSync === beforeSecondSync, 'v42 migration is idempotent')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})
