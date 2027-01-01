import { test } from 'bun:test'
import { parseAppSettings as parseSettings, type AppSettings } from '../../src/lib/app-settings.ts'
import { decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { validateSetting as validateDocument } from '../../src/server/settings-engine/validate.ts'
import { withSettingsFixture, TEST_APP_SETTINGS as DEFAULT_APP_SETTINGS, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

const parseAppSettings = (value: unknown) => parseSettings(value, TEST_CATALOG, TEST_POLICIES)
const sources = await readDefaultSettings(defaultSettingsDirectory())
const documents = Object.entries(sources).map(([path, source]) => decodeSettingsDocument(path, source))
const validateSetting = (document: ReturnType<typeof decodeSettingsDocument>) => validateDocument(document, documents.map((item) => item.id === document.id ? document : item))

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function rejected(run: () => unknown) {
  let failed = false
  try { run() } catch { failed = true }
  assert(failed, 'Invalid configuration must be rejected before it reaches runtime')
}

test('settings validation requires exactly the registered providers, agents, proxy agents and optional tools', () => {
  parseAppSettings(structuredClone(DEFAULT_APP_SETTINGS))
  const invalid: ((settings: AppSettings) => void)[] = [
    (settings) => { delete settings.agents['image-scratchpad'] },
    (settings) => { delete settings.proxyAgents.research },
    (settings) => { delete settings.providers.venice },
    (settings) => { delete settings.agents['image-scratchpad'].toolsets.research },
    (settings) => { delete settings.proxyAgents.research.toolsets.browser },
    (settings) => { settings.agents.unregistered = structuredClone(settings.agents['image-scratchpad']) },
    (settings) => { settings.proxyAgents.unregistered = structuredClone(settings.proxyAgents.research) },
    (settings) => { settings.providers.unregistered = structuredClone(settings.providers.openai) },
    (settings) => { settings.agents['image-scratchpad'].provider = 'provider-typo' },
    (settings) => { settings.proxyAgents.research.provider = 'provider-typo' },
    (settings) => { settings.agents['image-scratchpad'].toolsets['image-session'] = false },
    (settings) => { settings.agents['image-scratchpad'].toolsets['scratch-library'] = true },
    (settings) => { settings.proxyAgents.research.toolsets.unregistered = true },
  ]
  for (const change of invalid) {
    const settings = structuredClone(DEFAULT_APP_SETTINGS)
    change(settings)
    rejected(() => parseAppSettings(settings))
  }
})

test('settings validation rejects provider values that runtime capabilities would silently override', () => {
  for (const change of [
    (settings: AppSettings) => { settings.providers.openai.maxParallel = 33 },
    (settings: AppSettings) => { settings.providers.deepseek.auth = 'sign-in' },
    (settings: AppSettings) => { settings.providers['llm-gate'].parallel = false },
    (settings: AppSettings) => { settings.providers['llm-gate'].maxParallel = 1 },
  ]) {
    const settings = structuredClone(DEFAULT_APP_SETTINGS)
    change(settings)
    rejected(() => parseAppSettings(settings))
  }
  const valid = structuredClone(DEFAULT_APP_SETTINGS)
  valid.providers.venice.parallel = true
  valid.providers.venice.maxParallel = 2
  valid.providers.venice.baseUrl = 'http://venice.fixture/v1'
  valid.providers.openai.auth = 'sign-in'
  valid.providers.openai.maxParallel = 32
  valid.customProviders = [
    {
      id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
      apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
      modelContexts: { 'local-model': 524288 }, reasoning: true, images: 'yes',
      enabled: true, parallel: true, maxParallel: 2,
    },
    {
      id: 'custom-anthropic', label: 'Anthropic Server', baseUrl: 'http://local.fixture:8000', runtimeApi: 'anthropic-messages',
      apiKey: 'optional', models: 'listing', modelIds: [],
      enabled: true, parallel: true, maxParallel: 2,
    },
  ]
  valid.agents['image-scratchpad'].provider = 'custom-local'
  valid.agents['image-scratchpad'].model = 'local-model'
  valid.judge = { provider: 'custom-anthropic', model: 'local-model' }
  parseAppSettings(valid)
  const duplicate = structuredClone(valid)
  duplicate.customProviders = [valid.customProviders[0]!, { ...valid.customProviders[1]!, id: 'custom-local' }]
  rejected(() => parseAppSettings(duplicate))
  const unknownCustom = structuredClone(DEFAULT_APP_SETTINGS)
  unknownCustom.agents['image-scratchpad'].provider = 'custom-missing'
  rejected(() => parseAppSettings(unknownCustom))
})

test('settings validation requires every image-capable workspace agent and rejects unknown agent settings', async () => {
  const defaults = await readDefaultSettings(defaultSettingsDirectory())
  const source = decodeSettingsDocument('workspace/settings.json', defaults['workspace/settings.json'])
  validateSetting(source)
  for (const change of [
    (agents: Record<string, unknown>) => { delete agents['image-scratchpad'] },
    (agents: Record<string, unknown>) => { delete agents['image-scratchpad'] },
    (agents: Record<string, unknown>) => { agents.unregistered = structuredClone(agents['image-scratchpad']) },
  ]) {
    const document = structuredClone(source)
    const value = document.value as Record<string, unknown>
    change(value.agents as Record<string, unknown>)
    rejected(() => validateSetting(document))
  }
})

test('settings validation prevents raw editor omissions from replacing active complete configuration', () => withSettingsFixture(async ({ engine, global }) => {
  const before = await engine.read('global', 'app/settings')
  const files = await global.list('')
  let failed = false
  try {
    await engine.update('global', 'app/settings', (value) => ({ ...(value as Record<string, unknown>), agents: {} }))
  } catch { failed = true }
  assert(failed)
  assert((await engine.read('global', 'app/settings')).source === before.source)
  assert(JSON.stringify(await global.list('')) === JSON.stringify(files), 'A rejected edit must not alter document or baseline files')
}))

test('settings validation keeps every active typography value explicit in the source document', async () => {
  const defaults = await readDefaultSettings(defaultSettingsDirectory())
  const source = decodeSettingsDocument('workspace/settings.json', defaults['workspace/settings.json'])
  for (const field of ['sans', 'serif', 'mono', 'baseSize', 'headingSize', 'uiSize', 'monoSize', 'smallSize']) {
    const document = structuredClone(source)
    delete ((document.value as Record<string, unknown>).typography as Record<string, unknown>)[field]
    rejected(() => validateSetting(document))
  }
  const absent = structuredClone(source)
  delete (absent.value as Record<string, unknown>).typography
  rejected(() => validateSetting(absent))
  const empty = structuredClone(source)
  ;((empty.value as Record<string, unknown>).typography as Record<string, unknown>).sans = ' '
  rejected(() => validateSetting(empty))
})
