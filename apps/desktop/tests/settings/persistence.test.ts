import { test } from 'bun:test'
import { join } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import { createSettingsStore } from '../../src/server/settings-store.ts'
import { parseAppSettings } from '../../src/lib/app-settings.ts'
import { customProviderDefinition, getProvider, providerConcurrency } from '../../src/lib/providers/index.ts'
import { activeToolsets, getProxyToolset } from '../../src/lib/agents/catalog.ts'
import { withSettingsFixture, TEST_CATALOG, TEST_POLICIES, TEST_APP_SETTINGS } from '../support/settings.ts'
import type { SettingsEngine } from '../../src/lib/settings-engine/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(operation: () => unknown | Promise<unknown>) {
  try { await operation() } catch { return }
  throw new Error('Expected operation to reject')
}
async function fixture(run: (store: ReturnType<typeof createSettingsStore>, file: string, engine: SettingsEngine) => Promise<void>) {
  await withSettingsFixture(async ({ engine, root }) => run(createSettingsStore(engine), join(root, 'global/settings/app/settings.json'), engine))
}

test('stale provider settings save preserves a concurrent change to another section', () => fixture(async (store) => {
  const baseline = await store.read()
  const draft = structuredClone(baseline)
  draft.providers.venice.baseUrl = 'http://localhost:3001/v1'
  await store.update((current) => ({ ...current, agents: { ...current.agents, 'image-scratchpad': { provider: 'openai', model: 'served-model', toolsets: { ...current.agents['image-scratchpad'].toolsets, research: true } } } }))
  const saved = await store.write(draft, baseline)
  assert(saved.agents['image-scratchpad'].model === 'served-model' && saved.agents['image-scratchpad'].toolsets.research === true)
  assert(saved.providers.venice.baseUrl === draft.providers.venice.baseUrl)
}))

test('independent concurrent form fields merge while same-field conflicts reject', () => fixture(async (store) => {
  const baseline = await store.read()
  const first = structuredClone(baseline)
  first.providers.venice.baseUrl = 'https://first.fixture/v1'
  const second = structuredClone(baseline)
  second.providers.venice.enabled = true
  await Promise.all([store.write(first, baseline), store.write(second, baseline)])
  const current = await store.read()
  assert(current.providers.venice.baseUrl === 'https://first.fixture/v1' && current.providers.venice.enabled)
  const conflicting = structuredClone(baseline)
  conflicting.providers.venice.baseUrl = 'https://other.fixture/v1'
  await rejects(() => store.write(conflicting, baseline))
  assert((await store.read()).providers.venice.baseUrl === 'https://first.fixture/v1')
}))

test('corrupted settings are reported and never overwritten by defaults', () => fixture(async (store, file) => {
  await writeFile(file, '{broken')
  await rejects(() => store.read())
  await rejects(() => store.write(structuredClone(TEST_APP_SETTINGS)))
  assert(await readFile(file, 'utf8') === '{broken')
}))

test('atomic settings mutations serialize across store instances', () => fixture(async (store, _file, engine) => {
  const other = createSettingsStore(engine)
  const before = await store.read()
  await Promise.all([
    store.update((current) => ({ ...current, tabs: { ...current.tabs, limit: current.tabs.limit + 1 } })),
    other.update((current) => ({ ...current, tabs: { ...current.tabs, limit: current.tabs.limit + 1 } })),
  ])
  assert((await store.read()).tabs.limit === before.tabs.limit + 2)
}))


test('app settings require the complete current catalog rather than silently migrating partial legacy values', async () => {
  await rejects(() => parseAppSettings({ characters: { agent: { provider: 'venice', model: 'big' } } }, TEST_CATALOG, TEST_POLICIES))
  const partial = structuredClone(TEST_APP_SETTINGS)
  delete partial.providers.venice
  await rejects(() => parseAppSettings(partial, TEST_CATALOG, TEST_POLICIES))
  const unknown = { ...structuredClone(TEST_APP_SETTINGS), ignored: true }
  await rejects(() => parseAppSettings(unknown, TEST_CATALOG, TEST_POLICIES))
})

test('proxy agent model and tool switches persist against the configured catalog', () => fixture(async (store) => {
  const research = TEST_CATALOG.proxyAgents.find((agent) => agent.id === 'research')!
  const before = await store.read()
  assert(activeToolsets(research, before.proxyAgents.research.toolsets).join() === 'browser')
  await store.update((current) => ({ ...current, proxyAgents: { ...current.proxyAgents, research: { ...current.proxyAgents.research, provider: 'venice', model: 'big', toolsets: { browser: false } } } }))
  const saved = await store.read()
  assert(saved.proxyAgents.research.model === 'big' && saved.proxyAgents.research.provider === 'venice')
  assert(activeToolsets(research, saved.proxyAgents.research.toolsets).length === 0)
  assert(TEST_CATALOG.proxyAgents.every((agent) => agent.optional.every((item) => getProxyToolset(item.id, TEST_CATALOG))))
}))

test('provider concurrency respects catalog capability, custom endpoints and configurable policy bounds', () => {
  const venice = getProvider('venice', TEST_CATALOG)!
  const custom = customProviderDefinition({
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture/v1',
    runtimeApi: 'openai-completions', apiKey: 'optional', models: 'typed',
    modelIds: ['m'], enabled: true, parallel: true, maxParallel: 2,
  })
  const openai = getProvider('openai', TEST_CATALOG)!
  assert(providerConcurrency(venice, { parallel: false, maxParallel: 9 }, TEST_POLICIES).maxParallel === 1)
  assert(providerConcurrency(custom, undefined, TEST_POLICIES).maxParallel === 2 && providerConcurrency(custom, undefined, TEST_POLICIES).parallel)
  const edited = providerConcurrency(custom, { parallel: false, maxParallel: 8 }, TEST_POLICIES)
  assert(!edited.parallel && edited.maxParallel === 1)
  const cloud = providerConcurrency(openai, TEST_APP_SETTINGS.providers.openai, TEST_POLICIES)
  assert(cloud.parallel && cloud.maxParallel === TEST_APP_SETTINGS.providers.openai.maxParallel)
  assert(providerConcurrency(venice, { parallel: true, maxParallel: 99 }, TEST_POLICIES).maxParallel === TEST_POLICIES.validation.providerParallel.max)
  const policies = structuredClone(TEST_POLICIES)
  policies.validation.providerParallel.max = 7
  assert(providerConcurrency(venice, { parallel: true, maxParallel: 99 }, policies).maxParallel === 7)
})
