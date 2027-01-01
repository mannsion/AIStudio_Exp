import { test } from 'bun:test'
import { withSettingsFixture } from '../support/settings.ts'
import type { AppSettings } from '../../src/lib/app-settings.ts'
import { imageEditManifest } from '../../src/plugins/image-edit/contracts/manifest.ts'
import { modelLibraryManifest } from '../../src/plugins/model-library/contracts/manifest.ts'
import { evaluatePluginSetup, type PluginSetupCapture } from '../../src/server/plugins/evidence.ts'
import { createPluginSetupService } from '../../src/server/plugins/setup.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejects(operation: () => unknown | Promise<unknown>, text: string) { try { await operation() } catch (error) { assert(String(error).includes(text), String(error)); return }; throw new Error('Expected rejection') }
// the Image plugin with only its edit agent, whose model is the one chosen below
const plugin = {
  ...imageEditManifest, agents: imageEditManifest.agents.filter((agent) => agent.id === 'image-edit'),
  conductor: { contractVersion: 1 as const, agents: ['image-edit'], toolsets: [] }, requirements: { ...imageEditManifest.requirements, services: [], modelGroups: [], proxyAgents: [] },
}

async function capture(engine: Parameters<Parameters<typeof withSettingsFixture>[0]>[0]['engine']): Promise<PluginSetupCapture> {
  const documents = await engine.snapshot('global')
  const app = documents.find((document) => document.id === 'app/settings')!.value as unknown as AppSettings
  app.providers.venice.enabled = true
  app.agents['image-edit'] = { ...app.agents['image-edit'], provider: 'venice', model: 'fixture-model', toolsets: Object.fromEntries(Object.keys(app.agents['image-edit'].toolsets).map((id) => [id, false])) }
  return { documents, credentials: { 'providers.venice.apiKey': 'fixture-private-key' } }
}

test('a plugin works as soon as nothing it needs is missing: nothing to confirm, and changes that need nothing never ask again', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const current = await capture(engine)
    const initial = await evaluatePluginSetup(plugin, current)
    assert(initial.configured && initial.ready && initial.issues.length === 0, JSON.stringify(initial.issues))
    const settings = current.documents.find((document) => document.id === 'app/settings')!.value as unknown as AppSettings
    settings.agents['image-edit'].model = 'another-model'
    current.credentials['providers.venice.apiKey'] = 'replacement-private-key'
    const changed = await evaluatePluginSetup(plugin, current)
    assert(changed.configured && !JSON.stringify(changed).includes('private-key'), 'another model and a new key need nothing from the user')
    delete current.credentials['providers.venice.apiKey']
    const keyless = await evaluatePluginSetup(plugin, current)
    const missing = keyless.issues.find((issue) => issue.id === 'credential:venice')
    assert(!keyless.configured && missing?.action === 'Add the API key' && missing.href === '/settings/providers', JSON.stringify(keyless.issues))
    settings.agents['image-edit'].model = ''
    const unchosen = (await evaluatePluginSetup(plugin, current)).issues.find((issue) => issue.id === 'image-edit')
    assert(unchosen?.action === 'Choose its model' && unchosen.href.includes('plugin=image-edit'), 'a missing model is fixed on the plugin\'s own page')
    const plugins = current.documents.find((document) => document.id === 'app/plugins')!
    plugins.value = { entries: { ...(plugins.value as { entries: Record<string, unknown> }).entries, 'image-edit': { enabled: false } } }
    const off = await evaluatePluginSetup(plugin, current)
    assert(!off.enabled && !off.configured && off.issues.some((issue) => issue.id === 'disabled'))
  })
})

test('the settings page prepares missing services and models; not running yet is reported apart and never blocks', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const current = await capture(engine)
    let ready = false, installed = 0
    const service = createPluginSetupService({
      manifests: [plugin], capture: async () => structuredClone(current),
      runtime: async () => ({ ready, issues: ready ? [] : [{ id: 'service:comfyui', label: 'Image engine', message: 'It is not running.', action: 'Open runtime setup', href: '/settings/setup' }] }),
      install: async () => { installed++; ready = true },
    })
    const before = await service.read(plugin.id)
    assert(before.configured && !before.ready && before.issues.length === 0 && before.runtime?.issues[0]?.id === 'service:comfyui', JSON.stringify(before))
    assert((await service.list())[0].ready, 'the app-wide list opens it without checking services')
    assert((await service.install(plugin.id)).ready && installed === 1)
    delete current.credentials['providers.venice.apiKey']
    await rejects(() => service.install(plugin.id), 'Configure this plugin')
  })
})

test('a required plugin is always enabled and works once nothing it needs is missing', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const current = await capture(engine)
    const plugins = current.documents.find((document) => document.id === 'app/plugins')!
    plugins.value = { entries: { ...(plugins.value as { entries: Record<string, unknown> }).entries, 'model-library': { enabled: false } } }
    const status = await evaluatePluginSetup(modelLibraryManifest, current)
    assert(status.required && status.enabled && status.configured, JSON.stringify(status.issues))
  })
})

test('plugin setup treats an enabled custom provider with an optional key as ready, and flags missing address or required key', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const current = await capture(engine)
    const app = current.documents.find((document) => document.id === 'app/settings')!.value as unknown as AppSettings
    app.customProviders = [{
      id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
      apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
      enabled: true, parallel: true, maxParallel: 2,
    }]
    app.agents['image-edit'] = { ...app.agents['image-edit'], provider: 'custom-local', model: 'local-model' }
    current.credentials = {}
    const ok = await evaluatePluginSetup(plugin, current)
    assert(ok.configured && ok.issues.length === 0, JSON.stringify(ok.issues))
    app.customProviders[0]!.baseUrl = ''
    const noUrl = await evaluatePluginSetup(plugin, current)
    assert(!noUrl.configured && noUrl.issues.some((issue) => issue.id === 'address:custom-local'), JSON.stringify(noUrl.issues))
    app.customProviders[0]!.baseUrl = 'http://local.fixture:8000/v1'
    app.customProviders[0]!.apiKey = 'required'
    const noKey = await evaluatePluginSetup(plugin, current)
    assert(!noKey.configured && noKey.issues.some((issue) => issue.id === 'credential:custom-local'), JSON.stringify(noKey.issues))
    current.credentials['providers.custom-local.apiKey'] = 'secret-key'
    const withKey = await evaluatePluginSetup(plugin, current)
    assert(withKey.configured && withKey.issues.length === 0, JSON.stringify(withKey.issues))
  })
})
