import { test } from 'bun:test'
import { prepareSecretChange, readSecretFile } from '../../src/lib/secrets-store.ts'
import { parseServiceSettings } from '../../src/lib/services/config.ts'
import { withSettingsFixture } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejected(operation: () => Promise<unknown>) { let failed = false; try { await operation() } catch { failed = true }; assert(failed) }

test('global settings and private service credentials commit together and stale revisions touch neither', () => withSettingsFixture(async ({ engine, global }) => {
  const before = await engine.read('global', 'app/services')
  const saved = await engine.updateGlobalWithFiles('app/services', before.source, (value) => {
    const settings = parseServiceSettings(value)
    settings.connections.comfyui.configuration = { performance: 'autotune' }
    return settings
  }, async (files) => [await prepareSecretChange(files, 'services.comfyui.apiKey', 'fixture-private-key')])
  assert(parseServiceSettings(saved.value).connections.comfyui.configuration.performance === 'autotune')
  assert((await readSecretFile(global)).secrets['services.comfyui.apiKey'] === 'fixture-private-key')
  let prepared = false
  await rejected(() => engine.updateGlobalWithFiles('app/services', before.source, (value) => value, async () => { prepared = true; return [] }))
  assert(!prepared && (await engine.read('global', 'app/services')).source === saved.source)
  assert(!JSON.stringify(await engine.export('global')).includes('fixture-private-key'))
}))

test('failed private writes roll back the related settings document and baseline', () => withSettingsFixture(async ({ engine, global }) => {
  const before = await engine.read('global', 'app/services')
  const original = global.write
  global.write = async (path, ...args) => { if (path === 'private/secrets.json') throw new Error('Fixture write failure'); return original(path, ...args) }
  try {
    await rejected(() => engine.updateGlobalWithFiles('app/services', before.source, (value) => {
      const settings = parseServiceSettings(value); settings.connections.comfyui.configuration = { performance: 'autotune' }; return settings
    }, async (files) => [await prepareSecretChange(files, 'services.comfyui.apiKey', 'fixture-private-key')]))
    assert((await engine.read('global', 'app/services')).source === before.source)
    assert(!(await readSecretFile(global)).secrets['services.comfyui.apiKey'])
  } finally { global.write = original }
}))

test('related-file transactions cannot overwrite settings metadata or escape private namespaces', () => withSettingsFixture(async ({ engine }) => {
  const before = await engine.read('global', 'app/services')
  for (const path of ['settings/app/settings.json', 'settings-meta/app/services.json', 'private/../settings/app/services.json']) {
    await rejected(() => engine.updateGlobalWithFiles('app/services', before.source, (value) => value, async () => [{ path, bytes: new Uint8Array(), type: 'application/json', maxBytes: 10 }]))
    assert((await engine.read('global', 'app/services')).source === before.source)
  }
}))
