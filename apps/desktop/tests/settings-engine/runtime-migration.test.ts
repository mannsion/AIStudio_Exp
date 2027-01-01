import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { encodeSettingsDocument, decodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
test('runtime migration retires the legacy model backend and its model sources', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-runtime-migration-'))
  const current = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...current }
  const services = decodeSettingsDocument('app/services.json', current['app/services.json'])
  const serviceValue = structuredClone(services.value) as Record<string, unknown>
  serviceValue.backend = null; serviceValue.modelSources = {}
  ;(serviceValue.connections as Record<string, unknown>).retired = { mode: 'local', url: '', device: null, computeBackend: null, configuration: { model: 'existing/library-model.gguf' } }
  legacy['app/services.json'] = encodeSettingsDocument({ ...services, version: 1, value: serviceValue })
  const startup = decodeSettingsDocument('app/startup.json', current['app/startup.json'])
  legacy['app/startup.json'] = encodeSettingsDocument({ ...startup, version: 1, value: { required: true, requiredServices: ['weightroom', 'comfyui', 'browser'], requiredAgents: [], proxyAgentRequirements: [], requiredModelGroups: ['image', 'mesh'], providerServices: {}, proxyToolsetServices: {} } })
  let defaults = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({ global: async () => store, workspace: () => null, defaults: async () => defaults, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    defaults = current; validate = true
    await engine.synchronizeGlobal()
    const result = await engine.list('global')
    const migrated = result.find((document) => document.id === 'app/services')!.value as Record<string, unknown> & { connections: Record<string, unknown> }
    assert(!Object.hasOwn(migrated, 'backend') && !Object.hasOwn(migrated, 'modelSources') && !Object.hasOwn(migrated.connections, 'retired'))
    assert(!Object.hasOwn(result.find((document) => document.id === 'app/startup')!.value as object, 'requiredAgents'))
    await engine.synchronizeGlobal()
    assert(JSON.stringify(await engine.list('global')) === JSON.stringify(result), 'Migration is idempotent after retirement.')
  } finally { await rm(root, { recursive: true, force: true }) }
})
