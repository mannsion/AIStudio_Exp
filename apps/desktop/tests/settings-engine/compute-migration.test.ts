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

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
test('version3 explicit NVIDIA choices migrate once to CUDA without changing their GPU or configuration', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-compute-migration-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const services = decodeSettingsDocument('app/services.json', shipped['app/services.json'])
  const oldValue = structuredClone(services.value) as Record<string, unknown>
  for (const connection of Object.values(oldValue.connections as Record<string, Record<string, unknown>>)) delete connection.computeBackend
  legacy['app/services.json'] = encodeSettingsDocument({ ...services, version: 3, value: oldValue })
  let source = legacy, validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({ global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings, validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) } })
  try {
    await engine.initialize()
    const before = (await engine.list('global')).find((document) => document.id === 'app/services')!
    const selected = structuredClone(before.value) as { connections: Record<string, { mode: string; url: string; device: unknown; configuration: Record<string, string> }> }
    Object.assign(selected.connections.comfyui, { mode: 'local', device: { kind: 'nvidia', id: 'GPU-11111111-1111-1111-1111-111111111111' } })
    await engine.save('global', 'app/services', encodeSettingsDocument({ ...before, value: selected }))
    await store.write('private/fixture.json', new TextEncoder().encode('{"fixture":"preserved"}'), 'application/json', 1000)
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/services')!
    const value = migrated.value as { connections: Record<string, { mode: string; device: unknown; computeBackend: string | null; configuration: Record<string, string> }> }
    assert(value.connections.comfyui.computeBackend === 'cuda' && JSON.stringify(value.connections.comfyui.configuration) === JSON.stringify(selected.connections.comfyui.configuration))
    assert((value.connections.comfyui.device as { id: string }).id === (selected.connections.comfyui.device as { id: string }).id)
    assert(value.connections.browser.computeBackend === null)
    assert(new TextDecoder().decode((await store.read('private/fixture.json', 1000))!) === '{"fixture":"preserved"}')
    await engine.synchronizeGlobal()
    assert((await engine.list('global')).find((document) => document.id === 'app/services')!.source === migrated.source)
    value.connections.comfyui.computeBackend = null
    await engine.save('global', 'app/services', encodeSettingsDocument({ ...migrated, value }))
    await engine.synchronizeGlobal()
    assert(((await engine.list('global')).find((document) => document.id === 'app/services')!.value as typeof value).connections.comfyui.computeBackend === null, 'A deliberate version4 incomplete choice must never be silently filled by migration.')
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('changing a required compute backend changes runtime evidence instead of silently retaining its accepted setup', async () => {
  const { withSettingsFixture } = await import('../support/settings.ts')
  const { createSetupSnapshotReader, evaluateSetupState } = await import('../../src/server/setup/service.ts')
  await withSettingsFixture(async ({ engine }) => {
    const capture = await createSetupSnapshotReader(engine)()
    const before = await evaluateSetupState(capture)
    const services = capture.documents.find((document) => document.id === 'app/services')!.value as { connections: Record<string, { computeBackend: string | null }> }
    services.connections.comfyui.computeBackend = null
    const changed = await evaluateSetupState(capture)
    assert(changed.fingerprint !== before.fingerprint)
    assert(changed.issues.some((issue) => issue.id === 'backend:comfyui'))
  })
})

test('a saved connection for a retired service (NATS) is dropped on upgrade and the rest stays valid', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-retired-service-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const services = decodeSettingsDocument('app/services.json', shipped['app/services.json'])
  const oldValue = structuredClone(services.value) as { connections: Record<string, unknown> }
  oldValue.connections.nats = { mode: 'local', url: '', device: null, computeBackend: null, configuration: {} }
  let source: Record<string, string> = { ...shipped, 'app/services.json': encodeSettingsDocument({ ...services, version: 7, value: oldValue }) }
  let validate = false
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({ global: async () => store, workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings, validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) } })
  try {
    await engine.initialize()
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/services')!
    const connections = (migrated.value as { connections: Record<string, unknown> }).connections
    assert(!('nats' in connections) && 'conductor' in connections, JSON.stringify(Object.keys(connections)))
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})
