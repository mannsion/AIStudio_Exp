import { test } from 'bun:test'
import { createSetupService, createSetupSnapshotReader, evaluateSetupState } from '../../src/server/setup/service.ts'
import { setupRepositoryResponse } from '../../src/server/setup/repository.ts'
import { parseServiceSettings } from '../../src/lib/services/config.ts'
import { serviceCredentialId } from '../../src/lib/services/config.ts'
import { prepareSecretChange, SECRETS_FILE } from '../../src/lib/secrets-store.ts'
import { createGlobalStateStore } from '../../src/server/global-store/state.ts'
import { encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { desktopBootstrap } from '../../src/lib/policies/bootstrap.ts'
import { type FileStore, StorageLockedError } from '../../src/server/storage/file-store.ts'
import { withSettingsFixture } from '../support/settings.ts'
import type { SetupConfigurationRepository } from '../../../../infrastructure/conductor/contracts/setup.ts'
import { weightroomSourceCredentialId } from '../../../../infrastructure/conductor/contracts/weightroom.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('runtime setup revalidates its own requirements independently of plugin agents', () => withSettingsFixture(async ({ engine }) => {
  let receipt: { fingerprint: string; completedAt: string } | null = null
  const credentials = { [weightroomSourceCredentialId('weightroom', 'hf')]: 'fixture-hf-token', [weightroomSourceCredentialId('weightroom', 'civitai')]: 'fixture-civitai-token' }
  const setup = createSetupService({ snapshot: async () => ({ documents: await engine.snapshot('global'), credentials, receipt }), writeReceipt: async (value) => { receipt = value } })
  const initial = await setup.state()
  assert(!initial.complete && initial.issues.some((issue) => issue.id === 'library:home') && initial.issues.some((issue) => issue.id === 'device:comfyui'))
  assert(!initial.issues.some((issue) => issue.id === 'backend' || issue.id === 'image-edit'))
  const configure = (device: string) => engine.update('global', 'app/services', (value) => {
    const settings = parseServiceSettings(value)
    settings.connections.weightroom.configuration.home = '/fixture/model-library'
    settings.connections.comfyui.device = { kind: 'nvidia', id: device }
    return settings
  })
  await configure('GPU-11111111-1111-1111-1111-111111111111')
  const configured = await setup.state()
  assert(!configured.issues.length && !configured.complete)
  assert((await setup.complete(configured.fingerprint)).complete)
  await engine.update('global', 'app/settings', (value) => {
    const settings = structuredClone(value) as { agents: Record<string, { model: string }> }
    settings.agents['image-edit'].model = 'plugin-specific-choice'
    return settings
  })
  assert((await setup.state()).complete, 'Plugin agent choices must not invalidate runtime setup')
  await configure('GPU-22222222-2222-2222-2222-222222222222')
  assert(!(await setup.state()).complete, 'A receipt cannot bypass a later changed device')
}))

test('private setup repository requires a server credential before reading configuration', async () => {
  let reads = 0
  const repository = { snapshot: async () => { reads++; throw new Error('Fixture read reached') } } as unknown as SetupConfigurationRepository
  const denied = await setupRepositoryResponse(new Request('http://app/api/internal/setup'), repository, 'fixture-server-token')
  assert(denied.status === 401 && reads === 0)
  const accepted = await setupRepositoryResponse(new Request('http://app/api/internal/setup', { headers: { authorization: 'Bearer fixture-server-token' } }), repository, 'fixture-server-token')
  assert(accepted.status === 409 && reads === 1)
})

test('setup captures connections, credentials and receipt before a concurrent configuration transaction can commit', () => withSettingsFixture(async ({ engine, global }) => {
  const key = serviceCredentialId('comfyui')
  const initial = await engine.read('global', 'app/services')
  const first = await engine.updateGlobalWithFiles('app/services', initial.source, (value) => {
    const settings = parseServiceSettings(value)
    settings.connections.comfyui.configuration = { performance: 'autotune' }
    return settings
  }, async (files) => [await prepareSecretChange(files, key, 'first-fixture-key')])
  const receipt = { fingerprint: 'a'.repeat(64), completedAt: '2026-01-01T00:00:00.000Z' }
  await createGlobalStateStore(global).write('setup', receipt)
  const reached = Promise.withResolvers<void>()
  const release = Promise.withResolvers<void>()
  const originalRead = global.read.bind(global)
  let pause = true
  global.read = async (path, limit) => {
    if (pause && path === SECRETS_FILE) { pause = false; reached.resolve(); await release.promise }
    return originalRead(path, limit)
  }
  const read = createSetupSnapshotReader(engine)
  const pending = read()
  await reached.promise
  let changed = false
  const write = engine.updateGlobalWithFiles('app/services', first.source, (value) => {
    changed = true
    const settings = parseServiceSettings(value)
    settings.connections.comfyui.configuration = { performance: 'fp16_accumulation' }
    return settings
  }, async (files) => [await prepareSecretChange(files, key, 'second-fixture-key')])
  try {
    await new Promise((done) => setTimeout(done, 0))
    assert(!changed, 'the writer must wait for the complete private capture')
  } finally { release.resolve() }
  const captured = await pending
  await write
  assert(parseServiceSettings(captured.documents.find((document) => document.id === 'app/services')!.value).connections.comfyui.configuration.performance === 'autotune')
  assert(captured.credentials[key] === 'first-fixture-key' && captured.receipt?.fingerprint === receipt.fingerprint)
  const next = await read()
  assert(parseServiceSettings(next.documents.find((document) => document.id === 'app/services')!.value).connections.comfyui.configuration.performance === 'fp16_accumulation')
  assert(next.credentials[key] === 'second-fixture-key')
  assert(!JSON.stringify(await evaluateSetupState(next)).includes('fixture-key'), 'public setup evidence must exclude credential material')
}))

test('setup retries an externally changed store revision and rejects an unavailable store during private capture', () => withSettingsFixture(async ({ engine, global }) => {
  const store: FileStore = global
  let revision = 0
  let locked = false
  store.revision = async () => { if (locked) throw new StorageLockedError(); return revision }
  const initial = await engine.read('global', 'app/services')
  const value = parseServiceSettings(initial.value)
  value.connections.comfyui.configuration = { performance: 'autotune' }
  const source = encodeSettingsDocument({ ...initial, value })
  const key = serviceCredentialId('comfyui')
  const secret = await prepareSecretChange(global, key, 'replacement-fixture-key')
  const originalRead = global.read.bind(global)
  let changed = false
  global.read = async (path, limit) => {
    if (!changed && path === SECRETS_FILE) {
      changed = true
      await global.write('settings/app/services.json', new TextEncoder().encode(source), 'application/json', desktopBootstrap.settings.documentBytes)
      await global.write(secret.path, secret.bytes!, secret.type, secret.maxBytes)
      revision++
    }
    return originalRead(path, limit)
  }
  const read = createSetupSnapshotReader(engine)
  const captured = await read()
  assert(captured.documents.find((document) => document.id === 'app/services')!.source === source)
  assert(captured.credentials[key] === 'replacement-fixture-key')
  global.read = async (path, limit) => { const bytes = await originalRead(path, limit); if (path === 'state/setup.json') locked = true; return bytes }
  let rejected = false
  try { await read() } catch (error) { rejected = error instanceof StorageLockedError }
  assert(rejected, 'a capture cannot return private material after its store becomes unavailable')
}))

test('setup evidence ignores tuning options but changes with the compute device', () => withSettingsFixture(async ({ engine }) => {
  const read = createSetupSnapshotReader(engine)
  const fingerprint = async () => (await evaluateSetupState(await read())).fingerprint
  const change = async (mutate: (settings: ReturnType<typeof parseServiceSettings>) => void) => {
    const current = await engine.read('global', 'app/services')
    await engine.updateGlobalWithFiles('app/services', current.source, (value) => { const settings = parseServiceSettings(value); mutate(settings); return settings }, async () => [])
  }
  const base = await fingerprint()
  await change((settings) => { settings.connections.comfyui.configuration = { performance: 'autotune' } })
  assert(await fingerprint() === base, 'a tuning option is never evidence')
  await change((settings) => { settings.connections.comfyui.device = { kind: 'nvidia', id: 'GPU-11111111-1111-1111-1111-111111111111' } })
  assert(await fingerprint() !== base, 'choosing a device changes the evidence')
}))
