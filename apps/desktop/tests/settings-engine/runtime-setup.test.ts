import { test } from 'bun:test'
import { withSettingsFixture } from '../support/settings.ts'
import { createSetupRepository } from '../../src/server/setup/repository.ts'
import { readSecretFile } from '../../src/lib/secrets-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejects(run: () => Promise<unknown>) { try { await run() } catch { return }; throw new Error('Expected rejection') }

test('runtime library settings and required source keys commit together and exclude credentials from settings export', () => withSettingsFixture(async ({ engine, global }) => {
  const repository = createSetupRepository({ engine, finish: async () => {} })
  const before = await repository.snapshot()
  assert(before.evidence.issues.some((issue) => issue.id === 'library:credential:hf'))
  assert(before.evidence.issues.some((issue) => issue.id === 'library:credential:civitai'))
  const saved = await repository.configureWeightroom({ revision: before.revision, home: '/fixture/models', credentials: { hf: 'fixture-hf-token', civitai: 'fixture-civitai-token' } })
  assert(saved.connections[saved.runtime.libraryService].configuration.home === '/fixture/models')
  assert(saved.sourceCredentials.hf === 'fixture-hf-token' && saved.sourceCredentials.civitai === 'fixture-civitai-token')
  assert(!saved.evidence.issues.some((issue) => issue.id.startsWith('library:')))
  assert(!JSON.stringify(await engine.export('global')).includes('fixture-hf-token'))
  await rejects(() => repository.configureWeightroom({ revision: before.revision, home: '/fixture/changed', credentials: { hf: 'stale-token' } }))
  assert((await readSecretFile(global)).secrets['services.weightroom.hfToken'] === 'fixture-hf-token')
  assert((await repository.snapshot()).connections.weightroom.configuration.home === '/fixture/models')
}))

test('runtime services commit under one CAS and cannot touch the library or unknown services', () => withSettingsFixture(async ({ engine }) => {
  const repository = createSetupRepository({ engine, finish: async () => {} })
  const before = await repository.snapshot()
  const comfyui = { ...before.connections.comfyui, computeBackend: null }
  const saved = await repository.configureServices({ revision: before.revision, connections: { comfyui } })
  assert(saved.connections.comfyui.computeBackend === null && saved.revision !== before.revision)
  await rejects(() => repository.configureServices({ revision: before.revision, connections: { comfyui: before.connections.comfyui } }))
  await rejects(() => repository.configureServices({ revision: saved.revision, connections: { weightroom: saved.connections.weightroom } }))
  await rejects(() => repository.configureServices({ revision: saved.revision, connections: { comfyui: before.connections.comfyui }, credentials: { comfyui: 'not-remote' } }))
  assert((await repository.snapshot()).revision === saved.revision)
}))

test('runtime receipt ignores app preferences but changes for library credential rotation', () => withSettingsFixture(async ({ engine }) => {
  const { evaluateSetupState, createSetupSnapshotReader } = await import('../../src/server/setup/service.ts')
  const repository = createSetupRepository({ engine, finish: async () => {} })
  const before = await repository.snapshot()
  await repository.configureWeightroom({ revision: before.revision, home: '/fixture/models', credentials: { hf: 'fixture-hf', civitai: 'fixture-civitai' } })
  const saved = await repository.snapshot()
  const capture = await createSetupSnapshotReader(engine)()
  const base = await evaluateSetupState(capture)
  const changed = structuredClone(capture)
  changed.documents.find((item) => item.id === 'app/settings')!.value = { plugin: 'choice-only' }
  assert((await evaluateSetupState(changed)).fingerprint === base.fingerprint)
  const library = structuredClone(capture); library.credentials['services.weightroom.hfToken'] = 'rotated-hf'
  assert((await evaluateSetupState(library)).fingerprint !== base.fingerprint)
}))
