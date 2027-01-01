import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { prepareSecretChanges, readSecretFile } from '../../src/lib/secrets-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejected(run: () => Promise<unknown>) { try { await run() } catch { return }; throw new Error('Expected rejection') }
async function fixture(run: (engine: ReturnType<typeof createSettingsEngine>, store: ReturnType<typeof createDiskFileStore>) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-global-transaction-'))
  const store = createDiskFileStore(root)
  const engine = createSettingsEngine({ global: async () => store, workspace: () => null,
    defaults: async () => Object.fromEntries(['app/first', 'app/second'].map((id) => [`${id}.json`, encodeSettingsDocument({ id, kind: 'json', version: 1, value: { choice: 1 } })])),
    validateSet: (documents) => { const choices = documents.map((document) => (document.value as { choice: number }).choice); assert(choices[0] === choices[1], 'Both related choices must agree.') },
  })
  try { await engine.initialize(); await run(engine, store) } finally { await rm(root, { recursive: true, force: true }) }
}

test('multi-document settings transactions validate the whole candidate set and commit all credentials together', () => fixture(async (engine, store) => {
  const before = await engine.list('global')
  await engine.updateGlobalDocumentsWithFiles(before.map((document) => ({ id: document.id, expectedSource: document.source, mutate: () => ({ choice: 2 }) })), async (files) => [await prepareSecretChanges(files, { 'sources.hf': 'fixture-hf', 'sources.civitai': 'fixture-civitai' })])
  assert((await engine.list('global')).every((document) => (document.value as { choice: number }).choice === 2))
  const secrets = await readSecretFile(store)
  assert(secrets.secrets['sources.hf'] === 'fixture-hf' && secrets.secrets['sources.civitai'] === 'fixture-civitai')
  assert(!JSON.stringify(await engine.export('global')).includes('fixture-hf'))
  let prepared = false
  await rejected(() => engine.updateGlobalDocumentsWithFiles(before.map((document) => ({ id: document.id, expectedSource: document.source, mutate: () => ({ choice: 3 }) })), async () => { prepared = true; return [] }))
  assert(!prepared && (await engine.list('global')).every((document) => (document.value as { choice: number }).choice === 2))
}))

test('invalid multi-document candidates and failed private writes leave every source unchanged', () => fixture(async (engine, store) => {
  const before = await engine.list('global')
  let prepared = false
  await rejected(() => engine.updateGlobalDocumentsWithFiles(before.map((document, index) => ({ id: document.id, expectedSource: document.source, mutate: () => ({ choice: index + 2 }) })), async () => { prepared = true; return [] }))
  assert(!prepared)
  const write = store.write
  store.write = async (path, ...args) => { if (path === 'private/secrets.json') throw new Error('Fixture commit failure'); return write(path, ...args) }
  await rejected(() => engine.updateGlobalDocumentsWithFiles(before.map((document) => ({ id: document.id, expectedSource: document.source, mutate: () => ({ choice: 2 }) })), async (files) => [await prepareSecretChanges(files, { 'sources.hf': 'fixture-hf' })]))
  store.write = write
  assert(JSON.stringify((await engine.list('global')).map((document) => document.source)) === JSON.stringify(before.map((document) => document.source)))
  assert(!(await readSecretFile(store)).secrets['sources.hf'])
}))
