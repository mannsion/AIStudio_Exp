import { test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { unzipSync } from 'fflate'
import { canonicalSettingsJson, decodeSettingsDocument, MAX_SETTINGS_DOCUMENTS, MAX_SETTINGS_TOTAL_BYTES } from '../../src/lib/settings-engine/documents.ts'
import type { SettingsEngine, SettingsScope, SettingsValue } from '../../src/lib/settings-engine/types.ts'
import { SETTINGS_ARCHIVE } from '../../src/lib/settings-engine/export.ts'
import { readDefaultSettings, defaultSettingsDirectory } from '../../src/server/settings-engine/defaults.ts'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createSettingsArchive, createSettingsExporter } from '../../src/server/settings-engine/export.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { createDiskFileStore, StorageLockedError } from '../../src/server/storage/file-store.ts'
import { withSettingsFixture } from '../support/settings.ts'

const encoder = new TextEncoder()
const decoder = new TextDecoder()
const STORE_ID = 'f4c7959e-fb12-4f38-88c6-ae14a7612178'
const OTHER_ID = '9187d943-905d-4967-ac8b-f4b2c9c94f78'
const record = (value: SettingsValue) => value as Record<string, unknown>

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, message: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(message), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

function pausedExport(engine: Pick<SettingsEngine, 'export'>) {
  const entered = deferred()
  const release = deferred()
  return {
    entered: entered.promise,
    release: release.resolve,
    engine: { async export(scope: SettingsScope) {
      const sources = await engine.export(scope)
      entered.resolve()
      await release.promise
      return sources
    } },
  }
}

function sessionFixture(engine: Pick<SettingsEngine, 'export'>) {
  let workspace: { storeId: string } | null = { storeId: STORE_ID }
  let globalLocked = false
  const stops = new Set<() => Promise<void>>()
  const exportSettings = createSettingsExporter({
    engine,
    activeWorkspace: () => workspace,
    assertStorageReady: async () => { if (globalLocked) throw new StorageLockedError('Storage is unavailable.') },
    beforeWorkspaceChange: (stop) => { stops.add(stop); return () => { stops.delete(stop) } },
  })
  return {
    exportSettings, stops,
    setWorkspace: (next: { storeId: string } | null) => { workspace = next },
    lockGlobal: () => { globalLocked = true },
    beforeChange: async () => { for (const stop of stops) await stop() },
  }
}

test('settings archive contains the complete versioned tree and excludes credentials, runtime state and workspace content', () => withSettingsFixture(async ({ engine, global, workspace }) => {
  await engine.update('global', 'app/ui', (value) => ({ ...record(value), theme: 'dark' }))
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  await engine.update('workspace', 'agents/toolsets/research', () => '# Research\n\n## Instructions\nKeep café and 中文 in the result.')
  for (const [store, path] of [[global, 'private/secrets.json'], [global, 'state/ui/remembered.json'], [workspace, 'assets/private.txt'], [workspace, 'aistudio.workspace.json']] as const) {
    await store.write(path, encoder.encode('PRIVATE_CONTENT'), 'text/plain', 1024)
  }
  const before = await workspace.list('')
  const archive = await createSettingsArchive(engine, 'workspace')
  const entries = unzipSync(archive)
  const defaults = await readDefaultSettings(defaultSettingsDirectory())
  assert(canonicalSettingsJson(Object.keys(entries).sort()) === canonicalSettingsJson(Object.keys(defaults).sort()))
  const parsed = Object.fromEntries(Object.entries(entries).map(([path, bytes]) => [path, decodeSettingsDocument(path, decoder.decode(bytes))]))
  for (const document of Object.values(parsed)) validateSetting(document, Object.values(parsed))
  validateSettingsSet(Object.values(parsed))
  assert(record(parsed['workspace/settings.json'].value).nsfw === true)
  assert(record(parsed['app/ui.json'].value).theme === 'dark')
  assert(String(parsed['agents/toolsets/research.md'].value).includes('Keep café and 中文'))
  assert(String(parsed['agents/toolsets/research.md'].value).includes('## Tool: ask_research'), 'Missing sections inherit their complete default source')
  const contents = Object.values(entries).map((bytes) => decoder.decode(bytes)).join('\n')
  assert(!contents.includes('PRIVATE_CONTENT'))
  assert(!Object.keys(entries).some((path) => /^(private|state|assets|settings-meta)\//.test(path)))
  assert(canonicalSettingsJson(await workspace.list('')) === canonicalSettingsJson(before), 'Export does not alter workspace files')
  const repeated = await createSettingsArchive(engine, 'workspace')
  assert(archive.length === repeated.length && archive.every((byte, index) => byte === repeated[index]), 'Identical settings produce identical ZIPs')
}))

test('settings archive extracts directly into usable defaults with the same effective settings', () => withSettingsFixture(async ({ engine, root }) => {
  await engine.update('global', 'app/ui', (value) => ({ ...record(value), theme: 'light' }))
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  const entries = unzipSync(await createSettingsArchive(engine, 'workspace'))
  const directory = join(root, 'extracted-defaults')
  for (const [path, bytes] of Object.entries(entries)) {
    const parts = path.split('/')
    await mkdir(join(directory, ...parts.slice(0, -1)), { recursive: true })
    await writeFile(join(directory, ...parts), bytes)
  }
  const global = createDiskFileStore(join(root, 'fresh-global'))
  const workspace = createDiskFileStore(join(root, 'fresh-workspace'))
  const fresh = createSettingsEngine({ global: async () => global, workspace: () => workspace, defaults: () => readDefaultSettings(directory), validate: validateSetting, validateSet: validateSettingsSet })
  const expected = Object.fromEntries(Object.entries(entries).map(([path, bytes]) => [path, decoder.decode(bytes)]))
  assert(canonicalSettingsJson(await fresh.export('workspace')) === canonicalSettingsJson(expected))
  assert((await fresh.list('workspace')).every((document) => document.inherited))
}))

test('settings archive bounds document count and aggregate uncompressed bytes', async () => {
  const tooMany = Object.fromEntries(Array.from({ length: MAX_SETTINGS_DOCUMENTS + 1 }, (_, index) => [`agents/fixture-${index}.md`, 'text']))
  await rejects(() => createSettingsArchive({ export: async () => tooMany }, 'global'), 'Too many settings documents')
  await rejects(() => createSettingsArchive({ export: async () => ({ 'app/settings.json': 'x'.repeat(MAX_SETTINGS_TOTAL_BYTES + 1) }) }, 'global'), 'export size limit')
})

test('settings export returns private ZIP attachments for both scopes and cleans its workspace guard', () => withSettingsFixture(async ({ engine }) => {
  const session = sessionFixture(engine)
  for (const scope of ['workspace', 'global'] as const) {
    const response = await session.exportSettings(scope, scope === 'workspace' ? STORE_ID : undefined)
    assert(response.ok && response.headers.get('content-type') === 'application/zip')
    assert(response.headers.get('content-disposition') === `attachment; filename="${SETTINGS_ARCHIVE}"`)
    assert(response.headers.get('cache-control') === 'no-store' && response.headers.get('x-content-type-options') === 'nosniff')
    const bytes = new Uint8Array(await response.arrayBuffer())
    assert(response.headers.get('content-length') === String(bytes.length))
    assert(Object.keys(unzipSync(bytes)).includes('app/settings.json'))
    assert(session.stops.size === 0)
  }
  await rejects(() => session.exportSettings('workspace', OTHER_ID), 'workspace changed')
  session.setWorkspace(null)
  assert(await rejects(() => session.exportSettings('workspace', STORE_ID), 'workspace changed') instanceof StorageLockedError)
  assert((await session.exportSettings('global')).ok, 'Global export requires no active workspace')
}))

test('settings export cancels on request abort or workspace transition and never starts pre-aborted reads', () => withSettingsFixture(async ({ engine }) => {
  for (const mode of ['request', 'transition'] as const) {
    const paused = pausedExport(engine)
    const session = sessionFixture(paused.engine)
    const controller = new AbortController()
    const exporting = session.exportSettings('workspace', STORE_ID, controller.signal)
    await paused.entered
    if (mode === 'request') controller.abort(new Error('Download cancelled.'))
    else await session.beforeChange()
    paused.release()
    await rejects(() => exporting, mode === 'request' ? 'Download cancelled' : 'workspace changed')
    assert(session.stops.size === 0)
  }
  const controller = new AbortController()
  controller.abort(new Error('Already cancelled.'))
  let reads = 0
  await rejects(() => createSettingsArchive({ export: async () => { reads++; return {} } }, 'global', controller.signal), 'Already cancelled')
  assert(reads === 0)
}))

test('settings export rejects workspace close or reopen and a global lock after its snapshot', () => withSettingsFixture(async ({ engine }) => {
  for (const mode of ['close', 'reopen', 'global-lock'] as const) {
    const paused = pausedExport(engine)
    const session = sessionFixture(paused.engine)
    const exporting = session.exportSettings('workspace', STORE_ID)
    await paused.entered
    if (mode === 'close') session.setWorkspace(null)
    else if (mode === 'reopen') session.setWorkspace({ storeId: STORE_ID })
    else session.lockGlobal()
    paused.release()
    await rejects(() => exporting, mode === 'global-lock' ? 'Storage is unavailable' : 'workspace was closed')
    assert(session.stops.size === 0)
  }
  const paused = pausedExport(engine)
  const session = sessionFixture(paused.engine)
  const exporting = session.exportSettings('global')
  await paused.entered
  assert(session.stops.size === 0, 'Global export is independent of workspace transitions')
  session.setWorkspace(null)
  await session.beforeChange()
  paused.release()
  assert((await exporting).ok)
}))
