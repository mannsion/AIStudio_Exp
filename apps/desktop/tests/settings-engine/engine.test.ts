import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { unzipSync, zipSync } from 'fflate'
import { decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import type { SettingsDocument, SettingsValue } from '../../src/lib/settings-engine/types.ts'
import { createSettingsEngine, type SettingsEngineDependencies } from '../../src/server/settings-engine/engine.ts'
import { readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { type FileStore, StorageLockedError } from '../../src/server/storage/file-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function equal(actual: unknown, expected: unknown, message = 'Values differ') {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `${message}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}

async function rejects(operation: () => unknown | Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected rejection')
}

const encoder = new TextEncoder()
const decoder = new TextDecoder()
const json = (id: string, value: Record<string, unknown>, version = 1) => encodeSettingsDocument({ id, kind: 'json', version, value })
const markdown = (value: string, version = 1) => encodeSettingsDocument({ id: 'agents/session', kind: 'markdown', version, value })
const record = (value: SettingsValue) => value as Record<string, unknown>
const defaultMarkdown = '# Session\n\n## Instructions\nFollow the task.\n\n## Compaction\nRetain facts.\n'

function memoryStore() {
  const files = new Map<string, Uint8Array>()
  let revision = 0
  let locked = false
  let fail = false
  let reads = 0
  let revisions = 0
  let batches = 0
  const access = () => { if (locked) throw new StorageLockedError() }
  const store: FileStore = {
    key: `settings-engine-test:${crypto.randomUUID()}`,
    async revision() { access(); revisions++; return revision },
    async read(path, maxBytes) {
      access()
      reads++
      const bytes = files.get(path)
      if (bytes && bytes.byteLength > maxBytes) throw new Error('Fixture file exceeds limit.')
      return bytes?.slice() ?? null
    },
    async list(prefix) {
      access()
      return [...files].filter(([path]) => !prefix || path.startsWith(`${prefix}/`)).map(([path, bytes]) => ({ path, size: bytes.length, type: 'application/octet-stream', mtime: 0 }))
    },
    async write(path, bytes, _type, maxBytes) {
      access()
      if (bytes.byteLength > maxBytes) throw new Error('Fixture file exceeds limit.')
      files.set(path, bytes.slice())
      revision++
    },
    async remove(path) { access(); const existed = files.delete(path); if (existed) revision++; return Number(existed) },
    async apply(changes) {
      access()
      batches++
      assert(new Set(changes.map((change) => change.path)).size === changes.length, 'atomic batches cannot contain duplicate paths')
      const next = new Map(files)
      for (const change of changes) {
        if (change.bytes === null) next.delete(change.path)
        else {
          if (change.bytes.length > change.maxBytes) throw new Error('Fixture file exceeds limit.')
          next.set(change.path, change.bytes.slice())
        }
      }
      if (fail) { fail = false; throw new Error('Fixture commit failed.') }
      files.clear()
      for (const [path, bytes] of next) files.set(path, bytes)
      revision++
    },
  }
  return { store, files, lock: (value: boolean) => { locked = value }, failNext: () => { fail = true }, reads: () => reads, revisions: () => revisions, batches: () => batches }
}

function fixture(extra: Partial<SettingsEngineDependencies> = {}) {
  const global = memoryStore()
  const workspace = memoryStore()
  let active: FileStore | null = workspace.store
  const sources: Record<string, string> = {
    'app/settings.json': json('app/settings', { provider: 'llm-gate', parallel: false }),
    'app/ui.json': json('app/ui', { theme: 'system' }),
    'workspace/settings.json': json('workspace/settings', { nsfw: false, tree: { indent: 16, gap: 6 }, tabs: { limit: 20 } }),
    'agents/session.md': markdown(defaultMarkdown),
  }
  const deps: SettingsEngineDependencies = { global: async () => global.store, defaults: async () => ({ ...sources }), workspace: () => active, ...extra }
  const engine = createSettingsEngine(deps)
  return { engine, global, workspace, sources, deps, activate: (store: FileStore | null) => { active = store } }
}

test('settings engine initializes canonical global documents and leaves inherited workspace files absent', async () => {
  const { engine, global, workspace } = fixture()
  await engine.initialize()
  assert(global.batches() === 1, 'initial documents and baselines commit together')
  const globalList = await engine.list('global')
  const workspaceList = await engine.list('workspace')
  assert(globalList.length === 4 && globalList.every((item) => item.inherited))
  assert(workspaceList.length === 2 && workspaceList.every((item) => item.inherited))
  assert(workspace.files.size === 0, 'inheritance must not create workspace copies')
  const exported = await engine.export('workspace')
  equal(Object.keys(exported), ['agents/session.md', 'app/settings.json', 'app/ui.json', 'workspace/settings.json'])
  assert([...global.files.keys()].some((path) => path.startsWith('settings-meta/')))
  assert(!Object.keys(exported).some((path) => path.startsWith('settings-meta/')))
})

test('settings engine reconciles higher source versions by key, retains custom values and handles deletions', async () => {
  const { engine, sources } = fixture()
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), tree: { indent: 28, gap: 6 }, own: 'kept' }))
  sources['workspace/settings.json'] = json('workspace/settings', { nsfw: true, tree: { indent: 16, gap: 9 }, added: { enabled: true } }, 2)
  await engine.synchronizeGlobal()
  const current = await engine.read('global', 'workspace/settings')
  equal(current.value, { added: { enabled: true }, nsfw: true, own: 'kept', tree: { gap: 9, indent: 28 } })
  assert(current.version === 2 && current.conflicts.length === 0)
})

test('settings engine records same-key conflicts and resolves only conflicting incoming values', async () => {
  const { engine, sources } = fixture()
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), tree: { indent: 28, gap: 6 }, own: 'kept' }))
  sources['workspace/settings.json'] = json('workspace/settings', { nsfw: true, tree: { indent: 24, gap: 9 }, tabs: { limit: 20 } }, 2)
  await engine.synchronizeGlobal()
  const conflict = await engine.read('global', 'workspace/settings')
  assert(conflict.conflicts.length === 1 && conflict.conflicts[0].path === '/tree/indent')
  assert(record(record(conflict.value).tree as SettingsValue).indent === 28)
  const resolved = await engine.resolve('global', 'workspace/settings', 'incoming')
  equal(resolved.value, { nsfw: true, own: 'kept', tabs: { limit: 20 }, tree: { gap: 9, indent: 24 } })
  assert(resolved.conflicts.length === 0)
})

test('settings engine distinguishes deleted values from null and preserves current conflict choice', async () => {
  const { engine, sources } = fixture()
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), tabs: { limit: null } }))
  sources['workspace/settings.json'] = json('workspace/settings', { nsfw: false, tree: { indent: 16, gap: 6 } }, 2)
  await engine.synchronizeGlobal()
  const detail = await engine.read('global', 'workspace/settings')
  assert(detail.conflicts.length === 1 && detail.conflicts[0].incoming.exists === false)
  const resolved = await engine.resolve('global', 'workspace/settings', 'current')
  equal(record(resolved.value).tabs, { limit: null })
  assert(resolved.conflicts.length === 0)
  await engine.synchronizeGlobal()
  assert((await engine.read('global', 'workspace/settings')).conflicts.length === 0)
})

test('settings engine flags same-version edits and downgrades until explicit resolution or reset', async () => {
  const { engine, sources } = fixture()
  await engine.initialize()
  sources['app/ui.json'] = json('app/ui', { theme: 'dark' })
  await engine.synchronizeGlobal()
  const changed = await engine.read('global', 'app/ui')
  equal(changed.value, { theme: 'system' })
  assert(changed.conflicts[0].kind === 'source-version')
  await engine.resolve('global', 'app/ui', 'incoming')
  equal((await engine.read('global', 'app/ui')).value, { theme: 'dark' })
  sources['app/ui.json'] = json('app/ui', { theme: 'light' }, 3)
  await engine.synchronizeGlobal()
  sources['app/ui.json'] = json('app/ui', { theme: 'system' }, 2)
  await engine.synchronizeGlobal()
  const downgrade = await engine.read('global', 'app/ui')
  assert(downgrade.version === 3 && downgrade.conflicts[0].kind === 'source-version')
  const reset = await engine.reset('global', 'app/ui')
  assert(reset.version === 2 && reset.conflicts.length === 0)
  equal(reset.value, { theme: 'system' })
})

test('settings engine requires explicit retirement decisions when a default source disappears', async () => {
  const { engine, sources, global } = fixture()
  sources['workspace/optional.json'] = json('workspace/optional', { enabled: true })
  await engine.update('global', 'workspace/optional', () => ({ enabled: false, custom: 'preserved' }))
  delete sources['workspace/optional.json']
  await engine.synchronizeGlobal()
  const retired = await engine.read('global', 'workspace/optional')
  assert(retired.defaultSource === '' && retired.conflicts.length === 1 && retired.conflicts[0].incoming.exists === false)
  equal(retired.value, { custom: 'preserved', enabled: false })
  const kept = await engine.resolve('global', 'workspace/optional', 'current')
  assert(kept && kept.conflicts.length === 0)
  await engine.synchronizeGlobal()
  assert((await engine.read('global', 'workspace/optional')).conflicts.length === 0, 'an acknowledged retirement does not keep reappearing')
  await engine.update('global', 'workspace/optional', (value) => ({ ...record(value), custom: 'edited after retirement' }))
  assert(await engine.reset('global', 'workspace/optional') === null)
  assert(!global.files.has('settings/workspace/optional.json') && !global.files.has('settings-meta/workspace/optional.json'))
  await rejects(() => engine.read('global', 'workspace/optional'), 'Unknown')
})

test('settings engine workspace overrides survive global retirement until their own explicit choice', async () => {
  const { engine, sources, workspace } = fixture()
  sources['workspace/optional.json'] = json('workspace/optional', { enabled: true })
  await engine.update('workspace', 'workspace/optional', () => ({ enabled: false, local: 'kept' }))
  delete sources['workspace/optional.json']
  await engine.synchronizeGlobal()
  assert(await engine.resolve('global', 'workspace/optional', 'incoming') === null)
  const local = (await engine.list('workspace')).find((document) => document.id === 'workspace/optional')!
  assert(local && local.defaultSource === '' && local.conflicts[0].incoming.exists === false)
  equal(local.value, { enabled: false, local: 'kept' })
  assert(Object.hasOwn(await engine.export('workspace'), 'workspace/optional.json'), 'retained local configuration remains exportable')
  assert(await engine.resolve('workspace', 'workspace/optional', 'incoming') === null)
  assert(!workspace.files.has('settings/workspace/optional.json') && !workspace.files.has('settings-meta/workspace/optional.json'))
  assert(!Object.hasOwn(await engine.export('workspace'), 'workspace/optional.json'))
})

test('settings engine clears a pending retirement if the identical source returns', async () => {
  const { engine, sources } = fixture()
  const optional = json('workspace/optional', { enabled: true })
  sources['workspace/optional.json'] = optional
  await engine.initialize()
  delete sources['workspace/optional.json']
  await engine.synchronizeGlobal()
  assert((await engine.read('global', 'workspace/optional')).conflicts.length === 1)
  sources['workspace/optional.json'] = optional
  await engine.synchronizeGlobal()
  const restored = await engine.read('global', 'workspace/optional')
  assert(restored.conflicts.length === 0 && restored.inherited)
})

test('settings engine workspace baselines reconcile global edits even without a source version increment', async () => {
  const { engine } = fixture()
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), tree: { indent: 28, gap: 6 } }))
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), nsfw: true, tree: { indent: 16, gap: 9 } }))
  const inheritedChanges = await engine.read('workspace', 'workspace/settings')
  equal(inheritedChanges.value, { nsfw: true, tabs: { limit: 20 }, tree: { gap: 9, indent: 28 } })
  assert(inheritedChanges.version === 1 && inheritedChanges.conflicts.length === 0)
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), tree: { indent: 24, gap: 9 } }))
  assert((await engine.read('workspace', 'workspace/settings')).conflicts[0].path === '/tree/indent')
})

test('settings engine Markdown inherits missing sections and merges section changes without expanding templates', async () => {
  const { engine, sources } = fixture()
  const doc = await engine.read('workspace', 'agents/session')
  await engine.save('workspace', doc.id, encodeSettingsDocument({ ...doc, value: '# Session\n\n## Instructions\nCustom {{value}}.' }))
  let saved = await engine.read('workspace', doc.id)
  assert((saved.value as string).includes('## Compaction\nRetain facts.') && (saved.value as string).includes('{{value}}'))
  sources['agents/session.md'] = markdown('# Session\n\n## Instructions\nFollow the task.\n\n## Compaction\nRetain facts and decisions.\n\n## New section\nAdditive rule.', 2)
  await engine.synchronizeGlobal()
  saved = await engine.read('workspace', doc.id)
  assert((saved.value as string).includes('Custom {{value}}.') && (saved.value as string).includes('Retain facts and decisions.') && (saved.value as string).includes('Additive rule.'))
  assert(saved.version === 2 && saved.conflicts.length === 0)
})

test('settings engine serializes read-modify-write updates across engine instances', async () => {
  const fixtureValue = fixture()
  const other = createSettingsEngine(fixtureValue.deps)
  await Promise.all([fixtureValue.engine.initialize(), other.initialize()])
  const increment = (value: SettingsValue) => ({ ...record(value), count: Number(record(value).count ?? 0) + 1 })
  await Promise.all([fixtureValue.engine.update('global', 'app/ui', increment), other.update('global', 'app/ui', increment)])
  assert(record((await fixtureValue.engine.read('global', 'app/ui')).value).count === 2)
})

test('settings engine source saves reject concurrent editors with an already replaced baseline', async () => {
  const setup = fixture()
  const second = createSettingsEngine(setup.deps)
  await Promise.all([setup.engine.initialize(), second.initialize()])
  const loaded = await setup.engine.read('global', 'app/ui')
  const dark = encodeSettingsDocument({ ...loaded, value: { theme: 'dark' } })
  const light = encodeSettingsDocument({ ...loaded, value: { theme: 'light' } })
  const results = await Promise.allSettled([
    setup.engine.save('global', loaded.id, dark, loaded.source),
    second.save('global', loaded.id, light, loaded.source),
  ])
  assert(results[0].status === 'fulfilled', 'the first editor saves against the loaded baseline')
  assert(results[1].status === 'rejected' && String(results[1].reason).includes('changed since this draft was loaded'), 'the next queued editor cannot overwrite that save')
  const saved = await setup.engine.read('global', loaded.id)
  equal(saved.value, { theme: 'dark' })
  await rejects(() => setup.engine.save('global', loaded.id, light, ''), 'changed since this draft was loaded')
  assert((await setup.engine.read('global', loaded.id)).source === saved.source, 'an explicit empty baseline still requires a match')
})

test('settings engine source saves reject changed workspace parents and upgraded source versions', async () => {
  const { engine, sources } = fixture()
  const loaded = await engine.read('workspace', 'workspace/settings')
  const draft = encodeSettingsDocument({ ...loaded, value: { ...record(loaded.value), nsfw: true } })
  await engine.update('global', loaded.id, (value) => ({ ...record(value), newlyAdded: { enabled: true } }))
  await rejects(() => engine.save('workspace', loaded.id, draft, loaded.source), 'changed since this draft was loaded')
  const afterParentChange = await engine.read('workspace', loaded.id)
  assert(afterParentChange.inherited, 'a stale save does not create a workspace override')
  equal(record(afterParentChange.value).newlyAdded, { enabled: true })
  assert(record(afterParentChange.value).nsfw === false)

  sources[loaded.path] = json(loaded.id, { ...record(loaded.value), sourceAdded: 'new version' }, 2)
  await engine.synchronizeGlobal()
  await rejects(() => engine.save('workspace', loaded.id, encodeSettingsDocument({ ...afterParentChange, value: { ...record(afterParentChange.value), nsfw: true } }), afterParentChange.source), 'changed since this draft was loaded')
  const upgraded = await engine.read('workspace', loaded.id)
  assert(upgraded.version === 2 && upgraded.inherited)
  assert(record(upgraded.value).sourceAdded === 'new version' && record(upgraded.value).nsfw === false, 'the newer effective source remains intact')
})

test('settings engine update supplies the same captured parent source for field resets', async () => {
  const { engine } = fixture()
  await engine.update('global', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: false }))
  await engine.update('workspace', 'workspace/settings', (value, detail) => {
    const parent = decodeSettingsDocument(detail.path, detail.defaultSource)
    return { ...record(value), nsfw: record(parent.value).nsfw }
  })
  assert(record((await engine.read('workspace', 'workspace/settings')).value).nsfw === true)
})

test('settings engine restores only settings and leaves secrets/runtime files untouched', async () => {
  const { engine, global, workspace, sources } = fixture()
  await global.store.write('private/credentials.json', encoder.encode('fixture-credential'), 'application/json', 100)
  await global.store.write('runtime/ui.json', encoder.encode('fixture-runtime'), 'application/json', 100)
  await workspace.store.write('assets/fixture.txt', encoder.encode('fixture-asset'), 'text/plain', 100)
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  await engine.update('global', 'app/ui', () => ({ theme: 'dark' }))
  sources['app/ui.json'] = json('app/ui', { theme: 'light' })
  const restored = await engine.restore('global')
  equal(restored.find((item) => item.id === 'app/ui')!.value, { theme: 'light' })
  assert(decoder.decode(global.files.get('private/credentials.json')) === 'fixture-credential')
  assert(decoder.decode(global.files.get('runtime/ui.json')) === 'fixture-runtime')
  await engine.restore('workspace')
  assert((await engine.read('workspace', 'workspace/settings')).inherited)
  assert(decoder.decode(workspace.files.get('assets/fixture.txt')) === 'fixture-asset')
  const exported = await engine.export('workspace')
  assert(!Object.keys(exported).some((path) => /private|runtime|assets|settings-meta/.test(path)))
})

test('settings engine reset reads current defaults directly and removes workspace override metadata', async () => {
  const { engine, sources, workspace } = fixture()
  await engine.initialize()
  sources['app/ui.json'] = json('app/ui', { theme: 'dark' })
  equal((await engine.reset('global', 'app/ui')).value, { theme: 'dark' })
  await engine.update('workspace', 'workspace/settings', () => ({ custom: true }))
  const restored = await engine.reset('workspace', 'workspace/settings')
  assert(restored.inherited && restored.conflicts.length === 0)
  assert(!workspace.files.has('settings/workspace/settings.json') && !workspace.files.has('settings-meta/workspace/settings.json'))
})

test('settings engine whole restore repairs malformed documents and metadata without touching private data', async () => {
  const { engine, global } = fixture()
  await engine.initialize()
  await global.store.write('private/credentials.json', encoder.encode('fixture-private'), 'application/json', 100)
  await global.store.write('state/ui/remembered.json', encoder.encode('fixture-runtime'), 'application/json', 100)
  await global.store.write('settings/app/settings.json', encoder.encode('{broken'), 'application/json', 100)
  await global.store.write('settings-meta/app/ui.json', encoder.encode('{broken metadata'), 'application/json', 100)
  await global.store.write('settings-meta/broadcast.json', encoder.encode('broken broadcast'), 'application/json', 100)
  await global.store.write('settings-meta/obsolete.json', encoder.encode('obsolete fixture'), 'application/json', 100)
  await rejects(() => engine.read('global', 'app/settings'), 'app/settings.json is invalid')
  const before = global.batches()
  await engine.restore('global')
  assert(global.batches() === before + 1, 'recovery is one atomic replacement')
  assert((await engine.list('global')).every((document) => document.inherited && document.conflicts.length === 0))
  assert(decoder.decode(global.files.get('private/credentials.json')) === 'fixture-private')
  assert(decoder.decode(global.files.get('state/ui/remembered.json')) === 'fixture-runtime')
  assert(!global.files.has('settings-meta/obsolete.json'))
})

test('settings engine upgrade the new contract rejects takes the default and keeps the old source as a conflict', async () => {
  const setup = fixture()
  await setup.engine.update('global', 'app/ui', (value) => ({ ...record(value), retiredField: 'custom' }))
  await setup.engine.update('global', 'app/settings', (value) => ({ ...record(value), parallel: true }))
  setup.sources['app/ui.json'] = json('app/ui', { theme: 'dark' }, 2)
  const engine = createSettingsEngine({ ...setup.deps, validate: (document) => {
    if (document.id === 'app/ui' && Object.hasOwn(record(document.value), 'retiredField')) throw new Error('retiredField is no longer supported')
  } })
  await engine.initialize()
  const upgraded = await engine.read('global', 'app/ui')
  assert(upgraded.version === 2 && record(upgraded.value).theme === 'dark' && !Object.hasOwn(record(upgraded.value), 'retiredField'))
  assert(upgraded.conflicts.length === 1 && upgraded.conflicts[0].kind === 'source-version')
  assert(String(upgraded.conflicts[0].current.exists && upgraded.conflicts[0].current.value).includes('retiredField'), 'the replaced source stays reviewable')
  assert(record((await engine.read('global', 'app/settings')).value).parallel === true)
  const kept = await engine.resolve('global', 'app/ui', 'current')
  assert(kept?.conflicts.length === 0 && !Object.hasOwn(record(kept.value), 'retiredField'))
})

test('settings engine upgrade drops a customized Markdown section the new default removed and keeps other edits', async () => {
  const setup = fixture()
  await setup.engine.update('global', 'agents/session', () => '# Session\n\n## Instructions\nMy own task rules.\n\n## Compaction\nMy own retention.\n')
  setup.sources['agents/session.md'] = markdown('# Session\n\n## Instructions\nFollow the task.\n', 2)
  const engine = createSettingsEngine({ ...setup.deps, validate: (document) => {
    if (document.id === 'agents/session' && (document.value as string).includes('## Compaction')) throw new Error('## Compaction is not a section of this doc')
  } })
  await engine.initialize()
  const doc = await engine.read('global', 'agents/session')
  assert(doc.version === 2 && doc.conflicts.length === 0, JSON.stringify(doc.conflicts))
  assert((doc.value as string).includes('My own task rules.') && !(doc.value as string).includes('Compaction'), doc.value as string)
})

test('settings engine targeted recovery refuses another damaged document before changing its target', async () => {
  const { engine, global } = fixture()
  await engine.initialize()
  await global.store.write('settings/app/settings.json', encoder.encode('broken settings'), 'application/json', 100)
  await global.store.write('settings/app/ui.json', encoder.encode('broken UI'), 'application/json', 100)
  const batches = global.batches()
  await rejects(() => engine.reset('global', 'app/ui'), 'app/settings.json is invalid')
  assert(global.batches() === batches && decoder.decode(global.files.get('settings/app/ui.json')) === 'broken UI')
})

test('settings engine recovery failures remain atomic and invalid shipped sources are never installed', async () => {
  const { engine, sources, global } = fixture()
  await engine.initialize()
  await global.store.write('settings/app/settings.json', encoder.encode('broken settings'), 'application/json', 100)
  global.failNext()
  await rejects(() => engine.restore('global'), 'commit failed')
  assert(decoder.decode(global.files.get('settings/app/settings.json')) === 'broken settings')
  const valid = sources['app/settings.json']
  sources['app/settings.json'] = '{broken source'
  const batches = global.batches()
  await rejects(() => engine.restore('global'), 'JSON')
  assert(global.batches() === batches && decoder.decode(global.files.get('settings/app/settings.json')) === 'broken settings')
  sources['app/settings.json'] = valid
  global.lock(true)
  await rejects(() => engine.restore('global'), 'locked')
  global.lock(false)
  await engine.restore('global')
  assert((await engine.read('global', 'app/settings')).inherited)
})

test('settings engine workspace recovery repairs damaged overrides while preserving workspace content', async () => {
  const { engine, workspace } = fixture()
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  await workspace.store.write('assets/fixture.txt', encoder.encode('fixture asset'), 'text/plain', 100)
  await workspace.store.write('settings/workspace/settings.json', encoder.encode('broken override'), 'application/json', 100)
  await workspace.store.write('settings-meta/workspace/settings.json', encoder.encode('broken baseline'), 'application/json', 100)
  assert((await engine.reset('workspace', 'workspace/settings'))?.inherited)
  await workspace.store.write('settings/agents/session.md', encoder.encode('broken markdown'), 'text/markdown', 100)
  await workspace.store.write('settings-meta/broadcast.json', encoder.encode('broken broadcast'), 'application/json', 100)
  await engine.restore('workspace')
  assert((await engine.list('workspace')).every((document) => document.inherited))
  assert(decoder.decode(workspace.files.get('assets/fixture.txt')) === 'fixture asset')
})

test('settings engine rejects invalid scope/document access and source header mutations', async () => {
  const { engine } = fixture()
  for (const id of ['app/settings', 'app/ui', 'private/credentials', 'workspace/../app/settings']) {
    await rejects(() => engine.read('workspace', id), 'scope')
    await rejects(() => engine.reset('workspace', id), 'scope')
  }
  await rejects(() => engine.promoteWorkspace(['app/settings']), 'scope')
  await rejects(() => engine.applyGlobalToWorkspaces(['private/credentials']), 'scope')
  await rejects(() => engine.read('global', 'workspace/unknown'), 'Unknown')
  const current = await engine.read('global', 'app/ui')
  await rejects(() => engine.save('global', 'app/ui', encodeSettingsDocument({ ...current, version: 9 })), 'source version')
  await rejects(() => engine.save('global', 'app/ui', json('app/settings', {})), 'path')
})

test('settings engine validates the complete candidate set before committing any changes', async () => {
  const { engine, global } = fixture({ validateSet: (documents) => {
    if (documents.some((document) => document.kind === 'markdown' && (document.value as string).includes('INVALID_CHAIN'))) throw new Error('Invalid inherited document chain.')
  } })
  await engine.initialize()
  const before = new Map(global.files)
  const doc = await engine.read('global', 'agents/session')
  await rejects(() => engine.save('global', doc.id, encodeSettingsDocument({ ...doc, value: '## Instructions\nINVALID_CHAIN' })), 'inherited document chain')
  equal([...global.files].map(([path, bytes]) => [path, decoder.decode(bytes)]), [...before].map(([path, bytes]) => [path, decoder.decode(bytes)]))
})

test('settings engine atomic apply failure preserves document and baseline together', async () => {
  const { engine, global } = fixture()
  await engine.initialize()
  const before = await engine.read('global', 'app/ui')
  const metadata = decoder.decode(global.files.get('settings-meta/app/ui.json'))
  global.failNext()
  await rejects(() => engine.update('global', 'app/ui', () => ({ theme: 'dark' })), 'commit failed')
  assert((await engine.read('global', 'app/ui')).source === before.source)
  assert(decoder.decode(global.files.get('settings-meta/app/ui.json')) === metadata)
})

test('settings engine revision cache detects edits and locking without exposing mutable cached state', async () => {
  const { engine, global } = fixture()
  const first = await engine.read('global', 'app/ui')
  const reads = global.reads()
  record(first.value).theme = 'mutated outside engine'
  equal((await engine.read('global', 'app/ui')).value, { theme: 'system' })
  assert(global.reads() === reads && global.revisions() > 0, 'cache checks revision instead of rereading documents')
  await global.store.write('settings/app/ui.json', encoder.encode(json('app/ui', { theme: 'external edit' })), 'application/json', 10000)
  equal((await engine.read('global', 'app/ui')).value, { theme: 'external edit' })
  global.lock(true)
  await rejects(() => engine.read('global', 'app/ui'), 'locked')
  global.lock(false)
  engine.invalidate(global.store.key)
  equal((await engine.read('global', 'app/ui')).value, { theme: 'external edit' })
})

test('settings engine cache distinguishes recreated global stores with the same key and revision', async () => {
  const setup = fixture()
  const replacement = memoryStore()
  const replacementSources = { ...setup.sources, 'app/ui.json': json('app/ui', { theme: 'dark' }) }
  const replacementEngine = createSettingsEngine({ ...setup.deps, global: async () => replacement.store, defaults: async () => replacementSources })
  await replacementEngine.initialize()
  let selected: FileStore = { ...setup.global.store, incarnation: 'created-first' }
  const engine = createSettingsEngine({ ...setup.deps, global: async () => selected })
  equal((await engine.read('global', 'app/ui')).value, { theme: 'system' })
  assert(await setup.global.store.revision!() === await replacement.store.revision!())
  selected = { ...replacement.store, key: setup.global.store.key, incarnation: 'created-second' }
  equal((await engine.read('global', 'app/ui')).value, { theme: 'dark' })
})

test('settings engine stores without revisions never reuse an unchecked cache', async () => {
  const setup = fixture()
  const plain = { ...setup.global.store, revision: undefined }
  const engine = createSettingsEngine({ ...setup.deps, global: async () => plain })
  await engine.initialize()
  await engine.read('global', 'app/ui')
  const reads = setup.global.reads()
  await engine.read('global', 'app/ui')
  assert(setup.global.reads() > reads)
})

test('settings engine retries initialization after global unlock and captures the workspace before awaits', async () => {
  const setup = fixture()
  setup.global.lock(true)
  await rejects(() => setup.engine.initialize(), 'locked')
  setup.global.lock(false)
  await setup.engine.initialize()
  const second = memoryStore()
  const saving = setup.engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), owner: 'first' }))
  setup.activate(second.store)
  await saving
  assert(setup.workspace.files.has('settings/workspace/settings.json') && !second.files.has('settings/workspace/settings.json'))
  assert((await setup.engine.read('workspace', 'workspace/settings')).inherited)
})

test('settings engine promotes only workspace documents and lazily broadcasts every selected reset', async () => {
  const setup = fixture()
  const dormant = memoryStore()
  await setup.engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  await setup.engine.promoteWorkspace(['workspace/settings'])
  assert(record((await setup.engine.read('global', 'workspace/settings')).value).nsfw === true)
  setup.activate(dormant.store)
  await setup.engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: false }))
  await setup.engine.update('workspace', 'agents/session', () => '# Session\n\n## Instructions\nDormant custom rule.')
  const untouched = decoder.decode(dormant.files.get('settings/agents/session.md'))
  setup.activate(setup.workspace.store)
  dormant.lock(true)
  await setup.engine.applyGlobalToWorkspaces(['workspace/settings'])
  await setup.engine.applyGlobalToWorkspaces(['agents/session'])
  assert(decoder.decode(dormant.files.get('settings/agents/session.md')) === untouched, 'broadcast must not open or write dormant stores')
  dormant.lock(false)
  setup.activate(dormant.store)
  const documents = await setup.engine.list('workspace')
  assert(documents.every((document) => document.inherited), 'workspace consumes all broadcasts missed while locked')
  assert(record(documents.find((document) => document.id === 'workspace/settings')!.value).nsfw === true)
})

test('settings engine broadcast epochs reset acknowledgments after the global store is recreated', async () => {
  const setup = fixture()
  await setup.engine.applyGlobalToWorkspaces(['workspace/settings'])
  await setup.engine.applyGlobalToWorkspaces(['agents/session'])
  await setup.engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))
  const previous = JSON.parse(decoder.decode(setup.workspace.files.get('settings-meta/broadcast.json')))
  assert(previous.generation === 2)

  const replacement = memoryStore()
  const engine = createSettingsEngine({ ...setup.deps, global: async () => ({ ...replacement.store, incarnation: 'replacement' }) })
  await engine.initialize()
  await engine.applyGlobalToWorkspaces(['workspace/settings'])
  const current = await engine.read('workspace', 'workspace/settings')
  const acknowledged = JSON.parse(decoder.decode(setup.workspace.files.get('settings-meta/broadcast.json')))
  const published = JSON.parse(decoder.decode(replacement.files.get('settings-meta/broadcast.json')))
  assert(current.inherited && record(current.value).nsfw === false)
  assert(acknowledged.generation === 1 && acknowledged.epoch === published.epoch && acknowledged.epoch !== previous.epoch)
  assert(!Object.keys(await engine.export('workspace')).some((path) => path.includes('broadcast')))
})

test('settings engine ZIP files become fresh defaults without conversion and reproduce effective preferences', async () => {
  const { engine } = fixture()
  await engine.update('global', 'app/ui', () => ({ theme: 'dark' }))
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), tree: { indent: 24, gap: 8 } }))
  await engine.update('workspace', 'agents/session', () => '# Session\n\n## Instructions\nRoundtrip café 中文 {{value}}.')
  const exported = await engine.export('workspace')
  const archive = zipSync(Object.fromEntries(Object.entries(exported).map(([path, source]) => [path, encoder.encode(source)])))
  const extracted = unzipSync(archive)
  const directory = await mkdtemp(join(tmpdir(), 'aistudio-settings-roundtrip-'))
  try {
    for (const [path, bytes] of Object.entries(extracted)) {
      const parts = path.split('/')
      await mkdir(join(directory, ...parts.slice(0, -1)), { recursive: true })
      await writeFile(join(directory, ...parts), bytes)
    }
    const global = memoryStore()
    const workspace = memoryStore()
    const fresh = createSettingsEngine({ global: async () => global.store, defaults: () => readDefaultSettings(directory), workspace: () => workspace.store })
    equal(await fresh.export('workspace'), exported)
    assert((await fresh.list('workspace')).every((document) => document.inherited))
    assert(workspace.files.size === 0)
  } finally { await rm(directory, { recursive: true, force: true }) }
})
