import { test } from 'bun:test'
import { TEST_POLICIES, TEST_CATALOG } from '../support/settings.ts'
import { mergeSettingsChanges, settingsValuesEqual } from '../../src/lib/settings-engine/changes.ts'
import { createUiSettingsSynchronizer } from '../../src/lib/settings-engine/ui-sync.ts'
import type { UiState } from '../../src/lib/ui-state.ts'
import { createGlobalStateStore } from '../../src/server/global-store/state.ts'
import { createUiSettingsStore } from '../../src/server/settings-engine/ui-state.ts'
import { withSettingsFixture } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected rejection')
}

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

function syncFixture(initial: UiState, saveOverride?: (state: UiState, baseline: UiState, signal: AbortSignal) => Promise<UiState>) {
  let local = structuredClone(initial)
  let server = structuredClone(initial)
  let saves = 0
  let applied = 0
  let error: Error | null = null
  let acknowledged = 0
  const sync = createUiSettingsSynchronizer({
    readLocal: () => structuredClone(local),
    applyLocal: (next) => { local = structuredClone(next); applied++; sync.localChanged() },
    save: async (state, baseline, signal) => {
      saves++
      server = saveOverride ? await saveOverride(state, baseline, signal) : mergeSettingsChanges(server, baseline, state)
      return structuredClone(server)
    },
    onSaved: (next) => { acknowledged++; sync.receive(next) },
    onError: (next) => { error = next },
  }, TEST_POLICIES.ui.layoutAutosaveMs, initial)
  return {
    sync,
    local: () => local,
    server: () => server,
    saves: () => saves,
    applied: () => applied,
    error: () => error,
    acknowledged: () => acknowledged,
    edit: (next: UiState) => { local = structuredClone(next); sync.localChanged() },
    incoming: (next: UiState) => { server = structuredClone(next); sync.receive(next) },
  }
}

test('UI settings synchronization applies generic editor changes without an autosave echo', async () => {
  const fixture = syncFixture({ theme: 'light', remembered: {} })
  try {
    fixture.incoming({ theme: 'dark', remembered: {} })
    assert(fixture.local().theme === 'dark' && fixture.applied() === 1)
    await fixture.sync.flush()
    fixture.incoming({ remembered: {}, theme: 'dark' })
    await fixture.sync.flush()
    assert(fixture.saves() === 0 && fixture.applied() === 1, 'server application and key-order changes never start save loops')
  } finally { fixture.sync.dispose() }
})

test('UI settings synchronization preserves local changes while receiving independent global edits', async () => {
  const fixture = syncFixture({ theme: 'light', dock: { views: {} }, remembered: {} })
  try {
    fixture.edit({ theme: 'light', dock: { views: { models: { open: false, width: 320 } } }, remembered: {} })
    fixture.incoming({ theme: 'dark', dock: { views: {} }, remembered: {} })
    assert(fixture.local().theme === 'dark' && fixture.local().dock?.views?.models?.open === false)
    await fixture.sync.flush()
    assert(fixture.saves() === 1 && fixture.server().theme === 'dark' && fixture.server().dock?.views?.models?.open === false)
    await fixture.sync.flush()
    assert(fixture.saves() === 1)
  } finally { fixture.sync.dispose() }
})

test('UI settings synchronization surfaces same-field conflicts and explicitly loads saved settings', async () => {
  const fixture = syncFixture({ theme: 'light', remembered: {} })
  try {
    fixture.edit({ theme: 'dark', remembered: {} })
    fixture.incoming({ theme: 'system', remembered: {} })
    assert(fixture.error()?.message.includes('settings.theme') && fixture.local().theme === 'dark')
    await fixture.sync.flush()
    assert(fixture.saves() === 0, 'conflicting server changes are not overwritten automatically')
    fixture.sync.loadSaved(fixture.server())
    await fixture.sync.flush()
    assert(fixture.local().theme === 'system' && !fixture.error() && fixture.saves() === 0)
  } finally { fixture.sync.dispose() }
})

test('UI settings synchronization retains edits made during an outstanding save', async () => {
  const waiting = deferred()
  let server: UiState = { theme: 'light', dock: { views: {} }, remembered: {} }
  const fixture = syncFixture(server, async (state, baseline) => {
    await waiting.promise
    server = mergeSettingsChanges(server, baseline, state)
    return server
  })
  try {
    fixture.edit({ ...server, dock: { views: { models: { open: false, width: 320 } } } })
    const saving = fixture.sync.flush()
    fixture.edit({ ...fixture.local(), remembered: { 'models.page': 'browse' } })
    server = { ...server, theme: 'dark' }
    fixture.incoming(server)
    waiting.resolve()
    await saving
    assert(fixture.local().theme === 'dark' && fixture.local().remembered?.['models.page'] === 'browse')
    await fixture.sync.flush()
    assert(fixture.saves() === 2 && server.remembered?.['models.page'] === 'browse' && server.theme === 'dark')
  } finally { waiting.resolve(); fixture.sync.dispose() }
})

test('UI settings synchronization cancels timers and pending callbacks when the shell locks or unmounts', async () => {
  const waiting = deferred()
  let signal: AbortSignal | undefined
  const fixture = syncFixture({ theme: 'light' }, async (state, _baseline, currentSignal) => {
    signal = currentSignal
    await waiting.promise
    return state
  })
  fixture.edit({ theme: 'dark' })
  const saving = fixture.sync.flush()
  fixture.sync.dispose()
  assert(signal?.aborted)
  waiting.resolve()
  await saving
  fixture.incoming({ theme: 'system' })
  await fixture.sync.flush()
  assert(fixture.saves() === 1 && fixture.applied() === 0 && fixture.acknowledged() === 0)
})

test('UI settings synchronization retains changes after a failed request and retries against its baseline', async () => {
  let fail = true
  const fixture = syncFixture({ theme: 'light' }, async (state) => {
    if (fail) { fail = false; throw new Error('Storage is unavailable.') }
    return state
  })
  try {
    fixture.edit({ theme: 'dark' })
    await fixture.sync.flush()
    assert(fixture.error()?.message.includes('unavailable') && fixture.local().theme === 'dark')
    await fixture.sync.retry()
    assert(fixture.saves() === 2 && !fixture.error() && fixture.acknowledged() === 1)
  } finally { fixture.sync.dispose() }
})

test('UI settings persistence merges global document edits and keeps remembered data outside export', () => withSettingsFixture(async ({ engine, global }) => {
  const runtime = createGlobalStateStore(global)
  const store = createUiSettingsStore(engine, runtime)
  const baseline = await store.read()
  const desired = structuredClone(baseline)
  desired.dock!.left!.width = 360
  desired.remembered = { 'workspace.search': 'fixture private search' }
  await engine.update('global', 'app/ui', (value) => ({ ...(value as object), theme: 'dark' }))
  const saved = await store.write(desired, baseline)
  assert(saved.theme === 'dark' && saved.dock?.left?.width === 360)
  assert(saved.remembered?.['workspace.search'] === 'fixture private search')
  const exported = await engine.export('global')
  assert(!Object.values(exported).some((source) => source.includes('fixture private search')))
  assert((await runtime.read('ui/remembered', {} as Record<string, string>))['workspace.search'] === 'fixture private search')
}))

test('UI settings persistence rejects stale same-field edits and preserves restored global defaults', () => withSettingsFixture(async ({ engine, global }) => {
  const store = createUiSettingsStore(engine, createGlobalStateStore(global))
  const initial = await store.read()
  await engine.update('global', 'app/ui', (value) => ({ ...(value as object), theme: 'dark' }))
  const stale = await store.read()
  await engine.reset('global', 'app/ui')
  const desired = structuredClone(stale)
  desired.dock = { ...desired.dock, views: { ...desired.dock?.views, 'image-edit': { open: false, width: 320 } } }
  const saved = await store.write(desired, stale)
  assert(saved.theme === initial.theme && saved.dock?.views?.['image-edit']?.open === false)
  const conflicting = structuredClone(initial)
  conflicting.theme = 'light'
  await engine.update('global', 'app/ui', (value) => ({ ...(value as object), theme: 'dark' }))
  await rejects(() => store.write(conflicting, initial), 'changed concurrently')
  assert((await store.read()).theme === 'dark')
}))

test('UI settings persistence serializes concurrent remembered fields without losing either choice', () => withSettingsFixture(async ({ engine, global }) => {
  const store = createUiSettingsStore(engine, createGlobalStateStore(global))
  const baseline = await store.read()
  const first = structuredClone(baseline)
  const second = structuredClone(baseline)
  first.remembered = { 'models.page': 'browse' }
  second.remembered = { 'settings-engine.editor.mode': 'preview' }
  await Promise.all([store.write(first, baseline), store.write(second, baseline)])
  assert(settingsValuesEqual((await store.read()).remembered, { 'models.page': 'browse', 'settings-engine.editor.mode': 'preview' }))
}))

test('UI settings merge treats concurrent deletion as a conflict and object order as immaterial', async () => {
  assert(settingsValuesEqual({ a: 1, b: 2 }, { b: 2, a: 1 }))
  await rejects(() => mergeSettingsChanges({ value: 'changed remotely' }, { value: 'before' }, {}), 'changed concurrently')
})
