import { test } from 'bun:test'
import { createPluginRuntime, type PlatformSnapshot } from '../../src/lib/plugins/host/runtime.ts'
import { createCapability } from '../../src/lib/plugins/host/capabilities.ts'
import type { PluginManifest, PluginSetupStatus } from '../../src/lib/plugins/contracts.ts'
import type { TreeNode } from '../../src/components/tree/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejects(action: () => unknown) { let failed = false; try { action() } catch { failed = true } assert(failed, 'Expected a rejected host operation') }
const manifest = (id: string): PluginManifest => ({ id, contractVersion: 1, version: 1, label: id, description: id, colors: { light: '#336699', dark: '#6699cc' }, sectionId: id, basePath: `/${id}`, workspace: 'optional', state: { legacyKeys: [`${id}.search`] }, agents: [], requirements: { services: [], modelGroups: [], proxyAgents: [] }, capabilities: { provides: [], requires: [] }, api: { modules: [], paths: [] } })
const configured = (id: string): PluginSetupStatus => ({ id, label: id, enabled: true, configured: true, ready: true, issues: [], requiredAgents: [], requiredProxyAgents: [], requiredServices: [], requiredModelGroups: [] })

function fixture(manifests = [manifest('alpha'), manifest('beta')]) {
  let snapshot: PlatformSnapshot = { location: { href: '/alpha', pathname: '/alpha', search: '' }, workspace: { storeId: 'fixture', name: 'Fixture' }, docks: { right: { open: false }, bottom: { open: false, maximized: false } }, remembered: { 'alpha.search': 'kept search', 'beta.search': 'other search' } }
  const statuses = new Map(manifests.map((item) => [item.id, configured(item.id)]))
  const windows = new Set<string>()
  const navigations: string[] = []
  const runtime = createPluginRuntime({
    manifests, snapshot: () => snapshot, setup: (id) => statuses.get(id) ?? null,
    navigate: async (href) => { navigations.push(href) }, openPlugin: async (id) => { navigations.push(`plugin:${id}`) },
    keepTab() {}, closeTabs() {}, setDock() {}, maximizeBottom() {},
    openWindow(options) { windows.add(options.id) }, closeWindow(id) { windows.delete(id) }, focusWindow() {}, wrap: (_owner, content) => content,
    remember(key, value) { const remembered = { ...snapshot.remembered }; if (value) remembered[key] = value; else delete remembered[key]; snapshot = { ...snapshot, remembered } },
    identifierLimit: () => 1024, report: () => {},
  })
  return { runtime, windows, navigations, statuses, getSnapshot: () => snapshot, setSnapshot: (value: PlatformSnapshot) => { snapshot = value; runtime.update() } }
}

test('plugin windows and state belong to one owner, with explicit legacy state migration', () => {
  const test = fixture()
  const alpha = test.runtime.host('alpha')
  const beta = test.runtime.host('beta')
  assert(alpha.state.get('alpha.search') === 'kept search')
  assert(alpha.state.get('beta.search', 'private') === 'private')
  alpha.state.remember('alpha.search', 'new search')
  assert(alpha.state.get('alpha.search') === 'new search')
  assert(test.getSnapshot().remembered['alpha.search'] === undefined)
  assert(test.getSnapshot().remembered['plugin:alpha:state:alpha.search'] === 'new search')
  alpha.state.remember('alpha.search', '')
  test.runtime.update()
  assert(alpha.state.get('alpha.search') === '', 'Clearing a migrated key cannot resurrect its legacy value')
  alpha.windows.open({ id: 'preview', title: 'Alpha', content: null })
  beta.windows.open({ id: 'preview', title: 'Beta', content: null })
  assert(test.windows.size === 2)
  alpha.windows.close('preview')
  assert(test.windows.size === 1 && [...test.windows][0].includes('beta'))
  test.runtime.dispose()
  assert(test.windows.size === 0)
})

test('capability contracts require declared ownership and exact versions, and revoke on setup loss', () => {
  const a = manifest('alpha'), b = manifest('beta')
  a.capabilities.provides = [{ id: 'example.asset-library', version: 1 }]
  b.capabilities.requires = [{ id: 'example.asset-library', version: 1 }]
  const test = fixture([a, b])
  const alpha = test.runtime.host('alpha'), beta = test.runtime.host('beta')
  const token = createCapability<{ value: number }>('example.asset-library')
  const first = alpha.capabilities.provide(token, { value: 1 })
  const second = alpha.capabilities.provide(token, { value: 2 })
  first()
  assert(beta.capabilities.require(token).value === 2, 'A stale disposal must not remove a replacement registration')
  rejects(() => beta.capabilities.provide(token, { value: 3 }))
  rejects(() => beta.capabilities.get(createCapability('example.asset-library', 2)))
  test.statuses.set('alpha', { ...configured('alpha'), ready: false })
  assert(beta.capabilities.get(token) === undefined)
  second(); test.runtime.dispose()
})

test('plugin disposal aborts work, clears every owned region, and rejects retained handles', async () => {
  const test = fixture()
  const host = test.runtime.host('alpha')
  let signal: AbortSignal | null = null
  host.commands.register({ id: 'render', title: 'Render', run: (_input: void, active) => { signal = active; return 'started' } })
  host.docks.publish({ right: 'tools' })
  host.workspace.contribute({ items: [{ id: 'asset:one', label: 'One' }], open: () => {} })
  host.windows.open({ id: 'preview', title: 'Preview', content: null })
  assert(await host.commands.execute<void, string>('render', undefined) === 'started')
  test.runtime.deactivate('alpha', 'setup-required')
  assert((signal as AbortSignal | null)?.aborted)
  assert(test.runtime.views().docks.length === 0 && test.runtime.views().workspace.length === 0 && test.windows.size === 0)
  rejects(() => host.windows.open({ id: 'late', title: 'Late', content: null }))
  const fresh = test.runtime.host('alpha')
  assert(fresh !== host && !fresh.lifecycle.signal.aborted)
  test.runtime.dispose()
})

test('plugin navigation cannot claim another plugin route or escape the local application', async () => {
  const test = fixture()
  const host = test.runtime.host('alpha')
  await host.navigation.open('/alpha/item?view=details')
  await host.navigation.openPlugin('beta')
  assert(test.navigations.join('|') === '/alpha/item?view=details|plugin:beta')
  for (const path of ['/beta', '//external.invalid', '/alpha/../beta', 'https://external.invalid/']) {
    let denied = false
    try { await host.navigation.open(path) } catch { denied = true }
    assert(denied, 'Only owned local routes may be opened directly')
  }
  test.runtime.dispose()
})

test('workspace and navigation events are emitted only for actual identity changes', () => {
  const test = fixture()
  const host = test.runtime.host('alpha')
  let navigation = 0, workspace = 0
  host.events.on('navigation.changed', () => navigation++)
  host.events.on('workspace.changed', () => workspace++)
  test.runtime.update(); test.runtime.update()
  assert(navigation === 0 && workspace === 0)
  test.setSnapshot({ ...test.getSnapshot(), location: { href: '/alpha/one', pathname: '/alpha/one', search: '' } })
  test.setSnapshot({ ...test.getSnapshot(), workspace: { storeId: 'replacement', name: 'Replacement' } })
  assert(navigation === 1 && workspace === 1)
  test.runtime.deactivate('alpha')
  test.setSnapshot({ ...test.getSnapshot(), workspace: null })
  assert(workspace === 1, 'Disposed subscriptions must not receive another workspace')
  test.runtime.dispose()
})

test('a replaced workspace scope cannot dispose the new scope or an unrelated global plugin', () => {
  const test = fixture()
  const global = test.runtime.host('beta', 'application')
  global.windows.open({ id: 'browser', title: 'Library', content: null })
  const old = test.runtime.host('alpha', 'workspace-a')
  old.windows.open({ id: 'preview', title: 'Old', content: null })
  const removeOldDock = old.docks.publish({ right: 'old' })
  const next = test.runtime.host('alpha', 'workspace-b')
  next.windows.open({ id: 'preview', title: 'New', content: null })
  next.docks.publish({ right: 'new' })
  rejects(() => old.windows.close('preview'))
  removeOldDock()
  test.runtime.release(old)
  assert(old.lifecycle.signal.aborted && !next.lifecycle.signal.aborted && !global.lifecycle.signal.aborted)
  assert(test.windows.size === 2, 'Old workspace cleanup must preserve the new preview and global library window')
  assert(test.runtime.views().docks[0]?.value.right === 'new' && test.runtime.views().docks[0]?.scope === 'workspace-b')
  test.runtime.dispose()
})

test('one failing plugin cleanup cannot leave its remaining resources registered', () => {
  const test = fixture()
  const host = test.runtime.host('alpha')
  host.windows.open({ id: 'preview', title: 'Preview', content: null })
  host.workspace.contribute({ items: [], open: () => {} })
  host.lifecycle.onDispose(() => { throw new Error('Fixture plugin cleanup failed') })
  test.runtime.deactivate('alpha')
  assert(test.windows.size === 0 && test.runtime.views().workspace.length === 0)
  test.runtime.dispose()
})

test('workspace contributions reject duplicate IDs and cycles before replacing the current tree', () => {
  const test = fixture()
  const host = test.runtime.host('alpha')
  host.workspace.contribute({ items: [{ id: 'asset:kept', label: 'Kept' }], open: () => {} })
  const cycle: TreeNode = { id: 'cycle', label: 'Cycle', icon: 'folder', children: [] }
  cycle.children!.push(cycle)
  for (const items of [
    [cycle],
    [{ id: 'asset:duplicate', label: 'One' }, { id: 'folder:nested', label: 'Nested', icon: 'folder' as const, children: [{ id: 'asset:duplicate', label: 'Two' }] }],
    [{ id: 'folder:shared', label: 'One', icon: 'folder' as const }, { id: 'folder:shared', label: 'Two', icon: 'folder' as const }],
  ]) rejects(() => host.workspace.contribute({ items, open: () => {} }))
  assert(test.runtime.views().workspace[0].value.items[0].id === 'asset:kept')
  test.runtime.dispose()
})

test('workspace items are scoped to their plugin and copied: equal ids never collide, late mutations do nothing', () => {
  const test = fixture()
  const alpha = test.runtime.host('alpha'), beta = test.runtime.host('beta')
  const original: TreeNode[] = [{ id: 'item', label: 'Alpha', children: [] }]
  alpha.workspace.contribute({ items: original, open: () => {} })
  beta.workspace.contribute({ items: [{ id: 'item', label: 'Beta' }], open: () => {} })
  assert(test.runtime.views().workspace.length === 2, 'two plugins may use the same item id')
  original[0].children!.push({ id: 'late', label: 'Late mutation' })
  assert(test.runtime.views().workspace[0].value.items[0].children!.length === 0, 'a caller mutation cannot bypass contribution validation')
  test.runtime.dispose()
})

test('workspace ownership releases on disposal and stale cleanup cannot remove another owner’s replacement', () => {
  const test = fixture()
  const alpha = test.runtime.host('alpha'), beta = test.runtime.host('beta')
  const value = { items: [{ id: 'asset:reusable', label: 'Reusable' }], open: () => {} }
  const remove = alpha.workspace.contribute(value)
  alpha.workspace.contribute({ ...value, items: [{ ...value.items[0], label: 'Updated' }] })
  remove()
  test.runtime.deactivate('alpha')
  beta.workspace.contribute(value)
  remove()
  assert(test.runtime.views().workspace.length === 1 && test.runtime.views().workspace[0].owner === 'beta')
  test.runtime.dispose()
  assert(test.runtime.views().workspace.length === 0)
})

test('a plugin merged into another (legacyPlugins) is read as the merged plugin\'s own until it remembers that key itself', () => {
  const merged: PluginManifest = { ...manifest('alpha'), state: { legacyKeys: [], legacyPlugins: ['beta'] } }
  const test = fixture([merged])
  test.setSnapshot({ ...test.getSnapshot(), remembered: { 'plugin:beta:state:film.folds': '{"f":["s1"]}' } })
  const alpha = test.runtime.host('alpha')
  assert(alpha.state.get('film.folds') === '{"f":["s1"]}', 'the old plugin\'s choice carries over')
  alpha.state.remember('film.folds', '{"f":[]}')
  assert(test.getSnapshot().remembered['plugin:beta:state:film.folds'] === undefined && test.getSnapshot().remembered['plugin:alpha:state:film.folds'] === '{"f":[]}')
  test.runtime.update()
  assert(alpha.state.get('film.folds') === '{"f":[]}', 'the merged plugin\'s own value wins from then on')
})
