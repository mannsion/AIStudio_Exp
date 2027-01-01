import { test } from 'bun:test'
import { withDom } from '../support/dom.ts'
import { act, createContext, StrictMode, useContext, useEffect, useState, useSyncExternalStore, type ReactNode } from 'react'
import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query'
import { Boxes } from 'lucide-react'
import { PluginInstance } from '../../src/components/plugins/plugin-instance.tsx'
import { createPluginSlots } from '../../src/components/plugins/slot-registry.ts'
import { PluginRuntimeContext, usePluginViews } from '../../src/components/plugins/runtime-context.tsx'
import { PluginAccessGate, PluginContent } from '../../src/components/plugins/slots.tsx'
import { usePluginHost } from '../../src/lib/plugins/host/context.tsx'
import { createPluginRuntime, type PlatformSnapshot } from '../../src/lib/plugins/host/runtime.ts'
import type { PluginClientModule, PluginHost } from '../../src/lib/plugins/host/contracts.ts'
import type { PluginManifest, PluginSetupStatus } from '../../src/lib/plugins/contracts.ts'
import type { FloatingWindowOptions } from '../../src/components/floating/index.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const manifest = (id: string): PluginManifest => ({ id, contractVersion: 1, version: 1, label: id, description: id, colors: { light: '#336699', dark: '#6699cc' }, sectionId: id, basePath: `/${id}`, workspace: id === 'alpha' ? 'required' : 'optional', agents: [], requirements: { services: [], modelGroups: [], proxyAgents: [] }, capabilities: { provides: [], requires: [] }, api: { modules: [], paths: [] } })
const configured = (id: string): PluginSetupStatus => ({ id, label: id, enabled: true, configured: true, ready: true, issues: [], requiredAgents: [], requiredProxyAgents: [], requiredServices: [], requiredModelGroups: [] })

test('rendered plugin portals preserve owner providers and caches, and revoke views on setup or workspace changes', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  const queries = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { retry: false } } })
  const clients = new Set<QueryClient>()
  const registerQueries = (client: QueryClient) => { clients.add(client); return () => { clients.delete(client) } }
  const slots = createPluginSlots()
  let snapshot: PlatformSnapshot = { location: { href: '/alpha', pathname: '/alpha', search: '' }, workspace: { storeId: 'first', name: 'First' }, docks: { right: { open: true }, bottom: { open: false, maximized: false } }, remembered: {} }
  let statuses = [configured('alpha'), configured('beta')]
  let windows: readonly FloatingWindowOptions[] = []
  const windowListeners = new Set<() => void>()
  const publishWindows = () => { for (const listener of windowListeners) listener() }
  const openedSetup: string[] = []
  const runtime = createPluginRuntime({
    manifests: [manifest('alpha'), manifest('beta')], snapshot: () => snapshot, setup: (id) => statuses.find((status) => status.id === id) ?? null,
    navigate: async () => {}, openPlugin: async () => {}, keepTab() {}, closeTabs() {}, setDock() {}, maximizeBottom() {}, remember() {}, focusWindow() {},
    openWindow(value) { windows = [...windows.filter((item) => item.id !== value.id), value]; publishWindows() },
    closeWindow(id) { windows = windows.filter((item) => item.id !== id); publishWindows() },
    wrap: (owner, content, inline) => <PluginContent pluginId={owner} inline={inline}>{content}</PluginContent>, identifierLimit: () => 1024, report(error) { throw error },
  })
  const Owner = createContext<{ id: string; identity: string } | null>(null)
  const hosts = new Map<string, PluginHost>()
  const ownerClients = new Map<string, QueryClient>()
  let serial = 0
  function Probe({ id, region }: { id: string; region: string }) {
    const host = usePluginHost()
    const owner = useContext(Owner)
    const client = useQueryClient()
    assert(owner?.id === id && host.pluginId === id, `${region} lost its owner context`)
    assert(client !== queries && client.getQueryData(['same-key']) === id, `${region} lost its isolated query cache`)
    return <span data-owner={id} data-region={region} data-instance={owner.identity}>{id}:{region}</span>
  }
  function module(id: string): PluginClientModule {
    function Provider({ children }: { children: ReactNode }) {
      const host = usePluginHost()
      const client = useQueryClient()
      const [identity] = useState(() => `${id}:${++serial}`)
      client.setQueryData(['same-key'], id)
      hosts.set(id, host); ownerClients.set(id, client)
      return <Owner.Provider value={{ id, identity }}>{children}</Owner.Provider>
    }
    function Contributions() {
      const host = usePluginHost()
      useEffect(() => {
        const release = host.docks.publish({ right: <Probe id={id} region="dock" /> })
        host.windows.open({ id: 'preview', title: id, content: <Probe id={id} region="window" />, actions: <Probe id={id} region="window-actions" /> })
        return release
      }, [host])
      return null
    }
    return { id, icon: Boxes, Sidebar: () => null, Provider, Contributions }
  }
  const modules = [module('alpha'), module('beta')]
  const subscribeWindows = (listener: () => void) => { windowListeners.add(listener); return () => { windowListeners.delete(listener) } }
  function Regions() {
    const views = usePluginViews()
    const open = useSyncExternalStore(subscribeWindows, () => windows, () => windows)
    return <>
      <PluginAccessGate pluginId="alpha"><PluginContent pluginId="alpha"><Probe id="alpha" region="route" /></PluginContent></PluginAccessGate>
      <PluginContent pluginId="beta"><Probe id="beta" region="route" /></PluginContent>
      {views.docks.map((entry) => <div key={entry.owner}><PluginContent pluginId={entry.owner}>{entry.value.right}</PluginContent></div>)}
      {open.map((item) => <div key={item.id}>{item.content}{item.actions}</div>)}
    </>
  }
  async function render() {
    await act(async () => {
      root.render(<StrictMode><QueryClientProvider client={queries}><PluginRuntimeContext.Provider value={{ runtime, slots, statuses, loading: false, statusError: null, refresh() {}, failures: {}, workspace: snapshot.workspace, open: async () => {}, openSetup: async (id) => { openedSetup.push(id) }, restart() {}, invalidateQueries() {} }}>
        {modules.filter((item) => statuses.some((status) => status.id === item.id && status.ready)).map((item) => <PluginInstance key={`${item.id}:${item.id === 'alpha' ? snapshot.workspace!.storeId : 'application'}`} module={item} runtime={runtime} slots={slots} scope={item.id === 'alpha' ? snapshot.workspace!.storeId : 'application'} registerQueries={registerQueries} />)}
        <Regions />
      </PluginRuntimeContext.Provider></QueryClientProvider></StrictMode>)
    })
  }
  const nodes = (id: string) => [...document.querySelectorAll(`[data-owner="${id}"]`)]
  try {
    await render()
    assert(nodes('alpha').length === 4 && nodes('beta').length === 4, 'Routes, docks, window bodies and actions must all render through actual portal ownership')
    assert(clients.size === 2 && ownerClients.get('alpha') !== ownerClients.get('beta'), 'Sibling plugins must never share query caches')
    assert([...new Set(nodes('alpha').map((node) => node.getAttribute('data-instance')))].length === 1, 'Every region must share its single owner provider')
    const alphaRoute = nodes('alpha')[0], betaRoute = nodes('beta')[0]
    const firstHost = hosts.get('alpha')!, firstQueries = ownerClients.get('alpha')!
    for (let count = 0; count < 3; count++) {
      statuses = statuses.map((status) => ({ ...status }))
      await render()
      await act(async () => { runtime.update() })
    }
    assert(nodes('alpha')[0] === alphaRoute && nodes('beta')[0] === betaRoute && hosts.get('alpha') === firstHost, 'Identical status polls must not remount plugin views or revoke hosts')
    snapshot = { ...snapshot, workspace: { storeId: 'second', name: 'Second' } }
    await render()
    await act(async () => { runtime.update() })
    assert(firstHost.lifecycle.signal.aborted && firstQueries.getQueryCache().getAll().length === 0, 'Replacing the workspace must revoke and clear the old owner')
    assert(nodes('alpha')[0] !== alphaRoute && nodes('beta')[0] === betaRoute && nodes('alpha').length === 4, 'Workspace replacement must preserve the unrelated global plugin and keep one current set of portals')
    const replacement = hosts.get('alpha')!
    statuses = statuses.map((status) => status.id === 'alpha' ? { ...status, ready: false } : status)
    await act(async () => { runtime.update() })
    await render()
    assert(replacement.lifecycle.signal.aborted && nodes('alpha').length === 0 && nodes('beta')[0] === betaRoute, 'Setup revocation must remove every owned region while preserving siblings')
    assert(openedSetup.includes('alpha') && document.body.textContent?.includes('alpha needs setup'), 'A revoked direct route must expose setup rather than feature content')
    assert(windows.length === 1 && runtime.views().docks.length === 1 && clients.size === 1, 'Revocation must dispose owned windows, docks and query registrations')
    let rejected = false
    try { replacement.windows.open({ id: 'late', title: 'Late', content: null }) } catch { rejected = true }
    assert(rejected, 'Retained window handles cannot recreate a revoked plugin')
  } finally {
    await act(async () => { root.unmount() })
    runtime.dispose(); slots.clear(); queries.clear()
    assert(windows.length === 0 && clients.size === 0, 'Unmount must release every remaining resource')
  }
}))
