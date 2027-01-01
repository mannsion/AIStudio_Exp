import { useQuery } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { Component, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { closeFloatingWindow, focusFloatingWindow, openFloatingWindow } from '~/components/floating'
import { TooltipProvider } from '~/components/ui/tooltip'
import { pluginsSetupQuery } from '~/lib/plugins/api'
import type { PluginSetupStatus } from '~/lib/plugins/contracts'
import { createPluginRuntime, type PlatformSnapshot } from '~/lib/plugins/host/runtime'
import { usePolicies } from '~/lib/policies/context'
import { nextTab } from '~/lib/tabs/model'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { pluginModules } from '~/plugins/registry/client'
import { getPluginManifest, pluginForPath, pluginManifests } from '~/plugins/registry/manifests'
import { appStore, remember, setViewPanel, useApp, viewPanel } from '~/store/app-store'
import { closeCenterTab, keepCenterTab, tabStore } from '~/store/tab-store'
import { useEventCacheRegistration } from '~/hooks/use-event-hub'
import { PluginRuntimeContext } from './runtime-context'
import { createPluginSlots } from './slot-registry'
import { PluginContent } from './slots'
import { PluginInstance, usePluginDisposal } from './plugin-instance'

const NO_STATUSES: readonly PluginSetupStatus[] = []

class PluginBoundary extends Component<{ children: ReactNode; onFailure: (error: unknown) => void }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch(error: unknown) { this.props.onFailure(error) }
  render() { return this.state.failed ? null : this.props.children }
}

export function PluginRuntimeProvider({ children }: { children: ReactNode }) {
  const session = useQuery(workspaceSessionQuery)
  const active = session.data?.active ?? null
  const workspace = useMemo(() => active ? { storeId: active.storeId, name: active.name } : null, [active?.storeId, active?.name])
  return <WorkspacePluginRuntime workspace={workspace}>{children}</WorkspacePluginRuntime>
}

function WorkspacePluginRuntime({ workspace, children }: { workspace: PlatformSnapshot['workspace']; children: ReactNode }) {
  const navigate = useNavigate()
  const location = useRouterState({ select: (state) => state.location })
  // Only the app state the snapshot reads: subscribing to all of it re-rendered the runtime (and every view under its
  // context) on any unrelated app-state change.
  const right = useApp((value) => value.right)
  const views = useApp((value) => value.views)
  const bottomOpen = useApp((value) => value.bottom.open)
  const bottomMaximized = useApp((value) => value.bottom.maximized)
  const remembered = useApp((value) => value.remembered)
  const policies = usePolicies()
  // Follows setup, services, settings and model downloads through events; a ready plugin stays ready (server admission still checks).
  const query = useQuery(pluginsSetupQuery)
  // A background transport failure does not destroy mounted plugin UI. Every operation is also
  // admitted server-side against current readiness, and the next successful snapshot reconciles it.
  const statuses = query.data ?? NO_STATUSES
  const loading = !query.data && query.isPending
  const statusError = query.error?.message ?? null
  const refresh = useMemo(() => () => { void query.refetch() }, [query.refetch])
  const [failures, setFailures] = useState<Record<string, string>>({})
  const [generations, setGenerations] = useState<Record<string, number>>({})
  const [slots] = useState(createPluginSlots)
  const registerQueries = useEventCacheRegistration()
  const snapshot = useMemo<PlatformSnapshot>(() => ({
    location: { href: `${location.pathname}${location.searchStr ?? ''}`, pathname: location.pathname, search: location.searchStr ?? '' },
    workspace,
    // The right dock in a snapshot is the side panel of the view in front.
    docks: { right: { open: viewPanel({ right, views }, pluginForPath(location.pathname)?.id ?? '').open }, bottom: { open: bottomOpen, maximized: bottomMaximized } }, remembered,
  }), [location.pathname, location.searchStr, workspace, right, views, bottomOpen, bottomMaximized, remembered])
  const latest = useRef({ snapshot, statuses, policies, navigate, failures })
  latest.current = { snapshot, statuses, policies, navigate, failures }
  const openSetup = useMemo(() => async (id: string) => {
    if (!getPluginManifest(id)) throw new Error('Unknown installed plugin.')
    await latest.current.navigate({ href: `/settings/plugins?plugin=${encodeURIComponent(id)}` })
  }, [])
  const open = useMemo(() => async (id: string, href?: string) => {
    const manifest = getPluginManifest(id)
    if (!manifest) throw new Error('Unknown installed plugin.')
    const status = latest.current.statuses.find((status) => status.id === id)
    if (!status?.ready || latest.current.failures[id]) return openSetup(id)
    const path = href ?? manifest.basePath
    const address = new URL(path, 'http://aistudio.local')
    if (!path.startsWith('/') || path.startsWith('//') || address.origin !== 'http://aistudio.local' || (address.pathname !== manifest.basePath && !address.pathname.startsWith(`${manifest.basePath}/`))) throw new Error('The destination is outside that plugin.')
    await latest.current.navigate({ href: `${address.pathname}${address.search}` })
  }, [openSetup])
  const [runtime] = useState(() => createPluginRuntime({
    manifests: pluginManifests,
    // remembered values are read live: a plugin's own `remember` writes the store at once, and a snapshot from the last
    // render must not briefly put the older value back (a Keep/Yeet mark blinking off while live updates re-render)
    snapshot: () => ({ ...latest.current.snapshot, remembered: appStore.state.remembered }),
    setup: (id) => latest.current.failures[id] ? null : latest.current.statuses.find((status) => status.id === id) ?? null,
    navigate: async (href) => {
      const owner = pluginForPath(href.split('?')[0])
      if (owner) await open(owner.id, href)
      else await latest.current.navigate({ href })
    },
    openPlugin: open,
    keepTab: keepCenterTab,
    closeTabs: (predicate) => {
      const closing = tabStore.state.tabs.filter((tab) => predicate(tab.path))
      const current = latest.current.snapshot.location.href
      if (closing.some((tab) => tab.path === current)) {
        const remaining = tabStore.state.tabs.filter((tab) => !predicate(tab.path))
        const next = nextTab(remaining, () => true, current)
        void latest.current.navigate({ href: next?.path ?? '/' })
      }
      for (const tab of closing) closeCenterTab(tab.path)
    },
    setDock: (region, visible, owner) => region === 'right' ? setViewPanel(owner, visible) : appStore.setState((state) => ({ ...state, bottom: { ...state.bottom, open: visible === 'toggle' ? !state.bottom.open : visible } })),
    maximizeBottom: (maximized) => appStore.setState((state) => ({ ...state, bottom: { ...state.bottom, maximized, open: true } })),
    openWindow: (options) => openFloatingWindow(options, latest.current.policies.ui.floating), focusWindow: focusFloatingWindow, closeWindow: closeFloatingWindow,
    remember, wrap: (owner, content, inline) => <PluginContent pluginId={owner} inline={inline}>{content}</PluginContent>,
    identifierLimit: () => latest.current.policies.validation.pathChars,
    report: () => console.error('A plugin resource could not be disposed cleanly.'),
  }))
  usePluginDisposal(() => { runtime.dispose(); slots.clear() }, runtime)
  useEffect(() => { runtime.update() }, [runtime, snapshot, statuses, failures])
  const restart = useMemo(() => (id: string) => {
    runtime.deactivate(id)
    setFailures((current) => { const next = { ...current }; delete next[id]; return next })
    setGenerations((current) => ({ ...current, [id]: (current[id] ?? 0) + 1 }))
  }, [runtime])
  const value = useMemo(() => ({ runtime, slots, statuses, loading, statusError, refresh, failures, workspace, open, openSetup, restart }), [runtime, slots, statuses, loading, statusError, refresh, failures, workspace, open, openSetup, restart])
  // A view of a replaced instance that rendered once more (a hot update restarted the plugin) is not a failure: the plugin
  // starts again. The same within two seconds is, so a plugin that keeps ending itself still shows its failure.
  const autoRestarts = useRef<Record<string, number>>({})
  const failed = (id: string, error: unknown) => {
    if ((error as { name?: string } | null)?.name === 'PluginSessionEndedError' && Date.now() - (autoRestarts.current[id] ?? 0) > 2000) {
      autoRestarts.current[id] = Date.now()
      restart(id)
      return
    }
    runtime.deactivate(id)
    setFailures((current) => ({ ...current, [id]: 'Component failure' }))
  }
  return <PluginRuntimeContext.Provider value={value}><TooltipProvider>
    {pluginModules.filter((module) => statuses.some((status) => status.id === module.id && status.ready) && !failures[module.id] && (workspace || getPluginManifest(module.id)?.workspace !== 'required')).map((module) => {
      const scope = getPluginManifest(module.id)?.workspace === 'required' ? workspace!.storeId : 'application'
      return <PluginBoundary key={`${module.id}:${scope}:${generations[module.id] ?? 0}`} onFailure={(error) => failed(module.id, error)}><PluginInstance module={module} runtime={runtime} slots={slots} scope={scope} registerQueries={registerQueries} /></PluginBoundary>
    })}
    {children}
  </TooltipProvider></PluginRuntimeContext.Provider>
}
