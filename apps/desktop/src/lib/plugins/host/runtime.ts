import type { ReactNode } from 'react'
import type { PluginManifest, PluginSetupStatus } from '../contracts'
import type { FloatingWindowOptions } from '~/components/floating'
import type { TreeNode } from '~/components/tree/types'
import { PluginCapabilityUnavailableError } from './capabilities'
import type { CapabilityToken } from './capabilities'
import type { Dispose, DockRegion, PluginCommand, PluginDockContribution, PluginEventMap, PluginHost, PluginHostSnapshot, PluginWorkspaceContribution } from './contracts'

export type PlatformSnapshot = Omit<PluginHostSnapshot, 'setup'>
export type PluginViews = {
  docks: readonly { owner: string; scope: string; value: PluginDockContribution }[]
  workspace: readonly { owner: string; scope: string; value: PluginWorkspaceContribution }[]
}
type Owned<T> = { owner: string; scope: string; instance: string; value: T; token: symbol }
type HostEntry = { host: PluginHost; manifest: PluginManifest; scope: string; instance: string; controller: AbortController; snapshot: PluginHostSnapshot; listeners: Set<() => void>; cleanups: Set<Dispose> }

export type PluginPlatform = {
  manifests: readonly PluginManifest[]
  snapshot(): PlatformSnapshot
  setup(id: string): PluginSetupStatus | null
  navigate(href: string): Promise<void>
  openPlugin(id: string, href?: string): Promise<void>
  keepTab(href: string): void
  closeTabs(predicate: (href: string) => boolean): void
  /** The right dock is the owner's own side panel; the bottom dock is shared. */
  setDock(region: DockRegion, open: boolean | 'toggle', owner: string): void
  maximizeBottom(value: boolean): void
  openWindow(options: FloatingWindowOptions): void
  focusWindow(id: string): void
  closeWindow(id: string): void
  remember(key: string, value: string): void
  wrap(owner: string, content: ReactNode, inline?: boolean): ReactNode
  identifierLimit(): number
  report(error: unknown): void
}

function localHref(value: string): string {
  if (!value.startsWith('/') || value.startsWith('//') || /[\\\u0000-\u001f]/.test(value)) throw new Error('Plugin navigation requires a local application path.')
  const url = new URL(value, 'http://aistudio.local')
  if (url.origin !== 'http://aistudio.local' || url.hash) throw new Error('Plugin navigation requires a local application path without a fragment.')
  return `${url.pathname}${url.search}`
}

/** One application session owns its registrations. Disposed hosts cannot mutate their replacement. */
/**
 * A host operation from a plugin instance that has been replaced or stopped. During a restart (a hot update, a setup
 * change) the old instance's views may render once more before they unmount: the shell restarts the plugin instead of
 * treating it as a failure (its name is checked, since a hot update can load this module twice).
 */
export class PluginSessionEndedError extends Error {
  constructor() {
    super('This plugin session has ended.')
    this.name = 'PluginSessionEndedError'
  }
}

export function createPluginRuntime(platform: PluginPlatform) {
  const session = crypto.randomUUID()
  const entries = new Map<string, HostEntry>()
  const actors = new Set<HostEntry>()
  const docks = new Map<string, Owned<PluginDockContribution>>()
  const workspace = new Map<string, Owned<PluginWorkspaceContribution>>()
  const capabilities = new Map<string, Owned<{ version: number; implementation: unknown }>>()
  const commands = new Map<string, Owned<PluginCommand<unknown, unknown>>>()
  const events = new Map<keyof PluginEventMap, Set<(payload: never) => void>>()
  const viewListeners = new Set<() => void>()
  let views: PluginViews = { docks: [], workspace: [] }
  let previous = platform.snapshot()
  let disposed = false

  function publishViews() {
    const active = <T>(items: Iterable<Owned<T>>) => [...items].filter((item) => entries.get(item.owner)?.instance === item.instance).map(({ owner, scope, value }) => ({ owner, scope, value }))
    views = { docks: active(docks.values()), workspace: active(workspace.values()) }
    for (const listener of viewListeners) listener()
  }
  function emit<K extends keyof PluginEventMap>(event: K, payload: PluginEventMap[K]) {
    for (const listener of [...events.get(event) ?? []]) { try { listener(payload as never) } catch (error) { platform.report(error) } }
  }
  function capabilityChanged() {
    for (const entry of entries.values()) {
      entry.snapshot = { ...entry.snapshot }
      for (const listener of entry.listeners) listener()
    }
  }
  /**
   * Whether a plugin's view of the state is unchanged: the same place, workspace, docks, setup and its own remembered
   * values. An unchanged view keeps its object and wakes nothing, so a remembered choice of one plugin (or any app state
   * a plugin does not see) never redraws another plugin's views.
   */
  function sameSnapshot(a: PluginHostSnapshot, b: PluginHostSnapshot): boolean {
    const keysA = Object.keys(a.remembered)
    return a.location.href === b.location.href && a.workspace?.storeId === b.workspace?.storeId && a.workspace?.name === b.workspace?.name
      && a.docks.right.open === b.docks.right.open && a.docks.bottom.open === b.docks.bottom.open && a.docks.bottom.maximized === b.docks.bottom.maximized
      && (a.setup === b.setup || JSON.stringify(a.setup) === JSON.stringify(b.setup))
      && keysA.length === Object.keys(b.remembered).length && keysA.every((key) => a.remembered[key] === b.remembered[key])
  }
  function scopedSnapshot(manifest: PluginManifest): PluginHostSnapshot {
    const current = platform.snapshot()
    const prefix = `plugin:${manifest.id}:state:`
    const remembered: Record<string, string> = {}
    for (const key of manifest.state?.legacyKeys ?? []) if (current.remembered[key] !== undefined) remembered[key] = current.remembered[key]
    // a merged plugin's choices read as the plugin's own until it remembers that key itself
    for (const legacy of manifest.state?.legacyPlugins ?? []) {
      const old = `plugin:${legacy}:state:`
      for (const [key, value] of Object.entries(current.remembered)) if (key.startsWith(old)) remembered[key.slice(old.length)] = value
    }
    for (const [key, value] of Object.entries(current.remembered)) if (key.startsWith(prefix)) remembered[key.slice(prefix.length)] = value
    return { ...current, remembered, setup: platform.setup(manifest.id) }
  }
  function validKey(value: string) {
    if (!value || value.length > platform.identifierLimit() || /[\u0000-\u001f]/.test(value)) throw new Error('Invalid plugin resource identifier.')
    return value
  }
  function ownPath(manifest: PluginManifest, href: string) {
    const path = localHref(href)
    const pathname = new URL(path, 'http://aistudio.local').pathname
    if (pathname !== manifest.basePath && !pathname.startsWith(`${manifest.basePath}/`)) throw new Error(`The ${manifest.id} plugin does not own that route.`)
    return path
  }
  function guard(entry: HostEntry) {
    if (disposed || entry.controller.signal.aborted || entries.get(entry.manifest.id) !== entry) throw new PluginSessionEndedError()
    if (!platform.setup(entry.manifest.id)?.ready) throw new Error('Complete this plugin setup before using it.')
  }
  function track(entry: HostEntry, cleanup: Dispose): Dispose {
    let active = true
    const release = () => { if (!active) return; active = false; entry.cleanups.delete(release); cleanup() }
    entry.cleanups.add(release)
    return release
  }
  function register<T>(entry: HostEntry, registry: Map<string, Owned<T>>, key: string, value: T, changed: Dispose = () => {}) {
    guard(entry)
    const previous = registry.get(key)
    if (previous && previous.owner !== entry.manifest.id) throw new Error(`Plugin registration is already owned: ${key}`)
    const token = Symbol(key)
    registry.set(key, { owner: entry.manifest.id, scope: entry.scope, instance: entry.instance, value, token })
    changed()
    return track(entry, () => { if (registry.get(key)?.token === token) { registry.delete(key); changed() } })
  }
  /** Items are validated (keys, unique ids, no cycles) and copied, independent of the caller's mutable object. */
  function contributeWorkspace(entry: HostEntry, value: PluginWorkspaceContribution): Dispose {
    guard(entry)
    const ids = new Set<string>()
    const ancestors = new Set<TreeNode>()
    function copy(node: TreeNode): TreeNode {
      if (ancestors.has(node)) throw new Error('A plugin workspace contribution cannot contain a cycle.')
      validKey(node.id)
      if (ids.has(node.id)) throw new Error(`Duplicate plugin workspace item: ${node.id}.`)
      ids.add(node.id)
      ancestors.add(node)
      const children = node.children?.map(copy)
      ancestors.delete(node)
      return { ...node, ...(children ? { children } : {}) }
    }
    return register(entry, workspace, entry.manifest.id, { ...value, items: value.items.map(copy) }, publishViews)
  }
  function host(id: string, scope = 'application'): PluginHost {
    const existing = entries.get(id)
    if (existing?.scope === scope) return existing.host
    if (disposed) throw new Error('The plugin runtime has ended.')
    const manifest = platform.manifests.find((manifest) => manifest.id === id)
    if (!manifest) throw new Error('Unknown installed plugin.')
    const controller = new AbortController()
    const instance = crypto.randomUUID()
    const entry: HostEntry = { host: null as unknown as PluginHost, manifest, scope, instance, controller, snapshot: scopedSnapshot(manifest), listeners: new Set(), cleanups: new Set() }
    const windowIds = new Set<string>()
    const windowId = (local: string) => `plugin:${id}:${session}:${instance}:window:${validKey(local)}`
    const capability = <T>(token: CapabilityToken<T>): T | undefined => {
      guard(entry)
      if (![...manifest.capabilities.provides, ...manifest.capabilities.requires].some((item) => item.id === token.id && item.version === token.version)) throw new Error(`Plugin ${id} does not declare capability ${token.id}@${token.version}.`)
      const supplied = capabilities.get(`${token.id}@${token.version}`)
      if (!supplied || entries.get(supplied.owner)?.instance !== supplied.instance || supplied.value.version !== token.version || !platform.setup(supplied.owner)?.ready) return undefined
      return supplied.value.implementation as T
    }
    entry.host = {
      pluginId: id,
      snapshot: () => entry.snapshot,
      subscribe: (listener) => { entry.listeners.add(listener); return () => { entry.listeners.delete(listener) } },
      navigation: {
        open: async (href) => { guard(entry); await platform.navigate(ownPath(manifest, href)) },
        openPlugin: async (target, href) => { guard(entry); await platform.openPlugin(target, href) },
        openSettings: async (section = 'plugins') => { guard(entry); await platform.navigate(`/settings/${encodeURIComponent(section)}${section === 'plugins' ? `?plugin=${encodeURIComponent(id)}` : ''}`) },
      },
      tabs: {
        open: async (href, options) => { guard(entry); const path = ownPath(manifest, href); await platform.navigate(path); if (options?.keep) platform.keepTab(path) },
        focus: async (href) => { guard(entry); await platform.navigate(ownPath(manifest, href)) },
        close: (href) => { guard(entry); const path = ownPath(manifest, href); platform.closeTabs((candidate) => candidate === path) },
        closeUnder: (href) => { guard(entry); const path = ownPath(manifest, href).split('?')[0]; platform.closeTabs((candidate) => { const bare = candidate.split('?')[0]; return bare === path || bare.startsWith(`${path}/`) }) },
        keep: (href) => { guard(entry); platform.keepTab(ownPath(manifest, href)) },
      },
      views: { render: (content, options) => { guard(entry); return platform.wrap(id, content, options?.inline) } },
      docks: {
        publish: (value) => value ? register(entry, docks, id, value, publishViews) : () => {},
        open: (region) => { guard(entry); platform.setDock(region, true, id) },
        close: (region) => { guard(entry); platform.setDock(region, false, id) },
        toggle: (region) => { guard(entry); platform.setDock(region, 'toggle', id) },
        maximize: (_region, value) => { guard(entry); platform.maximizeBottom(value ?? !platform.snapshot().docks.bottom.maximized) },
      },
      windows: {
        open: (options) => {
          guard(entry)
          const key = windowId(options.id)
          windowIds.add(key)
          platform.openWindow({ ...options, id: key, group: options.group ? `plugin:${id}:group:${validKey(options.group)}` : undefined, content: platform.wrap(id, options.content), actions: options.actions ? platform.wrap(id, options.actions, true) : undefined })
          return { id: options.id, focus: () => { guard(entry); platform.focusWindow(key) }, close: () => { guard(entry); platform.closeWindow(key); windowIds.delete(key) } }
        },
        focus: (local) => { guard(entry); platform.focusWindow(windowId(local)) },
        close: (local) => { guard(entry); const key = windowId(local); platform.closeWindow(key); windowIds.delete(key) },
      },
      workspace: { current: () => entry.snapshot.workspace, contribute: (value) => value ? contributeWorkspace(entry, value) : () => {} },
      state: {
        get: (key, fallback = '') => entry.snapshot.remembered[validKey(key)] ?? fallback,
        remember: (key, value) => {
          guard(entry); validKey(key)
          if (manifest.state?.legacyKeys.includes(key)) platform.remember(key, '')
          for (const legacy of manifest.state?.legacyPlugins ?? []) if (entry.snapshot.remembered[key] !== undefined) platform.remember(`plugin:${legacy}:state:${key}`, '')
          platform.remember(`plugin:${id}:state:${key}`, value)
          const remembered = { ...entry.snapshot.remembered }
          if (value) remembered[key] = value; else delete remembered[key]
          entry.snapshot = { ...entry.snapshot, remembered }
          for (const listener of entry.listeners) listener()
        },
      },
      commands: {
        register: (command) => register(entry, commands, `${id}:${validKey(command.id)}`, command as PluginCommand<unknown, unknown>),
        execute: async <TInput, TResult>(local: string, input: TInput) => { guard(entry); const command = commands.get(`${id}:${validKey(local)}`); if (!command || command.instance !== entry.instance) throw new Error('Plugin command is unavailable.'); return await command.value.run(input, controller.signal) as TResult },
      },
      events: {
        on: (event, listener) => {
          guard(entry)
          const listeners = events.get(event) ?? new Set()
          events.set(event, listeners)
          const callback = listener as (value: never) => void
          listeners.add(callback)
          return track(entry, () => { listeners.delete(callback); if (!listeners.size) events.delete(event) })
        },
      },
      capabilities: {
        provide: (token, implementation) => {
          if (!manifest.capabilities.provides.some((item) => item.id === token.id && item.version === token.version)) throw new Error(`Plugin ${id} does not provide ${token.id}@${token.version}.`)
          return register(entry, capabilities, `${token.id}@${token.version}`, { version: token.version, implementation }, capabilityChanged)
        },
        get: capability,
        require: (token) => { const value = capability(token); if (value === undefined) throw new PluginCapabilityUnavailableError(token.id, platform.manifests.find((manifest) => manifest.capabilities.provides.some((item) => item.id === token.id && item.version === token.version))?.id); return value },
      },
      lifecycle: { signal: controller.signal, onDispose: (cleanup) => { guard(entry); return track(entry, cleanup) } },
    }
    track(entry, () => { for (const key of windowIds) platform.closeWindow(key); windowIds.clear() })
    entries.set(id, entry)
    actors.add(entry)
    return entry.host
  }
  function release(entry: HostEntry, reason: PluginEventMap['plugin.deactivated']['reason'] = 'shutdown') {
    if (!actors.has(entry)) return
    emit('plugin.deactivated', { pluginId: entry.manifest.id, reason })
    if (entries.get(entry.manifest.id) === entry) entries.delete(entry.manifest.id)
    actors.delete(entry)
    entry.controller.abort()
    for (const cleanup of [...entry.cleanups].reverse()) { try { cleanup() } catch (error) { platform.report(error) } }
    entry.listeners.clear()
  }
  function deactivate(id: string, reason: PluginEventMap['plugin.deactivated']['reason'] = 'shutdown') { const entry = entries.get(id); if (entry) release(entry, reason) }
  return {
    host,
    deactivate,
    release(host: PluginHost) { const entry = [...actors].find((entry) => entry.host === host); if (entry) release(entry) },
    activated: (id: string) => emit('plugin.activated', { pluginId: id }),
    update() {
      const current = platform.snapshot()
      for (const entry of [...actors]) {
        if (entries.get(entry.manifest.id) !== entry) release(entry, 'workspace-changed')
        else if (!platform.setup(entry.manifest.id)?.ready) release(entry, platform.setup(entry.manifest.id)?.enabled === false ? 'disabled' : 'setup-required')
      }
      for (const entry of [...entries.values()]) {
        const next = scopedSnapshot(entry.manifest)
        if (sameSnapshot(entry.snapshot, next)) continue
        entry.snapshot = next
        for (const listener of entry.listeners) listener()
      }
      if (previous.location.href !== current.location.href) emit('navigation.changed', { location: current.location })
      if (previous.workspace?.storeId !== current.workspace?.storeId) emit('workspace.changed', { previous: previous.workspace, current: current.workspace })
      previous = current
    },
    views: () => views,
    subscribeViews: (listener: () => void) => { viewListeners.add(listener); return () => { viewListeners.delete(listener) } },
    dispose() { if (disposed) return; for (const entry of [...actors]) release(entry); disposed = true; events.clear(); viewListeners.clear() },
  }
}

export type PluginRuntime = ReturnType<typeof createPluginRuntime>
