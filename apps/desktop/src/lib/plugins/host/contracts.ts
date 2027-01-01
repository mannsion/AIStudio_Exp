import type { ComponentType, ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import type { FloatingWindowOptions } from '~/components/floating'
import type { TreeMenuItem, TreeNode } from '~/components/tree/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import type { CapabilityToken } from './capabilities'
import type { PluginSetupStatus } from '../contracts'

export type Dispose = () => void
export type DockRegion = 'right' | 'bottom'
export type PluginDockContribution = { right?: ReactNode | false; bottom?: ReactNode | false }
/**
 * A plugin's place in the workspace tree: one node (the plugin's name, icon and colors) holding its items. Item ids are
 * the plugin's own; the host scopes them under the plugin, so plugins never collide.
 */
export type PluginWorkspaceContribution = {
  items: TreeNode[]
  /** Open the plugin's node (`null`: its home page) or one of its items. */
  open(itemId: string | null): void
  /** The item the plugin's view shows now, selected in the tree. */
  selected?: string | null
  /**
   * What the plugin's node (`null`) or one of its items can do: its right-click menu and, for `quick` and destructive items, its
   * hover buttons (components/tree/types.ts `TreeMenuItem`). Every item that can be deleted has a destructive Delete; a dialog an
   * item opens is drawn by the contribution (components/tree/menu-dialog.tsx `useMenuDialog`).
   */
  menu?: (itemId: string | null) => TreeMenuItem[]
  /** An item marked `drag` was dropped onto another of its items marked `drop`. */
  move?: (itemId: string, targetId: string) => void
  /**
   * Pictures were dropped on one of its items marked `pictures` (`null`: on the plugin's own node). Throwing (or
   * rejecting) shows the message in the workspace tree.
   */
  dropPictures?: (itemId: string | null, items: DraggedPicture[]) => void | Promise<void>
}
export type PluginWorkspaceIdentity = { storeId: string; name: string }
export type PluginLocation = { href: string; pathname: string; search: string }
export type PluginHostSnapshot = {
  location: PluginLocation
  workspace: PluginWorkspaceIdentity | null
  docks: { right: { open: boolean }; bottom: { open: boolean; maximized: boolean } }
  remembered: Readonly<Record<string, string>>
  setup: PluginSetupStatus | null
}
export type PluginClientModule = {
  id: string
  icon: LucideIcon
  TabLabel?: ComponentType<{ path: string }>
  Provider?: ComponentType<{ children: ReactNode }>
  Persistent?: ComponentType
  Contributions?: ComponentType
  routes?: readonly { path: string; Component: ComponentType<{ params: Record<string, string> }> }[]
  /**
   * The plugin's own settings, shown on its Settings › Plugins page while it is on. Rendered by that page, outside the
   * plugin's running instance: it may use only global queries and server functions, never the plugin host.
   */
  Settings?: ComponentType
  activate?: (host: PluginHost) => void | Dispose
}
export type PluginCommand<TInput = void, TResult = void> = {
  id: string
  title: string
  run(input: TInput, signal: AbortSignal): TResult | Promise<TResult>
}
export type PluginEventMap = {
  'workspace.changed': { previous: PluginWorkspaceIdentity | null; current: PluginWorkspaceIdentity | null }
  'navigation.changed': { location: PluginLocation }
  'plugin.activated': { pluginId: string }
  'plugin.deactivated': { pluginId: string; reason: 'disabled' | 'setup-required' | 'workspace-changed' | 'shutdown' }
}

/** A trusted installed plugin receives an owner-scoped host, never the platform stores. */
export interface PluginHost {
  readonly pluginId: string
  snapshot(): PluginHostSnapshot
  subscribe(listener: () => void): Dispose
  navigation: {
    open(href: string): Promise<void>
    openPlugin(pluginId: string, href?: string): Promise<void>
    openSettings(section?: string): Promise<void>
  }
  tabs: {
    open(href: string, options?: { keep?: boolean }): Promise<void>
    focus(href: string): Promise<void>
    close(href: string): void
    closeUnder(href: string): void
    keep(href: string): void
  }
  views: { render(content: ReactNode, options?: { inline?: boolean }): ReactNode }
  docks: {
    publish(contribution: PluginDockContribution | null): Dispose
    open(region: DockRegion): void
    close(region: DockRegion): void
    toggle(region: DockRegion): void
    maximize(region: 'bottom', value?: boolean): void
  }
  windows: {
    open(options: FloatingWindowOptions): { id: string; focus(): void; close(): void }
    focus(id: string): void
    close(id: string): void
  }
  workspace: {
    current(): PluginWorkspaceIdentity | null
    contribute(contribution: PluginWorkspaceContribution | null): Dispose
  }
  state: { get(key: string, fallback?: string): string; remember(key: string, value: string): void }
  commands: {
    register<TInput, TResult>(command: PluginCommand<TInput, TResult>): Dispose
    execute<TInput, TResult>(id: string, input: TInput): Promise<TResult>
  }
  events: {
    on<K extends keyof PluginEventMap>(event: K, listener: (payload: PluginEventMap[K]) => void): Dispose
  }
  capabilities: {
    provide<T>(token: CapabilityToken<T>, value: T): Dispose
    get<T>(token: CapabilityToken<T>): T | undefined
    require<T>(token: CapabilityToken<T>): T
  }
  lifecycle: { readonly signal: AbortSignal; onDispose(cleanup: Dispose): Dispose }
}
