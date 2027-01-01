import { useContext, useSyncExternalStore } from 'react'
import type { PluginSetupStatus } from '~/lib/plugins/contracts'
import type { PluginRuntime } from '~/lib/plugins/host/runtime'
import type { PluginSlots } from './slot-registry'
import { getPluginManifest } from '~/plugins/registry/manifests'
import type { PluginWorkspaceIdentity } from '~/lib/plugins/host/contracts'
import { stableContext } from '~/lib/stable-context'

export type PluginRuntimeContextValue = {
  runtime: PluginRuntime
  slots: PluginSlots
  statuses: readonly PluginSetupStatus[]
  loading: boolean
  statusError: string | null
  refresh(): void
  failures: Readonly<Record<string, string>>
  workspace: PluginWorkspaceIdentity | null
  open(pluginId: string, href?: string): Promise<void>
  openSetup(pluginId: string): Promise<void>
  restart(pluginId: string): void
}
export const PluginRuntimeContext = stableContext<PluginRuntimeContextValue | null>('plugin-runtime', null)

export function usePluginRuntime() {
  const value = useContext(PluginRuntimeContext)
  if (!value) throw new Error('The application plugin runtime is not mounted.')
  return value
}

export function usePluginViews() {
  const { runtime, statuses, failures, workspace } = usePluginRuntime()
  const snapshot = useSyncExternalStore(runtime.subscribeViews, runtime.views, runtime.views)
  const ready = (owner: string, scope: string) => statuses.some((status) => status.id === owner && status.ready) && !failures[owner] && (getPluginManifest(owner)?.workspace !== 'required' || Boolean(workspace && scope === workspace.storeId))
  return { docks: snapshot.docks.filter((entry) => ready(entry.owner, entry.scope)), workspace: snapshot.workspace.filter((entry) => ready(entry.owner, entry.scope)) }
}
