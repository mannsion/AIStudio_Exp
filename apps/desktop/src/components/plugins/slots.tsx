import { useEffect, useId, useLayoutEffect, useMemo, useState, type ReactNode } from 'react'
import { useBootHold } from '~/components/startup/boot-cover'
import { Button } from '~/components/ui/button'
import { getPluginManifest } from '~/plugins/registry/manifests'
import { usePluginRuntime } from './runtime-context'
import { createSlotContentBox, type PluginSlotKind } from './slot-registry'
import { ErrorLine } from '~/components/ui/alert'

export function PluginSlot({ pluginId, kind, path, route, params, children, inline = false, className }: {
  pluginId: string; kind: PluginSlotKind; path?: string; route?: string; params?: Record<string, string>; children?: ReactNode; inline?: boolean; className?: string
}) {
  const id = useId()
  const { slots, statuses, loading, statusError, refresh, failures, openSetup, restart } = usePluginRuntime()
  const [element, setElement] = useState<HTMLElement | null>(null)
  const stableParams = useMemo(() => params, [JSON.stringify(params)])
  const status = statuses.find((status) => status.id === pluginId)
  const ready = Boolean(status?.ready && !failures[pluginId])
  useBootHold(loading)
  const [content] = useState(() => createSlotContentBox(children))
  // New children reach the portal through the box; the slot itself registers only when its place changes.
  useLayoutEffect(() => { content.set(children) })
  useEffect(() => {
    if (!element || !ready) return
    return slots.register({ id, pluginId, kind, element, path, route, params: stableParams, content })
  }, [slots, id, pluginId, kind, element, ready, path, route, stableParams, content])
  if (!ready) {
    const label = getPluginManifest(pluginId)?.label ?? pluginId
    if (inline) return <span>{label}</span>
    return <div className="flex h-full min-h-0 flex-col items-start justify-center gap-3 p-5 text-ui">
      {statusError && !failures[pluginId] && !loading
        ? <ErrorLine variant="inline" message={`Cannot check ${label}: ${statusError}`} onRetry={refresh} />
        : <p role="status">{failures[pluginId] ? `${label} encountered a component error.` : loading ? `Checking ${label}…` : status && !status.enabled ? `${label} is turned off.` : status?.issues[0] ? `${label} can’t run yet. ${status.issues[0].label}: ${status.issues[0].message}` : `${label} needs setup before it can run.`}</p>}
      {failures[pluginId] ? <Button variant="outline" onClick={() => restart(pluginId)}>Restart plugin</Button> : null}
      {statusError && (failures[pluginId] || loading) ? <Button variant="outline" onClick={refresh}>Retry</Button> : null}
      {!loading && !statusError && !failures[pluginId] ? <Button onClick={() => void openSetup(pluginId)}>{status && !status.enabled ? 'Turn it on' : 'Fix it'}</Button> : null}
    </div>
  }
  return inline ? <span ref={setElement} className={className ?? 'contents'} /> : <div ref={setElement} className={className ?? 'flex h-full min-h-0 min-w-0 flex-1 flex-col'} />
}

export function PluginContent({ pluginId, children, inline = false }: { pluginId: string; children: ReactNode; inline?: boolean }) {
  return <PluginSlot pluginId={pluginId} kind="content" inline={inline}>{children}</PluginSlot>
}

export function PluginRouteView({ pluginId, route, params }: { pluginId: string; route: string; params: Record<string, string> }) {
  return <PluginSlot pluginId={pluginId} kind="route" route={route} params={params} />
}

/** Resolve plugin setup before any workspace gate, including direct links and restored tabs. */
export function PluginAccessGate({ pluginId, children }: { pluginId?: string; children: ReactNode }) {
  const { statuses, loading, openSetup } = usePluginRuntime()
  const status = statuses.find((status) => status.id === pluginId)
  useBootHold(Boolean(pluginId) && loading, 'gate')
  useEffect(() => { if (pluginId && status && !status.ready) void openSetup(pluginId) }, [status?.ready, pluginId, openSetup])
  if (pluginId && !status?.ready) return <PluginSlot pluginId={pluginId} kind="content" />
  return <>{children}</>
}
