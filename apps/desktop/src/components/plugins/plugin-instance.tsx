import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query'
import { memo, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import { PluginHostProvider } from '~/lib/plugins/host/context'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import type { PluginRuntime } from '~/lib/plugins/host/runtime'
import { getPluginManifest } from '~/plugins/registry/manifests'
import type { PluginSlots, PluginSlotTarget, SlotContentBox } from './slot-registry'

/** React StrictMode replays effects; only the final release disposes a live owned runtime. */
export function usePluginDisposal(cleanup: () => void, identity: unknown) {
  const lease = useRef(0)
  const latest = useRef(cleanup)
  latest.current = cleanup
  useEffect(() => {
    const generation = ++lease.current
    const dispose = latest.current
    return () => { queueMicrotask(() => { if (lease.current === generation) dispose() }) }
  }, [identity])
}

function BoxedContent({ box }: { box: SlotContentBox }) {
  return <>{useSyncExternalStore(box.subscribe, box.get, box.get)}</>
}

function SlotContent({ target, module }: { target: PluginSlotTarget; module: PluginClientModule }) {
  const manifest = getPluginManifest(module.id)!
  if (target.kind === 'content') return target.content ? <BoxedContent box={target.content} /> : null
  if (target.kind === 'tab-label') return module.TabLabel ? <module.TabLabel path={target.path ?? manifest.basePath} /> : <>{manifest.label}</>
  if (target.kind === 'persistent') return module.Persistent ? <module.Persistent /> : null
  const route = module.routes?.find((route) => route.path === target.route)
  if (!route) throw new Error('The plugin route has no registered view.')
  return <route.Component params={target.params ?? {}} />
}

/**
 * Every host region executes under its owner's provider and isolated query cache. Memoized: the runtime provider
 * re-renders on app state the plugin may not read; the plugin redraws through its host subscription instead.
 */
export const PluginInstance = memo(function PluginInstance({ module, runtime, slots, scope, registerQueries }: { module: PluginClientModule; runtime: PluginRuntime; slots: PluginSlots; scope: string; registerQueries: (client: QueryClient) => () => void }) {
  const host = useMemo(() => runtime.host(module.id, scope), [runtime, module.id, scope])
  const parentQueries = useQueryClient()
  const [queries] = useState(() => new QueryClient({ defaultOptions: parentQueries.getDefaultOptions() }))
  const targets = useSyncExternalStore(slots.subscribe, slots.snapshot, slots.snapshot)
  usePluginDisposal(() => { queries.clear(); runtime.release(host) }, host)
  useEffect(() => registerQueries(queries), [registerQueries, queries])
  useEffect(() => { const cleanup = module.activate?.(host); runtime.activated(module.id); return cleanup }, [module, runtime, host])
  const children = <>
    {module.Contributions ? <module.Contributions /> : null}
    {targets.filter((target) => target.pluginId === module.id).map((target) => createPortal(
      <SlotContent target={target} module={module} />, target.element, target.id,
    ))}
  </>
  return <PluginHostProvider host={host}><QueryClientProvider client={queries}>{module.Provider ? <module.Provider>{children}</module.Provider> : children}</QueryClientProvider></PluginHostProvider>
})
