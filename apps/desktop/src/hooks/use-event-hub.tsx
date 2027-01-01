import { useQuery, useQueryClient, type Query, type QueryClient } from '@tanstack/react-query'
import { applyEvent } from '~/lib/events/apply'
import { useContext, useEffect, useMemo, useRef, type ReactNode } from 'react'
import { connectEventHub } from '~/lib/events/client'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { tabSessionId } from '~/lib/session/tab-session'
import type { EventScope, HubEvent } from '~/lib/events/contract'
import { stableContext } from '~/lib/stable-context'

/** Queries made stale by a burst of events (a run's progress, a streaming turn) refetch once per window. */
const BATCH_MS = 100

type RegisterCache = (client: QueryClient) => () => void
const EventCaches = stableContext<RegisterCache | null>('event-caches', null)

/**
 * The tab's event hub, mounted in front of every gate below the foundation (src/components/startup/app-gate.tsx)
 * so the storage, setup and plugin screens follow events too. Plugin instances register their own query caches.
 */
export function EventHub({ children }: { children: ReactNode }) {
  const caches = useRef(new Set<QueryClient>())
  useEventHub(caches)
  const register = useMemo<RegisterCache>(() => (client) => { caches.current.add(client); return () => { caches.current.delete(client) } }, [])
  return <EventCaches.Provider value={register}>{children}</EventCaches.Provider>
}

/** Registers a plugin's query cache with the event hub; returns the unregister function. */
export function useEventCacheRegistration(): RegisterCache {
  const register = useContext(EventCaches)
  if (!register) throw new Error('The event hub is not mounted.')
  return register
}

/**
 * One event stream per tab (contract.ts), subscribed to `global`, this tab's own `session:<id>` and
 * `workspace:<id>` for whichever workspace this tab is attached to (re-subscribing when that changes).
 * Events update every query cache the same way: the host's and each registered plugin's.
 */
function useEventHub(caches: { current: Set<QueryClient> }) {
  const queryClient = useQueryClient()

  // The workspace this tab is attached to, from the same session query the workspace gate opens it through (so an
  // attach that happens while the stream connects is never missed).
  const session = useQuery(workspaceSessionQuery)
  const attachedStoreId = session.data?.active?.storeId ?? null

  const hubRef = useRef<ReturnType<typeof connectEventHub> | null>(null)
  const workspaceScope: EventScope | null = attachedStoreId ? `workspace:${attachedStoreId}` : null
  const workspaceScopeRef = useRef<EventScope | null>(null)
  const wantedScope = useRef(workspaceScope)
  wantedScope.current = workspaceScope

  useEffect(() => {
    const sessionId = tabSessionId()
    const stale = new Map<QueryClient, Set<Query>>()
    let timer: ReturnType<typeof setTimeout> | null = null
    const flush = () => {
      timer = null
      for (const [client, queries] of stale) void client.invalidateQueries({ predicate: (query) => queries.has(query) })
      stale.clear()
    }
    const receive = (event: HubEvent) => {
      for (const client of [queryClient, ...caches.current]) {
        const queries = applyEvent(client, event)
        if (queries.length) stale.set(client, new Set([...stale.get(client) ?? [], ...queries]))
      }
      if (stale.size && !timer) timer = setTimeout(flush, BATCH_MS)
    }
    const hub = connectEventHub(sessionId, {
      onEvent: receive,
      onResync: (scope) => receive({ scope, topic: 'resync', seq: 0, at: Date.now(), payload: {} }),
    })
    hubRef.current = hub
    hub.subscribe('global')
    hub.subscribe(`session:${sessionId}`)
    // a new connection (also React re-running effects) starts with the attached workspace's scope
    if (wantedScope.current) hub.subscribe(wantedScope.current)
    workspaceScopeRef.current = wantedScope.current
    return () => { hubRef.current = null; workspaceScopeRef.current = null; hub.close(); if (timer) clearTimeout(timer) }
  }, [queryClient, caches])

  useEffect(() => {
    const hub = hubRef.current
    const previous = workspaceScopeRef.current
    if (!hub || previous === workspaceScope) return
    if (previous) hub.unsubscribe(previous)
    if (workspaceScope) hub.subscribe(workspaceScope)
    workspaceScopeRef.current = workspaceScope
  }, [workspaceScope])
}
