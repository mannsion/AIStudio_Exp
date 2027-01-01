import { AFTER_QUERY, SCOPES_QUERY, SESSION_QUERY, type EventScope, type ServerMessage } from './contract'

/**
 * Browser event hub client: one Server-Sent Events connection per tab (see contract.ts for why SSE
 * instead of a WebSocket), reconnecting whenever the scope set changes (attaching to a workspace,
 * subscribing/unsubscribing) and resuming each scope from the last `seq` it applied.
 */
export type EventHubHandlers = {
  onEvent(event: import('./contract').HubEvent): void
  onResync(scope: EventScope): void
  onDenied?(scope: EventScope): void
}

export type EventHub = {
  subscribe(scope: EventScope): void
  unsubscribe(scope: EventScope): void
  close(): void
}

const RECONNECT_MS = 1500
const REOPEN_DEBOUNCE_MS = 0 // coalesce several subscribe/unsubscribe calls in the same tick into one reconnect

export function connectEventHub(sessionId: string, handlers: EventHubHandlers): EventHub {
  const scopes = new Map<EventScope, number | undefined>() // scope -> last applied seq
  let source: EventSource | null = null
  let closed = false
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let reopenTimer: ReturnType<typeof setTimeout> | null = null

  function url() {
    const after = Object.fromEntries([...scopes].filter(([, seq]) => seq !== undefined))
    const params = new URLSearchParams({ [SESSION_QUERY]: sessionId, [SCOPES_QUERY]: [...scopes.keys()].join(','), [AFTER_QUERY]: JSON.stringify(after) })
    return `/api/events?${params.toString()}`
  }

  function open() {
    if (closed) return
    source?.close()
    if (scopes.size === 0) { source = null; return }
    source = new EventSource(url())
    source.onmessage = (event) => {
      let message: ServerMessage
      try { message = JSON.parse(event.data) } catch { return }
      if (message.type === 'event') { scopes.set(message.event.scope, message.event.seq); handlers.onEvent(message.event) }
      else if (message.type === 'snapshot-required') { scopes.set(message.scope, message.seq); handlers.onResync(message.scope) }
      else if (message.type === 'denied') { scopes.delete(message.scope); handlers.onDenied?.(message.scope) }
    }
    source.onerror = scheduleReconnect
  }

  function scheduleReconnect() {
    if (closed || reconnectTimer) return
    reconnectTimer = setTimeout(() => { reconnectTimer = null; open() }, RECONNECT_MS)
  }

  function reopen() {
    if (closed) return
    if (reopenTimer) clearTimeout(reopenTimer)
    reopenTimer = setTimeout(() => { reopenTimer = null; open() }, REOPEN_DEBOUNCE_MS)
  }

  return {
    subscribe(scope) {
      if (scopes.has(scope)) return
      scopes.set(scope, undefined)
      reopen()
    },
    unsubscribe(scope) {
      if (!scopes.has(scope)) return
      scopes.delete(scope)
      reopen()
    },
    close() {
      closed = true
      if (reconnectTimer) clearTimeout(reconnectTimer)
      if (reopenTimer) clearTimeout(reopenTimer)
      source?.close()
    },
  }
}
