import { AsyncLocalStorage } from 'node:async_hooks'
import type { AppTopic, EventPayloads, EventScope, HubEvent } from '~/lib/events/contract'
import { processSingleton } from '~/server/process-singleton'
import { decodeEvent, encodeJson, eventSubject, type EventEnvelope } from '../../../../../infrastructure/conductor/backplane/contract'
import type { EventTransport } from '../../../../../infrastructure/conductor/backplane/transport'

/**
 * The event bus. The app publishes its own topics of the backplane contract
 * (infrastructure/conductor/backplane/contract.ts) into the event hub in Conductor over its socket
 * (`aistudio.<scope>.<topic>`), and receives every event from there (its own and Conductor's, in one order). Anything
 * arriving is checked against the contract first; a message outside it is dropped.
 *
 * Fire and forget, end to end: an event goes to the tabs subscribed at that moment and is gone. Nothing is kept for
 * later: a tab that reconnects having missed events (its `after` is behind) gets `snapshot-required` and refetches,
 * and every (re)connect to the hub sends `resync` to every scope with listeners, so views read current state.
 *
 * Without the hub (Conductor not up yet, or unreachable) the bus keeps working in-process with per-scope local seqs.
 */

type Listener = (event: HubEvent) => void

type ScopeState = { seq: number; listeners: Set<Listener> }

type Bus = {
  scopes: Map<EventScope, ScopeState>
  authorize: (sessionId: string, scope: EventScope) => boolean
  transport: EventTransport | null
  /** True while publishes go through the hub and its events come back. */
  following: boolean
  connectedOnce: boolean
  /** Events were delivered in-process since the last connect. */
  localSince: boolean
  detach: Array<() => void>
}

const bus = processSingleton<Bus>('events.bus', () => ({
  scopes: new Map(),
  authorize: defaultAuthorize,
  transport: null,
  following: false,
  connectedOnce: false,
  localSince: false,
  detach: [],
}))

/** Default: a session may subscribe to `global`, its own `session:<id>` and any `workspace:<id>` (narrowed by sources.ts). */
function defaultAuthorize(sessionId: string, scope: EventScope): boolean {
  if (scope === 'global') return true
  if (scope === `session:${sessionId}`) return true
  if (scope.startsWith('workspace:')) return true
  return false
}

/** Replaces the scope authorization policy (restricts `workspace:<id>` to the session's attached store). */
export function setScopeAuthorizer(fn: (sessionId: string, scope: EventScope) => boolean) {
  bus.authorize = fn
}

export function isScopeAllowed(sessionId: string, scope: EventScope): boolean {
  return bus.authorize(sessionId, scope)
}

function scopeState(scope: EventScope): ScopeState {
  let state = bus.scopes.get(scope)
  if (!state) { state = { seq: 0, listeners: new Set() }; bus.scopes.set(scope, state) }
  return state
}

/** Hands the event to the scope's current listeners; nothing is kept. */
function deliver(event: HubEvent) {
  const state = scopeState(event.scope)
  if (event.seq <= state.seq) return
  state.seq = event.seq
  for (const listener of [...state.listeners]) { try { listener(event) } catch { state.listeners.delete(listener) } }
}

function deliverLocal<T extends AppTopic>(scope: EventScope, topic: T, at: number, payload: EventPayloads[T]): HubEvent<T> {
  bus.localSince = true
  const event = { scope, topic, seq: scopeState(scope).seq + 1, at, payload } as HubEvent<T>
  deliver(event as HubEvent)
  return event
}

// A refused publish is said once a minute per topic (the event is still delivered to this process's listeners).
const reported = new Map<string, number>()
function reportFailure(topic: string, error: unknown, bytes: number) {
  const now = Date.now()
  if (now - (reported.get(topic) ?? 0) < 60_000) return
  reported.set(topic, now)
  console.error(`[events] publishing ${topic} (${Math.round(bytes / 1024)} KB) failed: ${error instanceof Error ? error.message : String(error)}`)
}

/**
 * Publishes one event on `scope`; listeners subscribed to that scope receive it in order. Returns the event
 * when it was delivered in-process, or null when it went to the hub (its seq is known once it comes back).
 */
export function publish<T extends AppTopic>(scope: EventScope, topic: T, payload: EventPayloads[T]): HubEvent<T> | null {
  const at = Date.now()
  const transport = bus.transport
  if (transport && bus.following && transport.connected()) {
    const envelope: EventEnvelope<T> = { at, payload }
    const data = encodeJson(envelope)
    transport.publish(eventSubject(scope, topic), data).catch((error) => {
      reportFailure(topic, error, data.byteLength)
      deliverLocal(scope, topic, at, payload)
    })
    return null
  }
  return deliverLocal(scope, topic, at, payload)
}

/** The hub connected: receive its events from now on (subscribed at once, before the hub publishes current state). */
function onConnected(transport: EventTransport) {
  if (bus.transport !== transport) return
  const reconnect = bus.connectedOnce || bus.localSince
  // local seqs are not the hub's; whatever a tab saw before is stale now and every view resyncs
  if (reconnect) for (const state of bus.scopes.values()) state.seq = 0
  for (const previous of bus.detach.splice(1)) previous()
  bus.detach.push(transport.follow(0, (message) => {
    const event = decodeEvent(message.subject, message.data, message.seq)
    if (event) deliver(event)
  }))
  bus.following = true
  bus.connectedOnce = true
  bus.localSince = false
  if (reconnect) for (const scope of new Set<EventScope>(['global', ...activeScopes()])) publish(scope, 'resync', {})
}

/**
 * Moves the bus onto the hub's transport (one per process; a second call replaces the first). Until it connects, and
 * whenever it drops, the bus delivers in-process.
 */
export function attachBusTransport(transport: EventTransport) {
  detachBusTransport()
  bus.transport = transport
  bus.detach.push(transport.onStatus((connected) => {
    if (connected) onConnected(transport)
    else { bus.following = false; for (const stop of bus.detach.splice(1)) stop() }
  }))
  if (transport.connected()) onConnected(transport)
}

export function detachBusTransport() {
  for (const stop of bus.detach.splice(0)) stop()
  bus.transport = null
  bus.following = false
}

export function busTransport(): EventTransport | null {
  return bus.transport
}

export type SubscribeResult =
  | { kind: 'replay'; events: HubEvent[]; unsubscribe: () => void }
  | { kind: 'snapshot-required'; seq: number; unsubscribe: () => void }

/**
 * Subscribes to `scope`; `listener` receives every event delivered after this call. A subscriber that says which event
 * it saw last (`after`) and is behind the scope missed something while it was away: it gets `snapshot-required` and
 * refetches before continuing from `seq` (nothing is replayed).
 */
export function subscribe(scope: EventScope, after: number | undefined, listener: Listener): SubscribeResult {
  const state = scopeState(scope)
  const snapshot = AsyncLocalStorage.snapshot()
  const bound: Listener = (event) => snapshot(() => listener(event))
  state.listeners.add(bound)
  const unsubscribe = () => { state.listeners.delete(bound) }
  if (after === undefined || after >= state.seq) return { kind: 'replay', events: [], unsubscribe }
  return { kind: 'snapshot-required', seq: state.seq, unsubscribe }
}

export function currentSeq(scope: EventScope): number {
  return bus.scopes.get(scope)?.seq ?? 0
}

/** Number of active subscribers on a scope. */
export function subscriberCount(scope: EventScope): number {
  return bus.scopes.get(scope)?.listeners.size ?? 0
}

/** Scopes that currently have at least one listener. */
export function activeScopes(): EventScope[] {
  return [...bus.scopes.entries()].filter(([, scope]) => scope.listeners.size > 0).map(([id]) => id)
}

/** Test-only: drop all scope state and the transport between tests. */
export function resetBusForTests() {
  detachBusTransport()
  bus.scopes.clear()
  bus.authorize = defaultAuthorize
  bus.connectedOnce = false
  bus.localSince = false
}
