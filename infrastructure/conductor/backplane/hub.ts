import { subjectMatches, type BusMessage, type EventTransport, type KvChange } from './transport.ts'

/**
 * The event hub: the one place events pass through, inside Conductor. Fire and forget: a published event goes to the
 * subscribers connected at that moment and is gone; with nobody subscribed it is simply dropped. Nothing is stored and
 * nothing is replayed: a subscriber that connects (or reconnects) gets events from then on, and reads current state from
 * its owner (every view refetches; the bus says `resync`). The only data the hub holds is current state the app hands
 * Conductor (the `aistudio-config` keys: each open workspace's configuration, credential-free): one value per key,
 * replaced on write, removed on delete, gone with the process.
 *
 * Conductor uses the hub in process (`client()`); the app connects over a WebSocket (`serve`, protocol in socket.ts).
 */

export type HubSocket = {
  readonly readyState: number
  send(data: string): void
  close(code?: number, reason?: string): void
  addEventListener(type: 'message', listener: (event: { data: string | ArrayBuffer | Uint8Array }) => void): void
  addEventListener(type: 'close' | 'error', listener: () => void): void
}

export type HubSocketData = {
  hub: EventHub
  token: string
  onMessage?: (data: string | Buffer | Uint8Array) => void
  onClose?: () => void
}

/** Bun.serve `websocket` handlers bridging ServerWebSocket into `EventHub.serve()`. */
export function createHubWebSocket(): Bun.WebSocketHandler<HubSocketData> {
  return {
    open(ws) {
      const messageListeners = new Set<(event: { data: string | ArrayBuffer | Uint8Array }) => void>()
      const closeListeners = new Set<() => void>()
      let closed = false
      const adapter: HubSocket = {
        get readyState() { return closed ? WebSocket.CLOSED : ws.readyState },
        send(data: string) { ws.send(data) },
        close(code?: number, reason?: string) { closed = true; ws.close(code, reason) },
        addEventListener(type: string, listener: (...args: any[]) => void) {
          if (type === 'message') messageListeners.add(listener)
          else if (type === 'close') closeListeners.add(listener)
        },
      }
      ws.data.onMessage = (data) => {
        for (const listener of [...messageListeners]) listener({ data })
      }
      ws.data.onClose = () => {
        closed = true
        for (const listener of [...closeListeners]) listener()
      }
      ws.data.hub.serve(adapter, ws.data.token)
    },
    message(ws, data) {
      ws.data.onMessage?.(data)
    },
    close(ws) {
      ws.data.onClose?.()
    },
  }
}

export type EventHub = {
  /** An in-process subscriber/publisher (Conductor itself, and tests). */
  client(): EventTransport
  /** A remote client on an accepted WebSocket (the app); `token` is the secret its first message must carry. */
  serve(socket: HubSocket, token: string): void
  /** Fires when a remote client has connected (and proved its token): the moment to publish current state for it. */
  onPeer(listener: () => void): () => void
  /** Current values held for the config keys (tests). */
  readonly state: ReadonlyMap<string, { value: Uint8Array; revision: number }>
  /** Test-only: every in-process client goes offline or comes back, as a dropped connection would. */
  setConnected(next: boolean): void
}

type Subscriber = { filter: string; onMessage: (message: BusMessage) => void }
type Watcher = { filter: string; onChange: (change: KvChange) => void }

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export function createEventHub(): EventHub {
  const subscribers = new Set<Subscriber>()
  const watchers = new Set<Watcher>()
  const values = new Map<string, { value: Uint8Array; revision: number }>()
  const statusListeners = new Set<(connected: boolean) => void>()
  const peerListeners = new Set<() => void>()
  // Sequences only order events while they are in flight. Seeded from the clock, so a restarted hub never hands out a
  // number an earlier run already used (a subscriber compares them across a reconnect).
  let seq = Date.now() * 1000
  let revision = 0
  let up = true

  function publish(subject: string, data: Uint8Array): number {
    const message: BusMessage = { subject, data, seq: ++seq }
    for (const subscriber of [...subscribers]) {
      if (!subscribers.has(subscriber) || !subjectMatches(subscriber.filter, subject)) continue
      try { subscriber.onMessage(message) } catch { /* one subscriber never breaks another */ }
    }
    return message.seq
  }

  function put(key: string, value: Uint8Array | null): number {
    revision += 1
    if (value) values.set(key, { value, revision })
    else if (!values.delete(key)) return revision
    const change: KvChange = { key, value, revision }
    for (const watcher of [...watchers]) {
      if (!watchers.has(watcher) || !subjectMatches(watcher.filter, key)) continue
      try { watcher.onChange(change) } catch { /* never breaks the hub */ }
    }
    return revision
  }

  function subscribe(filter: string, onMessage: (message: BusMessage) => void): () => void {
    const subscriber = { filter, onMessage }
    subscribers.add(subscriber)
    return () => { subscribers.delete(subscriber) }
  }

  function watch(filter: string, onChange: (change: KvChange) => void): () => void {
    const watcher = { filter, onChange }
    watchers.add(watcher)
    // current state first, then every change
    for (const [key, entry] of values) if (subjectMatches(filter, key)) onChange({ key, value: entry.value, revision: entry.revision })
    return () => { watchers.delete(watcher) }
  }

  function requireUp() { if (!up) throw new Error('The event hub is unavailable.') }

  const hub: EventHub = {
    state: values,
    client: () => {
      const stops = new Set<() => void>()
      const track = (stop: () => void) => { stops.add(stop); return () => { stop(); stops.delete(stop) } }
      return {
        connected: () => up,
        onStatus(listener) { statusListeners.add(listener); return () => { statusListeners.delete(listener) } },
        async publish(subject, data) { requireUp(); return publish(subject, data) },
        async streamInfo() { return { first: seq + 1, last: seq } },
        // live only: the start sequence never brings anything back
        follow(_startSeq, onMessage) { return track(subscribe('>', (message) => { if (up) onMessage(message) })) },
        listen(filter, onMessage) { return track(subscribe(filter, (message) => { if (up) onMessage({ subject: message.subject, data: message.data }) })) },
        async kvPut(key, value) { requireUp(); return put(key, value) },
        async kvDelete(key) { requireUp(); put(key, null) },
        kvWatch(filter, onChange) { return track(watch(filter, onChange)) },
        async close() { for (const stop of [...stops]) stop(); stops.clear() },
      }
    },
    serve(socket, token) {
      serveSocket(socket, token, { publish, put, subscribe, watch, seq: () => seq }, () => {
        for (const listener of [...peerListeners]) { try { listener() } catch { /* never breaks the hub */ } }
      })
    },
    onPeer(listener) { peerListeners.add(listener); return () => { peerListeners.delete(listener) } },
    setConnected(next) {
      up = next
      for (const listener of [...statusListeners]) { try { listener(next) } catch { /* never breaks the hub */ } }
    },
  }
  return hub
}

/** What a remote client may ask of the hub (socket.ts speaks the other side). */
type HubCore = {
  publish(subject: string, data: Uint8Array): number
  put(key: string, value: Uint8Array | null): number
  subscribe(filter: string, onMessage: (message: BusMessage) => void): () => void
  watch(filter: string, onChange: (change: KvChange) => void): () => void
  seq(): number
}

/** How long a new connection may take to prove it knows the token. */
const AUTH_MS = 5_000

function serveSocket(socket: HubSocket, token: string, hub: HubCore, onReady: () => void) {
  const stops = new Map<string, () => void>()
  let authorized = false
  const send = (frame: Record<string, unknown>) => { if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(frame)) }
  const timer = setTimeout(() => { if (!authorized) socket.close(4401, 'Not authorized.') }, AUTH_MS)
  const stopAll = () => { clearTimeout(timer); for (const stop of stops.values()) stop(); stops.clear() }
  socket.addEventListener('close', stopAll)
  socket.addEventListener('error', stopAll)
  socket.addEventListener('message', (event) => {
    let frame: Record<string, unknown>
    try { frame = JSON.parse(typeof event.data === 'string' ? event.data : decoder.decode(event.data as ArrayBuffer | Uint8Array)) } catch { return socket.close(4400, 'Malformed frame.') }
    if (!authorized) {
      if (frame.t === 'auth' && typeof frame.token === 'string' && constantTimeEqual(frame.token, token)) {
        authorized = true
        clearTimeout(timer)
        return send({ t: 'ready' })
      }
      return socket.close(4401, 'Not authorized.')
    }
    const id = typeof frame.i === 'string' ? frame.i : ''
    const request = frame.r
    try {
      switch (frame.t) {
        case 'pub': return send({ t: 'ok', r: request, v: hub.publish(String(frame.s), encoder.encode(String(frame.d))) })
        case 'info': return send({ t: 'ok', r: request, v: { first: hub.seq() + 1, last: hub.seq() } })
        case 'kvput': return send({ t: 'ok', r: request, v: hub.put(String(frame.k), encoder.encode(String(frame.d))) })
        case 'kvdel': hub.put(String(frame.k), null); return send({ t: 'ok', r: request })
        case 'sub': {
          stops.get(id)?.()
          stops.set(id, hub.subscribe(String(frame.f), (message) => send({ t: 'msg', i: id, s: message.subject, d: decoder.decode(message.data), q: message.seq })))
          return
        }
        case 'watch': {
          stops.get(id)?.()
          stops.set(id, hub.watch(String(frame.f), (change) => send({ t: 'kv', i: id, k: change.key, d: change.value ? decoder.decode(change.value) : null, v: change.revision })))
          return
        }
        case 'stop': stops.get(id)?.(); stops.delete(id); return
        // the client renewed its subscriptions after connecting: publish current state for it now
        case 'subscribed': return onReady()
        default: return send({ t: 'err', r: request, e: 'Unknown request.' })
      }
    } catch (error) {
      send({ t: 'err', r: request, e: error instanceof Error ? error.message : String(error) })
    }
  })
}

function constantTimeEqual(a: string, b: string): boolean {
  const left = encoder.encode(a)
  const right = encoder.encode(b)
  let difference = left.length ^ right.length
  for (let index = 0; index < Math.max(left.length, right.length); index++) difference |= (left[index] ?? 0) ^ (right[index] ?? 0)
  return difference === 0
}
