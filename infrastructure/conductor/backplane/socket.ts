import type { BusMessage, EventTransport, KvChange } from './transport.ts'

/**
 * The app's connection to the event hub in Conductor (hub.ts): one WebSocket that stays open and reconnects by itself.
 * The first message proves the token; then the app publishes, subscribes and writes its current configuration keys over
 * it. Nothing is replayed after a reconnect: subscriptions are renewed and the status listeners hear `connected`, which
 * is when the app republishes its state and every view refetches. Frames are JSON text (payloads are JSON already).
 * A handshake that never answers (the gateway holding the request while Conductor restarts) is given up after
 * `connectMs` and retried, and a heartbeat every `heartbeatMs` replaces a connection that went silent without closing.
 */

export type SocketTarget = { url: string; token: string }

type Pending = { resolve: (value: unknown) => void; reject: (error: Error) => void; timer: ReturnType<typeof setTimeout> }
type Subscription =
  | { kind: 'sub'; filter: string; onMessage: (message: BusMessage) => void }
  | { kind: 'watch'; filter: string; onChange: (change: KvChange) => void }

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export function createSocketTransport(options: { target: () => Promise<SocketTarget>; retryMs?: number; requestMs?: number; connectMs?: number; heartbeatMs?: number; WebSocket?: typeof WebSocket }): EventTransport {
  const retryMs = options.retryMs ?? 1000
  const requestMs = options.requestMs ?? 10_000
  const connectMs = options.connectMs ?? 10_000
  const heartbeatMs = options.heartbeatMs ?? 15_000
  const Socket = options.WebSocket ?? WebSocket
  const statusListeners = new Set<(connected: boolean) => void>()
  const subscriptions = new Map<string, Subscription>()
  const pending = new Map<number, Pending>()
  let socket: WebSocket | null = null
  let up = false
  let closed = false
  let nextRequest = 0
  let nextId = 0

  function setUp(next: boolean) {
    if (up === next) return
    up = next
    for (const listener of [...statusListeners]) { try { listener(next) } catch { /* a listener never breaks the transport */ } }
  }

  const send = (frame: Record<string, unknown>) => { if (socket && up) socket.send(JSON.stringify(frame)) }

  function request<T>(frame: Record<string, unknown>): Promise<T> {
    if (!socket || !up) return Promise.reject(new Error('The event hub is unavailable.'))
    const r = ++nextRequest
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => { pending.delete(r); reject(new Error('The event hub did not answer.')) }, requestMs)
      pending.set(r, { resolve: resolve as (value: unknown) => void, reject, timer })
      socket!.send(JSON.stringify({ ...frame, r }))
    })
  }

  function renew(id: string, subscription: Subscription) {
    send(subscription.kind === 'sub' ? { t: 'sub', i: id, f: subscription.filter } : { t: 'watch', i: id, f: subscription.filter })
  }

  function failPending(reason: string) {
    for (const [r, entry] of pending) { clearTimeout(entry.timer); entry.reject(new Error(reason)); pending.delete(r) }
  }

  async function connect() {
    while (!closed) {
      let target: SocketTarget
      try { target = await options.target() } catch { await new Promise((resolve) => setTimeout(resolve, retryMs)); continue }
      const opened = await new Promise<WebSocket | null>((resolve) => {
        let ws: WebSocket
        try { ws = new Socket(target.url) } catch { return resolve(null) }
        let settled = false
        const done = (value: WebSocket | null) => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          if (!value) { try { ws.close() } catch { /* never opened */ } }
          resolve(value)
        }
        const timer = setTimeout(() => done(null), connectMs)
        const fail = () => done(null)
        ws.addEventListener('error', fail, { once: true })
        ws.addEventListener('close', fail, { once: true })
        ws.addEventListener('open', () => ws.send(JSON.stringify({ t: 'auth', token: target.token })), { once: true })
        ws.addEventListener('message', function ready(event) {
          try { if (JSON.parse(String(event.data)).t === 'ready') { ws.removeEventListener('message', ready); ws.removeEventListener('error', fail); ws.removeEventListener('close', fail); done(ws) } } catch { /* not ready yet */ }
        })
      })
      if (!opened) { await new Promise((resolve) => setTimeout(resolve, retryMs)); continue }
      socket = opened
      let drop = () => {}
      const lost = new Promise<void>((resolve) => {
        drop = () => { try { opened.close() } catch { /* already closing */ } resolve() }
        opened.addEventListener('close', () => resolve(), { once: true })
        opened.addEventListener('error', drop, { once: true })
      })
      // a dropped socket that still delivers something is no longer this connection
      opened.addEventListener('message', (event) => { if (socket === opened) onFrame(String(event.data)) })
      setUp(true)
      for (const [id, subscription] of subscriptions) renew(id, subscription)
      // subscriptions are in place: the hub may publish current state for this connection now
      send({ t: 'subscribed' })
      const heartbeat = setInterval(() => { request({ t: 'info' }).catch(() => drop()) }, heartbeatMs)
      await lost
      clearInterval(heartbeat)
      socket = null
      failPending('The event hub connection closed.')
      setUp(false)
      if (!closed) await new Promise((resolve) => setTimeout(resolve, retryMs))
    }
  }

  function onFrame(text: string) {
    let frame: Record<string, unknown>
    try { frame = JSON.parse(text) } catch { return }
    if (frame.t === 'ok' || frame.t === 'err') {
      const entry = pending.get(Number(frame.r))
      if (!entry) return
      pending.delete(Number(frame.r))
      clearTimeout(entry.timer)
      if (frame.t === 'ok') entry.resolve(frame.v)
      else entry.reject(new Error(String(frame.e)))
      return
    }
    const subscription = subscriptions.get(String(frame.i))
    if (!subscription) return
    if (frame.t === 'msg' && subscription.kind === 'sub') subscription.onMessage({ subject: String(frame.s), data: encoder.encode(String(frame.d)), seq: Number(frame.q) })
    else if (frame.t === 'kv' && subscription.kind === 'watch') subscription.onChange({ key: String(frame.k), value: typeof frame.d === 'string' ? encoder.encode(frame.d) : null, revision: Number(frame.v) })
  }

  function add(subscription: Subscription): () => void {
    const id = String(++nextId)
    subscriptions.set(id, subscription)
    renew(id, subscription)
    return () => { subscriptions.delete(id); send({ t: 'stop', i: id }) }
  }

  void connect()

  return {
    connected: () => up,
    onStatus(listener) { statusListeners.add(listener); return () => { statusListeners.delete(listener) } },
    publish: (subject, data) => request<number>({ t: 'pub', s: subject, d: decoder.decode(data) }),
    streamInfo: () => request<{ first: number; last: number }>({ t: 'info' }),
    // live only: there is no history to start from
    follow: (_startSeq, onMessage) => add({ kind: 'sub', filter: '>', onMessage }),
    listen: (filter, onMessage) => add({ kind: 'sub', filter, onMessage: (message) => onMessage({ subject: message.subject, data: message.data }) }),
    kvPut: (key, value) => request<number>({ t: 'kvput', k: key, d: decoder.decode(value) }),
    kvDelete: (key) => request<void>({ t: 'kvdel', k: key }),
    kvWatch: (filter, onChange) => add({ kind: 'watch', filter, onChange }),
    async close() {
      closed = true
      failPending('The event hub connection closed.')
      try { socket?.close() } catch { /* already closed */ }
      setUp(false)
    },
  }
}
