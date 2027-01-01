import { AFTER_QUERY, SCOPES_QUERY, SESSION_QUERY, type EventScope, type ServerMessage } from '~/lib/events/contract'
import { isScopeAllowed, subscribe } from './bus'
import { isEventScope } from '../../../../../infrastructure/conductor/backplane/contract'
import { startEventSources } from './sources'

async function storageDown() {
  return !(await (await import('~/server/storage/service')).storage.check()).ok
}

const HEARTBEAT_MS = 20_000
const RECONNECT_MS = 1500

/**
 * Streams every requested scope's events to one browser tab as Server-Sent Events. See contract.ts for
 * why this is SSE and not a WebSocket. The client reconnects with a new `scopes`/`after` query string
 * whenever the set of scopes it wants changes (e.g. the tab attaches to a different workspace).
 */
export async function handleEventStream(request: Request, storageUnavailable: () => Promise<boolean> = storageDown): Promise<Response> {
  const url = new URL(request.url)
  const sessionId = url.searchParams.get(SESSION_QUERY)
  if (!sessionId) return new Response('Missing session id.', { status: 400 })

  // Only scopes the contract knows; a resume point only when it is a sequence number.
  const scopes = (url.searchParams.get(SCOPES_QUERY) ?? '').split(',').map((scope) => scope.trim()).filter(isEventScope)
  const after = new Map<EventScope, number>()
  try {
    const parsed = JSON.parse(url.searchParams.get(AFTER_QUERY) ?? '{}') as Record<string, unknown>
    for (const scope of scopes) if (Number.isSafeInteger(parsed[scope]) && (parsed[scope] as number) >= 0) after.set(scope, parsed[scope] as number)
  } catch { /* treat as no resume state */ }

  void startEventSources()
  // While storage is unavailable a tab learns only that something changed (`resync`, e.g. the root was fixed);
  // the stream then ends, and the tab reconnects to the full stream once storage is usable.
  const restricted = await storageUnavailable().catch(() => true)

  const encoder = new TextEncoder()
  const unsubscribes: Array<() => void> = []
  let heartbeat: ReturnType<typeof setInterval> | null = null

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      function send(message: ServerMessage, id?: number) {
        try { controller.enqueue(encoder.encode(`${id !== undefined ? `id: ${id}\n` : ''}data: ${JSON.stringify(message)}\n\n`)) } catch { /* consumer gone; cancel() will clean up */ }
      }
      // A first line at once: dev servers and proxies hold the response headers until the body's first byte, so without
      // it a (re)connecting tab stays "connecting" until the next event or heartbeat. `retry` is the browser's own reconnect delay.
      try { controller.enqueue(encoder.encode(`retry: ${RECONNECT_MS}\n\n`)) } catch { /* consumer gone */ }
      for (const scope of scopes) {
        if (!isScopeAllowed(sessionId, scope)) { send({ type: 'denied', scope }); continue }
        const result = subscribe(scope, after.get(scope), (event) => {
          if (!restricted) return send({ type: 'event', event }, event.seq)
          if (event.topic !== 'resync') return
          send({ type: 'event', event }, event.seq)
          cleanup()
          try { controller.close() } catch { /* already closing */ }
        })
        unsubscribes.push(result.unsubscribe)
        if (result.kind === 'snapshot-required') send({ type: 'snapshot-required', scope, seq: result.seq })
        else if (!restricted) for (const event of result.events) send({ type: 'event', event }, event.seq)
      }
      heartbeat = setInterval(() => { try { controller.enqueue(encoder.encode(': keep-alive\n\n')) } catch { cleanup() } }, HEARTBEAT_MS)
      heartbeat.unref?.()
      function cleanup() {
        for (const unsubscribe of unsubscribes) unsubscribe()
        if (heartbeat) clearInterval(heartbeat)
      }
      request.signal.addEventListener('abort', () => { cleanup(); try { controller.close() } catch { /* already closing */ } })
    },
    cancel() {
      for (const unsubscribe of unsubscribes) unsubscribe()
      if (heartbeat) clearInterval(heartbeat)
    },
  })

  return new Response(stream, {
    headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache, no-transform', connection: 'keep-alive' },
  })
}
