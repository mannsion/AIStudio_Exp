import type { ServerEvent } from '../../server/src/contract.ts'
import type { FetchLike } from './http.ts'

export type EventsOptions = {
  baseUrl: string
  token?: string
  fetch: FetchLike
  /** overridable for tests; defaults to `EventSource` when the global exists (browsers) */
  hasEventSource?: boolean
  /** overridable for tests; defaults to a credentialed native `EventSource` */
  openEventSource?: (url: string) => EventSourceLike
}

/** The part of `EventSource` used here (`readyState` 2 is `EventSource.CLOSED`). */
export type EventSourceLike = {
  readyState: number
  onopen: ((event: unknown) => void) | null
  onmessage: ((message: { data: string }) => void) | null
  onerror: ((event: unknown) => void) | null
  close(): void
}

const CLOSED = 2

const RECONNECT_DELAY_MS = 1000
const RECONNECT_MAX_MS = 15000

/** No `baseUrl`: stays root-relative-free (`'api/events'`) so `EventSource`/`fetch` resolve it
 * against the page's own location, same as every other request this package makes. */
function eventsUrl(baseUrl: string): string {
  return baseUrl ? `${baseUrl}/api/events` : 'api/events'
}

/**
 * Subscribes to `GET /api/events`. Same-origin browser use with no token rides the
 * `weightroom_session` cookie through the native `EventSource`; a Bearer token needs a
 * header `EventSource` cannot send, so that case (and non-browser Bun) parses the SSE
 * stream itself over `fetch`. Returns an unsubscribe function.
 */
export function subscribeToEvents(options: EventsOptions, onEvent: (event: ServerEvent) => void): () => void {
  const useEventSource = (options.hasEventSource ?? typeof EventSource !== 'undefined') && !options.token
  return useEventSource
    ? subscribeWithEventSource(options, onEvent)
    : subscribeWithFetchStream(options, onEvent)
}

/**
 * A native `EventSource` retries a dropped connection by itself, but gives up for good when a
 * (re)connection is answered with an HTTP error — the gateway's 502 while the server restarts —
 * after which the page would never hear of a job again. Then a new one is opened, with backoff;
 * each connection starts with the server's `connected` event, which refetches what may have
 * changed meanwhile.
 */
function subscribeWithEventSource(options: EventsOptions, onEvent: (event: ServerEvent) => void): () => void {
  const open = options.openEventSource ?? ((url: string) => new EventSource(url, { withCredentials: true }) as unknown as EventSourceLike)
  let stopped = false
  let delay = RECONNECT_DELAY_MS
  let timer: ReturnType<typeof setTimeout> | undefined
  let source: EventSourceLike

  const connect = () => {
    source = open(eventsUrl(options.baseUrl))
    source.onopen = () => {
      delay = RECONNECT_DELAY_MS
    }
    source.onmessage = (message) => {
      const parsed = parseEventData(message.data)
      if (parsed) onEvent(parsed)
    }
    source.onerror = () => {
      // still CONNECTING: the browser is retrying a dropped connection itself
      if (stopped || source.readyState !== CLOSED) return
      source.close()
      timer = setTimeout(connect, delay)
      delay = Math.min(delay * 2, RECONNECT_MAX_MS)
    }
  }

  connect()

  return () => {
    stopped = true
    if (timer) clearTimeout(timer)
    source.close()
  }
}

function subscribeWithFetchStream(options: EventsOptions, onEvent: (event: ServerEvent) => void): () => void {
  const controller = new AbortController()
  let stopped = false
  let timer: ReturnType<typeof setTimeout> | undefined

  const run = async () => {
    let delay = RECONNECT_DELAY_MS
    while (!stopped) {
      try {
        const headers: Record<string, string> = { accept: 'text/event-stream' }
        if (options.token) headers['authorization'] = `Bearer ${options.token}`
        const res = await options.fetch(eventsUrl(options.baseUrl), { headers, signal: controller.signal })
        if (!res.ok || !res.body) throw new Error(`SSE connection failed (${res.status})`)
        delay = RECONNECT_DELAY_MS
        await readSseBody(res.body, (data) => {
          const parsed = parseEventData(data)
          if (parsed) onEvent(parsed)
        })
        if (stopped) return
      } catch {
        if (stopped) return
      }
      await new Promise<void>((resolve) => {
        timer = setTimeout(resolve, delay)
      })
      delay = Math.min(delay * 2, RECONNECT_MAX_MS)
    }
  }

  run()

  return () => {
    stopped = true
    if (timer) clearTimeout(timer)
    controller.abort()
  }
}

/** Reads an SSE byte stream, calling `onData` with each message's joined `data:` payload. */
export async function readSseBody(body: ReadableStream<Uint8Array>, onData: (data: string) => void): Promise<void> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      buffer = consumeEvents(buffer, onData)
    }
    consumeEvents(buffer + '\n\n', onData)
  } finally {
    reader.releaseLock()
  }
}

function consumeEvents(buffer: string, onData: (data: string) => void): string {
  let rest = buffer
  for (;;) {
    const boundary = rest.search(/\r?\n\r?\n/)
    if (boundary === -1) return rest
    const block = rest.slice(0, boundary)
    rest = rest.slice(boundary).replace(/^(\r?\n)+/, '')
    const dataLines = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).replace(/^ /, ''))
    if (dataLines.length > 0) onData(dataLines.join('\n'))
  }
}

function parseEventData(data: string): ServerEvent | null {
  if (!data) return null
  try {
    return JSON.parse(data) as ServerEvent
  } catch {
    return null
  }
}
