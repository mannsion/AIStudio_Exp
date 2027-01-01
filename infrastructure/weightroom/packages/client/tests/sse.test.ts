import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { type EventSourceLike, readSseBody, subscribeToEvents } from '../src/sse.ts'

function streamFrom(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
}

test('readSseBody parses one event per blank-line-delimited block', async () => {
  const events: string[] = []
  await readSseBody(
    streamFrom(['data: {"type":"job","job":{"id":"1"}}\n\n', 'data: {"type":"job.removed","id":"1"}\n\n']),
    (data) => events.push(data),
  )
  assertEquals(events, ['{"type":"job","job":{"id":"1"}}', '{"type":"job.removed","id":"1"}'])
})

test('readSseBody joins multi-line data fields and tolerates chunk splits mid-event', async () => {
  const events: string[] = []
  await readSseBody(
    streamFrom(['data: {"type":"models.cha', 'nged","ids":["a"]}\n\n']),
    (data) => events.push(data),
  )
  assertEquals(events, ['{"type":"models.changed","ids":["a"]}'])
})

test('readSseBody flushes a final event with no trailing blank line', async () => {
  const events: string[] = []
  await readSseBody(streamFrom(['data: {"type":"views.changed","results":[]}']), (data) => events.push(data))
  assertEquals(events, ['{"type":"views.changed","results":[]}'])
})

test('readSseBody ignores comment and event-name lines', async () => {
  const events: string[] = []
  await readSseBody(streamFrom([': keep-alive\nevent: job\ndata: {"type":"job","job":{"id":"2"}}\n\n']), (data) => events.push(data))
  assertEquals(events, ['{"type":"job","job":{"id":"2"}}'])
})

/** A stand-in `EventSource` the test drives: open, deliver, fail. */
class FakeEventSource implements EventSourceLike {
  readyState = 0
  onopen: ((event: unknown) => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onerror: ((event: unknown) => void) | null = null
  closed = false
  constructor(readonly url: string) {}
  close() { this.closed = true; this.readyState = 2 }
}

test('a native event stream the browser gave up on (an HTTP error while the server restarts) is reopened, and stops when unsubscribed', async () => {
  const opened: FakeEventSource[] = []
  const events: string[] = []
  const unsubscribe = subscribeToEvents(
    { baseUrl: '/weightroom', fetch: fetch, hasEventSource: true, openEventSource: (url) => { const source = new FakeEventSource(url); opened.push(source); return source } },
    (event) => events.push(event.type),
  )
  assertEquals(opened.map((source) => source.url), ['/weightroom/api/events'])
  opened[0].onmessage?.({ data: '{"type":"connected"}' })
  opened[0].readyState = 0
  opened[0].onerror?.({})
  assertEquals(opened.length, 1, 'a dropped connection the browser is retrying is left to the browser')
  opened[0].readyState = 2
  opened[0].onerror?.({})
  await new Promise((resolve) => setTimeout(resolve, 1100))
  assertEquals(opened.length, 2, 'a closed stream is reopened after the backoff')
  opened[1].onmessage?.({ data: '{"type":"connected"}' })
  assertEquals(events, ['connected', 'connected'])
  opened[1].readyState = 2
  opened[1].onerror?.({})
  unsubscribe()
  await new Promise((resolve) => setTimeout(resolve, 2100))
  assertEquals(opened.length, 2, 'nothing reopens after unsubscribing')
  assertEquals(opened[1].closed, true)
})
