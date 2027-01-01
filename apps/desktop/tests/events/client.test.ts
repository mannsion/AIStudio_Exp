import { test } from 'bun:test'
import { connectEventHub } from '../../src/lib/events/client.ts'
import type { ServerMessage } from '../../src/lib/events/contract.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

/** A minimal fake EventSource: records the URL it was opened with and lets the test push frames/errors in. */
class FakeEventSource {
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: (() => void) | null = null
  closed = false
  constructor(public url: string) { FakeEventSource.instances.push(this) }
  close() { this.closed = true }
  push(message: ServerMessage) { this.onmessage?.({ data: JSON.stringify(message) }) }
  static instances: FakeEventSource[] = []
}

function withFakeEnv<T>(run: () => Promise<T>): Promise<T> {
  FakeEventSource.instances = []
  const globalAny = globalThis as unknown as { EventSource: unknown }
  const previous = globalAny.EventSource
  globalAny.EventSource = FakeEventSource
  return run().finally(() => { globalAny.EventSource = previous })
}

async function flush() { await new Promise((resolve) => setTimeout(resolve, 0)) }

test('subscribing opens one EventSource carrying the session id and the scope in its query string', () => withFakeEnv(async () => {
  const hub = connectEventHub('session-1', { onEvent() {}, onResync() {} })
  hub.subscribe('global')
  await flush()
  assert(FakeEventSource.instances.length === 1)
  const url = new URL(FakeEventSource.instances[0].url, 'http://app.localhost')
  assert(url.searchParams.get('session') === 'session-1')
  assert(url.searchParams.get('scopes') === 'global')
  hub.close()
}))

test('subscribing to a second scope in the same tick reconnects once with both scopes (debounced)', () => withFakeEnv(async () => {
  const hub = connectEventHub('session-1', { onEvent() {}, onResync() {} })
  hub.subscribe('global')
  hub.subscribe('session:session-1')
  await flush()
  assert(FakeEventSource.instances.length === 1, 'two subscribes in the same tick must coalesce into one connection')
  const url = new URL(FakeEventSource.instances[0].url, 'http://app.localhost')
  assert(url.searchParams.get('scopes')?.split(',').sort().join(',') === 'global,session:session-1')
  hub.close()
}))

test('after an event, changing scopes reconnects with that scope\'s last applied seq in `after`', () => withFakeEnv(async () => {
  const hub = connectEventHub('session-1', { onEvent() {}, onResync() {} })
  hub.subscribe('global')
  await flush()
  const first = FakeEventSource.instances[0]
  first.push({ type: 'event', event: { scope: 'global', topic: 'resync', seq: 7, at: 0, payload: {} } })
  hub.subscribe('workspace:store1') // a scope-set change must reconnect
  await flush()
  const second = FakeEventSource.instances[1]
  assert(second, 'changing the scope set must open a new connection')
  assert(first.closed, 'the old connection must be closed')
  const after = JSON.parse(new URL(second.url, 'http://app.localhost').searchParams.get('after') ?? '{}')
  assert(after.global === 7, `expected resume after.global=7, got ${JSON.stringify(after)}`)
  hub.close()
}))

test('a snapshot-required message calls onResync for that scope', () => withFakeEnv(async () => {
  const resynced: string[] = []
  const hub = connectEventHub('session-1', { onEvent() {}, onResync: (scope) => resynced.push(scope) })
  hub.subscribe('workspace:store1')
  await flush()
  FakeEventSource.instances[0].push({ type: 'snapshot-required', scope: 'workspace:store1', seq: 12 })
  assert(resynced.includes('workspace:store1'))
  hub.close()
}))

test('a denied message drops the scope and calls onDenied', () => withFakeEnv(async () => {
  const denied: string[] = []
  const hub = connectEventHub('session-1', { onEvent() {}, onResync() {}, onDenied: (scope) => denied.push(scope) })
  hub.subscribe('workspace:other')
  await flush()
  FakeEventSource.instances[0].push({ type: 'denied', scope: 'workspace:other' })
  assert(denied.includes('workspace:other'))
  hub.close()
}))

test('unsubscribing the only scope closes the connection and opens none until subscribed again', () => withFakeEnv(async () => {
  const hub = connectEventHub('session-1', { onEvent() {}, onResync() {} })
  hub.subscribe('global')
  await flush()
  const first = FakeEventSource.instances[0]
  hub.unsubscribe('global')
  await flush()
  assert(first.closed, 'the only scope going away must close the connection')
  assert(FakeEventSource.instances.length === 1, 'no new connection opens with zero scopes')
  hub.close()
}))
