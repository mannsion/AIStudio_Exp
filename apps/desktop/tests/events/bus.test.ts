import { test } from 'bun:test'
import { currentSeq, isScopeAllowed, publish, resetBusForTests, setScopeAuthorizer, subscribe } from '../../src/server/events/bus.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('publish assigns a monotonic per-scope seq and delivers events to live subscribers in order', () => {
  resetBusForTests()
  const received: HubEvent[] = []
  const { unsubscribe } = subscribe('global', undefined, (event) => received.push(event))
  const a = publish('global', 'resync', {})!
  const b = publish('global', 'resync', {})!
  publish('workspace:other', 'resync', {}) // a different scope must not affect this scope's seq or listener
  assert(a.seq === 1 && b.seq === 2)
  assert(received.length === 2 && received[0].seq === 1 && received[1].seq === 2)
  assert(currentSeq('global') === 2)
  unsubscribe()
  publish('global', 'resync', {})
  assert(received.length === 2, 'unsubscribe must stop delivery')
})

test('nothing is replayed: a subscriber that missed events (after behind the scope) is told to refetch', () => {
  resetBusForTests()
  publish('global', 'resync', {})
  publish('global', 'resync', {})
  publish('global', 'resync', {})
  const result = subscribe('global', 2, () => {})
  assert(result.kind === 'snapshot-required')
  if (result.kind === 'snapshot-required') assert(result.seq === currentSeq('global'))
})

test('subscribing already caught up (after >= current seq) replays nothing', () => {
  resetBusForTests()
  publish('global', 'resync', {})
  const result = subscribe('global', 1, () => {})
  assert(result.kind === 'replay')
  if (result.kind === 'replay') assert(result.events.length === 0)
})

test('the default authorizer allows global, the session\'s own scope and workspace scopes, and denies others', () => {
  resetBusForTests()
  assert(isScopeAllowed('abc', 'global'))
  assert(isScopeAllowed('abc', 'session:abc'))
  assert(!isScopeAllowed('abc', 'session:xyz'))
  assert(isScopeAllowed('abc', 'workspace:store1'))
})

test('setScopeAuthorizer replaces the authorization policy', () => {
  resetBusForTests()
  setScopeAuthorizer((sessionId, scope) => scope === 'global')
  assert(isScopeAllowed('abc', 'global'))
  assert(!isScopeAllowed('abc', 'session:abc'))
  resetBusForTests()
})
