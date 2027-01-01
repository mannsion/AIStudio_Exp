import { test } from 'bun:test'
import { isScopeAllowed, publish, resetBusForTests, setScopeAuthorizer, subscribe } from '../../src/server/events/bus.ts'
import { attachSession, authorizeScope, resetSessions } from '../../src/server/workspaces/sessions.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

function withClean(run: () => void) {
  resetBusForTests()
  resetSessions()
  setScopeAuthorizer((sessionId, scope) => authorizeScope(sessionId, scope))
  run()
  resetBusForTests()
  resetSessions()
}

test('a tab session attached to one workspace never receives another workspace\'s events through the bus', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-2')

  const seenByA: HubEvent[] = []
  const seenByB: HubEvent[] = []
  // Each session only ever subscribes to scopes it is authorized for (what the SSE handler and the
  // browser client do); this mirrors that boundary rather than bypassing it.
  assert(isScopeAllowed('tab-a', 'workspace:store-1'))
  subscribe('workspace:store-1', undefined, (event) => seenByA.push(event))
  assert(isScopeAllowed('tab-b', 'workspace:store-2'))
  subscribe('workspace:store-2', undefined, (event) => seenByB.push(event))

  publish('workspace:store-1', 'files.changed', { paths: ['heroes/a.json'] })
  publish('workspace:store-2', 'files.changed', { paths: ['heroes/b.json'] })

  assert(seenByA.length === 1 && seenByA[0].scope === 'workspace:store-1')
  assert(seenByB.length === 1 && seenByB[0].scope === 'workspace:store-2')
}))

test('subscribing to a workspace scope the session is not attached to is denied', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  assert(!isScopeAllowed('tab-a', 'workspace:store-2'), 'tab-a is not attached to store-2')
  assert(isScopeAllowed('tab-a', 'workspace:store-1'))
  assert(isScopeAllowed('tab-a', 'global'))
  assert(isScopeAllowed('tab-a', 'session:tab-a'))
  assert(!isScopeAllowed('tab-a', 'session:tab-b'))
}))

test('a session with no workspace attached is denied every workspace scope', () => withClean(() => {
  assert(!isScopeAllowed('tab-a', 'workspace:store-1'))
}))
