import { test } from 'bun:test'
import {
  allSessions, attachSession, authorizeScope, cleanupExpiredSessions, configureSessionGrace, currentSessionId,
  detachSession, detachSessionsOn, getSession, onSessionExpired, resetSessions, runWithSession,
  sessionsOn, touchSession,
} from '../../src/server/workspaces/sessions.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function withClean(run: () => void | Promise<void>) {
  resetSessions()
  configureSessionGrace(30 * 60 * 1000)
  return run()
}

test('two tab sessions on different workspaces stay isolated', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-2')
  assert(authorizeScope('tab-a', 'workspace:store-1'))
  assert(!authorizeScope('tab-a', 'workspace:store-2'), 'tab-a must not see store-2')
  assert(!authorizeScope('tab-b', 'workspace:store-1'), 'tab-b must not see store-1')
  assert(authorizeScope('tab-a', 'session:tab-a'))
  assert(!authorizeScope('tab-a', 'session:tab-b'), 'a session may never claim another session scope')
  assert(authorizeScope(null, 'global'))
  assert(!authorizeScope(null, 'workspace:store-1'), 'no session id means no workspace access')
}))

test('mirroring attaches a second tab session to the same open workspace', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-1') // mirror
  assert(sessionsOn('store-1').length === 2)
  assert(authorizeScope('tab-b', 'workspace:store-1'))
  assert(getSession('tab-a')?.storeId === 'store-1')
  assert(getSession('tab-b')?.storeId === 'store-1')
}))

test('forgetting or deleting a workspace detaches every session on it, or on all of them', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-1')
  attachSession('tab-c', 'store-2')
  detachSessionsOn('store-1')
  assert(getSession('tab-a')?.storeId === null && getSession('tab-b')?.storeId === null)
  assert(getSession('tab-c')?.storeId === 'store-2', 'an unrelated workspace is untouched')
  detachSessionsOn('all')
  assert(getSession('tab-c')?.storeId === null)
}))

test('detach returns a session to the picker', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  detachSession('tab-a')
  assert(getSession('tab-a')?.storeId === null)
}))

test('idle tab sessions are removed after the grace period; the workspace itself is not touched', () => withClean(() => {
  configureSessionGrace(1000)
  attachSession('tab-a', 'store-1')
  const session = getSession('tab-a')!
  session.lastSeen = Date.now() - 5000
  attachSession('tab-b', 'store-1')
  const expired = cleanupExpiredSessions()
  assert(expired.includes('tab-a'))
  assert(!expired.includes('tab-b'))
  assert(getSession('tab-a') === null)
  assert(getSession('tab-b') !== null)
}))

test('touching a session refreshes it past the grace period', () => withClean(() => {
  configureSessionGrace(1000)
  attachSession('tab-a', 'store-1')
  getSession('tab-a')!.lastSeen = Date.now() - 5000
  touchSession('tab-a')
  assert(cleanupExpiredSessions().length === 0)
}))

test('runWithSession scopes currentSessionId to the callback, including across awaits', async () => {
  resetSessions()
  assert(currentSessionId() === null)
  await runWithSession('tab-a', async () => {
    assert(currentSessionId() === 'tab-a')
    await Promise.resolve()
    assert(currentSessionId() === 'tab-a', 'the session id must survive an await inside the same request')
  })
  assert(currentSessionId() === null, 'the context must not leak to code outside the request')
})

test('grace-period expiry notifies hooks with the expired session id and its last store, for cleanup', () => withClean(() => {
  configureSessionGrace(1000)
  attachSession('tab-a', 'store-1')
  getSession('tab-a')!.lastSeen = Date.now() - 5000
  attachSession('tab-b', 'store-2') // not expired
  const seen: { id: string; storeId: string | null }[] = []
  const stop = onSessionExpired((expired) => seen.push(expired))
  try {
    cleanupExpiredSessions()
    assert(seen.length === 1 && seen[0].id === 'tab-a' && seen[0].storeId === 'store-1')
  } finally { stop() }
}))

test('every live tab session is visible to allSessions', () => withClean(() => {
  attachSession('tab-a', 'store-1')
  attachSession('tab-b', 'store-2')
  assert(allSessions().length === 2)
}))
