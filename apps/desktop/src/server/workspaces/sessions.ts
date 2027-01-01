import { AsyncLocalStorage } from 'node:async_hooks'
import { processSingleton } from '../process-singleton'
import type { EventScope } from '../../lib/events/contract'

/**
 * Browser tab sessions: one per `src/lib/session/tab-session.ts` id, carried on every request by
 * `SESSION_HEADER` (see `src/lib/events/contract.ts`). A tab session is *attached* to at most one open
 * workspace (a registered workspace folder; any number can be open at once). Two tabs can attach to the same
 * workspace (mirroring): they share the open store but keep independent navigation/tab-bar state.
 *
 * Nothing here opens or deletes workspaces; `./session.ts` does that and calls into this map to track
 * which tab sessions are attached to which workspace and to resolve the current request's session.
 */

export type TabSession = {
  id: string
  /** The workspace id this tab is attached to, or null while it is at the workspace picker. */
  storeId: string | null
  /** Runs once per tab session, mirroring the server-process `autoOpen()` behaviour per tab. */
  autoOpened: boolean
  lastSeen: number
}

type Sessions = {
  byId: Map<string, TabSession>
  graceMs: number
}

const sessions = processSingleton<Sessions>('workspaces.sessions', () => ({ byId: new Map(), graceMs: 30 * 60 * 1000 }))

/** Set once from policies (`app/policies.json` → `session.graceMs`) by whoever reads them first. */
export function configureSessionGrace(graceMs: number) {
  if (Number.isFinite(graceMs) && graceMs > 0) sessions.graceMs = graceMs
}

// Process state like the session map: every module copy (dev reloads, separate import graphs) must read the same request context.
const context = processSingleton('workspaces.sessions.context', () => new AsyncLocalStorage<{ sessionId: string | null }>())

/** Run `fn` with `sessionId` as the current request's tab session (middleware only). */
export function runWithSession<T>(sessionId: string | null, fn: () => T): T {
  return context.run({ sessionId }, fn)
}

/** The current request's tab session id, or null outside a request (background work) or with no header. */
export function currentSessionId(): string | null {
  return context.getStore()?.sessionId ?? null
}

function getOrCreate(id: string): TabSession {
  let found = sessions.byId.get(id)
  if (!found) {
    found = { id, storeId: null, autoOpened: false, lastSeen: Date.now() }
    sessions.byId.set(id, found)
  }
  return found
}

/** Call once per request carrying a session header; refreshes the grace-period clock. */
export function touchSession(id: string): TabSession {
  const session = getOrCreate(id)
  session.lastSeen = Date.now()
  return session
}

export function getSession(id: string): TabSession | null {
  return sessions.byId.get(id) ?? null
}

type AttachmentListener = (sessionId: string, storeId: string | null) => void
const attachmentListeners = processSingleton<Set<AttachmentListener>>('workspaces.sessions.attachment', () => new Set())

/** Called whenever a tab session's attached workspace changes (the event hub announces it to that tab). */
export function onSessionAttachment(listener: AttachmentListener): () => void {
  attachmentListeners.add(listener)
  return () => { attachmentListeners.delete(listener) }
}

function announce(sessionId: string, storeId: string | null) {
  for (const listener of [...attachmentListeners]) { try { listener(sessionId, storeId) } catch { /* a listener never blocks attach */ } }
}

/** Attach a tab session to an open workspace (fresh open, or mirroring another session's workspace). */
export function attachSession(id: string, storeId: string): TabSession {
  const session = getOrCreate(id)
  session.storeId = storeId
  announce(id, storeId)
  return session
}

/** Back to the workspace picker; the workspace itself stays open. */
export function detachSession(id: string): void {
  const session = sessions.byId.get(id)
  if (session) { session.storeId = null; announce(id, null) }
}

/** Every tab session currently attached to `storeId` (for mirror listings and fan-out). */
export function sessionsOn(storeId: string): TabSession[] {
  return [...sessions.byId.values()].filter((session) => session.storeId === storeId)
}

export function allSessions(): TabSession[] {
  return [...sessions.byId.values()]
}

/** A forgotten, relocated, unavailable or deleted workspace (or `all`) detaches every session on it back to the picker. */
export function detachSessionsOn(storeId: string | 'all'): void {
  for (const session of sessions.byId.values()) {
    if (storeId === 'all' || session.storeId === storeId) { session.storeId = null; announce(session.id, null) }
  }
}

type ExpiryHook = (expired: { id: string; storeId: string | null }) => void
const expiryHooks = processSingleton<Set<ExpiryHook>>('workspaces.sessions.expiryHooks', () => new Set())

/** Runs when a tab session is removed for being idle past the grace period (never on a plain detach). */
export function onSessionExpired(hook: ExpiryHook) {
  expiryHooks.add(hook)
  return () => { expiryHooks.delete(hook) }
}

/** Removes tab sessions idle past the grace period; the attached workspace is untouched (nothing closes). */
export function cleanupExpiredSessions(now = Date.now()): string[] {
  const expired: string[] = []
  for (const [id, session] of sessions.byId) {
    if (now - session.lastSeen > sessions.graceMs) {
      sessions.byId.delete(id)
      expired.push(id)
      for (const hook of expiryHooks) { try { hook({ id, storeId: session.storeId }) } catch { /* a cleanup hook's own failure must not block the others */ } }
    }
  }
  return expired
}

/** Tests only. */
export function resetSessions() {
  sessions.byId.clear()
}

type Timer = { started: boolean }
const timer = processSingleton<Timer>('workspaces.sessions.timer', () => ({ started: false }))

/** Starts the one grace-period sweep per process; safe to call repeatedly (e.g. from every request). */
export function ensureSessionCleanup() {
  if (timer.started) return
  timer.started = true
  const tick = async () => {
    try {
      const { readPolicies } = await import('../policies/store')
      configureSessionGrace((await readPolicies()).session.tabGraceMs)
    } catch {
      // Policies unavailable (storage unreadable, or in a test fixture): keep the current grace value.
    }
    cleanupExpiredSessions()
  }
  void tick()
  setInterval(tick, 60_000)
}

/**
 * Isolation: a tab session may subscribe to (or act within) `global`, its own `session:<id>` and the
 * workspace it is attached to; it may never see another session's data via a
 * scope it doesn't own. Job/service scopes are owned by the workspace that submitted them; callers that
 * know a job's owning store should check that separately (this only knows the attachment).
 */
export function authorizeScope(sessionId: string | null, scope: EventScope): boolean {
  if (scope === 'global') return true
  if (!sessionId) return false
  if (scope.startsWith('session:')) return scope === `session:${sessionId}`
  if (scope.startsWith('workspace:')) {
    const session = getSession(sessionId)
    return session?.storeId !== null && scope === `workspace:${session?.storeId}`
  }
  // job:/service: scopes carry no store id of their own; the owning module (ai-queue, conductor bridge)
  // must check the job's/service's workspace against `getSession(sessionId)?.storeId` before publishing
  // or admitting a subscription — worker A's bus.ts is expected to call back into this for that case.
  return false
}
