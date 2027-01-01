import type { ActiveImageInference } from '~/lib/image-inference/config'
import { subscribe } from '~/server/events/bus'
import { processSingleton } from '~/server/process-singleton'
import { SCRATCH_IMAGES, SCRATCH_LIBRARY } from '~/plugins/image-edit/make/contracts/storage'

/**
 * The engine a session runs on, kept in memory: resolved once (session-setup.ts `sessionInference`), then answered from RAM
 * on every image of a loop. It is forgotten by events, never by polling: the session store forgets a session when it writes
 * its document and every session when it writes the library (folders), and the bus forgets every session when something
 * else it depends on changes: the workspace's picture presets (its settings), the agent docs, the model library
 * (`weightroom.changed`), or a resync. Keys are `<store id>:<session id>`, so two workspaces never share an entry.
 */
type Cache = { entries: Map<string, Promise<ActiveImageInference>>; following: Set<string> }
const cache = processSingleton<Cache>('images.setup-cache', () => ({ entries: new Map(), following: new Set() }))

const keyOf = (storeId: string, sessionId: string) => `${storeId}:${sessionId}`

/** Forgets one session's resolved engine (every workspace's entry for it), or every session's when `sessionId` is left out. */
export function forgetSessionInference(sessionId?: string) {
  if (!sessionId) { cache.entries.clear(); return }
  for (const key of cache.entries.keys()) if (key.endsWith(`:${sessionId}`)) cache.entries.delete(key)
}

/** Whether a changed workspace path is a session document or the library: the setup of a session, or of every session, changed. */
function forgetForPath(path: string) {
  if (path === SCRATCH_LIBRARY) { cache.entries.clear(); return }
  const match = new RegExp(`^${SCRATCH_IMAGES}/([^/]+)/session\\.json$`).exec(path)
  if (match) forgetSessionInference(match[1])
}

/** Follows the events the cached engines depend on, once per scope. */
function follow(storeId: string) {
  if (!cache.following.has('global')) {
    cache.following.add('global')
    subscribe('global', undefined, (event) => {
      if (event.topic === 'resync' || (event.topic === 'weightroom.changed' && event.payload.models)) cache.entries.clear()
      else if (event.topic === 'settings.changed' && event.payload.ids.some((id) => id.startsWith('agents/') || id === 'app/catalog' || id === 'app/policies')) cache.entries.clear()
    })
  }
  const scope = `workspace:${storeId}` as const
  if (cache.following.has(scope)) return
  cache.following.add(scope)
  subscribe(scope, undefined, (event) => {
    if (event.topic === 'resync') cache.entries.clear()
    else if (event.topic === 'settings.changed') { if (event.payload.ids.some((id) => id === 'workspace/settings' || id.startsWith('agents/'))) cache.entries.clear() }
    else if (event.topic === 'files.changed') for (const path of event.payload.paths) forgetForPath(path)
  })
}

/** The session's resolved engine from RAM, else resolved now and kept until an event forgets it. A resolution that fails is not kept. */
export function cachedSessionInference(storeId: string, sessionId: string, resolve: () => Promise<ActiveImageInference>): Promise<ActiveImageInference> {
  follow(storeId)
  const key = keyOf(storeId, sessionId)
  const found = cache.entries.get(key)
  if (found) return found
  const pending = resolve()
  cache.entries.set(key, pending)
  pending.catch(() => { if (cache.entries.get(key) === pending) cache.entries.delete(key) })
  return pending
}
