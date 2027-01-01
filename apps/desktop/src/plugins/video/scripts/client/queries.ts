import { type QueryClient, type QueryKey, queryOptions, replaceEqualDeep } from '@tanstack/react-query'
import { resources } from '~/lib/events/resources'
import type { ImageJob } from '~/lib/image-runs/types'
import { applying } from '~/lib/query-scope'
import { poolFolder, SCRIPTS_ROOT, sessionFile } from '../contracts/storage'
import type { ScriptsItem, ScriptsSummary, ScriptsView } from '../contracts/types'
import { scriptsCalls } from './calls'
import { NO_JOBS, receiveJob, receivePreview, syncJobs } from './state/stores'

/**
 * Video › Scripts' queries and how they follow events.
 *
 * Live progress is kept apart from the view. A run's `image.run` events (a drawing, a frame, a take: several a second) go into the
 * session's live-runs store (state/stores.ts), never into the cached view, and each read of the view hands the server's list of
 * running runs to that store; the cached view's `jobs` is always empty (`NO_JOBS`). A take's preview frames (`run.preview`) go to
 * the same store. A part that shows progress reads one item's run with `useJob(itemId)` (state/hooks.ts), so a tick redraws only it.
 *
 * File events refetch cheaply. Only a write that changes what a query reads counts (the view: the session document, the pool's
 * index and the items' records, not their media or the files made from them; the list: the session documents and pool indexes, not
 * the journals or conversations). A burst becomes one read (QUIET_MS after its last event, at most MAX_WAIT_MS after its first), a
 * change that lands while the query is read is read again right after, and the end of a run reads at once what waits. A read keeps
 * the previous data until it lands, and the objects of what did not change: TanStack's sharing for the view's parts, and the pool's
 * items matched by id, so an item added or removed never gives every item after it a new object.
 */

// ---- Reading again after file events ------------------------------------------------------------------------

/** A burst of writes is read once: QUIET_MS after its last event, and at most MAX_WAIT_MS after its first. */
const QUIET_MS = 300
const MAX_WAIT_MS = 1000

/**
 * One query as this page's caches read it: the caches that read it (a plugin's own cache, from its first read until it lets the
 * query go), the refetch waiting for a burst to end, and the reads under way (what changes during one may be missing from it).
 */
type Follower = {
  readonly key: QueryKey
  readonly clients: Set<QueryClient>
  timer: ReturnType<typeof setTimeout> | null
  /** when the burst being waited out began */
  since: number
  reading: number
  /** something changed during a read: read again once it is done */
  again: boolean
  /** … at once, not after a pause (a user's action waits for it) */
  urgent: boolean
}

const follower = (key: QueryKey): Follower => ({ key, clients: new Set(), timer: null, since: 0, reading: 0, again: false, urgent: false })

/** A read starts: everything announced before it is in it, so a refetch waiting for that is not needed any more. */
function startRead(follow: Follower, client: QueryClient) {
  follow.clients.add(client)
  follow.reading++
  if (follow.timer) { clearTimeout(follow.timer); follow.timer = null }
}

/** A read ended: what changed meanwhile is read now (a user's action waits for it) or once its burst is over. */
function endRead(follow: Follower) {
  follow.reading = Math.max(0, follow.reading - 1)
  if (follow.reading || !follow.again) return
  const urgent = follow.urgent
  follow.again = false
  follow.urgent = false
  if (urgent) refetch(follow)
  else waitForQuiet(follow)
}

/** Refetches the query in every cache that still holds it; a cache that let it go is forgotten until it reads it again. */
function refetch(follow: Follower) {
  if (follow.timer) { clearTimeout(follow.timer); follow.timer = null }
  for (const client of [...follow.clients]) {
    if (!client.getQueryCache().find({ queryKey: follow.key, exact: true })) { follow.clients.delete(client); continue }
    void client.invalidateQueries({ queryKey: follow.key, exact: true })
  }
}

/** Refetches once the burst is over: QUIET_MS without a change, MAX_WAIT_MS after its first at most. */
function waitForQuiet(follow: Follower) {
  const now = Date.now()
  if (follow.timer) clearTimeout(follow.timer)
  else follow.since = now
  follow.timer = setTimeout(() => { follow.timer = null; refetch(follow) }, Math.max(0, Math.min(QUIET_MS, follow.since + MAX_WAIT_MS - now)))
}

/**
 * Something the query reads changed: it is read once the burst is over, or right after the read under way. False when no cache of
 * this page has read it yet (the event hub refetches it then).
 */
function changed(follow: Follower | undefined): boolean {
  if (!follow?.clients.size) return false
  if (follow.reading) follow.again = true
  else waitForQuiet(follow)
  return true
}

/** Reads now, or right after the read under way: never two reads at once, and none cancelled for another. */
function readNow(follow: Follower) {
  if (follow.reading) {
    follow.again = true
    follow.urgent = true
    return
  }
  refetch(follow)
}

/** What waits for the end of a burst is read now (a run ended: its item is written). */
function readWaiting(follow: Follower) {
  if (follow.timer) refetch(follow)
}

// ---- The session's view -----------------------------------------------------------------------------------------

/** The ids of a view's items, made once per list of items (a run event is matched against it). */
const idsOf = new WeakMap<readonly ScriptsItem[], ReadonlySet<string>>()
function itemIds(items: readonly ScriptsItem[]): ReadonlySet<string> {
  let ids = idsOf.get(items)
  if (!ids) idsOf.set(items, ids = new Set(items.map((item) => item.id)))
  return ids
}

/** Whether a run is one of the view's items' (its owner or its output). */
function ownsRun(view: ScriptsView, job: ImageJob): boolean {
  const ids = itemIds(view.items)
  return ids.has(job.ownerId) || ids.has(job.outputId)
}

/**
 * Whether a written file changes the view: the session document, the pool's index or an item's record. An item's media and the
 * files made from it (thumbnails, posters, frames) never do: the record that names them is written with them.
 */
function changesView(sessionId: string, path: string): boolean {
  if (path === sessionFile(sessionId)) return true
  const pool = poolFolder(sessionId)
  if (!path.startsWith(pool)) return false
  const parts = path.slice(pool.length).split('/')
  return parts.length !== 2 || parts[1] === 'item.json'
}

const isView = (value: unknown): value is ScriptsView =>
  typeof value === 'object' && value !== null && Array.isArray((value as { items?: unknown }).items)

/** The pool's items as read, each kept as the object it was when it did not change (matched by id, wherever it now stands). */
function shareItems(before: ScriptsItem[], next: ScriptsItem[]): ScriptsItem[] {
  const byId = new Map<string, ScriptsItem>()
  for (const item of before) byId.set(item.id, item)
  let same = before.length === next.length
  const items = next.map((item, at) => {
    const old = byId.get(item.id)
    const kept = old === undefined ? item : replaceEqualDeep(old, item)
    if (kept !== before[at]) same = false
    return kept
  })
  return same ? before : items
}

/**
 * Keeps what did not change: the view's parts by value (TanStack's own sharing) and its items by id, so a read that changed
 * nothing is the same view, and a changed item leaves every other item's object as it was.
 */
function shareView(previous: unknown, next: unknown): unknown {
  if (!isView(previous) || !isView(next)) return replaceEqualDeep(previous, next)
  try {
    const { items: itemsBefore, ...before } = previous
    const { items: itemsNext, ...after } = next
    const items = shareItems(itemsBefore, itemsNext)
    const rest = replaceEqualDeep(before, after)
    return items === itemsBefore && rest === before ? previous : { ...rest, items }
  } catch {
    return next
  }
}

/** Each session's view follower (the page and the dock read the same view). */
const viewFollowers = new Map<string, Follower>()

function viewQuery(sessionId: string) {
  const queryKey = ['video-scripts', sessionId]
  const follow = follower(queryKey)
  viewFollowers.set(sessionId, follow)
  return queryOptions({
    queryKey,
    queryFn: async ({ client }) => {
      startRead(follow, client)
      try {
        const view = await scriptsCalls.view(sessionId)
        // the runs go to the live store; the cached view never holds them, so a read that changed nothing else is the same object
        syncJobs(sessionId, view?.jobs ?? NO_JOBS)
        return view && { ...view, jobs: NO_JOBS }
      } finally {
        endRead(follow)
      }
    },
    structuralSharing: shareView,
    meta: {
      // the workspace's NSFW setting is part of the view (whether adult content is on)
      reads: [resources.files('workspace', sessionFile(sessionId)), resources.files('workspace', poolFolder(sessionId)), resources.run(''), resources.preview(''), ...resources.effectiveSettings('workspace/settings')],
      apply: applying<ScriptsView | null>((data, event) => {
        switch (event.topic) {
          case 'image.run': {
            // a run's moves go to the live store; the view stays the same object
            const job = event.payload
            if (!data || !ownsRun(data, job)) return data
            receiveJob(sessionId, job)
            // a run that ended has written its item: what waits for the end of a burst is read now
            if (!job.running) readWaiting(follow)
            return data
          }
          case 'run.preview':
            // a take's frame goes to the live store; the view stays the same object, so nothing is read again
            receivePreview(sessionId, event.payload)
            return data
          case 'files.changed':
            if (!event.payload.paths.some((path) => changesView(sessionId, path))) return data
            return changed(follow) ? data : undefined
          default:
            // a resync: read it again now
            return undefined
        }
      }),
    },
  })
}

const viewQueries = new Map<string, ReturnType<typeof viewQuery>>()

/**
 * The page's data (see ScriptsService.view): the session document and the pool's items, followed by their writes (the journal and
 * the conversation change on every action and never touch the view), with an empty `jobs`: the runs are in the live store. One
 * options object per session, so its event handling never changes identity.
 */
export function scriptsViewQuery(sessionId: string) {
  let options = viewQueries.get(sessionId)
  if (!options) viewQueries.set(sessionId, options = viewQuery(sessionId))
  return options
}

/** A user's action is done: the view is read now, or right after the read under way (never two at once, none cancelled). */
export function refreshScriptsView(client: QueryClient, sessionId: string) {
  const follow = viewFollowers.get(sessionId)
  if (follow?.clients.has(client)) readNow(follow)
  else void client.invalidateQueries({ queryKey: scriptsViewQuery(sessionId).queryKey, exact: true })
}

// ---- The sessions -------------------------------------------------------------------------------------------------

const listKey = ['video-scripts-list']
const listFollow = follower(listKey)

/** Whether a written file changes the sessions list: a session document or a pool's index (each item's files, the journals and the conversations do not). */
function changesList(path: string): boolean {
  const root = `${SCRIPTS_ROOT}/`
  if (!path.startsWith(root)) return false
  const parts = path.slice(root.length).split('/')
  if (parts.length === 2) return parts[1] !== 'journal.jsonl' && parts[1] !== 'conversation.json'
  if (parts.length >= 3 && parts[1] === 'pool') return parts.length === 3
  return true
}

const listQuery = queryOptions({
  queryKey: listKey,
  queryFn: async ({ client }): Promise<ScriptsSummary[]> => {
    startRead(listFollow, client)
    try { return await scriptsCalls.list() } finally { endRead(listFollow) }
  },
  meta: {
    reads: [resources.files('workspace', `${SCRIPTS_ROOT}/`)],
    apply: applying<ScriptsSummary[]>((data, event) => {
      if (event.topic !== 'files.changed') return undefined
      if (!event.payload.paths.some(changesList)) return data
      return changed(listFollow) ? data : undefined
    }),
  },
})

/** The sessions of the open workspace (the tree and the home list), refreshed by writes of their documents and pool indexes. */
export const scriptsListQuery = () => listQuery

/** The sessions list read again once a burst of changes is over (the page's actions come one after another). */
export function refreshScriptsList(client: QueryClient) {
  if (!listFollow.clients.has(client) || !changed(listFollow)) void client.invalidateQueries({ queryKey: listKey, exact: true })
}
