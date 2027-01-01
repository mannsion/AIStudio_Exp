import type { EventPayloads } from '~/lib/events/contract'
import type { ImageJob } from '~/lib/image-runs/types'

/**
 * Each Scripts session's live runs (a drawing being made, a frame being composed, a take rendering), kept apart from the view so
 * that progress, several ticks a second, never redraws the page. The view's `image.run` events bring every move and each read of
 * the view brings what the server lists as running (queries.ts feeds both in). They are read three ways:
 * - one item's run (`liveJob`, `subscribeJob`): `useJob`, which redraws only the part that shows it;
 * - every run (`liveJobs`, `subscribeJobs`): `useJobs`-style readers such as the toolbar's work chip;
 * - their shape (`jobShape`, `subscribeJobShape`): the runs as they stood when one last started, ended or changed phase, stage or
 *   error, published at most every SHAPE_MS: the `jobs` of the view `useScripts()` gives (provider.tsx).
 * A take's latest preview frame (`run.preview`) is kept beside its run and dropped with it (`receivePreview`, `livePreview`).
 * Only running runs are kept, and no list is ever changed in place: a new list is a change.
 */

/** No runs: one empty list, never changed (the view's `jobs` while nothing runs, and the cached view's always). */
export const NO_JOBS: ImageJob[] = []

/** How often the runs' shape may reach the view: a run's stage can change several times a second while its workflow starts. */
const SHAPE_MS = 400
/** A run this page heard of less than this long ago that a read of the view does not list may have started after the server read it. */
const UNLISTED_MS = 5000
/** How long an ended run is remembered, so a read of the view made before it ended does not bring it back. */
const ENDED_MS = 60_000

type Listener = () => void
/** A take's latest preview frame: the frame of the run `jobId`, as the app sends it (`data` is base64). */
type PreviewFrame = { jobId: string; at: number; mime: string; data: string }
type SessionJobs = {
  /** a read of the view has filled it (a hot update starts an empty store while the view stays cached) */
  known: boolean
  byOwner: ReadonlyMap<string, ImageJob>
  /** the same runs by item: their owner's id and their output's */
  byItem: ReadonlyMap<string, ImageJob>
  /** oldest first */
  list: readonly ImageJob[]
  shape: ImageJob[]
  shapeAt: number
  shapeDue: boolean
  shapeTimer: ReturnType<typeof setTimeout> | null
  /** run id → when this page first heard of it */
  seen: Map<string, number>
  /** run id → when this page heard it end */
  ended: Map<string, number>
  /** the latest preview frame of each take rendering, by its owner's id: kept only while that run is the one held for the owner */
  previews: Map<string, PreviewFrame>
  itemListeners: Map<string, Set<Listener>>
  listListeners: Set<Listener>
  shapeListeners: Set<Listener>
}

const NO_RUNS_BY_ID: ReadonlyMap<string, ImageJob> = new Map()
const sessionJobs = new Map<string, SessionJobs>()

function jobsOf(sessionId: string): SessionJobs {
  let jobs = sessionJobs.get(sessionId)
  if (!jobs) {
    jobs = {
      known: false, byOwner: NO_RUNS_BY_ID, byItem: NO_RUNS_BY_ID, list: NO_JOBS, shape: NO_JOBS, shapeAt: 0, shapeDue: false, shapeTimer: null,
      seen: new Map(), ended: new Map(), previews: new Map(), itemListeners: new Map(), listListeners: new Set(), shapeListeners: new Set(),
    }
    sessionJobs.set(sessionId, jobs)
  }
  return jobs
}

/** Nothing a reader shows moved: the same run in the same phase and stage, at the same progress, with the same error. */
const sameMove = (a: ImageJob, b: ImageJob) => a.id === b.id && a.phase === b.phase && a.stage === b.stage && a.error === b.error
  && a.progress?.value === b.progress?.value && a.progress?.max === b.progress?.max && a.progress?.unit === b.progress?.unit
/** The runs' shape did not change: the same run in the same phase and stage, with the same error (its progress may differ). */
const sameShape = (a: ImageJob, b: ImageJob) => a.id === b.id && a.phase === b.phase && a.stage === b.stage && a.error === b.error
const byStart = (a: ImageJob, b: ImageJob) => a.startedAt - b.startedAt || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)

/** Puts a session's runs in place and tells the readers of each run that moved; the shape follows, at most every SHAPE_MS. */
function commit(jobs: SessionJobs, next: ReadonlyMap<string, ImageJob>) {
  const before = jobs.byOwner
  const moved = new Set<string>()
  let reshaped = false
  for (const [owner, job] of next) {
    const old = before.get(owner)
    if (old === job) continue
    moved.add(job.ownerId).add(job.outputId)
    if (old) moved.add(old.outputId)
    if (!old || !sameShape(old, job)) reshaped = true
  }
  for (const [owner, old] of before) {
    if (next.has(owner)) continue
    moved.add(old.ownerId).add(old.outputId)
    reshaped = true
  }
  // a frame goes with the run it came from: once that run is no longer the one held for its owner, the frame is dropped
  for (const [owner, frame] of jobs.previews) {
    if (next.get(owner)?.id === frame.jobId) continue
    jobs.previews.delete(owner)
    moved.add(owner)
  }
  if (!moved.size) return
  const byItem = new Map<string, ImageJob>()
  for (const job of next.values()) byItem.set(job.outputId, job).set(job.ownerId, job)
  jobs.byOwner = next
  jobs.byItem = byItem
  jobs.list = next.size ? [...next.values()].sort(byStart) : NO_JOBS
  for (const id of moved) for (const listener of [...jobs.itemListeners.get(id) ?? []]) listener()
  for (const listener of [...jobs.listListeners]) listener()
  if (reshaped) reshape(jobs)
}

/** The view's `jobs` follows the runs' shape: at once, or SHAPE_MS after it last did (with the runs as they are then). */
function reshape(jobs: SessionJobs) {
  jobs.shapeDue = true
  if (jobs.shapeTimer) return
  const wait = jobs.shapeAt + SHAPE_MS - Date.now()
  if (wait > 0) jobs.shapeTimer = setTimeout(() => { jobs.shapeTimer = null; publishShape(jobs) }, wait)
  else publishShape(jobs)
}

function publishShape(jobs: SessionJobs) {
  if (!jobs.shapeDue) return
  jobs.shapeDue = false
  const before = jobs.shape
  const next = jobs.list as ImageJob[]
  // a run that started and ended in between, or stages that went and came back, leave the shape as it was
  if (next.length === before.length && next.every((job, at) => sameShape(job, before[at]!))) return
  jobs.shapeAt = Date.now()
  jobs.shape = next
  for (const listener of [...jobs.shapeListeners]) listener()
}

/** Forgets ended runs after ENDED_MS, and when it first heard of runs it no longer holds. */
function forget(jobs: SessionJobs, now: number) {
  for (const [id, at] of jobs.ended) if (now - at > ENDED_MS) jobs.ended.delete(id)
  if (jobs.seen.size <= jobs.byOwner.size) return
  const held = new Set<string>()
  for (const job of jobs.byOwner.values()) held.add(job.id)
  for (const [id, at] of jobs.seen) if (!held.has(id) && now - at > UNLISTED_MS) jobs.seen.delete(id)
}

/** A run event of one of the session's items (queries.ts). */
export function receiveJob(sessionId: string, job: ImageJob) {
  const jobs = jobsOf(sessionId)
  const held = jobs.byOwner.get(job.ownerId)
  const now = Date.now()
  if (!job.running) {
    jobs.ended.set(job.id, now)
    forget(jobs, now)
    // the end of an older run leaves a newer run of the item alone
    if (!held || (held.id !== job.id && held.startedAt > job.startedAt)) return
    const next = new Map(jobs.byOwner)
    next.delete(job.ownerId)
    commit(jobs, next)
    return
  }
  if (jobs.ended.has(job.id)) return
  if (!jobs.seen.has(job.id)) jobs.seen.set(job.id, now)
  if (held && (held.id === job.id ? sameMove(held, job) : held.startedAt > job.startedAt)) return
  const next = new Map(jobs.byOwner)
  next.set(job.ownerId, job)
  commit(jobs, next)
}

/**
 * A take's preview frame (`run.preview`, queries.ts). It is kept while its run is the one this page holds for the owner, so a frame of
 * a run that has ended, or that this page has not heard of, is not shown. The item's listeners hear of it at once.
 */
export function receivePreview(sessionId: string, frame: EventPayloads['run.preview']) {
  const jobs = jobsOf(sessionId)
  if (jobs.byOwner.get(frame.ownerId)?.id !== frame.jobId) return
  jobs.previews.set(frame.ownerId, { jobId: frame.jobId, at: frame.at, mime: frame.mime, data: frame.data })
  for (const listener of [...jobs.itemListeners.get(frame.ownerId) ?? []]) listener()
}

/**
 * What a read of the view listed as running (queries.ts). A run this page has not heard of joins (it started before the page
 * followed the session, or before its item reached the view); a run the read leaves out has ended, unless the page heard of it only
 * a moment ago (it may have started after the server read the view). A run the page heard end stays ended (the read is older).
 */
export function syncJobs(sessionId: string, listed: readonly ImageJob[]) {
  const jobs = jobsOf(sessionId)
  const now = Date.now()
  jobs.known = true
  forget(jobs, now)
  const next = new Map(jobs.byOwner)
  const running = new Set<string>()
  for (const job of listed) {
    if (!job.running || jobs.ended.has(job.id)) continue
    running.add(job.id)
    if (!jobs.seen.has(job.id)) jobs.seen.set(job.id, now)
    const held = next.get(job.ownerId)
    // the page's own copy is as new as the read's (every move reaches it), and an older run gives way to a newer one
    if (held && (held.id === job.id || held.startedAt > job.startedAt)) continue
    next.set(job.ownerId, job)
  }
  for (const [owner, job] of next) {
    if (!running.has(job.id) && now - (jobs.seen.get(job.id) ?? 0) >= UNLISTED_MS) next.delete(owner)
  }
  commit(jobs, next)
}

/** An item's live run, by the item's id (a run's owner or its output), or undefined while none runs. */
export const liveJob = (sessionId: string, itemId: string): ImageJob | undefined => sessionJobs.get(sessionId)?.byItem.get(itemId)
/** An item's latest preview frame while its take renders, or undefined while none is kept. */
export const livePreview = (sessionId: string, itemId: string): PreviewFrame | undefined => sessionJobs.get(sessionId)?.previews.get(itemId)
/** The session's live runs, oldest first: the same list until one of them moves. */
export const liveJobs = (sessionId: string): readonly ImageJob[] => sessionJobs.get(sessionId)?.list ?? NO_JOBS
/** The runs' shape: the same list until a run starts, ends or changes phase, stage or error (the view's `jobs`). */
export const jobShape = (sessionId: string): ImageJob[] => sessionJobs.get(sessionId)?.shape ?? NO_JOBS
/** Whether a read of the session's view has filled its runs yet. */
export const knowsJobs = (sessionId: string): boolean => sessionJobs.get(sessionId)?.known ?? false

/** Tells `listener` when the run of one item (its owner or output id) starts, moves or ends. */
export function subscribeJob(sessionId: string, itemId: string, listener: Listener): () => void {
  const listeners = jobsOf(sessionId).itemListeners
  const set = listeners.get(itemId) ?? new Set<Listener>()
  listeners.set(itemId, set)
  set.add(listener)
  return () => {
    set.delete(listener)
    if (!set.size && listeners.get(itemId) === set) listeners.delete(itemId)
  }
}

/** Tells `listener` when any run of the session starts, moves or ends. */
export function subscribeJobs(sessionId: string, listener: Listener): () => void {
  const listeners = jobsOf(sessionId).listListeners
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

/** Tells `listener` when the runs' shape changes (at most every SHAPE_MS). */
export function subscribeJobShape(sessionId: string, listener: Listener): () => void {
  const listeners = jobsOf(sessionId).shapeListeners
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
