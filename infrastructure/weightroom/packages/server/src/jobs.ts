import { DatabaseSync } from 'node:sqlite'
import { ulid } from 'ulid'
import type { JobStore, ProgressSink } from '../../core/src/ports.ts'
import type { Job, JobProgress, JobState, JobType } from '../../core/src/types.ts'

/**
 * Jobs (downloads, verify, views) persisted in SQLite under
 * `<home>/state/jobs.sqlite`, so a restart picks them up again: a job that was
 * running goes back to the queue and its transfer resumes from its partials.
 */
const EMPTY_PROGRESS: JobProgress = { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: null, speed: 0, eta: null }

export function createJobStore(path: string): JobStore & { close(): void } {
  const db = new DatabaseSync(path)
  db.exec(`create table if not exists jobs (
    id text primary key, type text not null, state text not null, created_at text not null, data text not null
  )`)
  const insert = db.prepare('insert into jobs (id, type, state, created_at, data) values (?, ?, ?, ?, ?)')
  const select = db.prepare('select data from jobs where id = ?')
  const all = db.prepare('select data from jobs order by created_at desc')
  const write = db.prepare('update jobs set state = ?, data = ? where id = ?')
  const drop = db.prepare('delete from jobs where id = ?')
  const parse = (row: unknown) => JSON.parse((row as { data: string }).data) as Job

  return {
    create(input) {
      const job: Job = { ...input, id: ulid(), createdAt: new Date().toISOString(), state: 'queued', progress: { ...EMPTY_PROGRESS }, modelIds: [] }
      insert.run(job.id, job.type, job.state, job.createdAt, JSON.stringify(job))
      return job
    },
    get(id) {
      const row = select.get(id)
      return row ? parse(row) : null
    },
    list(filter) {
      return all.all().map(parse).filter((job) =>
        (!filter?.state?.length || filter.state.includes(job.state)) && (!filter?.type || job.type === filter.type))
    },
    update(id, patch) {
      const current = this.get(id)
      if (!current) throw new Error(`No job ${id}.`)
      const next = { ...current, ...patch, progress: { ...current.progress, ...(patch.progress ?? {}) } }
      write.run(next.state, JSON.stringify(next), id)
      return next
    },
    remove(id) {
      drop.run(id)
    },
    close() {
      db.close()
    },
  }
}

export type JobContext = {
  signal: AbortSignal
  progress: ProgressSink
  /** records this job created or touched (shown with the job, published as models.changed) */
  touched(ids: string[]): void
}

export type JobHandler = (job: Job, context: JobContext) => Promise<void>

const PUBLISH_MS = 250
const PERSIST_MS = 1000
const SPEED_SMOOTHING = 0.3

class Interrupted extends Error {
  constructor(readonly reason: 'pause' | 'cancel' | 'shutdown') {
    super(reason === 'pause' ? 'Paused.' : reason === 'cancel' ? 'Cancelled.' : 'Shutting down.')
  }
}

export function createJobRunner(options: {
  store: JobStore
  handlers: Record<JobType, JobHandler>
  /** how many jobs of a type run at once */
  limits: Record<JobType, number>
  publish: (job: Job) => void
  onTouched?: (ids: string[]) => void
}) {
  const { store, handlers, limits, publish } = options
  const active = new Map<string, AbortController>()
  let stopping = false

  // A restart finds jobs that were running: back to the queue (transfers resume from their partials).
  for (const job of store.list({ state: ['running'] })) store.update(job.id, { state: 'queued', progress: { ...job.progress, stage: 'queued', speed: 0, eta: null, wait: null } })

  function runningOf(type: JobType) {
    return [...active.keys()].map((id) => store.get(id)).filter((job) => job?.type === type).length
  }

  function pump() {
    if (stopping) return
    const queued = store.list({ state: ['queued'] }).reverse() // oldest first
    for (const job of queued) {
      if (active.has(job.id) || runningOf(job.type) >= (limits[job.type] ?? 1)) continue
      void start(job)
    }
  }

  async function start(job: Job) {
    const controller = new AbortController()
    active.set(job.id, controller)
    let current = store.update(job.id, { state: 'running', startedAt: job.startedAt ?? new Date().toISOString(), error: undefined, progress: { ...job.progress, speed: 0, eta: null, wait: null } })
    publish(current)
    let lastPublish = 0
    let lastPersist = 0
    let lastSample = { at: Date.now(), bytes: current.progress.bytesDone }
    const touched = new Set(current.modelIds)

    const progress: ProgressSink = (patch) => {
      const now = Date.now()
      const next: JobProgress = { ...current.progress, ...patch }
      if (patch.bytesDone !== undefined && now - lastSample.at >= 500) {
        const instant = ((patch.bytesDone - lastSample.bytes) * 1000) / (now - lastSample.at)
        next.speed = current.progress.speed ? current.progress.speed * (1 - SPEED_SMOOTHING) + Math.max(0, instant) * SPEED_SMOOTHING : Math.max(0, instant)
        lastSample = { at: now, bytes: patch.bytesDone }
      }
      next.eta = next.bytesTotal && next.speed > 0 ? Math.max(0, Math.round((next.bytesTotal - next.bytesDone) / next.speed)) : null
      // a stage or a wait that starts or ends is told at once: the UI says why nothing arrives
      const stageChanged = next.stage !== current.progress.stage || JSON.stringify(next.wait ?? null) !== JSON.stringify(current.progress.wait ?? null)
      current = { ...current, progress: next }
      if (stageChanged || now - lastPersist >= PERSIST_MS) {
        current = store.update(job.id, { progress: next })
        lastPersist = now
      }
      if (stageChanged || now - lastPublish >= PUBLISH_MS) {
        publish(current)
        lastPublish = now
      }
    }

    try {
      await handlers[job.type](current, {
        signal: controller.signal,
        progress,
        touched: (ids) => {
          for (const id of ids) touched.add(id)
          current = store.update(job.id, { modelIds: [...touched] })
          options.onTouched?.(ids)
        },
      })
      current = store.update(job.id, {
        state: 'done', finishedAt: new Date().toISOString(), modelIds: [...touched],
        progress: { ...current.progress, stage: 'done', speed: 0, eta: 0, wait: null },
      })
    } catch (error) {
      const reason = controller.signal.aborted && controller.signal.reason instanceof Interrupted ? controller.signal.reason.reason : null
      const stopped: Record<string, JobState> = { pause: 'paused', cancel: 'cancelled', shutdown: 'queued' }
      current = store.update(job.id, reason
        ? { state: stopped[reason], progress: { ...current.progress, speed: 0, eta: null, wait: null }, ...(reason === 'cancel' ? { finishedAt: new Date().toISOString() } : {}) }
        : { state: 'failed', error: error instanceof Error ? error.message : String(error), finishedAt: new Date().toISOString(), progress: { ...current.progress, speed: 0, eta: null, wait: null } })
    } finally {
      active.delete(job.id)
      publish(current)
      pump()
    }
  }

  function interrupt(id: string, reason: 'pause' | 'cancel'): Job {
    const job = store.get(id)
    if (!job) throw new NotFound(`No job ${id}.`)
    const controller = active.get(id)
    if (controller) {
      controller.abort(new Interrupted(reason))
      return job
    }
    if (job.state === 'queued' || (job.state === 'paused' && reason === 'cancel')) {
      const next = store.update(id, reason === 'pause' ? { state: 'paused' } : { state: 'cancelled', finishedAt: new Date().toISOString() })
      publish(next)
      return next
    }
    return job
  }

  return {
    submit(type: JobType, title: string, params: Record<string, unknown>): Job {
      const job = store.create({ type, title, params })
      publish(job)
      pump()
      return job
    },
    pause: (id: string) => interrupt(id, 'pause'),
    cancel: (id: string) => interrupt(id, 'cancel'),
    resume(id: string): Job {
      const job = store.get(id)
      if (!job) throw new NotFound(`No job ${id}.`)
      if (job.state !== 'paused' && job.state !== 'failed') return job
      const next = store.update(id, { state: 'queued', error: undefined, finishedAt: undefined })
      publish(next)
      pump()
      return next
    },
    remove(id: string) {
      const job = store.get(id)
      if (!job) throw new NotFound(`No job ${id}.`)
      if (job.state === 'running' || job.state === 'queued') throw new Conflict('Stop the job before removing it.')
      store.remove(id)
    },
    /** removes every job in these finished states (done, cancelled, failed) at once and returns their ids; never a running, queued or paused one */
    clear(states: JobState[]): string[] {
      const finished = states.filter((state) => state === 'done' || state === 'cancelled' || state === 'failed')
      if (!finished.length) return []
      const removed = store.list({ state: finished }).map((job) => job.id)
      for (const id of removed) store.remove(id)
      return removed
    },
    counts(): { running: number; queued: number } {
      return { running: active.size, queued: store.list({ state: ['queued'] }).length }
    },
    pump,
    /** abort everything (shutdown); interrupted jobs go back to the queue and resume on the next start */
    stop() {
      stopping = true
      for (const controller of active.values()) controller.abort(new Interrupted('shutdown'))
    },
  }
}

export type JobRunner = ReturnType<typeof createJobRunner>

export class NotFound extends Error {}
export class Conflict extends Error {}

export type { JobState }
