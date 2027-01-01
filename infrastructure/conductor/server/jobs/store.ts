import type { ComfyWorker, EngineJobPayload, JobLane, JobOutputItem, JobPayload, JobQueueView, JobRecord, JobState } from '../../contracts/jobs.ts'
import type { JobEngine, JobExecutionOutput, PreviewFrame } from '../../contracts/plugins.ts'
import { createBuiltinPlugins, type BuiltinPlugins } from '../plugins/builtins.ts'
import { createLaneRegistry, type Lane, type LaneRegistry } from '../plugins/lanes.ts'
import { engineLaneId, engineLaneSettings } from '../providers/index.ts'
import { createComfyPool, type PoolCard, type PoolKind, type PoolWorker } from './pool.ts'

/**
 * Execution jobs. ComfyUI jobs wait in the pool (`pool.ts`), which gives each its worker when one frees up (video on the
 * video-first card only and ahead of the rest, any other job on whichever card is free, the video-first one first); each
 * ComfyUI container then runs it in its own engine lane (capacity 1). Media jobs wait in the media lane (a few ffmpeg jobs
 * at once), strictly FCFS across workspaces. Lanes come from the shared primitive in `plugins/lanes.ts`, so the
 * accounting middleware sees every job. Job ids are caller-supplied and submission is idempotent. Everything is in memory
 * only: no job, prompt or output ever touches disk or a log line.
 *
 * Retention: a terminal job (and its output bytes, if any) is kept until
 * collected via GET /jobs/:id/output, or for `outputRetentionMs` after
 * finishing if never collected, or until `maxFinishedPerWorkspace` finished
 * jobs for that workspace forces the oldest out — whichever comes first.
 * This bounds memory without silently dropping an output before the app had
 * a chance to collect it under normal operation (the app follows progress
 * and fetches the output as soon as the job finishes).
 */

const OUTPUT_RETENTION_MS = 10 * 60_000
const MAX_FINISHED_PER_WORKSPACE = 200

type Internal = {
  record: JobRecord
  payload: JobPayload
  controller: AbortController
  children: Set<string>
  output: Uint8Array | null
  outputs: JobExecutionOutput[]
  promptHandle: unknown
  /** The address of the ComfyUI worker the pool gave the job; null while it waits and for media jobs. */
  target: string | null
  /** The card the pool gave an engine job and the workers on it to free. */
  card: { id: string; free: string[] } | null
}

export type JobStore = ReturnType<typeof createJobStore>

const ticketOf = (id: string) => `job:${id}`

const comfyKind = (lane: JobLane): lane is PoolKind => lane === 'comfyui' || lane === 'comfyui-video'

/** `workers`: the ComfyUI pool's workers to start with (tests); Conductor sets them from its control status (`workers`). */
/** The lanes whose jobs wait in the lane itself, not in the ComfyUI pool: each shows in the queue view with its own count. */
const OWN_LANES = ['blender', 'anatomy'] as const satisfies readonly JobLane[]

export function createJobStore(options: { now?: () => number; plugins?: BuiltinPlugins; lanes?: LaneRegistry; workers?: readonly PoolWorker[] } = {}) {
  const now = options.now ?? (() => Date.now())
  const plugins = options.plugins ?? createBuiltinPlugins()
  const registry = options.lanes ?? createLaneRegistry({ middleware: () => plugins.host.middleware(), now })
  const jobs = new Map<string, Internal>()
  const listeners = new Set<() => void>()
  const previewListeners = new Set<(jobId: string, frame: PreviewFrame) => void>()
  const pool = createComfyPool()
  let workersKey = ''
  if (options.workers) pool.update(options.workers)

  function engine(lane: JobLane): { id: string; engine: JobEngine } {
    const plugin = plugins.host.providers().find((candidate) => candidate.capabilities.jobLane === lane && candidate.engine)
    if (!plugin?.engine) throw new Error(`No engine provider plugin owns the ${lane} lane.`)
    return { id: plugin.id, engine: plugin.engine }
  }

  /** The media lane, or a ComfyUI worker's own lane (worker ids name their lanes). */
  function laneFor(lane: JobLane): Lane {
    return registry.ensure(engineLaneId(lane), () => engineLaneSettings(lane))
  }

  function bump() {
    for (const listener of listeners) { try { listener() } catch { /* a broken subscriber should not break the store */ } }
  }

  /** A live preview is a picture of the work, not its state: only the preview listeners hear it (no record change, no bump). */
  function previewed(id: string, frame: PreviewFrame) {
    for (const listener of previewListeners) { try { listener(id, frame) } catch { /* a broken subscriber should not break the store */ } }
  }

  /** `clear`: the pool's first video on a card other work ran on, which the engine frees before it runs. */
  function startExecution(internal: Internal, lane: Lane, clear = false) {
    internal.record.state = 'running'
    internal.record.startedAt = now()
    let owner: ReturnType<typeof engine>
    try { owner = engine(internal.record.lane) } catch (error) { fail(internal, lane, 'unknown', error); return }
    owner.engine.execute({
      jobId: internal.record.id,
      payload: internal.payload,
      ...internal.target !== null && { target: internal.target },
      ...internal.card && { card: internal.card },
      ...clear && { clear: true },
      signal: internal.controller.signal,
      onPromptId: (id) => { internal.promptHandle = id },
      onProgress: (progress) => { internal.record.progress = progress; bump() },
      onPreview: (frame) => previewed(internal.record.id, frame),
    }).then((outcome) => {
      internal.output = outcome.bytes
      internal.outputs = outcome.outputs ?? []
      if (outcome.outputs) {
        internal.record.outputs = outcome.outputs.map((item, index): JobOutputItem => ({
          index, ...item.file, ...item.companion && { companion: item.companion.filename },
          ...item.file.size === undefined && item.bytes.length && { size: item.bytes.length },
        }))
      }
      if (outcome.probe) internal.record.probe = outcome.probe
      internal.record.state = 'done'
      internal.record.progress = null
      internal.record.finishedAt = now()
      lane.settle(ticketOf(internal.record.id), {
        kind: 'job', provider: owner.id, workspaceId: internal.record.workspaceId, final: true, ok: true, status: null, retryAfterMs: null,
        latencyMs: internal.record.finishedAt - (internal.record.startedAt ?? internal.record.finishedAt), usage: outcome.usage ?? null, costUsd: null,
      })
      finished(internal)
    }).catch((error) => fail(internal, lane, owner.id, error, owner.engine))
  }

  function fail(internal: Internal, lane: Lane, provider: string, error: unknown, owner?: JobEngine) {
    const cancelled = internal.controller.signal.aborted
    internal.record.state = cancelled ? 'cancelled' : 'failed'
    internal.record.progress = null
    internal.record.finishedAt = now()
    internal.record.error = cancelled ? null : String(error instanceof Error ? error.message : error)
    // A Conductor-side/transport failure (not an engine rejection) is retryable; resubmitting the same id is safe (idempotent).
    internal.record.retryable = !cancelled && !(owner?.rejected?.(error) ?? false)
    lane.settle(ticketOf(internal.record.id), {
      kind: 'job', provider, workspaceId: internal.record.workspaceId, final: true, ok: false, status: null, retryAfterMs: null, latencyMs: null, usage: null, costUsd: null,
    })
    finished(internal)
  }

  function finished(internal: Internal) {
    if (internal.record.worker) pool.finished(internal.record.worker, internal.record.id)
    if (internal.record.lane === 'engine') pool.finishedEngine(internal.record.id)
    prune(internal.record.workspaceId)
    bump()
  }

  function cascadeCancel(id: string, reason: string) {
    const internal = jobs.get(id)
    if (!internal) return
    if (internal.record.state === 'queued') {
      if (comfyKind(internal.record.lane) || internal.record.lane === 'engine') pool.withdraw(id)
      if (!comfyKind(internal.record.lane)) laneFor(internal.record.lane).withdraw(ticketOf(id))
      internal.record.state = 'cancelled'
      internal.record.finishedAt = now()
      internal.record.error = reason
    } else if (internal.record.state === 'running') {
      internal.controller.abort(new Error(reason))
      let owner: JobEngine | undefined
      try { owner = engine(internal.record.lane).engine } catch { owner = undefined }
      owner?.cancel?.(internal.payload, internal.promptHandle, internal.target ?? undefined).catch(() => {})
      // startExecution's catch() transitions state to 'cancelled' once the executor actually stops.
    }
    for (const childId of internal.children) cascadeCancel(childId, reason)
  }

  function prune(workspaceId: string) {
    const terminal = new Set<JobState>(['done', 'failed', 'cancelled'])
    const cutoff = now() - OUTPUT_RETENTION_MS
    for (const [id, internal] of jobs) {
      if (internal.record.workspaceId !== workspaceId) continue
      if (!terminal.has(internal.record.state)) continue
      const aged = internal.record.finishedAt !== null && internal.record.finishedAt < cutoff
      const collectedLongEnough = internal.record.collected && aged
      if (collectedLongEnough || aged) jobs.delete(id)
    }
    const finished = [...jobs.values()].filter((internal) => internal.record.workspaceId === workspaceId && terminal.has(internal.record.state))
      .sort((a, b) => (a.record.finishedAt ?? 0) - (b.record.finishedAt ?? 0))
    while (finished.length > MAX_FINISHED_PER_WORKSPACE) jobs.delete(finished.shift()!.record.id)
  }

  registry.onChange(bump)

  return {
    onChange(listener: () => void) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },

    /** Live previews of running jobs, as `previewed` hands them on: they never reach the record or the change listeners. */
    onPreview(listener: (jobId: string, frame: PreviewFrame) => void) {
      previewListeners.add(listener)
      return () => previewListeners.delete(listener)
    },

    /** Submitting the same id twice returns the same job and never runs it twice. */
    /** `worker` pins a `comfyui` job to one pool worker (Merge Exp: the card whose RAM holds the merged model). */
    submit(input: { id: string; workspaceId: string; parentId?: string | null; lane: JobLane; payload: JobPayload; worker?: ComfyWorker }): JobRecord {
      const existing = jobs.get(input.id)
      if (existing) {
        if (existing.record.workspaceId !== input.workspaceId) throw new Error('A job with this id already exists for a different workspace.')
        return { ...existing.record }
      }
      const record: JobRecord = {
        id: input.id, workspaceId: input.workspaceId, parentId: input.parentId ?? null, lane: input.lane, worker: null,
        state: 'queued', queuedAt: now(), startedAt: null, finishedAt: null, progress: null, error: null, retryable: false, collected: false,
      }
      const internal: Internal = { record, payload: input.payload, controller: new AbortController(), children: new Set(), output: null, outputs: [], promptHandle: null, target: null, card: null }
      jobs.set(input.id, internal)
      if (input.parentId) jobs.get(input.parentId)?.children.add(input.id)
      if (comfyKind(input.lane)) {
        pool.enqueue(input.id, input.lane, (worker, clear) => {
          record.worker = worker.id
          internal.target = worker.url
          const lane = laneFor(worker.id)
          lane.enqueue(ticketOf(input.id), () => startExecution(internal, lane, clear))
        }, input.worker)
      } else if (input.lane === 'engine' && (input.payload as EngineJobPayload).card !== 'cpu') {
        pool.enqueueEngine(input.id, (input.payload as EngineJobPayload).card as 'fast' | 'other', (card, free) => {
          record.card = card.name
          internal.card = { id: card.id, free }
          // one job a card: the pool placed it, so its own lane is that card's
          const lane = registry.ensure(`engine:card:${card.id}`, () => engineLaneSettings('comfyui'))
          lane.enqueue(ticketOf(input.id), () => startExecution(internal, lane))
        })
      } else {
        const lane = laneFor(input.lane)
        lane.enqueue(ticketOf(input.id), () => startExecution(internal, lane))
      }
      bump()
      return { ...record }
    },

    get(id: string): JobRecord | undefined {
      const internal = jobs.get(id)
      return internal ? { ...internal.record } : undefined
    },

    /** Raw output bytes of a finished job, if still retained. Marks the job collected. */
    output(id: string): Uint8Array | null {
      return this.outputItem(id, 0)?.bytes ?? null
    },

    /** The `index`th output (or its companion JSON with `part: 'companion'`) of a finished job; null for a `files` descriptor, which has no bytes. */
    outputItem(id: string, index: number, part?: 'companion'): { bytes: Uint8Array; mime: string } | null {
      const internal = jobs.get(id)
      if (!internal || internal.record.state !== 'done') return null
      let item: { bytes: Uint8Array; mime: string } | null
      if (!internal.outputs.length) item = index === 0 && internal.output ? { bytes: internal.output, mime: 'image/png' } : null
      else {
        const found = internal.outputs[index]
        item = !found ? null : part === 'companion' ? found.companion ? { bytes: found.companion.bytes, mime: 'application/json' } : null : { bytes: found.bytes, mime: found.mime }
      }
      if (!item || !item.bytes.length) return null
      internal.record.collected = true
      return item
    },

    cancel(id: string): JobRecord | undefined {
      const internal = jobs.get(id)
      if (!internal) return undefined
      cascadeCancel(id, 'Cancelled.')
      bump()
      return { ...internal.record }
    },

    /** Cancels every job owned by a workspace (its own parent jobs; cascadeCancel reaches their children). Used when a workspace seals. */
    cancelWorkspace(workspaceId: string): number {
      let count = 0
      for (const internal of [...jobs.values()]) {
        if (internal.record.workspaceId !== workspaceId) continue
        if (internal.record.state === 'queued' || internal.record.state === 'running') { cascadeCancel(internal.record.id, 'The workspace sealed.'); count++ }
      }
      if (count) bump()
      return count
    },

    /** The ComfyUI pool's workers as Conductor sees them now: the enabled ComfyUI services, their address and health. */
    workers(next: readonly PoolWorker[]) {
      const key = JSON.stringify([...next].sort((a, b) => a.id.localeCompare(b.id)))
      if (key === workersKey) return
      workersKey = key
      pool.update(next)
      bump()
    },

    /** The GPUs of this box, as the GPU inventory lists them. */
    cards(next: readonly PoolCard[]) {
      pool.cards(next)
      bump()
    },

    /** Own jobs in full, plus a count (never content) of other workspaces' queued jobs ahead of this one's own in each line. */
    view(workspaceId: string): JobQueueView {
      const own = [...jobs.values()].filter((internal) => internal.record.workspaceId === workspaceId).map((internal) => ({ ...internal.record })).sort((a, b) => a.queuedAt - b.queuedAt)
      const ownerOf = (id: string) => jobs.get(id)?.record.workspaceId
      let othersAhead = 0
      const media = laneFor('media')
      const jobIds = (lane: Lane) => lane.waiting().map((ticket) => ticket.startsWith('job:') ? ticket.slice(4) : '')
      // waiting job ids per line (a media ticket that is not a job counts as someone else's)
      const own_lanes = OWN_LANES.map((lane) => ({ lane, at: laneFor(lane) }))
      for (const order of [pool.waiting('comfyui'), pool.waiting('comfyui-video'), jobIds(media), pool.waitingEngines(), ...own_lanes.map((entry) => jobIds(entry.at))]) {
        const ownIndex = order.findIndex((id) => ownerOf(id) === workspaceId)
        const boundary = ownIndex === -1 ? order.length : ownIndex
        othersAhead += order.slice(0, boundary).filter((id) => ownerOf(id) !== workspaceId).length
      }
      const mediaView = media.view()
      const cardViews = pool.cardViews()
      const engineView = laneFor('engine').view()
      const lanes = [...pool.lanes(), { lane: 'media' as const, capacity: mediaView.capacity, running: mediaView.running, queued: mediaView.queued },
        { lane: 'engine' as const, capacity: cardViews.length + engineView.capacity, running: pool.holdingEngines() + engineView.running, queued: pool.waitingEngines().length + engineView.queued },
        // the lanes of the services that run one job at a time on their own (Blender's renders, the anatomy worker's ops)
        ...own_lanes.map(({ lane, at }) => { const seen = at.view(); return { lane, capacity: seen.capacity, running: seen.running, queued: seen.queued } })]
      return { at: now(), lanes, workers: pool.workers(), cards: cardViews, own, othersAhead, usage: plugins.accounting.workspace(workspaceId) }
    },
  }
}
