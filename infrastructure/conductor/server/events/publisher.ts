import type { JobQueueView, JobRecord } from '../../contracts/jobs.ts'
import type { PreviewFrame } from '../../contracts/plugins.ts'
import type { SetupWorkflow } from '../../contracts/setup-status.ts'
import type { ControlStatus } from '../control/types.ts'
import { encodeJson, eventSubject, type ConductorTopic, type EventEnvelope, type EventPayloads, type EventScope } from '../../backplane/contract.ts'
import type { EventTransport } from '../../backplane/transport.ts'
import type { RuntimeChanges } from '../control/changes.ts'

/**
 * Conductor as an event producer on the shared backplane (backplane/contract.ts). It publishes only the
 * topics the contract assigns to Conductor into the hub; the app's bus receives them over its socket and fans
 * them out to browsers. Fire and forget: an event nobody is subscribed to is gone, and when the app (re)connects
 * `forget()` makes every observer republish its current state.
 */

export type EventPublisher = ReturnType<typeof createEventPublisher>

export function createEventPublisher(transport: () => EventTransport | null, log: (message: string) => void = (message) => console.error(message)) {
  const last = new Map<string, string>()
  // A refused publish is a lost update somewhere: said once a minute per topic, never swallowed.
  const reported = new Map<string, number>()
  const failed = (topic: string, error: unknown, bytes: number) => {
    const now = Date.now()
    if (now - (reported.get(topic) ?? 0) < 60_000) return
    reported.set(topic, now)
    log(`[events] publishing ${topic} (${Math.round(bytes / 1024)} KB) failed: ${error instanceof Error ? error.message : String(error)}`)
  }
  const publisher = {
    publish<T extends ConductorTopic>(scope: EventScope, topic: T, payload: EventPayloads[T]) {
      const target = transport()
      if (!target?.connected()) return
      const envelope: EventEnvelope<T> = { at: Date.now(), payload }
      const data = encodeJson(envelope)
      target.publish(eventSubject(scope, topic), data).catch((error) => failed(topic, error, data.byteLength))
    },
    /** Publishes only when `compare` (default: the payload) differs from the last publish on this scope+topic(+key). */
    publishOnChange<T extends ConductorTopic>(scope: EventScope, topic: T, payload: EventPayloads[T], options: { key?: string; compare?: unknown } = {}) {
      if (!transport()?.connected()) return
      const id = `${scope}\n${topic}\n${options.key ?? ''}`
      const next = JSON.stringify(options.compare === undefined ? payload : options.compare)
      if (last.get(id) === next) return
      last.set(id, next)
      publisher.publish(scope, topic, payload)
    },
    /** Forgets every deduplicated value, so the next observation republishes it (after a reconnect). */
    forget() { last.clear() },
    /** Drops the dedupe state of one scope (a closed workspace). */
    forgetScope(scope: EventScope) { for (const id of [...last.keys()]) if (id.startsWith(`${scope}\n`)) last.delete(id) },
  }
  return publisher
}

/** Service states that a probe has to follow: the process is up but cannot announce when it becomes ready. */
const TRANSITIONAL = new Set(['starting', 'model-loading'])

/**
 * Service and setup state on `global`, published on change: `service.state` (Conductor's control status) and
 * `setup.state` (complete/ready, with a revision of installation and library progress). Observed at once and on
 * every runtime change (Docker events, setup progress, the app's events); while a service is starting or loading,
 * or an operation is applying, the observation holds a probe so its readiness is seen (changes.ts).
 */
export function observeRuntime(publisher: EventPublisher, sources: { status?: () => Promise<ControlStatus>; setup?: Pick<SetupWorkflow, 'access' | 'progress'> }, changes: RuntimeChanges) {
  let running = false
  let again = false
  let release: (() => void) | null = null
  async function tick() {
    if (running) { again = true; return }
    running = true
    try {
      do {
        again = false
        const status = sources.status ? await sources.status().catch(() => null) : null
        if (status) {
          publisher.publishOnChange('global', 'service.state', { services: status.services, operation: status.operation, docker: status.docker })
          const transitional = status.operation?.state === 'running' || status.services.some((service) => TRANSITIONAL.has(service.state))
          if (transitional && !release) release = changes.probe()
          else if (!transitional && release) { release(); release = null }
        }
        const access = sources.setup ? await sources.setup.access().catch(() => null) : null
        if (access) publisher.publishOnChange('global', 'setup.state', { complete: access.complete, ready: access.ready, revision: await revisionOf(sources.setup!.progress()) })
      } while (again)
    } finally { running = false }
  }
  const unsubscribe = changes.onChange(() => { void tick() })
  void tick()
  return { stop: () => { unsubscribe(); release?.() }, refresh: () => { void tick() } }
}

async function revisionOf(text: string) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)))
  return [...digest.slice(0, 8)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
}

const SETUP_CHANGES = ['configureWeightroom', 'startWeightroom', 'configureServices', 'install', 'configure', 'complete'] as const

/**
 * The setup workflow with its events: every setup change is a runtime change (so `setup.state` is observed at
 * once), and `gpu.inventory` is published whenever GPU discovery changes or its status is read. It never starts a
 * discovery itself.
 */
export function withSetupEvents(setup: SetupWorkflow, publisher: EventPublisher, changes: RuntimeChanges): { setup: SetupWorkflow; stop: () => void } {
  const emit = () => publisher.publishOnChange('global', 'gpu.inventory', setup.discovered())
  const stop = changes.onChange(emit)
  const wrapped: SetupWorkflow = { ...setup, gpus(prepare?: boolean, refresh?: boolean) { const value = setup.gpus(prepare, refresh); emit(); return value } }
  for (const name of SETUP_CHANGES) {
    const change = setup[name] as (...args: unknown[]) => Promise<unknown>
    Object.assign(wrapped, { [name]: async (...args: unknown[]) => { try { return await change.apply(setup, args) } finally { changes.notify() } } })
  }
  return { setup: wrapped, stop }
}

/**
 * `proxy.changed` on `global` whenever the model request queue changes (requests queued, started, streaming,
 * finished), at most once per `throttleMs`. It carries no details: the queue spans workspaces, and the app
 * reads its own view when told.
 */
export function observeProxyQueue(publisher: EventPublisher, queue: { onChange(listener: () => void): () => void }, throttleMs: number): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null
  let last = 0
  const unsubscribe = queue.onChange(() => {
    if (timer) return
    timer = setTimeout(() => { timer = null; last = Date.now(); publisher.publish('global', 'proxy.changed', {}) }, Math.max(0, last + throttleMs - Date.now()))
  })
  return () => { unsubscribe(); if (timer) clearTimeout(timer) }
}

type JobSource = { onChange(listener: () => void): () => void; view(workspaceId: string): JobQueueView }

/**
 * Per-workspace job events from the job store's change notification: `queue.changed` (that workspace's
 * JobQueueView, compared without its timestamp) and `job.state` for each own job whose state, progress or
 * error changed, both on `workspace:<id>`. `workspaces()` lists the workspaces to publish for (the open
 * live contexts). Returns `{ stop, refresh }`; call `refresh` when the workspace set changes.
 */
export function observeJobs(publisher: EventPublisher, jobs: JobSource, workspaces: () => Iterable<string>) {
  let scheduled = false
  function publishAll() {
    scheduled = false
    for (const workspaceId of workspaces()) {
      const scope: EventScope = `workspace:${workspaceId}`
      const view = jobs.view(workspaceId)
      const { at: _at, ...stable } = view
      publisher.publishOnChange(scope, 'queue.changed', view, { compare: stable })
      for (const job of view.own) publisher.publishOnChange(scope, 'job.state', jobState(job), { key: job.id })
    }
  }
  function schedule() {
    if (scheduled) return
    scheduled = true
    queueMicrotask(publishAll)
  }
  const unsubscribe = jobs.onChange(schedule)
  return { stop: () => { unsubscribe() }, refresh: schedule }
}

type PreviewSource = {
  onPreview(listener: (jobId: string, frame: PreviewFrame) => void): () => void
  get(id: string): JobRecord | undefined
}

/**
 * Live previews of running ComfyUI jobs, as `job.preview` on each job's workspace scope. The engine has already thinned them
 * (the newest frame, two a second at most), so each one goes out as it comes. A preview is a picture of the work, not its state:
 * it never reaches `queue.changed`, `job.state` or the job's record.
 */
export function observeJobPreviews(publisher: EventPublisher, jobs: PreviewSource): () => void {
  return jobs.onPreview((jobId, frame) => {
    const job = jobs.get(jobId)
    if (!job) return
    const scope: EventScope = `workspace:${job.workspaceId}`
    publisher.publish(scope, 'job.preview', { jobId, lane: job.lane, at: frame.at, mime: frame.mime, data: frame.data })
  })
}

function jobState(job: JobRecord): EventPayloads['job.state'] {
  return { jobId: job.id, lane: job.lane, worker: job.worker, state: job.state, progress: job.progress, error: job.error }
}
