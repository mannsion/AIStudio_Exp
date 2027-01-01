/**
 * A minimal fake Conductor serving only the job routes `src/server/comfy/client.ts`
 * calls (infrastructure/conductor/contracts/jobs.ts). Used by tests that exercise
 * `createImageRuns`/hero and scratch jobs without a real ComfyUI or Conductor.
 * Like the real one it announces job changes as `job.state` events (here straight onto the app's
 * in-process bus, as they arrive through the event hub). Submitting a job marks it running with
 * `options.progress`, then shortly after (so tests can observe the running state) finishes it as done
 * with `options.output`, or as failed with `options.error`, unless `options.hang` keeps it running
 * forever (for cancel tests).
 */
import { publish } from '../../src/server/events/bus.ts'

/** How long a submitted job runs before it finishes. */
const RUN_MS = 30
export type FakeConductorOptions = {
  output?: Uint8Array
  /** The image a finished job returns, from the graph it ran (else `output`): the same graph, the same image. */
  outputFor?: (graph: unknown) => Uint8Array
  error?: string
  retryable?: boolean
  progress?: { stage: string; value: number; max: number; queued: boolean }
  hang?: boolean
  onSubmit?: (input: { id: string; workspaceId: string; graph: unknown; images: { name: string; data: string }[] }) => void
}

type FakeJob = { id: string; workspaceId: string; state: 'running' | 'done' | 'failed' | 'cancelled'; graph: unknown; images: { name: string; data: string }[] }

export function startFakeConductor(options: FakeConductorOptions = {}) {
  const jobs = new Map<string, FakeJob>()
  const submitted: unknown[] = []
  const cancelled = new Set<string>()
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: async (request) => {
    const url = new URL(request.url)
    const parts = url.pathname.split('/').filter(Boolean).map(decodeURIComponent)
    if (parts[0] === 'jobs' && parts.length === 1 && request.method === 'POST') {
      const body = await request.json() as { id: string; workspaceId: string; payload: { graph: unknown; images: { name: string; data: string }[] } }
      let job = jobs.get(body.id)
      if (!job) {
        const started: FakeJob = { id: body.id, workspaceId: body.workspaceId, state: 'running', graph: body.payload.graph, images: body.payload.images }
        job = started
        jobs.set(body.id, started)
        submitted.push(body.payload.graph)
        options.onSubmit?.({ id: body.id, workspaceId: body.workspaceId, graph: body.payload.graph, images: body.payload.images })
        announce(started)
        if (!options.hang) setTimeout(() => {
          if (started.state !== 'running') return
          started.state = options.error ? 'failed' : 'done'
          announce(started)
        }, RUN_MS)
      }
      return Response.json(record(job))
    }
    if (parts[0] === 'jobs' && parts.length === 2 && request.method === 'GET') {
      const job = jobs.get(parts[1])
      if (!job) return Response.json({ error: { message: 'not found', code: 'not_found' } }, { status: 404 })
      return Response.json(record(job))
    }
    if (parts[0] === 'jobs' && parts.length === 3 && parts[2] === 'output' && request.method === 'GET') {
      const job = jobs.get(parts[1])
      if (!job || job.state !== 'done') return Response.json({ error: { message: 'no output', code: 'not_found' } }, { status: 404 })
      return new Response((options.outputFor?.(job.graph) ?? options.output ?? new Uint8Array()) as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'image/png' } })
    }
    if (parts[0] === 'jobs' && parts.length === 3 && parts[2] === 'cancel' && request.method === 'POST') {
      const job = jobs.get(parts[1])
      if (job) { job.state = 'cancelled'; cancelled.add(job.id); announce(job) }
      return Response.json({ ok: true })
    }
    return Response.json({ error: { message: 'unhandled', code: 'not_found' } }, { status: 404 })
  } })
  function announce(job: FakeJob) {
    const { state, progress, error } = record(job)
    publish(`workspace:${job.workspaceId}`, 'job.state', { jobId: job.id, lane: 'comfyui', state, progress, error })
  }
  function record(job: FakeJob) {
    return {
      id: job.id, workspaceId: job.workspaceId, parentId: null, lane: 'comfyui', worker: 'comfyui', state: job.state,
      queuedAt: 0, startedAt: 0, finishedAt: job.state === 'running' ? null : Date.now(),
      progress: job.state === 'running' ? (options.progress ?? { stage: 'Running', value: 0, max: 0, queued: false }) : null,
      error: job.state === 'failed' ? (options.error ?? 'Failed.') : null,
      retryable: options.retryable ?? false, collected: false,
    }
  }
  const addr = { port: server.port! }
  process.env['AISTUDIO_CONDUCTOR_URL'] = `http://127.0.0.1:${addr.port}`
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = 'fixture-token'
  return {
    url: `http://127.0.0.1:${addr.port}`,
    submitted,
    cancelled,
    close: () => server.stop(true),
  }
}
