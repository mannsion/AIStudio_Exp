import { test } from 'bun:test'
import { createImageRuns, type ImageRunDeps, type ImageRunRequest } from '../../src/server/image-runs/runner.ts'
import type { WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { publish } from '../../src/server/events/bus.ts'

/**
 * Reconciliation against a fake Conductor: running jobs reattach and keep
 * following (Conductor's job.state events), finished jobs are collected once, and an id Conductor has no
 * record of (or that it cannot reach at all) fails with a retry affordance.
 * Mirrors infrastructure/conductor's own job tests but from the app's thin
 * client's point of view.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function waitFor(check: () => boolean, timeoutMs = 2000) {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (check()) return
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
  throw new Error('waitFor timed out')
}

type FakeJob = { id: string; workspaceId: string; state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'; error: string | null; retryable: boolean; output?: Uint8Array }

/** A minimal fake Conductor serving just the job routes this client calls. */
function fakeConductor(initial: FakeJob[] = []) {
  const jobs = new Map(initial.map((job) => [job.id, job]))
  const posted: { id: string; payload: { graph: Record<string, { inputs: Record<string, unknown> }> } }[] = []
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: async (request) => {
    const url = new URL(request.url)
    const parts = url.pathname.split('/').filter(Boolean).map(decodeURIComponent)
    if (parts[0] === 'jobs' && parts.length === 1 && request.method === 'POST') {
      const body = await request.json() as { id: string; workspaceId: string; payload: { graph: Record<string, { inputs: Record<string, unknown> }> } }
      posted.push(body)
      let job = jobs.get(body.id)
      if (!job) { job = { id: body.id, workspaceId: body.workspaceId, state: 'running', error: null, retryable: false }; jobs.set(body.id, job) }
      return Response.json({ id: job.id, workspaceId: job.workspaceId, parentId: null, lane: 'comfyui', state: job.state, queuedAt: 0, startedAt: 0, finishedAt: null, progress: null, error: job.error, retryable: job.retryable, collected: false })
    }
    if (parts[0] === 'jobs' && parts.length === 2 && request.method === 'GET') {
      const job = jobs.get(parts[1])
      if (!job) return Response.json({ error: { message: 'not found', code: 'not_found' } }, { status: 404 })
      return Response.json({ id: job.id, workspaceId: job.workspaceId, parentId: null, lane: 'comfyui', state: job.state, queuedAt: 0, startedAt: 0, finishedAt: job.state === 'queued' || job.state === 'running' ? null : Date.now(), progress: job.state === 'running' ? { stage: 'Running', value: 0, max: 0, queued: false } : null, error: job.error, retryable: job.retryable, collected: false })
    }
    if (parts[0] === 'jobs' && parts.length === 3 && parts[2] === 'output' && request.method === 'GET') {
      const job = jobs.get(parts[1])
      if (!job?.output) return Response.json({ error: { message: 'no output', code: 'not_found' } }, { status: 404 })
      return new Response(job.output, { headers: { 'content-type': 'image/png' } })
    }
    if (parts[0] === 'jobs' && parts.length === 3 && parts[2] === 'cancel' && request.method === 'POST') {
      const job = jobs.get(parts[1])
      if (job) job.state = 'cancelled'
      return Response.json({ ok: true })
    }
    return Response.json({ error: { message: 'unhandled', code: 'not_found' } }, { status: 404 })
  } })
  const addr = { port: server.port! }
  return {
    url: `http://127.0.0.1:${addr.port}`,
    posted,
    close: () => server.stop(true),
    setState: (id: string, state: FakeJob['state'], extra: Partial<FakeJob> = {}) => { const job = jobs.get(id); if (job) Object.assign(job, { state, ...extra }) },
  }
}

const PNG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130])

function testDeps(conductorUrl: string): ImageRunDeps {
  process.env['AISTUDIO_CONDUCTOR_URL'] = conductorUrl
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = 'fixture-token'
  return {

    workspaceId: () => 'w1',
    policies: async () => ({ validation: { errorChars: 4000 } }) as never,
    loadWorkflow: async () => ({ name: 'fake', parameters: {}, outputs: { image: { node: '1', kind: 'images' } }, graph: {} }) as WorkflowDefinition,
    seed: () => 1,
  }
}

function request(overrides: Partial<ImageRunRequest> = {}): ImageRunRequest {
  const calls = { completed: false, failed: null as string | null }
  return {
    ownerId: 'owner-1', outputId: 'step-1', kind: 'generate',
    input: async () => ({ workflow: 'fake', parameters: {} }),
    complete: async () => { calls.completed = true },
    fail: async (_status, error) => { calls.failed = error },
    ...overrides,
  }
}

test('reattach follows an already-running job and collects its output once done', async () => {
  const conductor = fakeConductor([{ id: 'owner-1:step-1', workspaceId: 'w1', state: 'running', error: null, retryable: false }])
  try {
    const runs = createImageRuns(testDeps(conductor.url))
    let completed = false
    const result = await runs.reattach(request({ complete: async (png) => { completed = true; assert(png.length === PNG.length) } }), {})
    assert(result !== null)
    conductor.setState('owner-1:step-1', 'done', { output: PNG })
    publish('workspace:w1', 'job.state', { jobId: 'owner-1:step-1', state: 'done', progress: null })
    const job = await result!.finished
    assert(job.phase === 'complete', `expected complete, got ${job.phase}`)
    assert(completed, 'the output was collected')
  } finally { conductor.close() }
})

test('a finished job is collected without resubmitting it', async () => {
  const conductor = fakeConductor([{ id: 'owner-1:step-1', workspaceId: 'w1', state: 'done', error: null, retryable: false, output: PNG }])
  try {
    const runs = createImageRuns(testDeps(conductor.url))
    const result = await runs.reattach(request(), {})
    const job = await result!.finished
    assert(job.phase === 'complete')
  } finally { conductor.close() }
})

test('an unknown job id fails with a retryable error (Conductor lost it)', async () => {
  const conductor = fakeConductor([])
  try {
    const runs = createImageRuns(testDeps(conductor.url))
    const result = await runs.reattach(request(), {})
    const job = await result!.finished
    assert(job.phase === 'error')
    assert(job.retryable === true, 'an unknown job is a Conductor-side problem, not a workflow rejection')
  } finally { conductor.close() }
})

test('an unreachable Conductor fails the run with a retry affordance', async () => {
  const runs = createImageRuns(testDeps('http://127.0.0.1:1'))
  const result = await runs.reattach(request(), {})
  const job = await result!.finished
  assert(job.phase === 'error')
  assert(job.retryable === true)
})

test('cancel aborts a reattached run and calls the Conductor cancel route', async () => {
  const conductor = fakeConductor([{ id: 'owner-1:step-1', workspaceId: 'w1', state: 'running', error: null, retryable: false }])
  try {
    const runs = createImageRuns(testDeps(conductor.url))
    await runs.reattach(request(), {})
    await waitFor(() => runs.running('owner-1'))
    const job = await runs.cancel('owner-1')
    assert(job?.phase === 'cancelled')
  } finally { conductor.close() }
})

test('a fresh run submits what its engine loads in place of its choice (a converted copy of its model) and records the choice', async () => {
  const conductor = fakeConductor([])
  try {
    const runs = createImageRuns({
      ...testDeps(conductor.url),
      loadWorkflow: async () => ({
        name: 'fake', parameters: { model: { type: 'string', default: 'base.safetensors' } }, outputs: { image: { node: '1', kind: 'images' } },
        graph: { '1': { class_type: 'UNETLoader', inputs: { unet_name: '{{model}}' } } },
      }) as unknown as WorkflowDefinition,
      // weight_dtype is not declared by this workflow, so it is never sent
      prepare: async () => ({ model: 'mine.int8-convrot.safetensors', weight_dtype: 'default' }),
    })
    let recorded: Record<string, unknown> = {}
    const started = await runs.start(request({
      input: async () => ({ workflow: 'fake', parameters: { model: 'mine.safetensors' } }),
      complete: async (_png, parameters) => { recorded = parameters },
    }))
    await waitFor(() => conductor.posted.length > 0)
    const graph = conductor.posted[0].payload.graph
    assert(graph['1'].inputs.unet_name === 'mine.int8-convrot.safetensors', JSON.stringify(graph))
    conductor.setState('owner-1:step-1', 'done', { output: PNG })
    publish('workspace:w1', 'job.state', { jobId: 'owner-1:step-1', state: 'done', progress: null })
    const job = await started.finished
    assert(job.phase === 'complete' && recorded.model === 'mine.safetensors' && !('weight_dtype' in recorded), JSON.stringify(recorded))
  } finally { conductor.close() }
})
