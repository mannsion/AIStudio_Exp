import { test } from 'bun:test'
import { parseJobSubmitRequest, type AnatomyJobPayload } from '../contracts/jobs.ts'
import type { AnatomyJobRequest, AnatomyJobStatus } from '../../anatomy/contracts/api.ts'
import { AnatomyRejectedError, cancelAnatomyJob, executeAnatomyJob } from '../server/jobs/anatomy.ts'
import { createJobStore } from '../server/jobs/store.ts'
import { assert, assertEquals, rejects, serve, waitFor } from './test-helpers.ts'

/**
 * Anatomy lane tests against a fake in-process anatomy worker (the real contract is infrastructure/anatomy/contracts/api.ts):
 * submission under the job id, SSE progress with a polling fallback, outputs as descriptors, failures carrying the service's
 * own error, cancel, one job at a time, and request validation.
 */

const fast = { pollMs: 5 }
const encoder = new TextEncoder()
const terminal = (state: string) => ['succeeded', 'failed', 'cancelled'].includes(state)

function fakeAnatomy(options: { sse?: boolean; onSubmit?: (request: AnatomyJobRequest) => Partial<AnatomyJobStatus> | void } = {}) {
  const sse = options.sse ?? true
  const jobs = new Map<string, AnatomyJobStatus>()
  const streams = new Map<string, Set<ReadableStreamDefaultController<Uint8Array>>>()
  const submitted: AnatomyJobRequest[] = []
  const cancels: string[] = []
  const push = (next: AnatomyJobStatus) => {
    jobs.set(next.id, next)
    for (const controller of streams.get(next.id) ?? []) {
      try {
        controller.enqueue(encoder.encode(`event: status\ndata: ${JSON.stringify(next)}\n\n`))
        if (terminal(next.state)) controller.close()
      } catch { /* already closed */ }
    }
    if (terminal(next.state)) streams.delete(next.id)
  }
  const server = serve(async (request) => {
    const url = new URL(request.url)
    const parts = url.pathname.split('/').filter(Boolean)
    if (parts[0] !== 'jobs') return new Response('', { status: 404 })
    if (request.method === 'POST' && parts.length === 1) {
      const body = await request.json() as AnatomyJobRequest
      if (jobs.has(body.id)) return Response.json(jobs.get(body.id))
      submitted.push(body)
      if (body.op === 'bogus') return Response.json({ error: { message: 'Unknown op "bogus".' } }, { status: 400 })
      const created: AnatomyJobStatus = { id: body.id, op: body.op, state: 'queued', progress: { stage: 'Queued', value: 0, max: 0 }, ...options.onSubmit?.(body) }
      jobs.set(body.id, created)
      return Response.json(created)
    }
    const id = parts[1]
    if (request.method === 'POST' && parts[2] === 'cancel') {
      cancels.push(id)
      const current = jobs.get(id)
      if (current && !terminal(current.state)) push({ ...current, state: 'cancelled' })
      return Response.json(jobs.get(id) ?? {})
    }
    if (parts[2] === 'events') {
      if (!sse || !jobs.has(id)) return new Response('', { status: 404 })
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          const current = jobs.get(id)!
          controller.enqueue(encoder.encode(`: ping\n\nevent: status\ndata: ${JSON.stringify(current)}\n\n`))
          if (terminal(current.state)) return controller.close()
          if (!streams.has(id)) streams.set(id, new Set())
          streams.get(id)!.add(controller)
        },
      })
      return new Response(stream, { headers: { 'content-type': 'text/event-stream' } })
    }
    const current = jobs.get(id)
    return current ? Response.json(current) : new Response('', { status: 404 })
  })
  return {
    url: server.url, jobs, submitted, cancels, push,
    streaming: (id: string) => (streams.get(id)?.size ?? 0) > 0,
    close: async () => { for (const set of streams.values()) for (const controller of set) { try { controller.close() } catch { /* closed */ } } await server.close() },
  }
}

const payload = (anatomyUrl: string, op = 'raycast'): AnatomyJobPayload => ({ kind: 'anatomy', anatomyUrl, op, params: { samples: 1 }, inputs: ['mesh.glb'] })
const signal = () => new AbortController().signal

test('an anatomy job is posted under its own id, follows SSE progress and lists its outputs as descriptors', async () => {
  const anatomy = fakeAnatomy()
  try {
    const progress: string[] = []
    let handle: string | null = null
    const run = executeAnatomyJob({ jobId: 'anatomy-1', payload: payload(anatomy.url), signal: signal(), timing: fast, onPromptId: (id) => { handle = id }, onProgress: (p) => progress.push(`${p.stage}:${p.value}/${p.max}`) })
    await waitFor(() => anatomy.streaming('anatomy-1'))
    const base = anatomy.jobs.get('anatomy-1')!
    anatomy.push({ ...base, state: 'running', progress: { stage: 'Casting rays', value: 3, max: 10 } })
    anatomy.push({ ...base, state: 'succeeded', progress: { stage: 'Done', value: 10, max: 10 }, result: { shots: [] }, outputs: [{ name: 'front.png', mime: 'image/png', size: 12 }] })
    const outcome = await run
    assertEquals(handle, 'anatomy-1')
    assertEquals(anatomy.submitted, [{ id: 'anatomy-1', op: 'raycast', params: { samples: 1 }, inputs: ['mesh.glb'] }])
    assert(progress.includes('Casting rays:3/10'), progress.join(','))
    assertEquals(outcome.outputs, [{ file: { filename: 'front.png', subfolder: '', type: 'anatomy', size: 12 }, mime: 'image/png', bytes: new Uint8Array() }])
  } finally { await anatomy.close() }
})

test('without SSE the anatomy job is polled to its end', async () => {
  const anatomy = fakeAnatomy({ sse: false })
  try {
    const run = executeAnatomyJob({ jobId: 'p', payload: payload(anatomy.url), signal: signal(), timing: fast })
    await waitFor(() => anatomy.jobs.has('p'))
    anatomy.push({ ...anatomy.jobs.get('p')!, state: 'succeeded', outputs: [] })
    assertEquals((await run).outputs, [])
  } finally { await anatomy.close() }
})

test('a refused or failed anatomy job is a rejection carrying the service text', async () => {
  const anatomy = fakeAnatomy({ onSubmit: (request) => request.op === 'medial' ? { state: 'failed', error: { message: 'The mesh is not closed.' } } : undefined })
  try {
    const refused = await rejects(() => executeAnatomyJob({ jobId: 'r', payload: payload(anatomy.url, 'bogus'), signal: signal(), timing: fast }), 'Unknown op')
    assert(refused instanceof AnatomyRejectedError)
    const failed = await rejects(() => executeAnatomyJob({ jobId: 'f', payload: payload(anatomy.url, 'medial'), signal: signal(), timing: fast }), 'not closed')
    assert(failed instanceof AnatomyRejectedError)
  } finally { await anatomy.close() }
})

test('the anatomy lane runs one job at a time and cancelling reaches the service job', async () => {
  const anatomy = fakeAnatomy()
  const store = createJobStore()
  try {
    store.submit({ id: 'a1', workspaceId: 'w', lane: 'anatomy', payload: payload(anatomy.url) })
    store.submit({ id: 'a2', workspaceId: 'w', lane: 'anatomy', payload: payload(anatomy.url) })
    await waitFor(() => anatomy.jobs.has('a1'))
    assertEquals([store.get('a1')?.state, store.get('a2')?.state], ['running', 'queued'])
    const lane = store.view('w').lanes.find((entry) => entry.lane === 'anatomy')
    assertEquals([lane?.capacity, lane?.running, lane?.queued], [1, 1, 1])
    store.cancel('a1')
    await waitFor(() => anatomy.cancels.includes('a1'))
    await waitFor(() => anatomy.jobs.has('a2'))
    anatomy.push({ ...anatomy.jobs.get('a2')!, state: 'succeeded', outputs: [] })
    await waitFor(() => store.get('a2')?.state === 'done')
  } finally {
    store.cancel('a2')
    await anatomy.close()
  }
})

test('cancelling an anatomy job tolerates an unreachable service', async () => {
  await cancelAnatomyJob('http://127.0.0.1:1', 'gone')
})

test('anatomy job submissions take an anatomy payload and reject mismatches', () => {
  const base = { id: 'j', workspaceId: 'w' }
  const good = payload('http://a')
  assertEquals(parseJobSubmitRequest({ ...base, lane: 'anatomy', payload: good }).payload, good)
  for (const bad of [
    { ...base, lane: 'anatomy', payload: { ...good, kind: 'media' } },
    { ...base, lane: 'anatomy', payload: { ...good, anatomyUrl: '' } },
    { ...base, lane: 'anatomy', payload: { ...good, op: '' } },
    { ...base, lane: 'anatomy', payload: { ...good, params: [] } },
    { ...base, lane: 'anatomy', payload: { ...good, inputs: [1] } },
    { ...base, lane: 'media', payload: good },
  ]) {
    let error: unknown = null
    try { parseJobSubmitRequest(bad) } catch (caught) { error = caught }
    assert(error instanceof Error, `expected ${JSON.stringify(bad).slice(0, 60)} to be rejected`)
  }
})
