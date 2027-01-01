import { test } from 'bun:test'
import { parseJobSubmitRequest, type MediaJobPayload } from '../contracts/jobs.ts'
import type { MediaJobSpec, MediaJobStatus } from '../../media/contracts/api.ts'
import { cancelMediaJob, executeMediaJob, MediaRejectedError } from '../server/jobs/media.ts'
import { createJobStore } from '../server/jobs/store.ts'
import { assert, assertEquals, rejects, serve, waitFor } from './test-helpers.ts'

/**
 * Media lane tests against a fake in-process media service (the real contract is infrastructure/media/contracts/api.ts):
 * submission under the job id, SSE progress with a polling fallback, outputs as descriptors, failures carrying the
 * service's own error, cancel, lane capacity, and request validation for the three lanes.
 */

const fast = { pollMs: 5 }
const encoder = new TextEncoder()
const terminal = (state: string) => ['done', 'failed', 'cancelled'].includes(state)

function status(id: string, spec: MediaJobSpec, patch: Partial<MediaJobStatus> = {}): MediaJobStatus {
  return { id, state: 'running', op: spec.op, progress: null, outputs: [], startedAt: 1, finishedAt: null, ...patch }
}

function fakeMedia(options: { sse?: boolean; onSubmit?: (request: { id: string; spec: MediaJobSpec }) => Partial<MediaJobStatus> | void } = {}) {
  const sse = options.sse ?? true
  const jobs = new Map<string, MediaJobStatus>()
  const streams = new Map<string, Set<ReadableStreamDefaultController<Uint8Array>>>()
  const submitted: { id: string; spec: MediaJobSpec }[] = []
  const cancels: string[] = []
  const push = (next: MediaJobStatus) => {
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
      const body = await request.json() as { id: string; spec: MediaJobSpec }
      if (jobs.has(body.id)) return Response.json(jobs.get(body.id))
      submitted.push(body)
      if ((body.spec as { op: string }).op === 'bogus') return Response.json({ error: 'Unknown operation "bogus".' }, { status: 400 })
      const created = status(body.id, body.spec, { state: 'queued', ...options.onSubmit?.(body) })
      jobs.set(body.id, created)
      return Response.json(created)
    }
    const id = parts[1]
    if (request.method === 'POST' && parts[2] === 'cancel') {
      cancels.push(id)
      const current = jobs.get(id)
      if (current && !terminal(current.state)) push({ ...current, state: 'cancelled', finishedAt: 2 })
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

const assemble: MediaJobSpec = { op: 'assemble', clips: [{ input: 'a.mp4' }], fps: 24, size: { width: 1280, height: 720 }, codec: 'h264', quality: 'proxy', output: 'film.mp4' }
const payload = (mediaUrl: string, spec: MediaJobSpec = assemble, label?: string): MediaJobPayload => ({ kind: 'media', mediaUrl, spec, ...label && { label } })
const signal = () => new AbortController().signal

test('a media job is submitted under its own id, follows SSE progress and returns its outputs as descriptors', async () => {
  const media = fakeMedia()
  const progress: { stage: string; value: number; max: number; queued: boolean }[] = []
  try {
    const run = executeMediaJob({ jobId: 'job-1', payload: payload(media.url), signal: signal(), onProgress: (item) => progress.push(item), timing: fast })
    await waitFor(() => media.streaming('job-1'))
    assertEquals(media.submitted, [{ id: 'job-1', spec: assemble }])
    media.push(status('job-1', assemble, { progress: { frame: 12, totalFrames: 48, outTimeMs: 500, speed: 2 } }))
    media.push(status('job-1', assemble, { state: 'done', progress: { frame: 48, totalFrames: 48, outTimeMs: 2000, speed: 2 }, outputs: [{ name: 'film.mp4', size: 4096, mime: 'video/mp4' }], finishedAt: 3 }))
    const outcome = await run
    assertEquals(outcome.bytes.length, 0)
    assertEquals(outcome.outputs!.map((item) => ({ ...item.file, mime: item.mime, bytes: item.bytes.length })), [{ filename: 'film.mp4', subfolder: '', type: 'media', size: 4096, mime: 'video/mp4', bytes: 0 }])
    assertEquals(progress[0], { stage: 'Queued', value: 0, max: 0, queued: true })
    assert(progress.some((item) => item.stage === 'Assembling video' && item.value === 12 && item.max === 48 && !item.queued), 'frames map to value and max, the stage names the op')
  } finally { await media.close() }
})

test('a job label replaces the op text in progress, and a probe job returns its result', async () => {
  const probe: MediaJobSpec = { op: 'probe', input: 'a.mp4' }
  const result = { durationMs: 1000, video: null, audio: null, sizeBytes: 10, format: 'mp4' }
  const media = fakeMedia({ onSubmit: ({ id }) => ({ state: 'done', probe: result, finishedAt: 2, id }) })
  try {
    const outcome = await executeMediaJob({ jobId: 'p', payload: payload(media.url, probe), signal: signal(), timing: fast })
    assertEquals(outcome.probe, result)
    assertEquals(outcome.outputs, [])
  } finally { await media.close() }
  const running = fakeMedia({ onSubmit: () => ({ state: 'running', progress: { frame: 1, totalFrames: null, outTimeMs: 0, speed: null } }) })
  const seen: string[] = []
  try {
    const run = executeMediaJob({ jobId: 'l', payload: payload(running.url, assemble, 'Assembling the film'), signal: signal(), onProgress: (item) => seen.push(`${item.stage}:${item.max}`), timing: fast })
    await waitFor(() => running.streaming('l'))
    running.push(status('l', assemble, { state: 'done' }))
    await run
    assertEquals(seen[0], 'Assembling the film:0')
  } finally { await running.close() }
})

test('without an event stream the job is followed by polling', async () => {
  const media = fakeMedia({ sse: false })
  const stages: number[] = []
  try {
    const run = executeMediaJob({ jobId: 'poll', payload: payload(media.url), signal: signal(), onProgress: (item) => stages.push(item.value), timing: fast })
    await waitFor(() => media.jobs.has('poll'))
    media.push(status('poll', assemble, { progress: { frame: 3, totalFrames: 9, outTimeMs: 0, speed: null } }))
    await waitFor(() => stages.includes(3))
    media.push(status('poll', assemble, { state: 'done', outputs: [{ name: 'o.mp4', size: 1, mime: 'video/mp4' }] }))
    assertEquals((await run).outputs!.length, 1)
  } finally { await media.close() }
})

test('a failed media job throws the service\'s own error text and is not retryable; a refused spec is rejected the same way', async () => {
  const media = fakeMedia()
  try {
    const run = executeMediaJob({ jobId: 'bad', payload: payload(media.url), signal: signal(), timing: fast })
    await waitFor(() => media.streaming('bad'))
    media.push(status('bad', assemble, { state: 'failed', error: 'Invalid data found when processing input\nlast stderr line', finishedAt: 2 }))
    const error = await rejects(() => run) as Error
    assertEquals(error.message, 'Invalid data found when processing input\nlast stderr line')
    assert(error instanceof MediaRejectedError)
    const refused = await rejects(() => executeMediaJob({ jobId: 'x', payload: payload(media.url, { op: 'bogus' } as unknown as MediaJobSpec), signal: signal(), timing: fast })) as Error
    assertEquals(refused.message, 'Unknown operation "bogus".')
    assert(refused instanceof MediaRejectedError)
  } finally { await media.close() }
})

test('a media job in the store: descriptors, no bytes, cancel reaches the service, a failure keeps the service text, capacity is two', async () => {
  const media = fakeMedia()
  const store = createJobStore()
  try {
    for (const id of ['a', 'b', 'c']) store.submit({ id, workspaceId: 'w', lane: 'media', payload: payload(media.url) })
    await waitFor(() => media.streaming('a') && media.streaming('b'))
    assertEquals([store.get('a')!.state, store.get('b')!.state, store.get('c')!.state], ['running', 'running', 'queued'])
    assertEquals(store.view('w').lanes.find((lane) => lane.lane === 'media')?.capacity, 2)

    media.push(status('a', assemble, { state: 'done', outputs: [{ name: 'film.mp4', size: 99, mime: 'video/mp4' }], finishedAt: 5 }))
    await waitFor(() => store.get('a')?.state === 'done')
    assertEquals(store.get('a')!.outputs, [{ index: 0, filename: 'film.mp4', subfolder: '', type: 'media', size: 99 }])
    assertEquals(store.outputItem('a', 0), null, 'a media output has no bytes in Conductor: the app downloads it from the media service')
    await waitFor(() => media.streaming('c'))

    store.cancel('b')
    await waitFor(() => store.get('b')?.state === 'cancelled')
    assertEquals(media.cancels, ['b'])

    media.push(status('c', assemble, { state: 'failed', error: 'Encoder not found' }))
    await waitFor(() => store.get('c')?.state === 'failed')
    assertEquals(store.get('c')!.error, 'Encoder not found')
    assertEquals(store.get('c')!.retryable, false)
  } finally { await media.close() }
})

test('cancelling a media job tolerates an unreachable service', async () => {
  await cancelMediaJob('http://127.0.0.1:1', 'gone')
})

test('job submissions accept the four lanes with their payloads and reject mismatches', () => {
  const comfy = { kind: 'comfyui', graph: { '1': {} }, images: [], output: { node: '1', kind: 'images', as: 'videos' } }
  const base = { id: 'j', workspaceId: 'w' }
  for (const lane of ['comfyui', 'comfyui-video']) {
    const parsed = parseJobSubmitRequest({ ...base, lane, payload: comfy })
    assertEquals(parsed.lane, lane)
    assertEquals((parsed.payload as { output: { as?: string } }).output.as, 'videos')
  }
  const media = { kind: 'media', mediaUrl: 'http://m', spec: assemble, label: 'Assembling' }
  assertEquals(parseJobSubmitRequest({ ...base, lane: 'media', payload: media }).payload, media)
  const blender = {
    kind: 'blender', blenderUrl: 'http://b',
    spec: {
      width: 768, height: 439, nearM: 0.5, farM: 150, floor: { widthM: 200, depthM: 200 },
      camera: { position: [0, 1.7, -10], target: [0, 2, 0], lensMm: 35, sensorMm: 36 },
      boxes: [], render: { depth: true, clay: true, lineart: true, samples: 4 },
    },
  }
  assertEquals(parseJobSubmitRequest({ ...base, lane: 'blender', payload: blender }).payload, blender)
  for (const bad of [
    { ...base, lane: 'blender', payload: comfy },
    { ...base, lane: 'media', payload: comfy },
    { ...base, lane: 'comfyui', payload: media },
    { ...base, lane: 'media', payload: { ...media, mediaUrl: '' } },
    { ...base, lane: 'media', payload: { ...media, spec: {} } },
    { ...base, lane: 'media', payload: { ...media, spec: 'probe' } },
    { ...base, lane: 'comfyui', payload: { ...comfy, output: { ...comfy.output, as: 'audio' } } },
  ]) {
    let error: unknown = null
    try { parseJobSubmitRequest(bad) } catch (caught) { error = caught }
    assert(error instanceof Error, `expected ${JSON.stringify(bad).slice(0, 60)} to be rejected`)
  }
})
