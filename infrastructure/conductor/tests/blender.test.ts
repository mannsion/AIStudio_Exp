import { test } from 'bun:test'
import { BlenderRejectedError, executeBlenderJob } from '../server/jobs/blender.ts'
import type { BlenderJobPayload, BlenderSetSpec, BlenderShotSpec } from '../../blender/contracts/api.ts'
import { serve } from './test-helpers.ts'

/** The Blender lane's executor against a fake set service: submit the tool the payload names, poll, fetch named files, cancel and reject. */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const spec: BlenderSetSpec = {
  width: 512, height: 293, nearM: 0.5, farM: 150, floor: { widthM: 200, depthM: 200 },
  camera: { position: [0, 1.7, -10], target: [0, 2, 0], lensMm: 35, sensorMm: 36 },
  boxes: [], render: { depth: true, clay: false, lineart: false, samples: 1 },
}
const payload = (url: string): BlenderJobPayload => ({ kind: 'blender', blenderUrl: url, spec })
const shot: BlenderShotSpec = {
  width: 320, height: 180, fps: 24, frames: 16, nearM: 0.5, farM: 30, floor: { widthM: 200, depthM: 200 },
  camera: { sensorMm: 36, keys: [{ frame: 0, position: [0, 1.6, -6], target: [0, 1.2, 0], lensMm: 35 }] },
  pieces: [], people: [], render: { depthVideo: true, clayVideo: false, stills: [], lineartStills: false, samples: 1, crf: 18, videoScale: 1 },
}

test('a Blender set job submits, follows and returns its named files', async () => {
  let polls = 0
  let cancelled = false
  let tool = ''
  const server = serve(async (request) => {
    const url = new URL(request.url)
    if (request.method === 'POST' && url.pathname === '/jobs') {
      tool = (await request.json() as { tool: string }).tool
      return Response.json({ id: 'b1', state: 'queued', progress: 0, message: 'Queued' }, { status: 202 })
    }
    if (url.pathname === '/jobs/b1') {
      polls++
      return Response.json({ id: 'b1', state: 'succeeded', progress: 1, message: 'Complete', result: { files: [{ name: 'jobs/b1/depth.png', mime: 'image/png', size: 3 }, { name: 'jobs/b1/camera.json', mime: 'application/json', size: 2 }] } })
    }
    if (url.pathname === '/jobs/b1/files/jobs/b1/depth.png') return new Response(new Uint8Array([1, 2, 3]), { headers: { 'content-type': 'image/png' } })
    if (url.pathname === '/jobs/b1/files/jobs/b1/camera.json') return new Response('{}', { headers: { 'content-type': 'application/json' } })
    if (url.pathname === '/jobs/b1/cancel') { cancelled = true; return Response.json({}) }
    return new Response('missing', { status: 404 })
  })
  try {
    const progress: string[] = []
    const result = await executeBlenderJob({ payload: payload(server.url), signal: new AbortController().signal, onProgress: (p) => progress.push(p.stage) })
    assert(tool === 'render_set', 'a payload that names no tool renders the set')
    assert(result.outputs?.length === 2, 'both files')
    assert(result.outputs![0]!.file.filename === 'depth.png' && result.outputs![0]!.mime === 'image/png', 'the depth plate')
    assert([...result.outputs![0]!.bytes].join(',') === '1,2,3', 'the bytes are fetched')
    assert(result.outputs![1]!.file.filename === 'camera.json', 'the camera facts')
    assert(polls >= 1 && progress.length >= 0, 'the job was followed')
    assert(!cancelled, 'nothing was cancelled')
  } finally { await server.close() }
})

test('a Blender shot job submits its own tool and returns its video with the mime the service listed', async () => {
  let submitted: { tool?: string; arguments?: { spec?: unknown } } = {}
  const server = serve(async (request) => {
    const url = new URL(request.url)
    if (request.method === 'POST' && url.pathname === '/jobs') {
      submitted = await request.json()
      return Response.json({ id: 's1', state: 'queued', progress: 0, message: 'Queued' }, { status: 202 })
    }
    if (url.pathname === '/jobs/s1') return Response.json({ id: 's1', state: 'succeeded', progress: 1, message: 'Complete', result: { files: [{ name: 'jobs/s1/depth.mp4', mime: 'video/mp4', size: 4 }, { name: 'jobs/s1/camera.json', mime: 'application/json', size: 2 }] } })
    if (url.pathname === '/jobs/s1/files/jobs/s1/depth.mp4') return new Response(new Uint8Array([0, 0, 0, 24]), { headers: { 'content-type': 'video/mp4' } })
    if (url.pathname === '/jobs/s1/files/jobs/s1/camera.json') return new Response('{}', { headers: { 'content-type': 'application/json' } })
    return new Response('missing', { status: 404 })
  })
  try {
    const result = await executeBlenderJob({ payload: { kind: 'blender', blenderUrl: server.url, tool: 'render_shot', spec: shot }, signal: new AbortController().signal })
    assert(submitted.tool === 'render_shot', 'the shot tool is submitted')
    assert(JSON.stringify(submitted.arguments?.spec) === JSON.stringify(shot), 'the spec goes as it is')
    assert(result.outputs?.length === 2, 'both files')
    assert(result.outputs![0]!.file.filename === 'depth.mp4' && result.outputs![0]!.mime === 'video/mp4', 'the depth video with its mime')
    assert(result.outputs![0]!.bytes.length === 4, 'the video bytes are fetched')
    assert(result.outputs![1]!.file.filename === 'camera.json', 'the camera facts')
  } finally { await server.close() }
})

test('a refused set is a rejection, not a retryable transport fault', async () => {
  const server = serve(() => Response.json({ error: { message: 'The scene has no camera.' } }, { status: 422 }))
  try {
    let error: unknown = null
    try { await executeBlenderJob({ payload: payload(server.url), signal: new AbortController().signal }) } catch (caught) { error = caught }
    assert(error instanceof BlenderRejectedError, 'a refusal is rejected')
  } finally { await server.close() }
})

test('cancelling an accepted set reaches the service job', async () => {
  let resolveJob: (() => void) | null = null
  const held = new Promise<void>((resolve) => { resolveJob = resolve })
  let cancelled = false
  const server = serve(async (request) => {
    const url = new URL(request.url)
    if (request.method === 'POST' && url.pathname === '/jobs') return Response.json({ id: 'b2', state: 'queued', progress: 0, message: 'Queued' }, { status: 202 })
    if (url.pathname === '/jobs/b2') { await held; return Response.json({ id: 'b2', state: 'succeeded', progress: 1, message: 'Complete', result: { files: [] } }) }
    if (url.pathname === '/jobs/b2/cancel') { cancelled = true; resolveJob?.(); return Response.json({}) }
    return new Response('missing', { status: 404 })
  })
  try {
    const controller = new AbortController()
    const run = executeBlenderJob({ payload: payload(server.url), signal: controller.signal })
    setTimeout(() => controller.abort(new Error('Stopped')), 50)
    let aborted = false
    try { await run } catch { aborted = true }
    await new Promise((resolve) => setTimeout(resolve, 100))
    assert(aborted && cancelled, 'the service was told to cancel')
  } finally { await server.close() }
})

test('a Blender tool job whose result lists string file names fetches them and infers their mimes', async () => {
  const server = serve((request) => {
    const url = new URL(request.url)
    if (request.method === 'POST' && url.pathname === '/jobs') return Response.json({ id: 'b3', state: 'queued', progress: 0, message: 'Queued' }, { status: 202 })
    if (url.pathname === '/jobs/b3') return Response.json({ id: 'b3', state: 'succeeded', progress: 1, message: 'Complete', result: { files: ['normal_1001.png', 'jobs/b3/human.blend'], displacementScaleMm: 2.4 } })
    if (url.pathname === '/jobs/b3/files/normal_1001.png') return new Response(new Uint8Array([9, 8, 7]), { headers: { 'content-type': 'image/png' } })
    if (url.pathname === '/jobs/b3/files/jobs/b3/human.blend') return new Response(new Uint8Array([1, 2]), { headers: { 'content-type': 'application/x-blender' } })
    return new Response('missing', { status: 404 })
  })
  try {
    const result = await executeBlenderJob({ payload: { kind: 'blender', blenderUrl: server.url, tool: 'bake_body_maps', arguments: { spec: {} } }, signal: new AbortController().signal })
    assert(result.outputs?.length === 3, 'two files plus result.json')
    assert(result.outputs![0]!.file.filename === 'normal_1001.png' && result.outputs![0]!.mime === 'image/png' && result.outputs![0]!.file.size === 3, 'bare png name')
    assert(result.outputs![1]!.file.filename === 'human.blend' && result.outputs![1]!.mime === 'application/x-blender' && result.outputs![1]!.file.size === 2, 'job-prefixed blend name')
    assert(result.outputs![2]!.file.filename === 'result.json', 'result.json appended')
  } finally { await server.close() }
})
