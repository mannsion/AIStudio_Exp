import { test } from 'bun:test'
import { followComfyJob, type ComfyJobRecord } from '../../src/server/comfy/client.ts'
import { publish, resetBusForTests } from '../../src/server/events/bus.ts'

/** Runs follow Conductor's job.state events: a record read at the start, on a terminal event, on resync, and at a slow recheck that catches a lost event. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function fakeConductor(initial: ComfyJobRecord['state']) {
  let state = initial
  let reads = 0
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: (request) => {
    const id = decodeURIComponent(new URL(request.url).pathname.split('/')[2] ?? '')
    reads++
    return Response.json({ id, workspaceId: 'w1', parentId: null, lane: 'comfyui', state, queuedAt: 0, startedAt: 0, finishedAt: null, progress: null, error: null, retryable: false, collected: false })
  } })
  process.env['AISTUDIO_CONDUCTOR_URL'] = `http://127.0.0.1:${server.port!}`
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = 'fixture-token'
  return { set: (next: ComfyJobRecord['state']) => { state = next }, reads: () => reads, close: () => server.stop(true) }
}

const tick = (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms))

test('a run follows job.state progress and reads the record once more when it ends', async () => {
  resetBusForTests()
  const conductor = fakeConductor('running')
  try {
    const progress: string[] = []
    const followed = followComfyJob('s:i', 'w1', new AbortController().signal, (update) => progress.push(update.stage))
    await tick()
    assert(conductor.reads() === 1, 'one read at the start')
    publish('workspace:w1', 'job.state', { jobId: 'other', state: 'running', progress: { stage: 'Other', value: 0, max: 0, queued: false } })
    publish('workspace:w1', 'job.state', { jobId: 's:i', state: 'running', progress: { stage: 'Sampling', value: 3, max: 40, queued: false } })
    await tick(100)
    assert(conductor.reads() === 1, 'progress events need no reads')
    assert(JSON.stringify(progress) === JSON.stringify(['Sampling']))
    conductor.set('done')
    publish('workspace:w1', 'job.state', { jobId: 's:i', state: 'done', progress: null })
    const record = await followed
    assert(record.state === 'done' && conductor.reads() === 2)
  } finally { await conductor.close() }
})

test('a run that ended while no event arrived is seen on resync, and abort stops following', async () => {
  resetBusForTests()
  const conductor = fakeConductor('running')
  try {
    const followed = followComfyJob('s:j', 'w1', new AbortController().signal)
    await tick()
    conductor.set('failed')
    publish('workspace:w1', 'resync', {})
    assert((await followed).state === 'failed')
    const controller = new AbortController()
    conductor.set('running')
    const aborted = followComfyJob('s:k', 'w1', controller.signal).then(() => 'resolved', () => 'rejected')
    await tick()
    controller.abort(new Error('stop'))
    assert(await aborted === 'rejected')
  } finally { await conductor.close() }
})

test('a run is handed the live preview frames of its own job and no other job\'s, without reading the record again', async () => {
  resetBusForTests()
  const conductor = fakeConductor('running')
  try {
    const frames: string[] = []
    const followed = followComfyJob('s:p', 'w1', new AbortController().signal, undefined, (frame) => frames.push(`${frame.mime} ${frame.at} ${frame.data}`))
    await tick()
    publish('workspace:w1', 'job.preview', { jobId: 'other', lane: 'comfyui', at: 1, mime: 'image/jpeg', data: 'AAAA' })
    publish('workspace:w1', 'job.preview', { jobId: 's:p', lane: 'comfyui', at: 2, mime: 'image/jpeg', data: 'BBBB' })
    publish('workspace:w1', 'job.preview', { jobId: 's:p', lane: 'comfyui', at: 3, mime: 'image/png', data: 'CCCC' })
    await tick(50)
    assert(JSON.stringify(frames) === JSON.stringify(['image/jpeg 2 BBBB', 'image/png 3 CCCC']), JSON.stringify(frames))
    assert(conductor.reads() === 1, 'frames need no reads')
    conductor.set('done')
    publish('workspace:w1', 'job.state', { jobId: 's:p', state: 'done', progress: null })
    assert((await followed).state === 'done')
  } finally { await conductor.close() }
})

test('a run whose terminal event never arrived is seen at the next recheck', async () => {
  resetBusForTests()
  const conductor = fakeConductor('running')
  try {
    const followed = followComfyJob('s:lost', 'w1', new AbortController().signal, undefined, undefined, 40)
    await tick()
    conductor.set('done')
    const record = await followed
    assert(record.state === 'done', 'the recheck read the finished record with no event')
    const reads = conductor.reads()
    await tick(120)
    assert(conductor.reads() === reads, 'nothing is read once the run is settled')
  } finally { await conductor.close() }
})
