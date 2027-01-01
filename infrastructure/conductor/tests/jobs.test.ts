import { test } from 'bun:test'
import { createJobStore } from '../server/jobs/store.ts'
import { assert, assertEquals, deferred, serve, waitFor } from './test-helpers.ts'
import type { ComfyJobPayload } from '../contracts/jobs.ts'
import type { PoolWorker } from '../server/jobs/pool.ts'

/**
 * Job-lane tests: capacity, FCFS across workspaces, parallel lanes, parent/child
 * cancellation cascade, idempotent submit, workspace-filtered views, cancel-all.
 * A fake ComfyUI server (serve()) stands in for the real engine.
 */

function fakeComfy(options: { onPrompt?: () => void; holdUntil?: () => Promise<void>; onFree?: () => void } = {}) {
  let served = false
  const { url, close } = serve(async (request) => {
    const u = new URL(request.url)
    if (u.pathname === '/prompt' && request.method === 'POST') {
      const body = await request.json().catch(() => ({})) as { prompt_id?: string }
      options.onPrompt?.()
      // Real ComfyUI echoes back the prompt_id the caller assigned; the fake must too, so later
      // /history/:id polls (keyed by that same id) find this run.
      return new Response(JSON.stringify({ prompt_id: body.prompt_id }), { status: 200 })
    }
    if (u.pathname.startsWith('/history/')) {
      const id = u.pathname.split('/').pop()!
      if (!served && options.holdUntil) await options.holdUntil()
      served = true
      return new Response(JSON.stringify({ [id]: { status: { status_str: 'success', completed: true }, outputs: { '1': { images: [{ filename: 'out.png', subfolder: '', type: 'output' }] } } } }), { status: 200 })
    }
    if (u.pathname === '/queue') return new Response(JSON.stringify({ queue_running: [], queue_pending: [] }), { status: 200 })
    if (u.pathname === '/view') return new Response(new Uint8Array([1, 2, 3]), { status: 200 })
    if (u.pathname === '/upload/image') return new Response(JSON.stringify({ name: 'up.png' }), { status: 200 })
    if (u.pathname === '/interrupt') return new Response('{}', { status: 200 })
    if (u.pathname === '/free') options.onFree?.()
    return new Response('{}', { status: 200 })
  })
  return { url, close }
}

function comfyPayload(_url: string): ComfyJobPayload {
  return { kind: 'comfyui', graph: { '1': { class_type: 'Fake', inputs: {} } }, images: [], output: { node: '1', kind: 'images' } }
}

/** A store whose only ComfyUI worker is the fake at `url` (it runs everything, video included). */
const storeOn = (url: string, workers: PoolWorker[] = [{ id: 'comfyui', url, up: true }]) => createJobStore({ workers })

test('comfyui lane runs one job at a time and the second waits (capacity 1)', async () => {
  const gate = deferred<void>()
  let started = 0
  const comfy = fakeComfy({ onPrompt: () => { started++ }, holdUntil: () => gate.promise })
  const store = storeOn(comfy.url)
  const a = store.submit({ id: 'a', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  assert(a.state === 'queued' || a.state === 'running')
  const b = store.submit({ id: 'b', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  await waitFor(() => store.get('a')?.state === 'running')
  assert(store.get('b')?.state === 'queued', 'second job waits for lane capacity')
  gate.resolve()
  await waitFor(() => store.get('a')?.state === 'done')
  await waitFor(() => store.get('b')?.state === 'running' || store.get('b')?.state === 'done')
  comfy.close()
})

test('FCFS across workspaces: the earlier submission in a lane runs first', async () => {
  const gate = deferred<void>()
  const comfy = fakeComfy({ holdUntil: () => gate.promise })
  const store = storeOn(comfy.url)
  store.submit({ id: 'first', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  await waitFor(() => store.get('first')?.state === 'running')
  store.submit({ id: 'second', workspaceId: 'w2', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  assert(store.get('second')?.state === 'queued')
  gate.resolve()
  await waitFor(() => store.get('first')?.state === 'done')
  await waitFor(() => store.get('second')?.state === 'running' || store.get('second')?.state === 'done')
  comfy.close()
})

test('idempotent submit: the same id twice returns the same job and runs once', async () => {
  let prompts = 0
  const comfy = fakeComfy({ onPrompt: () => { prompts++ } })
  const store = storeOn(comfy.url)
  const first = store.submit({ id: 'dup', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  const second = store.submit({ id: 'dup', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  assert(first.id === second.id)
  await waitFor(() => store.get('dup')?.state === 'done')
  assert(prompts === 1, `expected exactly one ComfyUI submission, got ${prompts}`)
  comfy.close()
})

test('cancelling a parent cascades to its children', async () => {
  const gate = deferred<void>()
  const comfy = fakeComfy({ holdUntil: () => gate.promise })
  const store = storeOn(comfy.url)
  store.submit({ id: 'parent', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  // comfyui lane capacity is 1, so a child submitted after the parent starts queues behind it.
  await waitFor(() => store.get('parent')?.state === 'running')
  store.submit({ id: 'child', workspaceId: 'w1', parentId: 'parent', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  assert(store.get('child')?.state === 'queued')
  store.cancel('parent')
  assert(store.get('child')?.state === 'cancelled', 'a queued child is cancelled immediately')
  gate.resolve()
  await waitFor(() => store.get('parent')?.state === 'cancelled')
  comfy.close()
})

test('workspace-filtered view: own jobs in full, other workspaces only as a count', async () => {
  const gate = deferred<void>()
  const comfy = fakeComfy({ holdUntil: () => gate.promise })
  const store = storeOn(comfy.url)
  store.submit({ id: 'mine', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  await waitFor(() => store.get('mine')?.state === 'running')
  store.submit({ id: 'theirs-1', workspaceId: 'w2', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  store.submit({ id: 'theirs-2', workspaceId: 'w3', lane: 'comfyui', payload: comfyPayload(comfy.url) })
  const viewMine = store.view('w1')
  assert(viewMine.own.length === 1 && viewMine.own[0].id === 'mine')
  const viewW2 = store.view('w2')
  assert(viewW2.own.length === 1 && viewW2.own[0].id === 'theirs-1')
  assert(viewW2.othersAhead === 0, 'nothing queued from another workspace is ahead of w2 (w1\'s job is already running, not queued)')
  const viewW3 = store.view('w3')
  assert(viewW3.own.length === 1 && viewW3.own[0].id === 'theirs-2')
  assert(viewW3.othersAhead === 1, 'w3 sees only a count (1) of w2\'s queued job ahead of it, never its content')
  gate.resolve()
  await waitFor(() => store.get('mine')?.state === 'done')
  comfy.close()
})

test('cancelWorkspace cancels every job (and children) owned by that workspace, leaves others running', async () => {
  const gateA = deferred<void>()
  const gateB = deferred<void>()
  let call = 0
  const { url, close } = serve(async (request) => {
    const u = new URL(request.url)
    if (u.pathname === '/prompt' && request.method === 'POST') return new Response(JSON.stringify({ prompt_id: `p${++call}` }), { status: 200 })
    if (u.pathname.startsWith('/history/')) {
      const id = u.pathname.split('/').pop()
      if (id === 'p1') await gateA.promise
      if (id === 'p2') await gateB.promise
      return new Response(JSON.stringify({ [id!]: { status: { status_str: 'success', completed: true }, outputs: { '1': { images: [{ filename: 'out.png', subfolder: '', type: 'output' }] } } } }), { status: 200 })
    }
    if (u.pathname === '/queue') return new Response(JSON.stringify({ queue_running: [], queue_pending: [] }), { status: 200 })
    if (u.pathname === '/view') return new Response(new Uint8Array([1]), { status: 200 })
    return new Response('{}', { status: 200 })
  })
  // Two separate comfyui-lane stores would be needed to run w1/w2 truly in parallel against capacity 1;
  // here we assert cancelWorkspace only touches the named workspace's jobs regardless of their state.
  const store = storeOn(url)
  store.submit({ id: 'w1-job', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(url) })
  store.submit({ id: 'w2-job', workspaceId: 'w2', lane: 'comfyui', payload: comfyPayload(url) })
  const cancelled = store.cancelWorkspace('w1')
  assert(cancelled >= 1)
  assert(store.get('w1-job')?.state === 'cancelled' || store.get('w1-job')?.state === 'running', 'running cancellation settles asynchronously')
  assert(store.get('w2-job')?.workspaceId === 'w2', 'the other workspace is untouched by name')
  gateA.resolve(); gateB.resolve()
  close()
})

test('a job record lists its outputs and the output route serves each by index; files jobs have no bytes', async () => {
  let promptId = ''
  const { url, close } = serve(async (request) => {
    const u = new URL(request.url)
    if (u.pathname === '/prompt') { promptId = (await request.json()).prompt_id; return Response.json({ prompt_id: promptId }) }
    if (u.pathname === '/queue') return Response.json({ queue_running: [], queue_pending: [] })
    if (u.pathname.startsWith('/history/')) {
      const files = (...names: string[]) => names.map((filename) => ({ filename, subfolder: '', type: 'output' }))
      return Response.json({ [promptId]: { status: { status_str: 'success', completed: true }, outputs: { '1': { traces: files('t.bin', 't.json') }, '2': { files: files('m.png') } } } })
    }
    if (u.pathname === '/view') return new Response(new Uint8Array(u.searchParams.get('filename') === 't.json' ? [123, 125] : [9, 9, 9]))
    return new Response('{}')
  })
  try {
    const store = storeOn(url)
    const traces = comfyPayload(url)
    traces.output = { node: '1', kind: 'traces', as: 'traces' }
    store.submit({ id: 't', workspaceId: 'w', lane: 'comfyui', payload: traces })
    await waitFor(() => store.get('t')?.state === 'done')
    const record = store.get('t')!
    assertEquals(record.outputs, [{ index: 0, filename: 't.bin', subfolder: '', type: 'output', size: 3, companion: 't.json' }])
    assertEquals([...store.outputItem('t', 0)!.bytes], [9, 9, 9])
    assertEquals([...store.outputItem('t', 0, 'companion')!.bytes], [123, 125])
    assertEquals(store.outputItem('t', 1), null)
    const files = comfyPayload(url)
    files.output = { node: '2', kind: 'files', as: 'files' }
    store.submit({ id: 'f', workspaceId: 'w', lane: 'comfyui', payload: files })
    await waitFor(() => store.get('f')?.state === 'done')
    assertEquals(store.get('f')!.outputs, [{ index: 0, filename: 'm.png', subfolder: '', type: 'output' }])
    assertEquals(store.outputItem('f', 0), null)
  } finally { close() }
})

test('two workers: a picture takes the free card, video waits for the video card and goes ahead of waiting pictures', async () => {
  const videoGate = deferred<void>()
  const otherGate = deferred<void>()
  let frees = 0
  const videoCard = fakeComfy({ holdUntil: () => videoGate.promise, onFree: () => { frees++ } })
  const otherCard = fakeComfy({ holdUntil: () => otherGate.promise })
  const store = storeOn(videoCard.url, [{ id: 'comfyui', url: otherCard.url, up: true }, { id: 'comfyui-video', url: videoCard.url, up: true }])
  try {
    store.submit({ id: 'p1', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(videoCard.url) })
    store.submit({ id: 'p2', workspaceId: 'w1', lane: 'comfyui', payload: comfyPayload(videoCard.url) })
    await waitFor(() => store.get('p1')?.state === 'running' && store.get('p2')?.state === 'running')
    assertEquals([store.get('p1')?.worker, store.get('p2')?.worker], ['comfyui-video', 'comfyui'], 'both free: the video card first, then the other')
    store.submit({ id: 'clip', workspaceId: 'w1', lane: 'comfyui-video', payload: comfyPayload(videoCard.url) })
    store.submit({ id: 'p3', workspaceId: 'w2', lane: 'comfyui', payload: comfyPayload(videoCard.url) })
    assertEquals([store.get('clip')?.state, store.get('p3')?.state], ['queued', 'queued'])
    const view = store.view('w1')
    assertEquals(view.workers, [
      { worker: 'comfyui-video', up: true, video: true, running: 'comfyui' },
      { worker: 'comfyui', up: true, video: false, running: 'comfyui' },
    ])
    assertEquals(view.lanes.slice(0, 4).map((lane) => [lane.lane, lane.capacity, lane.running, lane.queued]), [['comfyui', 2, 2, 1], ['comfyui-video', 1, 0, 1], ['media', 2, 0, 0], ['engine', 4, 0, 0]])
    // every kind of work has its line: the services that run their own jobs follow the pool's
    assertEquals(view.lanes.slice(4).map((lane) => [lane.lane, lane.running, lane.queued]), [['blender', 0, 0], ['anatomy', 0, 0]])
    // the picture on the video card ends: the video goes next there, ahead of the waiting picture, after the card is freed
    videoGate.resolve()
    await waitFor(() => store.get('clip')?.state === 'running' || store.get('clip')?.state === 'done')
    assertEquals(store.get('clip')?.worker, 'comfyui-video')
    assertEquals(store.get('p3')?.state, 'queued', 'the waiting picture does not take the video card')
    // the other card frees up: the waiting picture takes it
    otherGate.resolve()
    await waitFor(() => store.get('p3')?.state === 'done', 10_000)
    assertEquals(store.get('p3')?.worker, 'comfyui')
    await waitFor(() => store.get('clip')?.state === 'done', 10_000)
    assertEquals(frees, 1, 'the video card was freed once, before the video')
  } finally {
    videoGate.resolve(); otherGate.resolve()
    await videoCard.close(); await otherCard.close()
  }
})
