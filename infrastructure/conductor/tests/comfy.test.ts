import { test } from 'bun:test'
import { executeComfyJob } from '../server/jobs/comfy.ts'
import { assert, assertEquals, rejects, serve, waitFor } from './test-helpers.ts'

const fast = { disconnectedPollMs: 5, unseenRetryMs: 5, reconnectMs: 60_000, unseenMs: 100 }
const payload = (_url: string) => ({ kind: 'comfyui' as const, graph: { '1': { class_type: 'SaveImage', inputs: {} } }, images: [], output: { node: '1', kind: 'images' } })

test('an unacknowledged submission ComfyUI never queued fails instead of waiting forever', async () => {
  const comfy = serve((request) => {
    const path = new URL(request.url).pathname
    if (path === '/prompt') return new Response('', { status: 502 })
    if (path === '/queue') return Response.json({ queue_running: [], queue_pending: [] })
    if (path.startsWith('/history/')) return Response.json({})
    return new Response('', { status: 404 })
  })
  try {
    await rejects(() => executeComfyJob({ payload: payload(comfy.url), baseUrl: comfy.url, signal: new AbortController().signal, timing: fast }), 'ComfyUI never received the workflow')
  } finally { await comfy.close() }
})

test('an unacknowledged submission that ComfyUI did queue is followed to its output', async () => {
  let promptId = ''
  const comfy = serve(async (request) => {
    const url = new URL(request.url)
    if (url.pathname === '/prompt') { promptId = (await request.json()).prompt_id; return new Response('', { status: 502 }) }
    if (url.pathname === '/queue') return Response.json({ queue_running: [], queue_pending: [] })
    if (url.pathname.startsWith('/history/')) return Response.json({ [promptId]: { status: { status_str: 'success', completed: true }, outputs: { '1': { images: [{ filename: 'a.png', subfolder: '', type: 'output' }] } } } })
    if (url.pathname === '/view') return new Response(new Uint8Array([1, 2, 3]))
    return new Response('', { status: 404 })
  })
  try {
    const outcome = await executeComfyJob({ payload: payload(comfy.url), baseUrl: comfy.url, signal: new AbortController().signal, timing: fast })
    assertEquals([...outcome.bytes], [1, 2, 3])
  } finally { await comfy.close() }
})

test('a connected prompt follows its websocket: history is read when the socket opens and when it reports the end, never polled', async () => {
  let promptId = ''
  let finished = false
  let historyReads = 0
  let socket: Bun.ServerWebSocket<unknown> | null = null
  const opened = Promise.withResolvers<void>()
  const comfy = serve(async (request, server) => {
    const url = new URL(request.url)
    if (url.pathname === '/ws') {
      if (server.upgrade(request)) return undefined
      return new Response('upgrade failed', { status: 400 })
    }
    if (url.pathname === '/prompt') { promptId = (await request.json()).prompt_id; return Response.json({ prompt_id: promptId }) }
    if (url.pathname === '/queue') return Response.json({ queue_running: finished ? [] : [[0, promptId]], queue_pending: [] })
    if (url.pathname.startsWith('/history/')) {
      historyReads++
      return Response.json(finished ? { [promptId]: { status: { status_str: 'success', completed: true }, outputs: { '1': { images: [{ filename: 'a.png', subfolder: '', type: 'output' }] } } } } : {})
    }
    if (url.pathname === '/view') return new Response(new Uint8Array([4, 5]))
    return new Response('', { status: 404 })
  }, {
    open(ws) { socket = ws; opened.resolve() },
    message() {},
  })
  try {
    const job = executeComfyJob({ payload: payload(comfy.url), baseUrl: comfy.url, signal: new AbortController().signal, timing: { disconnectedPollMs: 5, reconnectMs: 60_000 } })
    await opened.promise
    await new Promise((resolve) => setTimeout(resolve, 100))
    const whileRunning = historyReads
    assert(whileRunning <= 2, `history was polled ${whileRunning} times while the socket was open`)
    finished = true
    socket!.send(JSON.stringify({ type: 'executing', data: { node: null, prompt_id: promptId } }))
    const outcome = await job
    assertEquals([...outcome.bytes], [4, 5])
    assert(historyReads <= whileRunning + 2)
  } finally {
    try { socket?.close() } catch { /* closed */ }
    await comfy.close()
  }
})

function finishedComfy(outputs: Record<string, unknown>, onView?: (name: string) => void) {
  let promptId = ''
  return serve(async (request) => {
    const url = new URL(request.url)
    if (url.pathname === '/prompt') { promptId = (await request.json()).prompt_id; return Response.json({ prompt_id: promptId }) }
    if (url.pathname === '/queue') return Response.json({ queue_running: [], queue_pending: [] })
    if (url.pathname.startsWith('/history/')) return Response.json({ [promptId]: { status: { status_str: 'success', completed: true }, outputs } })
    if (url.pathname === '/view') {
      const name = url.searchParams.get('filename') ?? ''
      onView?.(name)
      return new Response(new Uint8Array(name.endsWith('.json') ? [123, 125] : name.startsWith('big.') ? new Array(64).fill(1) : [name.length]))
    }
    return new Response('', { status: 404 })
  })
}
const listing = (...names: string[]) => names.map((filename) => ({ filename, subfolder: 'forge', type: 'output' }))
const run = (url: string, output: Record<string, unknown>) =>
  executeComfyJob({ payload: { ...payload(url), output: { node: '1', kind: 'images', ...output } }, baseUrl: url, signal: new AbortController().signal, timing: fast })

test('several images of one node come back as a list when the job declares many', async () => {
  const comfy = finishedComfy({ '1': { images: listing('m1.png', 'm22.png') }, '2': { images: listing('m333.png') } })
  try {
    const outcome = await run(comfy.url, { many: true, nodes: ['2'] })
    assertEquals(outcome.outputs.map((item) => item.file.filename), ['m1.png', 'm22.png', 'm333.png'])
    assertEquals(outcome.outputs.map((item) => item.mime), ['image/png', 'image/png', 'image/png'])
    assertEquals([...outcome.bytes], [...outcome.outputs[0].bytes])
  } finally { await comfy.close() }
})

test('the single-image rule still rejects several images without many', async () => {
  const comfy = finishedComfy({ '1': { images: listing('a.png', 'b.png') } })
  try { await rejects(() => run(comfy.url, {}), 'exactly one image') } finally { await comfy.close() }
})

test('traces are fetched as binary with their companion JSON, under the size cap', async () => {
  const comfy = finishedComfy({ '1': { traces: listing('t.bin', 't.json') } })
  try {
    const outcome = await run(comfy.url, { as: 'traces', kind: 'traces' })
    assertEquals(outcome.outputs.length, 1)
    assertEquals(outcome.outputs[0].file.filename, 't.bin')
    assertEquals(outcome.outputs[0].mime, 'application/octet-stream')
    assertEquals(outcome.outputs[0].companion?.filename, 't.json')
    assertEquals([...outcome.outputs[0].companion!.bytes], [123, 125])
  } finally { await comfy.close() }
  const big = finishedComfy({ '1': { traces: listing('big.bin') } })
  try { await rejects(() => run(big.url, { as: 'traces', kind: 'traces', maxBytes: 16 }), 'byte limit') } finally { await big.close() }
})

test('files return descriptors only and never fetch the bytes', async () => {
  const viewed: string[] = []
  const comfy = finishedComfy({ '1': { files: listing('mask0.png', 'mask1.png') } }, (name) => viewed.push(name))
  try {
    const outcome = await run(comfy.url, { as: 'files', kind: 'files' })
    assertEquals(outcome.outputs.map((item) => ({ filename: item.file.filename, subfolder: item.file.subfolder, type: item.file.type })), [
      { filename: 'mask0.png', subfolder: 'forge', type: 'output' }, { filename: 'mask1.png', subfolder: 'forge', type: 'output' },
    ])
    assertEquals(outcome.bytes.length, 0)
    assertEquals(viewed, [])
  } finally { await comfy.close() }
})

test('videos are fetched as binary under their history key, one file unless many, with the mime from the extension', async () => {
  const viewed: string[] = []
  const comfy = finishedComfy({ '1': { images: listing('clip.mp4') }, '2': { gifs: listing('a.webm', 'b.gif') } }, (name) => viewed.push(name))
  try {
    const one = await run(comfy.url, { as: 'videos', kind: 'images' })
    assertEquals(one.outputs.map((item) => [item.file.filename, item.file.size, item.mime]), [['clip.mp4', 1, 'video/mp4']])
    assertEquals(one.bytes.length, 1)
    const several = await run(comfy.url, { as: 'videos', kind: 'gifs', node: '2', many: true })
    assertEquals(several.outputs.map((item) => item.mime), ['video/webm', 'image/gif'])
    await rejects(() => run(comfy.url, { as: 'videos', kind: 'gifs', node: '2' }), 'exactly one video')
    await rejects(() => run(comfy.url, { as: 'videos', kind: 'frames' }), 'no videos')
  } finally { await comfy.close() }
})

test('videos obey the byte cap: a declared length past it is refused before reading, and a total past it fails', async () => {
  const big = finishedComfy({ '1': { images: listing('big.mp4') } })
  try { await rejects(() => run(big.url, { as: 'videos', kind: 'images', maxBytes: 16 }), 'byte limit') } finally { await big.close() }
  const many = finishedComfy({ '1': { images: listing('a.mp4', 'b.mp4') } })
  try { await rejects(() => run(many.url, { as: 'videos', kind: 'images', many: true, maxBytes: 1 }), 'byte limit') } finally { await many.close() }
})

/** A ComfyUI that takes one prompt and opens its websocket for the job. `finish()` ends the prompt the way ComfyUI does on its socket. */
function liveComfy() {
  let promptId = ''
  let finished = false
  let server: Bun.ServerWebSocket<unknown> | null = null
  const socket = Promise.withResolvers<Bun.ServerWebSocket<unknown>>()
  const submitted = Promise.withResolvers<void>()
  const comfy = serve(async (request, srv) => {
    const url = new URL(request.url)
    if (url.pathname === '/ws') {
      if (srv.upgrade(request)) return undefined
      return new Response('upgrade failed', { status: 400 })
    }
    if (url.pathname === '/prompt') { promptId = (await request.json()).prompt_id; submitted.resolve(); return Response.json({ prompt_id: promptId }) }
    if (url.pathname === '/queue') return Response.json({ queue_running: finished ? [] : [[0, promptId]], queue_pending: [] })
    if (url.pathname.startsWith('/history/')) return Response.json(finished ? { [promptId]: { status: { status_str: 'success', completed: true }, outputs: { '1': { images: [{ filename: 'a.png', subfolder: '', type: 'output' }] } } } } : {})
    if (url.pathname === '/view') return new Response(new Uint8Array([4, 5]))
    return new Response('', { status: 404 })
  }, {
    open(ws) { server = ws; socket.resolve(ws) },
    message() {},
  })
  return {
    comfy,
    /** The job's websocket, once its prompt is in. */
    async open() {
      await submitted.promise
      return await socket.promise
    },
    async close() {
      try { server?.close() } catch { /* already closed */ }
      await comfy.close()
    },
    async finish() {
      finished = true
      ;(await socket.promise).send(JSON.stringify({ type: 'executing', data: { node: null, prompt_id: promptId } }))
    },
  }
}

test('a JPEG preview frame reaches onPreview as base64; a binary event that is not an image is ignored', async () => {
  const live = liveComfy()
  const previews: { at: number; mime: string; data: string }[] = []
  try {
    const job = executeComfyJob({ payload: payload(live.comfy.url), baseUrl: live.comfy.url, signal: new AbortController().signal, timing: { disconnectedPollMs: 5, reconnectMs: 60_000 }, onPreview: (frame) => previews.push(frame) })
    const ws = await live.open()
    // Event 1 with image type 1 (JPEG), then the bytes. Event 3 is text, not an image, so it must not reach onPreview.
    ws.send(new Uint8Array([0, 0, 0, 1, 0, 0, 0, 1, 0xff, 0xd8, 0xff, 0xe0, 1, 2, 3]))
    ws.send(new Uint8Array([0, 0, 0, 3, 0, 0, 0, 2, 0x68, 0x69]))
    await live.finish()
    await job
    assertEquals(previews.map((frame) => [frame.mime, frame.data]), [['image/jpeg', '/9j/4AECAw==']])
    assert(typeof previews[0].at === 'number', 'a preview carries its arrival time')
  } finally { await live.close() }
})

test('live previews are thinned: the first goes out at once, then the newest frame of each window, and the last one is never dropped', async () => {
  const live = liveComfy()
  const previews: { data: string }[] = []
  const picture = (last: number) => btoa(String.fromCharCode(0xff, 0xd8, last))
  try {
    const job = executeComfyJob({ payload: payload(live.comfy.url), baseUrl: live.comfy.url, signal: new AbortController().signal, timing: { disconnectedPollMs: 5, reconnectMs: 60_000 }, onPreview: (frame) => previews.push(frame) })
    const ws = await live.open()
    const jpegFrame = (last: number) => new Uint8Array([0, 0, 0, 1, 0, 0, 0, 1, 0xff, 0xd8, last])
    // Three frames inside one window: the first goes out at once, the second is replaced by the third, which goes out when the window ends.
    ws.send(jpegFrame(1))
    ws.send(jpegFrame(2))
    ws.send(jpegFrame(3))
    await waitFor(() => previews.length === 1)
    assertEquals(previews.map((frame) => frame.data), [picture(1)])
    await waitFor(() => previews.length === 2)
    assertEquals(previews.map((frame) => frame.data), [picture(1), picture(3)])
    await live.finish()
    await job
    assertEquals(previews.length, 2)
  } finally { await live.close() }
})
