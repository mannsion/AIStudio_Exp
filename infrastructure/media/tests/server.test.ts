import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { MediaJobStatus } from '../contracts/api.ts'
import { parseAnalysis } from '../lib/ffmpeg/sound.ts'
import { parseRange } from '../server/handler.ts'
import { createMediaServer } from '../server/main.ts'
import { SCENES_LOG } from './analysis-samples.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const fake = new URL('./fake-ffmpeg.ts', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')

async function withServer(fn: (base: string, scratch: string) => Promise<void>, parallel = 2, fontFile: string | null = null) {
  const scratch = await mkdtemp(join(tmpdir(), 'media-test-'))
  const tool = (name: string) => [process.execPath, 'run', fake, name]
  const { server, manager: _ } = createMediaServer({
    port: 0,
    bind: '127.0.0.1',
    scratchDir: scratch,
    parallel,
    ffmpeg: tool('ffmpeg'),
    ffprobe: tool('ffprobe'),
    fontFile,
    retentionMs: 60000,
  }, { graceMs: 500 })
  const base = `http://127.0.0.1:${server.port}`
  try {
    await fn(base, scratch)
  } finally {
    await server.stop(true)
    await rm(scratch, { recursive: true, force: true })
  }
}

const put = (base: string, job: string, name: string, body = 'input') => fetch(`${base}/files/${job}/${name}`, { method: 'PUT', body })
const submit = (base: string, id: string, spec: unknown) =>
  fetch(`${base}/jobs`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ id, spec }) })

async function waitFor(base: string, id: string, states: string[]): Promise<MediaJobStatus> {
  for (let i = 0; i < 200; i++) {
    const status = await (await fetch(`${base}/jobs/${id}`)).json() as MediaJobStatus
    if (states.includes(status.state)) return status
    await new Promise((resolve) => setTimeout(resolve, 50))
  }
  throw new Error(`job ${id} never reached ${states}`)
}

const transcode = (input: string, output = 'out.mp4') => ({ op: 'transcode', input, codec: 'h264', quality: 'proxy', output })

test('range parsing', () => {
  assert(JSON.stringify(parseRange('bytes=0-4', 20)) === '[0,4]')
  assert(JSON.stringify(parseRange('bytes=15-', 20)) === '[15,19]')
  assert(JSON.stringify(parseRange('bytes=-5', 20)) === '[15,19]')
  assert(parseRange('bytes=20-', 20) === null)
  assert(parseRange('bytes=5-2', 20) === null)
})

test('health, submit to done, Range reads, delete', () =>
  withServer(async (base) => {
    const health = await (await fetch(`${base}/health`)).json()
    assert(health.ok && health.ffmpeg.includes('7.1-fake'))
    assert((await put(base, 'j1', 'in.mp4')).ok)
    const accepted = await (await submit(base, 'j1', transcode('in.mp4'))).json() as MediaJobStatus
    assert(accepted.id === 'j1' && accepted.op === 'transcode')
    const done = await waitFor(base, 'j1', ['done', 'failed'])
    assert(done.state === 'done', JSON.stringify(done))
    assert(done.outputs[0].name === 'out.mp4' && done.outputs[0].size === 20 && done.outputs[0].mime === 'video/mp4')
    assert(done.progress?.frame === 48)

    const full = await fetch(`${base}/files/j1/out.mp4`)
    assert(await full.text() === '0123456789abcdefghij')
    const ranged = await fetch(`${base}/files/j1/out.mp4`, { headers: { range: 'bytes=5-9' } })
    assert(ranged.status === 206 && ranged.headers.get('content-range') === 'bytes 5-9/20')
    assert(await ranged.text() === '56789')
    const bad = await fetch(`${base}/files/j1/out.mp4`, { headers: { range: 'bytes=99-' } })
    assert(bad.status === 416)
    await bad.body?.cancel()

    const removed = await (await fetch(`${base}/files/j1`, { method: 'DELETE' })).json()
    assert(removed.deleted === 2)
    const gone = await fetch(`${base}/jobs/j1`)
    assert(gone.status === 404)
    await gone.body?.cancel()
  }))

test('probe job returns the probe', () =>
  withServer(async (base) => {
    await put(base, 'p1', 'in.mp4')
    await submit(base, 'p1', { op: 'probe', input: 'in.mp4' })
    const done = await waitFor(base, 'p1', ['done', 'failed'])
    assert(done.state === 'done' && done.probe?.video?.width === 640 && done.probe.durationMs === 2000)
  }))

test('failed job carries the stderr tail; missing input fails', () =>
  withServer(async (base) => {
    await put(base, 'f1', 'fail.mp4')
    await submit(base, 'f1', transcode('fail.mp4'))
    const failed = await waitFor(base, 'f1', ['done', 'failed'])
    assert(failed.state === 'failed' && failed.error?.includes('Conversion failed!'), JSON.stringify(failed))
    await submit(base, 'f2', transcode('nothing.mp4'))
    const missing = await waitFor(base, 'f2', ['done', 'failed'])
    assert(missing.state === 'failed' && missing.error?.includes('nothing.mp4'))
  }))

test('cancel a running and a queued job', () =>
  withServer(async (base) => {
    await put(base, 'c1', 'slow.mp4')
    await submit(base, 'c1', transcode('slow.mp4'))
    await put(base, 'c2', 'slow.mp4')
    await submit(base, 'c2', transcode('slow.mp4'))
    await put(base, 'c3', 'in.mp4')
    await submit(base, 'c3', transcode('in.mp4'))
    await waitFor(base, 'c1', ['running'])
    await waitFor(base, 'c2', ['running'])
    assert((await waitFor(base, 'c3', ['queued'])).state === 'queued')
    const queued = await (await fetch(`${base}/jobs/c3/cancel`, { method: 'POST' })).json()
    assert(queued.state === 'cancelled')
    await fetch(`${base}/jobs/c1/cancel`, { method: 'POST' }).then((r) => r.body?.cancel())
    const cancelled = await waitFor(base, 'c1', ['cancelled', 'done', 'failed'])
    assert(cancelled.state === 'cancelled', JSON.stringify(cancelled))
    await fetch(`${base}/jobs/c2/cancel`, { method: 'POST' }).then((r) => r.body?.cancel())
    assert((await waitFor(base, 'c2', ['cancelled', 'done', 'failed'])).state === 'cancelled')
  }))

test('POST /jobs is idempotent by id; SSE ends with the final status', () =>
  withServer(async (base) => {
    await put(base, 'i1', 'in.mp4')
    await submit(base, 'i1', transcode('in.mp4'))
    const again = await (await submit(base, 'i1', transcode('in.mp4', 'other.mp4'))).json() as MediaJobStatus
    assert(again.id === 'i1')
    const events = await fetch(`${base}/jobs/i1/events`)
    const text = await events.text()
    assert(text.includes('event: status'))
    const last = text.trim().split('\n\n').pop()!.split('\ndata: ')[1]
    assert((JSON.parse(last) as MediaJobStatus).state === 'done')
    const done = await waitFor(base, 'i1', ['done'])
    assert(done.outputs.length === 1 && done.outputs[0].name === 'out.mp4', 'second spec must not replace the first')
  }))

test('rejects bad names and bad audio specs', () =>
  withServer(async (base) => {
    const traversal = await fetch(`${base}/files/j1/..%2Fx`, { method: 'PUT', body: 'x' })
    assert(traversal.status === 400)
    await traversal.body?.cancel()
    const audio = await submit(base, 'a1', {
      op: 'assemble', clips: [{ input: 'a.mp4' }], fps: 24, size: { width: 64, height: 64 }, codec: 'h264', quality: 'final', output: 'o.mp4',
      audio: [{ kind: 'music', clips: [] }],
    })
    assert(audio.status === 400 && (await audio.json()).error.includes('at least one clip'))
    const folder = await submit(base, 'a2', transcode('x/y.mp4'))
    assert(folder.status === 400)
    await folder.body?.cancel()
    const sound = await submit(base, 'a3', { op: 'audio', input: 'in.mp4', fromMs: 500, toMs: 100, output: 'cut.m4a' })
    assert(sound.status === 400 && (await sound.json()).error.includes('toMs must be after fromMs'))
  }))

test('analyze job carries the analysis from the filters\' log and writes no file', () =>
  withServer(async (base) => {
    await put(base, 'an1', 'sound.mp4')
    await submit(base, 'an1', { op: 'analyze', input: 'sound.mp4' })
    const done = await waitFor(base, 'an1', ['done', 'failed'])
    assert(done.state === 'done' && done.op === 'analyze' && done.outputs.length === 0, JSON.stringify(done))
    // the fake probe says 2 s; the log is the recorded 3 s clip's, parsed the same way
    const expected = parseAnalysis(SCENES_LOG, 2000)
    assert(JSON.stringify(done.analysis) === JSON.stringify(expected), JSON.stringify(done.analysis))
    assert(done.analysis?.loudness?.integrated === -22.7 && done.analysis.silences[0][0] === 1 && done.analysis.sceneChanges[0] === 1)
    // a failing analysis is an ordinary failed job
    await put(base, 'an2', 'fail.mp4')
    await submit(base, 'an2', { op: 'analyze', input: 'fail.mp4' })
    const failed = await waitFor(base, 'an2', ['done', 'failed'])
    assert(failed.state === 'failed' && failed.analysis === undefined && failed.error?.includes('Conversion failed!'), JSON.stringify(failed))
  }))

test('waveform and audio jobs write their files; a file without sound is refused', () =>
  withServer(async (base) => {
    await put(base, 'w1', 'sound.mp4')
    await submit(base, 'w1', { op: 'waveform', input: 'sound.mp4', size: { width: 300, height: 50 }, output: 'wave.png' })
    const wave = await waitFor(base, 'w1', ['done', 'failed'])
    assert(wave.state === 'done' && wave.outputs[0].name === 'wave.png' && wave.outputs[0].mime === 'image/png', JSON.stringify(wave))
    await put(base, 'w2', 'sound.mp4')
    await submit(base, 'w2', { op: 'audio', input: 'sound.mp4', fromMs: 100, toMs: 900, fadeOutMs: 100, output: 'cut.m4a' })
    const cut = await waitFor(base, 'w2', ['done', 'failed'])
    assert(cut.state === 'done' && cut.outputs[0].name === 'cut.m4a' && cut.outputs[0].mime === 'audio/mp4', JSON.stringify(cut))
    await put(base, 'w3', 'in.mp4')
    await submit(base, 'w3', { op: 'waveform', input: 'in.mp4', size: { width: 300, height: 50 }, output: 'wave.png' })
    const silent = await waitFor(base, 'w3', ['done', 'failed'])
    assert(silent.state === 'failed' && silent.error?.includes('has no sound to draw'), JSON.stringify(silent))
  }))

test('titles need the service\'s font file', async () => {
  const spec = {
    op: 'assemble', clips: [{ input: 'in.mp4' }], fps: 24, size: { width: 64, height: 64 }, codec: 'h264', quality: 'proxy', output: 'film.mp4',
    titles: [{ text: 'Hello', startMs: 0, endMs: 1000, position: 'center', size: 24, color: 'white' }],
  }
  await withServer(async (base) => {
    await put(base, 't1', 'in.mp4')
    await submit(base, 't1', spec)
    const refused = await waitFor(base, 't1', ['done', 'failed'])
    assert(refused.state === 'failed' && refused.error?.includes('Titles need a font'), JSON.stringify(refused))
  })
  // any readable file stands in for the font: only its existence is checked before ffmpeg runs
  await withServer(async (base) => {
    await put(base, 't2', 'in.mp4')
    await submit(base, 't2', spec)
    const drawn = await waitFor(base, 't2', ['done', 'failed'])
    assert(drawn.state === 'done' && drawn.outputs[0].name === 'film.mp4', JSON.stringify(drawn))
  }, 2, fake)
})

test('numbered frame outputs are collected in order', () =>
  withServer(async (base) => {
    await put(base, 'n1', 'in.mp4')
    await submit(base, 'n1', { op: 'frames', input: 'in.mp4', at: { every: 1 }, output: 'fr' })
    const done = await waitFor(base, 'n1', ['done', 'failed'])
    assert(done.state === 'done' && done.outputs.map((o) => o.name).join() === 'fr-1.png', JSON.stringify(done))
  }))
