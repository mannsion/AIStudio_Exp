import { test } from 'bun:test'
import type { VisionPipeline, VisionStatus } from '../../../../infrastructure/vision/contracts/api.ts'
import { createVisionBoot, newBootStore, type BootDeps, type BootModelRow } from '../../src/server/vision/boot.ts'
import type { VisionClient } from '../../src/server/vision/client.ts'
import type { VisionBoot } from '../../src/lib/vision/types.ts'

/** The boot machine: off, downloading, preparing, ready or failed, from fakes; one run at a time, retry starts over. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PIPELINE: VisionPipeline = { id: 'fake', label: 'Fake', analyzers: [] }
const status = (state: VisionStatus['state'], extra: Partial<VisionStatus> = {}): VisionStatus => ({
  ok: true, version: 1, state, pipeline: { id: 'fake', label: 'Fake', hash: 'h1' }, detail: null, progress: null,
  device: { kind: 'cpu', name: 'AMD Ryzen', providers: [] }, cpu: {} as VisionStatus['cpu'], models: [], queue: 0, error: null, ...extra,
})
const row = (title: string, state: string, progress: BootModelRow['progress'] = null, error: string | null = null): BootModelRow => ({ title, state, progress, error })

type Script = {
  models?: () => { ready: boolean; issues: { message: string }[]; models: BootModelRow[] }
  client?: Partial<VisionClient>
  enabled?: boolean
  engine?: boolean
}

function machine(script: Script = {}) {
  const published: VisionBoot[] = []
  const calls = { start: 0, put: 0, status: 0 }
  const deps: BootDeps = {
    client: {
      status: async () => { calls.status++; return status('ready') },
      putPipeline: async () => { calls.put++; return status('preparing') },
      analyze: async () => { throw new Error('unused') },
      ...script.client,
    },
    models: {
      status: async () => (script.models ?? (() => ({ ready: true, issues: [], models: [row('a', 'present')] })))(),
      start: async () => { calls.start++ },
    },
    policy: async () => ({ analyzeTimeoutMs: 1000, readyWaitMs: 60, pendingStaleMs: 1000, bootPollMs: 5, concurrency: 1 }),
    enabled: async () => script.enabled ?? true,
    engine: async () => script.engine === false ? null : { id: 'fake-engine', pipeline: PIPELINE },
    publish: (boot) => { published.push(boot) },
    now: Date.now,
  }
  const boot = createVisionBoot(deps, newBootStore())
  return { boot, published, calls, states: () => published.map((item) => item.state) }
}

test('boot is off when vision is disabled or no engine exists, and never touches the service', async () => {
  for (const script of [{ enabled: false }, { engine: false }]) {
    const m = machine(script)
    m.boot.current()
    await m.boot.settled()
    const last = m.published.at(-1)
    assert(last?.state === 'off' && last.reason.length > 0, JSON.stringify(last))
    assert(m.calls.status === 0 && m.calls.put === 0 && m.calls.start === 0)
  }
})

test('boot goes downloading, preparing, ready: the download starts once, the pipeline is put, ready needs its hash', async () => {
  let polls = 0
  let served = 0
  let puts = 0
  const m = machine({
    models: () => {
      polls++
      if (polls === 1) return { ready: false, issues: [], models: [row('yolo.pt', 'missing'), row('pose.pt', 'missing')] }
      if (polls === 2) return { ready: false, issues: [], models: [row('yolo.pt', 'downloading', { bytesDone: 50, bytesTotal: 100 }), row('pose.pt', 'waiting', { bytesDone: 0, bytesTotal: 100 })] }
      return { ready: true, issues: [], models: [row('yolo.pt', 'present'), row('pose.pt', 'present')] }
    },
    client: {
      status: async () => {
        served++
        // an old pipeline's hash is not ready; the pushed pipeline's hash with `ready` is
        if (served === 1) return status('ready', { pipeline: { id: 'old', label: 'Old', hash: 'h0' } })
        if (served === 2) return status('preparing', { detail: 'Converting yolo26x-seg.pt to ONNX (1024 px)', progress: { done: 1, total: 3 } })
        return status('ready')
      },
      putPipeline: async () => { puts++; return status('preparing', { detail: 'Converting yolo26x-seg.pt to ONNX (1024 px)', progress: { done: 0, total: 3 } }) },
    },
  })
  m.boot.current()
  await m.boot.settled()
  const states = m.states()
  assert(states.includes('downloading') && states.includes('preparing') && states.at(-1) === 'ready', states.join(','))
  assert(states.indexOf('downloading') < states.lastIndexOf('preparing'), 'downloading comes before the service prepares')
  assert(m.calls.start === 1, `the download started ${m.calls.start} times`)
  assert(puts === 1, `the pipeline was put ${puts} times`)
  const download = m.published.find((item) => item.state === 'downloading' && item.progress)
  assert(download?.state === 'downloading' && download.progress?.bytesDone === 50 && download.progress.bytesTotal === 200, JSON.stringify(download))
  const preparing = m.published.find((item) => item.state === 'preparing' && item.detail.startsWith('Converting'))
  assert(preparing?.state === 'preparing' && preparing.progress?.total === 3, JSON.stringify(preparing))
  const ready = m.published.at(-1)
  assert(ready?.state === 'ready' && ready.engine === 'fake-engine' && ready.device === 'AMD Ryzen')
})

test('boot fails with the service sentence, and retry starts over', async () => {
  let broken = true
  const m = machine({ client: { status: async () => broken ? status('failed', { error: 'Could not convert yolo26x-seg.pt.' }) : status('ready') } })
  m.boot.current()
  await m.boot.settled()
  const failed = m.published.at(-1)
  assert(failed?.state === 'failed' && failed.error === 'Could not convert yolo26x-seg.pt.', JSON.stringify(failed))
  broken = false
  const before = m.calls.put
  m.boot.retry()
  await m.boot.settled()
  assert(m.published.at(-1)?.state === 'ready' && m.calls.put === before + 1, 'retry puts the pipeline again and reaches ready')
})

test('boot fails on a failed download and on an unreachable model library or service', async () => {
  const download = machine({ models: () => ({ ready: false, issues: [], models: [row('yolo.pt', 'failed', null, 'No space left on the device.')] }) })
  download.boot.current()
  await download.boot.settled()
  const a = download.published.at(-1)
  assert(a?.state === 'failed' && a.error.includes('yolo.pt') && a.error.includes('No space left'), JSON.stringify(a))
  assert(download.calls.start === 1, 'a download that failed before the run is tried again once')

  const library = machine({ models: () => ({ ready: false, issues: [{ message: 'The model library is not reachable.' }], models: [] }) })
  library.boot.current()
  await library.boot.settled()
  const b = library.published.at(-1)
  assert(b?.state === 'failed' && b.error === 'The model library is not reachable.', JSON.stringify(b))

  const silent = machine({ client: { status: async () => { throw new Error('The vision service could not be reached.') } } })
  silent.boot.current()
  await silent.boot.settled()
  const c = silent.published.at(-1)
  assert(c?.state === 'failed' && c.error === 'The vision service could not be reached.', JSON.stringify(c))
  assert(silent.published.some((item) => item.state === 'preparing' && item.detail.includes('Waiting')), 'it says what it waits for')
})

test('boot puts the pipeline again when the service forgets it, and a newer run replaces an older one', async () => {
  let served = 0
  const m = machine({
    client: { status: async () => ++served === 1 ? status('idle', { pipeline: null }) : status('ready') },
  })
  m.boot.current()
  await m.boot.settled()
  assert(m.published.at(-1)?.state === 'ready' && m.calls.put >= 1)
  // current() does not start a second run once one exists
  const count = m.calls.status
  m.boot.current()
  assert(m.calls.status === count)
})
