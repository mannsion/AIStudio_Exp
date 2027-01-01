import { test } from 'bun:test'
import { runtimeConfig } from './test-helpers.ts'
import { createConfigStore, type ConfigStore } from '../server/config.ts'
import { createQueue, EARLY_KEYS } from '../server/queue.ts'
import type { ProviderConfig, ProxyConfig } from '../server/types.ts'
import { assert } from './test-helpers.ts'

function provider(overrides: Partial<ProviderConfig> = {}): ProviderConfig {
  return {
    id: 'p',
    label: 'P',
    baseUrl: 'http://upstream.test/v1',
    apiKey: null,
    api: 'openai-completions',
    parallel: false,
    maxParallel: 1,
    enabled: true,
    ...overrides,
  }
}

function fakeConfigStore(providers: ProviderConfig[]): ConfigStore {
  const store = createConfigStore()
  store.set({ ...runtimeConfig(), revision: 'r1', providers, agents: {}, browser: null })
  return store
}

function clock(start = 0) {
  let now = start
  return { now: () => now, advance: (ms: number) => (now += ms) }
}

test('a serial lane (parallel:false) runs one request at a time, FIFO, with queued positions', async () => {
  const time = clock()
  const config = fakeConfigStore([provider({ id: 'custom-local', parallel: false })])
  const queue = createQueue({ config, now: time.now })

  const a = queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' } })
  const aOutcome = await a.wait
  assert(aOutcome.kind === 'run', 'first request runs immediately')
  assert(queue.get(a.record.id)?.state === 'running')

  const b = queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' } })
  assert(queue.get(b.record.id)?.state === 'queued')
  assert(queue.get(b.record.id)?.position === 1, 'second request is next in line')

  const c = queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' } })
  assert(queue.get(c.record.id)?.position === 2)

  let bRan = false
  b.wait.then((outcome) => {
    if (outcome.kind === 'run') bRan = true
  })
  await Promise.resolve()
  assert(!bRan, 'the second request must not run before the first finishes')

  queue.finish(a.record.id, { state: 'done', status: 200, error: null })
  const bOutcome = await b.wait
  assert(bOutcome.kind === 'run', 'finishing the first frees the lane for the second')
  assert(queue.get(c.record.id)?.position === 1, 'positions shift down after one leaves the queue')
})

test('a parallel lane runs up to maxParallel at once and queues the rest', async () => {
  const config = fakeConfigStore([provider({ id: 'openai', parallel: true, maxParallel: 2 })])
  const queue = createQueue({ config })

  const make = () => queue.create({ provider: 'openai', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' } })
  const a = make()
  const b = make()
  const c = make()

  assert((await a.wait).kind === 'run')
  assert((await b.wait).kind === 'run')
  assert(queue.get(c.record.id)?.state === 'queued' && queue.get(c.record.id)?.position === 1)

  queue.finish(a.record.id, { state: 'done', status: 200, error: null })
  assert((await c.wait).kind === 'run', 'the third request starts once a slot frees up')
})

test('cancelling a queued request resolves its wait with cancelled and records the reason', async () => {
  const config = fakeConfigStore([provider({ id: 'p' })])
  const queue = createQueue({ config })
  const busy = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  await busy.wait
  const queued = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })

  const outcome = queue.cancelRequest(queued.record.id)
  assert(outcome === 'queued')
  assert((await queued.wait).kind === 'cancelled')
  assert(queue.get(queued.record.id)?.state === 'cancelled')
  assert(queue.get(queued.record.id)?.error === 'Cancelled in the AI queue')
})

test('a client disconnect while queued records "The app stopped waiting"', async () => {
  const config = fakeConfigStore([provider({ id: 'p' })])
  const queue = createQueue({ config })
  const busy = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  await busy.wait
  const queued = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })

  queue.cancelRequest(queued.record.id, 'client')
  assert((await queued.wait).kind === 'cancelled')
  assert(queue.get(queued.record.id)?.error === 'The app stopped waiting')
})

test('cancelling an active request aborts its signal but leaves finishing to the caller', async () => {
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 1 })])
  const queue = createQueue({ config })
  const running = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  await running.wait
  assert(queue.cancelRequest(running.record.id) === 'active')
  assert(running.signal.aborted)
  assert(queue.get(running.record.id)?.state === 'running', 'state only flips once the caller calls finish()')
  queue.finish(running.record.id, { state: 'cancelled', status: null, error: 'Cancelled in the AI queue' })
  assert(queue.get(running.record.id)?.state === 'cancelled')
})

test('flush drops every queued request matching the filter and the rest keep running', async () => {
  const config = fakeConfigStore([provider({ id: 'a' }), provider({ id: 'b' })])
  const queue = createQueue({ config })
  const runningA = queue.create({ provider: 'a', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  await runningA.wait
  const queuedA = queue.create({ provider: 'a', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  const queuedB = queue.create({ provider: 'b', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })

  const dropped = queue.flush({ provider: 'a' })
  assert(dropped === 1)
  assert((await queuedA.wait).kind === 'dropped')
  assert(queue.get(queuedA.record.id)?.state === 'dropped')
  assert(queue.get(runningA.record.id)?.state === 'running', 'flush only touches queued requests')
  assert(queue.get(queuedB.record.id)?.state !== 'dropped', 'flush with a provider filter leaves other lanes alone')
})

test('PUT /sessions upsert stamps turnId onto requests created afterward', () => {
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 5 })])
  const queue = createQueue({ config })
  queue.upsertSession('s1', { turnId: 'turn-1', label: 'Hero designer' })
  const request = queue.create({ provider: 'p', sessionId: 's1', endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  assert(request.record.turnId === 'turn-1')
  assert(queue.session('s1')?.label === 'Hero designer')

  queue.upsertSession('s1', { turnId: 'turn-2' })
  const next = queue.create({ provider: 'p', sessionId: 's1', endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  assert(next.record.turnId === 'turn-2', 'later requests see the session\'s current turn')
})

test('a session not seen before is auto-created with label = id', () => {
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 5 })])
  const queue = createQueue({ config })
  queue.create({ provider: 'p', sessionId: 'auto-1', endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  assert(queue.session('auto-1')?.label === 'auto-1')
})

test('forgetRequest refuses an active request and removes a finished one', () => {
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 5 })])
  const queue = createQueue({ config })
  const request = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  assert(queue.forgetRequest(request.record.id) === 'active')
  queue.finish(request.record.id, { state: 'done', status: 200, error: null })
  assert(queue.forgetRequest(request.record.id) === 'ok')
  assert(queue.forgetRequest(request.record.id) === 'not_found')
})

test('retention keeps at most 500 finished requests and drops the oldest first', () => {
  const time = clock()
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 1000 })])
  const queue = createQueue({ config, now: time.now })
  const ids: string[] = []
  for (let i = 0; i < 520; i++) {
    const request = queue.create({ provider: 'p', sessionId: null, endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
    ids.push(request.record.id)
    time.advance(1)
    queue.finish(request.record.id, { state: 'done', status: 200, error: null })
  }
  const snapshot = queue.snapshot()
  assert(snapshot.requests.length === 500, `expected 500 kept, got ${snapshot.requests.length}`)
  assert(queue.get(ids[0]) === undefined, 'the oldest finished request was dropped')
  assert(queue.get(ids[ids.length - 1]) !== undefined, 'the newest finished request is kept')
})

test('retention forgets finished requests and idle sessions older than 6 hours', () => {
  const time = clock()
  const config = fakeConfigStore([provider({ id: 'p', parallel: true, maxParallel: 5 })])
  const queue = createQueue({ config, now: time.now })
  const request = queue.create({ provider: 'p', sessionId: 's1', endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  queue.finish(request.record.id, { state: 'done', status: 200, error: null })
  assert(queue.get(request.record.id) !== undefined)
  assert(queue.session('s1') !== undefined)

  time.advance(6 * 60 * 60 * 1000 + 1)
  queue.snapshot() // retention runs inside snapshot/prune
  assert(queue.get(request.record.id) === undefined, 'the finished request aged out')
  assert(queue.session('s1') === undefined, 'the idle session aged out too')
})

test('snapshot lists one lane per configured provider and marks sessions closed once nothing is active', async () => {
  const config = fakeConfigStore([provider({ id: 'a', label: 'A', parallel: true, maxParallel: 3 }), provider({ id: 'b', label: 'B', enabled: false })])
  const queue = createQueue({ config })
  const request = queue.create({ provider: 'a', sessionId: 's1', endpoint: 'e', model: null, stream: false, origin: { kind: 'app' } })
  await request.wait
  let snapshot = queue.snapshot()
  assert(snapshot.lanes.length === 2)
  const laneA = snapshot.lanes.find((lane) => lane.provider === 'a')!
  assert(laneA.limit === 3 && laneA.running === 1 && laneA.queued === 0)
  const laneB = snapshot.lanes.find((lane) => lane.provider === 'b')!
  assert(laneB.enabled === false)
  assert(snapshot.sessions.find((session) => session.id === 's1')?.closed === false, 'an active request keeps the session open')

  queue.finish(request.record.id, { state: 'done', status: 200, error: null })
  snapshot = queue.snapshot()
  assert(snapshot.sessions.find((session) => session.id === 's1')?.closed === true, 'closed once nothing is active')
})

test('a request keeps the source it was created with, and shows Unlabeled when it had none', () => {
  const queue = createQueue({ config: fakeConfigStore([provider({ id: 'custom-local' })]), now: clock().now })
  const named = queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' }, source: { kind: 'judge', label: 'Picture judge · Image import' } })
  const bare = queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' } })
  assert(queue.get(named.record.id)?.source.label === 'Picture judge · Image import')
  assert(queue.get(bare.record.id)?.source.label === 'Unlabeled')
})

const keyed = (queue: ReturnType<typeof createQueue>, key: string) => queue.create({ provider: 'custom-local', sessionId: null, endpoint: 'chat/completions', model: 'm', stream: false, origin: { kind: 'app' }, key })

test('cancelling by key ends a queued request as a client disconnect does', async () => {
  const queue = createQueue({ config: fakeConfigStore([provider({ id: 'custom-local', parallel: false })]), now: clock().now })
  const a = keyed(queue, 'a')
  await a.wait
  const b = keyed(queue, 'b')
  assert(queue.get(b.record.id)?.state === 'queued')
  assert(queue.cancelKey('b') === 'queued')
  assert((await b.wait).kind === 'cancelled')
  assert(queue.get(b.record.id)?.state === 'cancelled' && queue.get(b.record.id)?.error === 'The app stopped waiting')
  assert(queue.get(a.record.id)?.state === 'running', 'another key is left alone')
  assert(!JSON.stringify(queue.snapshot()).includes('"b"'), 'the key is not shown')
})

test('cancelling by key aborts a running request\'s upstream signal', async () => {
  const queue = createQueue({ config: fakeConfigStore([provider({ id: 'custom-local' })]), now: clock().now })
  const a = keyed(queue, 'a')
  await a.wait
  assert(!a.signal.aborted)
  assert(queue.cancelKey('a') === 'active')
  assert(a.signal.aborted)
  queue.finish(a.record.id, { state: 'cancelled', status: null, error: 'The app stopped waiting' })
  assert(queue.get(a.record.id)?.state === 'cancelled')
})

test('cancelling by key leaves a finished request as it is', async () => {
  const queue = createQueue({ config: fakeConfigStore([provider({ id: 'custom-local' })]), now: clock().now })
  const a = keyed(queue, 'a')
  await a.wait
  queue.finish(a.record.id, { state: 'done', status: 200, error: null })
  assert(queue.cancelKey('a') === 'not_found')
  assert(queue.get(a.record.id)?.state === 'done' && !a.signal.aborted)
})

test('a key cancelled before its request exists ends that request when it is created, and early keys are bounded', async () => {
  const queue = createQueue({ config: fakeConfigStore([provider({ id: 'custom-local' })]), now: clock().now })
  assert(queue.cancelKey('early') === 'not_found')
  const a = keyed(queue, 'early')
  assert(queue.get(a.record.id)?.state === 'running' ? a.signal.aborted : queue.get(a.record.id)?.state === 'cancelled', 'ended at creation')
  const b = keyed(queue, 'early')
  assert(!b.signal.aborted && queue.get(b.record.id)?.state !== 'cancelled', 'an early key is used once')
  for (let index = 0; index < EARLY_KEYS + 5; index++) queue.cancelKey(`k${index}`)
  const old = keyed(queue, 'k0')
  assert(!old.signal.aborted, 'the oldest early keys are forgotten past the bound')
  const recent = keyed(queue, `k${EARLY_KEYS + 4}`)
  assert(recent.signal.aborted || queue.get(recent.record.id)?.state === 'cancelled', 'the newest are kept')
})
