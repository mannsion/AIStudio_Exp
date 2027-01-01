import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { HostLimiter } from '../src/limiter.ts'
import { createHttp } from '../mod.ts'
import { startServer } from './test-server.ts'

/** The per-host gate: concurrency, spacing, a host-wide pause after "slow down", and callers that stop while waiting. */

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0))

test('at most maxConcurrent run at once per host, first come first served; other hosts are not held up', async () => {
  const limiter = new HostLimiter({ maxConcurrent: 2 })
  const started: string[] = []
  const holds = new Map<string, ReturnType<typeof deferred>>()
  const job = (host: string, name: string) => limiter.run(host, async () => {
    started.push(name)
    const hold = deferred()
    holds.set(name, hold)
    await hold.promise
  })
  const runs = [job('a.test', 'a1'), job('a.test', 'a2'), job('a.test', 'a3'), job('a.test', 'a4'), job('b.test', 'b1')]
  await tick()
  assertEquals(started, ['a1', 'a2', 'b1'], 'two of a.test at once, b.test runs beside them')
  assertEquals(limiter.load('a.test'), { active: 2, waiting: 2, nextStartAt: limiter.load('a.test').nextStartAt })
  holds.get('a1')!.resolve()
  await tick()
  assertEquals(started, ['a1', 'a2', 'b1', 'a3'], 'the next in line takes the freed slot')
  for (const name of ['a2', 'a3', 'b1']) holds.get(name)!.resolve()
  await tick()
  holds.get('a4')!.resolve()
  await Promise.all(runs)
  assertEquals(started, ['a1', 'a2', 'b1', 'a3', 'a4'])
})

test('starts on one host are spaced by minIntervalMs', async () => {
  const limiter = new HostLimiter({ maxConcurrent: 4 }, { 'api.test': { minIntervalMs: 40 } })
  const at: number[] = []
  await Promise.all([1, 2, 3].map(() => limiter.run('api.test', async () => { at.push(performance.now()) })))
  assert(at[1] - at[0] >= 35 && at[2] - at[1] >= 35, `starts ${at.map((value) => Math.round(value - at[0])).join(', ')} ms apart`)
  const other: number[] = []
  await Promise.all([1, 2].map(() => limiter.run('other.test', async () => { other.push(performance.now()) })))
  assert(other[1] - other[0] < 30, 'a host without spacing starts at once')
})

test('a host that asked us to wait pauses its whole queue until then', async () => {
  const limiter = new HostLimiter({ maxConcurrent: 4 })
  const from = performance.now()
  limiter.coolDown('api.test', Date.now() + 60)
  let started = 0
  await Promise.all([1, 2].map(() => limiter.run('api.test', async () => { started = performance.now() })))
  assert(started - from >= 50, `started ${Math.round(started - from)} ms after the pause began`)
})

test('a caller that stops while waiting leaves the queue at once, and the queue goes on', async () => {
  const limiter = new HostLimiter({ maxConcurrent: 1 })
  const hold = deferred()
  const first = limiter.run('api.test', () => hold.promise)
  const stop = new AbortController()
  const waiting = limiter.run('api.test', async () => 'never', stop.signal)
  let third = false
  const later = limiter.run('api.test', async () => { third = true })
  await tick()
  assertEquals(limiter.load('api.test').waiting, 2)
  stop.abort(new Error('the caller left'))
  await assertRejects(() => waiting, Error, 'the caller left')
  assertEquals(limiter.load('api.test').waiting, 1, 'it left the queue')
  hold.resolve()
  await first
  await later
  assert(third, 'the one after it still ran')
  await assertRejects(() => limiter.run('api.test', async () => {}, AbortSignal.abort(new Error('already stopped'))), Error, 'already stopped')
})

test('a 429 with Retry-After pauses every request waiting for that host, then they all go through', async () => {
  let calls = 0
  const api = startServer(() => {
    calls++
    return calls === 1 ? new Response('slow down', { status: 429, headers: { 'retry-after': '1' } }) : new Response('ok')
  })
  try {
    const http = createHttp({ maxPerHost: 1, retries: 1 })
    const from = performance.now()
    const [first, second] = await Promise.all([http.request(`${api.origin}/a`), http.request(`${api.origin}/b`)])
    const elapsed = performance.now() - from
    assertEquals([first.status, second.status], [200, 200])
    await first.body?.cancel()
    await second.body?.cancel()
    assertEquals(calls, 3, 'the throttled request was retried once; the other waited instead of being throttled too')
    assert(elapsed >= 900, `both waited for the Retry-After (${Math.round(elapsed)} ms)`)
  } finally {
    await api.close()
  }
})
