import { tmpdir } from 'node:os'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { Job, JobType } from '../../core/src/types.ts'
import { ensureToken, hostAllowed, originAllowed, tokensEqual } from '../src/auth.ts'
import { resolveHome } from '../src/home.ts'
import { createJobRunner, createJobStore, type JobHandler } from '../src/jobs.ts'

test('the home is the OS cache folder unless overridden', () => {
  assertEquals(resolveHome({ env: { HOME: '/home/u' }, os: 'linux' }), '/home/u/.cache/aistudio/models')
  assertEquals(resolveHome({ env: { HOME: '/home/u', XDG_CACHE_HOME: '/x/cache' }, os: 'linux' }), '/x/cache/aistudio/models')
  assertEquals(resolveHome({ env: { HOME: '/home/u', XDG_CACHE_HOME: 'relative' }, os: 'linux' }), '/home/u/.cache/aistudio/models')
  assertEquals(resolveHome({ env: { HOME: '/Users/u' }, os: 'darwin' }), '/Users/u/Library/Caches/AIStudio/models')
  assertEquals(resolveHome({ env: { LOCALAPPDATA: 'C:\\Users\\u\\AppData\\Local' }, os: 'windows' }), 'C:\\Users\\u\\AppData\\Local\\AIStudio\\cache\\models')
  assertEquals(resolveHome({ env: { HOME: '/home/u', WEIGHTROOM_HOME: '/data/.cache/aistudio/models' }, os: 'linux' }), '/data/.cache/aistudio/models')
  assertEquals(resolveHome({ override: '/elsewhere', env: { HOME: '/home/u', WEIGHTROOM_HOME: '/data/x' }, os: 'linux' }), '/elsewhere')
})

test('the token is created once, private, and compared exactly', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'weightroom-auth-'))
  try {
    const token = await ensureToken(join(dir, 'state'))
    assertEquals(await ensureToken(join(dir, 'state')), token)
    assertEquals((await stat(join(dir, 'state', 'api.token'))).mode! & 0o777, 0o600)
    assert(tokensEqual(token, token) && !tokensEqual(`${token}x`, token) && !tokensEqual(null, token))
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('only loopback hosts (or allowed names) and same-origin browser writes pass', () => {
  assert(hostAllowed('127.0.0.1:8793', []) && hostAllowed('localhost:8793', []) && hostAllowed('[::1]:8793', []))
  assert(!hostAllowed('evil.example:8793', []) && !hostAllowed(null, []))
  assert(hostAllowed('weightroom:8793', ['weightroom']))
  assert(hostAllowed('aistudio.localhost:8080', []), '*.localhost is this machine')
  assert(!hostAllowed('localhost.evil.example', []))
  assert(originAllowed('http://127.0.0.1:8793', '127.0.0.1:8793', []))
  assert(!originAllowed('http://evil.example', '127.0.0.1:8793', []))
  assert(originAllowed('http://127.0.0.1:3001', '127.0.0.1:8793', ['http://127.0.0.1:3001']))
  assert(!originAllowed(null, '127.0.0.1:8793', []))
})

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

async function until(check: () => boolean, ms = 3000) {
  const end = Date.now() + ms
  while (!check()) {
    if (Date.now() > end) throw new Error('timed out')
    await new Promise((done) => setTimeout(done, 10))
  }
}

test('jobs run within per-type limits, pause and resume, cancel, and survive a restart', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'weightroom-jobs-'))
  const path = join(dir, 'jobs.sqlite')
  const gates = new Map<string, ReturnType<typeof deferred>>()
  const runs: string[] = []
  const handler: JobHandler = async (job, ctx) => {
    runs.push(job.id)
    ctx.progress({ stage: 'downloading', bytesDone: 10, bytesTotal: 100 })
    const gate = gates.get(job.id) ?? deferred()
    gates.set(job.id, gate)
    await Promise.race([gate.promise, new Promise((_, reject) => ctx.signal.addEventListener('abort', () => reject(ctx.signal.reason)))])
    ctx.touched([`model-${job.id}`])
  }
  const handlers = Object.fromEntries((['download', 'verify', 'views', 'resync', 'learn', 'learn-all', 'convert', 'register', 'remove'] as JobType[]).map((type) => [type, handler])) as Record<JobType, JobHandler>
  const published: Job[] = []
  let store = createJobStore(path)
  let runner = createJobRunner({ store, handlers, limits: { download: 2, verify: 1, views: 1, resync: 1, learn: 1, 'learn-all': 1, convert: 1, register: 1, remove: 1 }, publish: (job) => published.push(job) })
  try {
    const a = runner.submit('download', 'a', {})
    const b = runner.submit('download', 'b', {})
    const c = runner.submit('download', 'c', {})
    await until(() => runs.length === 2)
    assertEquals(store.get(c.id)!.state, 'queued', 'the third download waits for a slot')

    runner.pause(a.id)
    await until(() => store.get(a.id)!.state === 'paused')
    await until(() => runs.includes(c.id))
    runner.cancel(b.id)
    await until(() => store.get(b.id)!.state === 'cancelled')
    gates.get(c.id)!.resolve()
    await until(() => store.get(c.id)!.state === 'done')
    assertEquals(store.get(c.id)!.modelIds, [`model-${c.id}`])
    assertEquals(store.get(c.id)!.progress.stage, 'done')

    runner.resume(a.id)
    await until(() => store.get(a.id)!.state === 'running')
    // Restart while running: the job goes back to the queue and runs again.
    runner.stop()
    await until(() => store.get(a.id)!.state === 'queued')
    store.close()
    store = createJobStore(path)
    runner = createJobRunner({ store, handlers, limits: { download: 2, verify: 1, views: 1, resync: 1, learn: 1, 'learn-all': 1, convert: 1, register: 1, remove: 1 }, publish: () => {} })
    gates.delete(a.id)
    runner.pump()
    await until(() => store.get(a.id)!.state === 'running')
    gates.get(a.id)!.resolve()
    await until(() => store.get(a.id)!.state === 'done')
    assert(published.some((job) => job.id === a.id && job.state === 'paused'))
  } finally {
    runner.stop()
    store.close()
    await rm(dir, { recursive: true, force: true })
  }
})

test('login codes work once, only within five minutes, and only for this token', async () => {
  const { createLoginCodes, loginCode, LOGIN_CODE_TTL_MS } = await import('../src/auth.ts')
  const codes = createLoginCodes('secret-token')
  const now = Date.now()
  const code = loginCode('secret-token', now)
  assert(codes.redeem(code, now + 1000))
  assert(!codes.redeem(code, now + 2000), 'single use')
  assert(!codes.redeem(loginCode('secret-token', now - LOGIN_CODE_TTL_MS - 1), now), 'expired')
  assert(!codes.redeem(loginCode('other-token', now), now), 'other token')
  assert(!codes.redeem('garbage', now) && !codes.redeem(null, now))
})

test('a proxy prefix is used only when it is a clean path', async () => {
  const { forwardedPrefix } = await import('../src/auth.ts')
  assertEquals(forwardedPrefix('/weightroom'), '/weightroom')
  assertEquals(forwardedPrefix('/apps/weightroom'), '/apps/weightroom')
  assertEquals(forwardedPrefix(null), '')
  assertEquals(forwardedPrefix('/'), '')
  assertEquals(forwardedPrefix('/a;b'), '')
  assertEquals(forwardedPrefix('//evil.example'), '')
  assertEquals(forwardedPrefix('/../x'), '')
  assertEquals(forwardedPrefix('/weightroom/..'), '')
})
