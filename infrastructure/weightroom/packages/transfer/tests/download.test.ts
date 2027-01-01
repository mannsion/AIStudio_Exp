import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, readFile, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { createHash } from 'node:crypto'
import { destId, downloadFile, hashFile, LockHeld } from '../mod.ts'
import { startFakeServer } from './fake-server.ts'

function payloadOf(size: number, seed = 1): Uint8Array {
  const buf = new Uint8Array(size)
  let x = seed
  for (let i = 0; i < size; i++) {
    x = (x * 1103515245 + 12345) & 0x7fffffff
    buf[i] = x & 0xff
  }
  return buf
}

test('downloadFile: plain download verifies by sha256', async () => {
  const payload = payloadOf(200_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const result = await downloadFile(
      { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers`, rangeSize: 64 * 1024 },
      new AbortController().signal,
    )
    assertEquals(result.sha256, sha256)
    assertEquals(result.size, payload.length)
    assertEquals(result.reused, false)
    const onDisk = new Uint8Array(await readFile(dest))
    assertEquals(onDisk, payload)
  } finally {
    await server.stop()
  }
})

test('downloadFile: reuses an already-published, verified destination without network', async () => {
  const payload = payloadOf(50_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const req = { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers` }
    await downloadFile(req, new AbortController().signal)
    const requestsAfterFirst = server.requests.length
    const result = await downloadFile(req, new AbortController().signal)
    assertEquals(result.reused, true)
    assertEquals(result.sha256, sha256)
    assertEquals(server.requests.length, requestsAfterFirst, 'no new network requests on reuse')
  } finally {
    await server.stop()
  }
})

test('downloadFile: a server that ignores Range (200) is handled as a single stream', async () => {
  const payload = payloadOf(90_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload, { ignoreRange: true })
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const result = await downloadFile(
      { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers`, rangeSize: 16 * 1024 },
      new AbortController().signal,
    )
    assertEquals(result.sha256, sha256)
    const onDisk = new Uint8Array(await readFile(dest))
    assertEquals(onDisk, payload)
  } finally {
    await server.stop()
  }
})

test('downloadFile: a wrong Content-Range on a 206 is rejected', async () => {
  const payload = payloadOf(90_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload, { wrongContentRange: true })
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    await assertRejects(
      () =>
        downloadFile(
          { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers`, rangeSize: 16 * 1024 },
          new AbortController().signal,
        ),
      Error,
      'Content-Range',
    )
    await assertRejects(() => stat(dest))
  } finally {
    await server.stop()
  }
})

test('downloadFile: a sha256 mismatch errors and leaves no published file', async () => {
  const payload = payloadOf(40_000)
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    await assertRejects(
      () =>
        downloadFile(
          { source: server.byteSource('f'.repeat(64)), dest, partialDir: `${dir}/transfers` },
          new AbortController().signal,
        ),
      Error,
      'sha256 mismatch',
    )
    await assertRejects(() => stat(dest))
  } finally {
    await server.stop()
  }
})

test('downloadFile: verifies by git blob sha1 when no sha256 is known', async () => {
  const payload = payloadOf(30_000)
  const gitOid = createHash('sha1').update(`blob ${payload.length}\0`).update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const result = await downloadFile(
      { source: server.byteSource(null, gitOid), dest, partialDir: `${dir}/transfers` },
      new AbortController().signal,
    )
    assertEquals(result.size, payload.length)
    const expectedSha256 = createHash('sha256').update(payload).digest('hex')
    assertEquals(result.sha256, expectedSha256)
  } finally {
    await server.stop()
  }
})

test('downloadFile: resumes after an abort mid-way, reusing persisted range state', async () => {
  const payload = payloadOf(4096)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const partialDir = `${dir}/transfers`
    const controller = new AbortController()

    let aborted = false
    const result1 = downloadFile(
      {
        source: server.byteSource(sha256),
        dest,
        partialDir,
        rangeSize: 1024,
        maxConcurrentRanges: 1,
        onProgress: (p) => {
          if (!aborted && p.bytesDone >= 2048) {
            aborted = true
            controller.abort(new Error('simulated client cancel'))
          }
        },
      },
      controller.signal,
    )
    await assertRejects(() => result1)

    const requestsBeforeResume = server.requests.length
    const result2 = await downloadFile(
      { source: server.byteSource(sha256), dest, partialDir, rangeSize: 1024, maxConcurrentRanges: 1 },
      new AbortController().signal,
    )
    assertEquals(result2.sha256, sha256)
    assertEquals(result2.resumed, true)
    assert(server.requests.length - requestsBeforeResume < 4, 'should not refetch all ranges from scratch')

    const onDisk = new Uint8Array(await readFile(dest))
    assertEquals(onDisk, payload)
  } finally {
    await server.stop()
  }
})

test('downloadFile: a lock file prevents two concurrent writers of the same destination', async () => {
  const payload = payloadOf(200_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const partialDir = `${dir}/transfers`
    const req = { source: server.byteSource(sha256), dest, partialDir, rangeSize: 8 * 1024 }
    const [a, b] = await Promise.allSettled([
      downloadFile(req, new AbortController().signal),
      downloadFile(req, new AbortController().signal),
    ])
    const outcomes = [a, b]
    const rejected = outcomes.filter((o) => o.status === 'rejected')
    const fulfilled = outcomes.filter((o) => o.status === 'fulfilled')
    assertEquals(rejected.length, 1)
    assertEquals(fulfilled.length, 1)
    const rejection = rejected[0] as PromiseRejectedResult
    assert(rejection.reason instanceof LockHeld, `expected LockHeld, got ${rejection.reason}`)
  } finally {
    await server.stop()
  }
})

test('downloadFile: a zero-byte file publishes cleanly', async () => {
  const payload = new Uint8Array(0)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/empty.bin`
    const result = await downloadFile(
      { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers` },
      new AbortController().signal,
    )
    assertEquals(result.size, 0)
    assertEquals(result.sha256, sha256)
    const onDisk = new Uint8Array(await readFile(dest))
    assertEquals(onDisk.length, 0)
  } finally {
    await server.stop()
  }
})

test('downloadFile: retries a transient 500 and then succeeds', async () => {
  const payload = payloadOf(20_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload, { flaky: { status: 500, failCount: 1 } })
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const result = await downloadFile(
      { source: server.byteSource(sha256), dest, partialDir: `${dir}/transfers` },
      new AbortController().signal,
    )
    assertEquals(result.sha256, sha256)
  } finally {
    await server.stop()
  }
})

test('downloadFile: a lock file left by a process that died does not block the destination', async () => {
  const payload = payloadOf(50_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const dest = `${dir}/model.bin`
    const partialDir = `${dir}/transfers`
    await mkdir(partialDir, { recursive: true })
    // what a writer killed mid-download leaves behind: the lock file, held by no process
    await writeFile(`${partialDir}/${destId(dest)}.lock`, '41\n2026-01-01T00:00:00.000Z\n', 'utf8')
    const result = await downloadFile({ source: server.byteSource(sha256), dest, partialDir, rangeSize: 8 * 1024 }, new AbortController().signal)
    assertEquals(result.sha256, sha256)
  } finally {
    await server.stop()
  }
})

/** A byte source over memory that answers ranges itself; `refuse` throws for the first calls (an `HttpError`'s shape). */
function memorySource(payload: Uint8Array, sha256: string, options: { refuse?: number; retryAfterMs?: number; maxConcurrentRanges?: number; rangeSize?: number } = {}) {
  let refusals = options.refuse ?? 0
  let active = 0
  const seen = { peak: 0, calls: 0 }
  return {
    seen,
    source: {
      name: 'model.bin', size: payload.length, sha256, maxConcurrentRanges: options.maxConcurrentRanges, rangeSize: options.rangeSize,
      async get(range: { start: number; end: number } | null) {
        seen.calls++
        if (refusals > 0) {
          refusals--
          throw Object.assign(new Error('HTTP 429 for https://files.example/model.bin'), { status: 429, url: 'https://files.example/model.bin', retryAfterMs: options.retryAfterMs ?? null })
        }
        active++
        seen.peak = Math.max(seen.peak, active)
        await new Promise((resolve) => setTimeout(resolve, 5))
        active--
        if (!range) return new Response(payload.slice(), { status: 200, headers: { 'content-length': String(payload.length) } })
        return new Response(payload.slice(range.start, range.end + 1), { status: 206, headers: { 'content-range': `bytes ${range.start}-${range.end}/${payload.length}` } })
      },
    },
  }
}

test('downloadFile: a rate-limited range waits at least the server\'s Retry-After, says why, and goes on', async () => {
  const payload = payloadOf(100_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const { source } = memorySource(payload, sha256, { refuse: 1, retryAfterMs: 1200 })
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const waits: ({ reason: string; untilMs: number | null } | null)[] = []
  const started = Date.now()
  const result = await downloadFile({ source, dest: `${dir}/model.bin`, partialDir: `${dir}/transfers`, rangeSize: 32 * 1024, onWait: (wait) => waits.push(wait) }, new AbortController().signal)
  assertEquals(result.sha256, sha256)
  assert(Date.now() - started >= 1150, 'the Retry-After was honored')
  const first = waits[0]!
  assert(first.reason.includes('files.example') && first.reason.includes('429') && first.reason.includes('rate limit'), first.reason)
  assert(first.untilMs! - started >= 1100, `retries after the server's wait: ${first.untilMs! - started} ms`)
  assertEquals(waits.at(-1), null, 'the wait ends once data flows')
})

test('downloadFile: a source that asks for fewer parallel ranges gets them; a gated refusal is not retried', async () => {
  const payload = payloadOf(300_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const limited = memorySource(payload, sha256, { maxConcurrentRanges: 2 })
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  await downloadFile({ source: limited.source, dest: `${dir}/a.bin`, partialDir: `${dir}/transfers`, rangeSize: 16 * 1024 }, new AbortController().signal)
  assert(limited.seen.peak <= 2, `at most two ranges at once: ${limited.seen.peak}`)

  let calls = 0
  const gated = { name: 'g.bin', size: 1000, sha256: null, async get() { calls++; throw Object.assign(new Error('HTTP 403'), { status: 403, url: 'https://files.example/g.bin', retryAfterMs: null }) } }
  await assertRejects(() => downloadFile({ source: gated, dest: `${dir}/g.bin`, partialDir: `${dir}/transfers` }, new AbortController().signal))
  assertEquals(calls, 1, 'a 403 fails at once')
})

test('downloadFile: a source that asks for large ranges is fetched in that many requests; a size named by the request still wins', async () => {
  const payload = payloadOf(300_000)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const large = memorySource(payload, sha256, { rangeSize: 128 * 1024 })
  const result = await downloadFile({ source: large.source, dest: `${dir}/a.bin`, partialDir: `${dir}/transfers` }, new AbortController().signal)
  assertEquals(result.sha256, sha256)
  assertEquals(large.seen.calls, 3, 'three ranges of 128 KB cover 300 KB')

  const asked = memorySource(payload, sha256, { rangeSize: 128 * 1024 })
  await downloadFile({ source: asked.source, dest: `${dir}/b.bin`, partialDir: `${dir}/transfers`, rangeSize: 32 * 1024 }, new AbortController().signal)
  assertEquals(asked.seen.calls, 10, 'the request named 32 KB ranges')
})
