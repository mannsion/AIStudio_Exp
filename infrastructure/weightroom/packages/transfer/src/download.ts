import type { Stats } from 'node:fs'
import { mkdir, open, rename, stat as fsStat, type FileHandle } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import type { ByteSource, FileProgress, TransferRequest, TransferResult, TransferWait } from '../../core/mod.ts'
import { destId, gitBlobSha1, hashFile } from './hash.ts'
import { withLock } from './lock.ts'
import type { PartialState } from './state.ts'
import { readJson, removeQuiet, writeJsonAtomic } from './state.ts'

const DEFAULT_RANGE_SIZE = 16 * 1024 * 1024
const DEFAULT_MAX_CONCURRENT_RANGES = 4
const IDLE_TIMEOUT_MS = 30_000
const MAX_ATTEMPTS = 4
const PROGRESS_THROTTLE_MS = 250

/** Thrown for conditions worth retrying (network hiccup, 5xx, 429, idle stall, short read); `retryAfterMs` is the server's own wait. */
class RetryableError extends Error {
  constructor(message: string, readonly retryAfterMs: number | null = null) {
    super(message)
  }
}

/** Statuses a range is fetched again after (timeouts, rate limits, server trouble), as the HTTP client retries them. */
const RETRY_STATUS = new Set([408, 425, 429, 500, 502, 503, 504])
/** The longest wait a server's Retry-After can impose before one attempt. */
const MAX_RETRY_AFTER_MS = 60_000

/** The HTTP status of an error a byte source threw (`HttpError`), and the wait its server asked for. */
function statusOf(err: unknown): { status: number; retryAfterMs: number | null; url: string } | null {
  const value = err as { status?: unknown; retryAfterMs?: unknown; url?: unknown } | null
  if (!value || typeof value.status !== 'number') return null
  return { status: value.status, retryAfterMs: typeof value.retryAfterMs === 'number' ? value.retryAfterMs : null, url: typeof value.url === 'string' ? value.url : '' }
}

const hostOf = (url: string) => {
  try {
    return new URL(url).host
  } catch {
    return ''
  }
}

/** Why an attempt failed, in words for the job: the host and status for a refusal, else the error itself. */
function waitReason(err: unknown): string {
  const http = statusOf(err)
  if (http) return `${hostOf(http.url) || 'the server'}: HTTP ${http.status}${http.status === 429 ? ' (rate limit)' : ''}`
  return err instanceof Error ? err.message : String(err)
}

function backoffMs(attempt: number): number {
  const base = Math.min(500 * 2 ** attempt, 8_000)
  return base + Math.floor(Math.random() * 250)
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms)
    signal?.addEventListener('abort', () => {
      clearTimeout(t)
      reject(signal.reason)
    }, { once: true })
  })
}

/** Parses `bytes <start>-<end>/<size-or-*>`; returns null when unparsable. */
function parseContentRange(header: string | null): { start: number; end: number; size: number | null } | null {
  if (!header) return null
  const m = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(header.trim())
  if (!m) return null
  return { start: Number(m[1]), end: Number(m[2]), size: m[3] === '*' ? null : Number(m[3]) }
}

type ProgressState = { bytesDone: number; bytesTotal: number | null; wireBytes: number; lastEmit: number; lastStage: FileProgress['stage'] | null }

function emitProgress(sink: ((p: FileProgress) => void) | undefined, state: ProgressState, stage: FileProgress['stage'], force: boolean) {
  if (!sink) return
  const now = Date.now()
  const stageChanged = state.lastStage !== stage
  if (!force && !stageChanged && now - state.lastEmit < PROGRESS_THROTTLE_MS) return
  state.lastStage = stage
  state.lastEmit = now
  sink({ bytesDone: state.bytesDone, bytesTotal: state.bytesTotal, wireBytes: state.wireBytes, stage })
}

/** Reads a body into a file handle at `start`, with an idle timeout; returns bytes written. */
async function writeBodyToFile(
  body: ReadableStream<Uint8Array>,
  file: FileHandle,
  start: number,
  expectedLength: number | null,
  signal: AbortSignal,
  onChunk: (n: number) => void,
): Promise<number> {
  const reader = body.getReader()
  let written = 0
  try {
    while (true) {
      signal.throwIfAborted()
      let timer: ReturnType<typeof setTimeout> | undefined
      const chunk = await Promise.race([
        reader.read(),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new RetryableError('idle timeout waiting for data')), IDLE_TIMEOUT_MS)
        }),
      ]).finally(() => clearTimeout(timer))
      if (chunk.done) break
      const value = chunk.value
      if (value && value.length > 0) {
        let offset = 0
        while (offset < value.length) {
          const { bytesWritten } = await file.write(value, offset, value.length - offset, start + written + offset)
          offset += bytesWritten
        }
        written += value.length
        onChunk(value.length)
      }
      if (expectedLength !== null && written >= expectedLength) break
    }
  } finally {
    try {
      await reader.cancel()
    } catch {
      // already closed
    }
  }
  if (expectedLength !== null && written < expectedLength) {
    throw new RetryableError(`short read: got ${written} of ${expectedLength} bytes`)
  }
  return written
}

/** Runs `worker` over `items` with up to `limit` concurrent in-flight calls; aborts the rest on first failure. */
async function runPool<T>(items: T[], limit: number, worker: (item: T) => Promise<void>): Promise<void> {
  if (items.length === 0) return
  let idx = 0
  let stopped = false
  let firstError: unknown

  async function runOne() {
    while (!stopped && idx < items.length) {
      const item = items[idx++]
      try {
        await worker(item)
      } catch (err) {
        stopped = true
        firstError = err
        throw err
      }
    }
  }

  const workers = Array.from({ length: Math.min(limit, items.length) }, () => runOne())
  const results = await Promise.allSettled(workers)
  if (firstError !== undefined) throw firstError
  const rejected = results.find((r): r is PromiseRejectedResult => r.status === 'rejected')
  if (rejected) throw rejected.reason
}

type FetchOutcome = { kind: 'ranged'; start: number; end: number } | { kind: 'whole' }

/** Fetches one logical unit (a range, or — only for a fresh index 0 — possibly the whole body) with bounded retries. */
async function fetchWithRetry(
  source: ByteSource,
  range: { start: number; end: number } | null,
  allowWholeBodyFallback: boolean,
  file: FileHandle,
  outerSignal: AbortSignal,
  onChunk: (n: number) => void,
  onWait?: (wait: TransferWait) => void,
): Promise<FetchOutcome> {
  let lastErr: unknown
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    outerSignal.throwIfAborted()
    const attemptController = new AbortController()
    const signal = AbortSignal.any([outerSignal, attemptController.signal])
    try {
      const res = await source.get(range, signal, onWait)
      if (range === null) {
        if (!res.ok) throw classifyStatus(res)
        const total = res.headers.get('content-length')
        const expected = total ? Number(total) : null
        if (!res.body) throw new RetryableError('empty body')
        await writeBodyToFile(res.body, file, 0, expected, signal, onChunk)
        return { kind: 'whole' }
      }
      if (res.status === 206) {
        const cr = parseContentRange(res.headers.get('content-range'))
        if (!cr || cr.start !== range.start || cr.end !== range.end) {
          await res.body?.cancel().catch(() => {})
          throw new Error(
            `invalid Content-Range for bytes=${range.start}-${range.end}: ${res.headers.get('content-range')}`,
          )
        }
        if (!res.body) throw new RetryableError('empty body')
        await writeBodyToFile(res.body, file, range.start, range.end - range.start + 1, signal, onChunk)
        return { kind: 'ranged', start: range.start, end: range.end }
      }
      if (res.status === 200 && allowWholeBodyFallback) {
        if (!res.body) throw new RetryableError('empty body')
        const total = res.headers.get('content-length')
        const expected = total ? Number(total) : null
        await writeBodyToFile(res.body, file, 0, expected, signal, onChunk)
        return { kind: 'whole' }
      }
      await res.body?.cancel().catch(() => {})
      // a server that ignores Range (a re-signed CDN link on resume) sends the whole file: the caller fetches it whole
      if (res.status === 200) throw new RangeIgnoredError()
      throw classifyStatus(res)
    } catch (err) {
      lastErr = err
      if (!isTransientStatus(err)) throw err
      if (attempt < MAX_ATTEMPTS - 1) {
        // at least as long as the server asked (its Retry-After), else the backoff
        const asked = err instanceof RetryableError ? err.retryAfterMs : statusOf(err)?.retryAfterMs ?? null
        const delay = Math.max(backoffMs(attempt), Math.min(asked ?? 0, MAX_RETRY_AFTER_MS))
        onWait?.({ reason: waitReason(err), untilMs: Date.now() + delay })
        await sleep(delay, outerSignal)
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr))
}

/** The server answered a range with the whole body (200): the download starts over as one stream. */
class RangeIgnoredError extends Error {
  constructor() {
    super('the server ignored the byte range')
  }
}

class StatusError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

function classifyStatus(res: Response): Error {
  const msg = `unexpected status ${res.status} ${res.statusText}`
  if (res.status === 429 || res.status >= 500) {
    const seconds = Number(res.headers.get('retry-after'))
    return new RetryableError(msg, Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : null)
  }
  return new StatusError(res.status, msg)
}

function isTransientStatus(err: unknown): boolean {
  if (err instanceof RetryableError) return true
  const http = statusOf(err)
  return http !== null && RETRY_STATUS.has(http.status)
}

export async function downloadFile(request: TransferRequest, signal: AbortSignal): Promise<TransferResult> {
  signal.throwIfAborted()
  const { source, dest } = request
  const rangeSize = request.rangeSize ?? source.rangeSize ?? DEFAULT_RANGE_SIZE
  const maxConcurrentRanges = request.maxConcurrentRanges ?? source.maxConcurrentRanges ?? DEFAULT_MAX_CONCURRENT_RANGES
  const id = destId(dest)
  const partialDir = request.partialDir
  await mkdir(partialDir, { recursive: true })
  const partialPath = join(partialDir, `${id}.partial`)
  const statePath = join(partialDir, `${id}.state.json`)
  const lockPath = join(partialDir, `${id}.lock`)

  return await withLock(lockPath, async () => {
    const progress: ProgressState = { bytesDone: 0, bytesTotal: source.size, wireBytes: 0, lastEmit: 0, lastStage: null }
    // a wait is told once when it starts (each retry tells its own) and ends as soon as data flows again
    let waiting = false
    const onWait = (wait: TransferWait) => {
      waiting = true
      request.onWait?.(wait)
    }
    const onChunk = (n: number) => {
      if (waiting) {
        waiting = false
        request.onWait?.(null)
      }
      progress.bytesDone += n
      progress.wireBytes += n
      emitProgress(request.onProgress, progress, 'downloading', false)
    }

    // 1. Already published and valid?
    const already = await verifyExistingDest(dest, source)
    if (already) {
      await removeQuiet(partialPath)
      await removeQuiet(statePath)
      return { path: dest, size: already.size, sha256: already.sha256, resumed: false, reused: true }
    }

    // 2. Load or create resume state.
    let state = await readJson<PartialState>(statePath)
    let resumed = false
    const mode: 'ranged' | 'single' = source.size === null ? 'single' : 'ranged'
    if (state && (state.dest !== dest || (source.size !== null && state.size !== source.size) || state.mode !== mode)) {
      // stale/mismatched state for this id; start clean
      await removeQuiet(partialPath)
      await removeQuiet(statePath)
      state = null
    }
    if (state) {
      resumed = true
    } else {
      const size = source.size
      const effectiveRangeSize = rangeSize
      const totalRanges = mode === 'ranged' ? Math.max(1, Math.ceil((size as number) / effectiveRangeSize)) : 0
      state = {
        schema: 1,
        dest,
        size,
        rangeSize: effectiveRangeSize,
        ranges: mode === 'ranged' ? new Array(totalRanges).fill(false) : [],
        mode,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
      }
      await writeJsonAtomic(statePath, state)
    }

    await mkdir(dirname(partialPath), { recursive: true })

    if (mode === 'ranged' && (state.size as number) === 0) {
      // Zero-byte file: nothing to range-fetch; just publish an empty file.
      const f = await open(partialPath, 'w')
      await f.close()
    } else if (mode === 'ranged') {
      const size = state.size as number
      // (Re)size the partial file to its final length up front.
      {
        const f = await open(partialPath, 'a+')
        try {
          await f.truncate(size)
        } finally {
          await f.close()
        }
      }

      const usedRangeSize = state.rangeSize
      const pending = state.ranges
        .map((done, i) => ({ done, i }))
        .filter((r) => !r.done)
        .map((r) => r.i)

      const bytesAlreadyDone = state.ranges.filter(Boolean).length * usedRangeSize
      progress.bytesDone = Math.min(bytesAlreadyDone, size)
      emitProgress(request.onProgress, progress, 'downloading', true)

      const rangeBounds = (i: number) => {
        const start = i * usedRangeSize
        const end = Math.min(start + usedRangeSize, size) - 1
        return { start, end }
      }

      // Index 0 gets one sequential attempt first: the server may ignore Range and send the whole body.
      const firstIsPending = pending.includes(0)
      let remaining = pending
      if (firstIsPending) {
        remaining = pending.filter((i) => i !== 0)
        const { start, end } = rangeBounds(0)
        const f = await open(partialPath, 'r+')
        try {
          const outcome = await fetchWithRetry(source, { start, end }, true, f, signal, onChunk, onWait)
          if (outcome.kind === 'whole') {
            state.ranges = state.ranges.map(() => true)
            remaining = []
          } else {
            state.ranges[0] = true
          }
        } finally {
          await f.close()
        }
        state.updatedAt = new Date().toISOString()
        await writeJsonAtomic(statePath, state)
      }

      try {
      await runPool(remaining, maxConcurrentRanges, async (i) => {
        const { start, end } = rangeBounds(i)
        const f = await open(partialPath, 'r+')
        try {
          await fetchWithRetry(source, { start, end }, false, f, signal, onChunk, onWait)
        } finally {
          await f.close()
        }
        state!.ranges[i] = true
        state!.updatedAt = new Date().toISOString()
        await writeJsonAtomic(statePath, state!)
      })
      } catch (err) {
        if (!(err instanceof RangeIgnoredError)) throw err
        // start over as one whole-body stream over the same partial file
        progress.bytesDone = 0
        emitProgress(request.onProgress, progress, 'downloading', true)
        const f = await open(partialPath, 'r+')
        try {
          await fetchWithRetry(source, null, true, f, signal, onChunk, onWait)
        } finally {
          await f.close()
        }
        state.ranges = state.ranges.map(() => true)
        state.updatedAt = new Date().toISOString()
        await writeJsonAtomic(statePath, state)
      }
    } else {
      // Unknown size: one whole-body stream.
      const f = await open(partialPath, 'w+')
      try {
        await fetchWithRetry(source, null, true, f, signal, onChunk, onWait)
      } finally {
        await f.close()
      }
      const st = await fsStat(partialPath)
      state.size = st.size
      progress.bytesTotal = st.size
      await writeJsonAtomic(statePath, state)
    }

    // 3. Verify.
    emitProgress(request.onProgress, progress, 'verifying', true)
    const finalSize = (await fsStat(partialPath)).size
    const sha256 = await hashFile(partialPath, { signal })
    if (source.sha256) {
      if (sha256 !== source.sha256) {
        await removeQuiet(partialPath)
        await removeQuiet(statePath)
        throw new Error(`sha256 mismatch for ${dest}: expected ${source.sha256}, got ${sha256}`)
      }
    } else if (source.gitOid) {
      const oid = await gitBlobSha1(partialPath, finalSize, { signal })
      if (oid !== source.gitOid) {
        await removeQuiet(partialPath)
        await removeQuiet(statePath)
        throw new Error(`git blob sha1 mismatch for ${dest}: expected ${source.gitOid}, got ${oid}`)
      }
    } else if (source.size !== null && finalSize !== source.size) {
      await removeQuiet(partialPath)
      await removeQuiet(statePath)
      throw new Error(`size mismatch for ${dest}: expected ${source.size}, got ${finalSize}`)
    }

    // 4. Publish.
    await mkdir(dirname(dest), { recursive: true })
    await rename(partialPath, dest)
    await removeQuiet(statePath)

    progress.bytesDone = finalSize
    progress.bytesTotal = finalSize
    emitProgress(request.onProgress, progress, 'done', true)

    return { path: dest, size: finalSize, sha256, resumed, reused: false }
  })
}

async function verifyExistingDest(
  dest: string,
  source: ByteSource,
): Promise<{ size: number; sha256: string } | null> {
  let stat: Stats
  try {
    stat = await fsStat(dest)
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') return null
    throw err
  }
  if (!stat.isFile()) return null
  if (source.sha256) {
    const sha256 = await hashFile(dest)
    if (sha256 !== source.sha256) return null
    return { size: stat.size, sha256 }
  }
  if (source.gitOid) {
    const oid = await gitBlobSha1(dest, stat.size)
    if (oid !== source.gitOid) return null
    return { size: stat.size, sha256: await hashFile(dest) }
  }
  if (source.size !== null && stat.size !== source.size) return null
  return { size: stat.size, sha256: await hashFile(dest) }
}

export { destId } from './hash.ts'
