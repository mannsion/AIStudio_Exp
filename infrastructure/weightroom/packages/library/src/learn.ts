import { readFile } from 'node:fs/promises'
import type { LearnDeps, LearningState, ModelRecord, SourcePage } from '../../core/mod.ts'
import { readJson } from './atomic.ts'
import type { LibraryContext } from './library.ts'
import { cardPath, pagePath } from './paths.ts'
import { listRecordIds, readRecord, writeRecord } from './records.ts'

/** Attempts per learn when `LearnDeps.limits` says nothing (docs/compatibility.md §9); the waits between them are `limits.backoffMs` (default below). */
export const MAX_LEARN_ATTEMPTS = 3
const DEFAULT_BACKOFF_MS = [2_000, 8_000]

async function pageOf(ctx: LibraryContext, record: ModelRecord): Promise<SourcePage | null> {
  if (!record.page) return null
  try {
    return await readJson<SourcePage>(pagePath(ctx.home, record.id))
  } catch {
    return null
  }
}

async function cardOf(ctx: LibraryContext, record: ModelRecord): Promise<string | null> {
  if (!record.card) return null
  try {
    return await readFile(cardPath(ctx.home, record.id), 'utf8')
  } catch {
    return null
  }
}

/** A profile is stale once the page was fetched after it was written (a resync brought new text); an unfinished or failed one is not "done". */
function needsLearn(record: ModelRecord, page: SourcePage | null): boolean {
  if (!record.profile || record.learning?.state !== 'done') return true
  return Boolean(page && page.fetchedAt > record.profile.at)
}

/** Writes `change` onto the freshest copy of the record, so a user edit made while the assistant worked is not lost. */
async function patch(ctx: LibraryContext, id: string, change: Partial<Pick<ModelRecord, 'profile' | 'learning'>>): Promise<ModelRecord> {
  const current = await readRecord(ctx.home, id)
  if (!current) throw new Error(`no such record: ${id}`)
  const next: ModelRecord = { ...current, ...change }
  await writeRecord(ctx.home, next)
  // the list carries what the profile says (recommended strength, negative, recipe steps, warnings): keep it current
  if (change.profile !== undefined) ctx.indexDb.upsertRecord(next)
  return next
}

function state(value: LearningState['state'], attempts: number, error?: string, permanent = false): LearningState {
  return { state: value, attempts, at: new Date().toISOString(), ...(error ? { error } : {}), ...(permanent ? { permanent: true } : {}) }
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason)
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal.reason)
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * Runs the assistant on one record and keeps the result on it (`profile`, `learning`). A transient failure retries with
 * backoff up to `limits.attempts`; a permanent one (`transient: false`) is recorded at once with `permanent`. The record's
 * files are never touched, and an assistant failure never throws. An abort (pause, shutdown, cancel) is not a failure: the
 * record goes back to `pending` and the abort is rethrown, so the next run picks it up again.
 */
export async function learn(
  ctx: LibraryContext, id: string, options: { assistant: LearnDeps; force?: boolean; signal: AbortSignal },
): Promise<ModelRecord> {
  let record = await readRecord(ctx.home, id)
  if (!record) throw new Error(`no such record: ${id}`)
  const page = await pageOf(ctx, record)
  if (!options.force && !needsLearn(record, page)) return record
  const card = await cardOf(ctx, record)
  const { assistant, signal } = options
  const backoff = assistant.backoffMs ?? assistant.limits?.backoffMs ?? DEFAULT_BACKOFF_MS
  const attempts = Math.max(1, assistant.limits?.attempts ?? MAX_LEARN_ATTEMPTS)

  /** an interruption puts the record back in the queue (no error, not counted) and passes the abort on */
  const interrupted = async (attempt: number, cause: unknown): Promise<never> => {
    await patch(ctx, id, { learning: state('pending', Math.max(0, attempt - 1)) })
    throw signal.reason ?? cause
  }

  for (let attempt = 1; attempt <= attempts; attempt++) {
    if (signal.aborted) return await interrupted(attempt, undefined)
    record = await patch(ctx, id, { learning: state('running', attempt) })
    let error: string
    let transient = true
    try {
      const result = await assistant.learnModel({
        record, page, card, fetch: assistant.fetch ?? ((input, init) => globalThis.fetch(input, init)), config: assistant.config, limits: assistant.limits, signal,
      })
      if (signal.aborted) return await interrupted(attempt, undefined)
      if (result.profile) return await patch(ctx, id, { profile: result.profile, learning: state('done', attempt) })
      error = result.error ?? 'The assistant returned no profile.'
      transient = result.transient !== false
    } catch (cause) {
      if (signal.aborted) return await interrupted(attempt, cause)
      error = cause instanceof Error ? cause.message : String(cause)
    }
    if (!transient) return await patch(ctx, id, { learning: state('failed', attempt, error, true) })
    if (attempt === attempts) return await patch(ctx, id, { learning: state('failed', attempt, error) })
    record = await patch(ctx, id, { learning: state('pending', attempt, error) })
    try {
      await wait(backoff[Math.min(attempt - 1, backoff.length - 1)] ?? 0, signal)
    } catch (cause) {
      return await interrupted(attempt + 1, cause)
    }
  }
  return record
}

/** Whether the record's last failure was permanent and nothing new (a resync) has arrived since: only an explicit re-learn retries it. */
export function isPermanentFailure(record: ModelRecord, page: SourcePage | null): boolean {
  const learning = record.learning
  return learning?.state === 'failed' && learning.permanent === true && !(page && page.fetchedAt > learning.at)
}

/**
 * The records to learn: those whose profile is missing, stale, failed or interrupted (what `learn-all` learns).
 * `skipPermanent` leaves out permanent failures (the automatic backfill); `all` lists every learnable record.
 */
export async function needsLearning(ctx: LibraryContext, options: { skipPermanent?: boolean; all?: boolean } = {}): Promise<string[]> {
  const ids: string[] = []
  for (const id of await listRecordIds(ctx.home)) {
    const record = await readRecord(ctx.home, id)
    // a model made here has no source page to learn from
    if (!record || record.source.type === 'local') continue
    const page = await pageOf(ctx, record)
    if (options.all || (needsLearn(record, page) && !(options.skipPermanent && isPermanentFailure(record, page)))) ids.push(id)
  }
  return ids
}
