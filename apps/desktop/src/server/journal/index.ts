import type { JsonObject, JsonValue } from '~/lib/json'
import { matchesJournal } from '~/lib/journal'
import type { JournalEntry } from '~/lib/journal/types'
import { cleanStorePath, type Files } from '../storage/file-store'

/**
 * Journals on disk: `journal.jsonl` beside a subject's document, one JSON object per line,
 * appended in the order things happen. The FileStore has no append, so an append reads the file, adds its lines and writes it
 * whole, inside the store's queue; a journal never grows past `JOURNAL_BYTES` (when it would, its oldest lines go, whole lines
 * only, down to three quarters of that), and every read is bounded by the same ceiling. A line that is not an entry is skipped.
 * Callers never append from inside the store's queue (it is not re-entrant): they append once their own write is done.
 */

/** The most a journal file holds. */
export const JOURNAL_BYTES = 16 * 1024 * 1024
const KEEP_BYTES = Math.floor(JOURNAL_BYTES * 0.75)
/** The most entries one read returns. */
export const JOURNAL_PAGE_MAX = 500
const JOURNAL_PAGE_DEFAULT = 50

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export type JournalQuery = { limit?: number; query?: string | null; before?: number | null }

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

/** The journal's text; a file above the ceiling is read from its newest part (its first, partial, line dropped). */
async function readText(files: Files, path: string): Promise<string> {
  const clean = cleanStorePath(path)
  const stat = files.store.stat ? await files.store.stat(clean) : null
  if (stat && stat.size > JOURNAL_BYTES && files.store.openRead) {
    const stream = await files.store.openRead(clean, { start: stat.size - JOURNAL_BYTES })
    if (!stream) return ''
    const text = decoder.decode(new Uint8Array(await new Response(stream).arrayBuffer()))
    return text.slice(text.indexOf('\n') + 1)
  }
  const bytes = await files.store.read(clean, JOURNAL_BYTES)
  return bytes ? decoder.decode(bytes) : ''
}

/** One line as an entry in its shape, or null when it is not one. */
function parseLine(line: string): JournalEntry | null {
  try {
    const value: unknown = JSON.parse(line)
    if (!isObject(value) || typeof value.at !== 'number' || !Number.isFinite(value.at) || typeof value.action !== 'string') return null
    const text = (field: unknown) => typeof field === 'string' ? field : null
    return {
      at: value.at, by: value.by === 'user' || value.by === 'agent' ? value.by : 'system', turn: text(value.turn), area: text(value.area), action: value.action,
      target: text(value.target), args: plainArgs(isObject(value.args) ? value.args : {}), result: text(value.result),
    }
  } catch { return null }
}

/** Adds entries (one, or several that happened together) to the end of the journal at `path`. */
export async function appendJournal(files: Files, path: string, entry: JournalEntry | readonly JournalEntry[]): Promise<void> {
  const entries = 'action' in entry ? [entry] : entry
  if (!entries.length) return
  const added = encoder.encode(entries.map((item) => `${JSON.stringify(item)}\n`).join(''))
  await files.serial(async () => {
    const before = encoder.encode(await readText(files, path))
    const separator = before.byteLength && before[before.byteLength - 1] !== 10 ? 1 : 0
    const whole = new Uint8Array(before.byteLength + separator + added.byteLength)
    whole.set(before)
    if (separator) whole[before.byteLength] = 10
    whole.set(added, before.byteLength + separator)
    let from = 0
    if (whole.byteLength > JOURNAL_BYTES) {
      // the oldest lines go: from a line start at or after the point that leaves KEEP_BYTES, never into the lines just added
      from = Math.min(whole.byteLength - KEEP_BYTES, whole.byteLength - added.byteLength)
      while (from > 0 && whole[from - 1] !== 10) from++
    }
    await files.writeBytes(path, from ? whole.slice(from) : whole, 'application/x-ndjson', JOURNAL_BYTES * 2)
  })
}

/**
 * The entries of the journal at `path`, oldest first within the window asked for: the newest `limit` (50 by default, 500 at most)
 * that happened before `before` (a time) and contain every word of `query` (see `matchesJournal`).
 */
export async function readJournal(files: Files, path: string, query: JournalQuery = {}): Promise<JournalEntry[]> {
  const limit = Math.min(JOURNAL_PAGE_MAX, Math.max(1, Math.floor(query.limit ?? JOURNAL_PAGE_DEFAULT)))
  const lines = (await readText(files, path)).split('\n')
  const found: JournalEntry[] = []
  for (let index = lines.length - 1; index >= 0 && found.length < limit; index--) {
    const line = lines[index]!
    if (!line.trim()) continue
    const entry = parseLine(line)
    if (!entry) continue
    if (query.before != null && entry.at >= query.before) continue
    if (query.query && !matchesJournal(entry, query.query)) continue
    found.push(entry)
  }
  return found.reverse()
}

// ---- Arguments ------------------------------------------------------------------------------------------

const STRING_MAX = 400
const KEYS_MAX = 40
const ITEMS_MAX = 50
const DEPTH_MAX = 5

/** A value as plain JSON a journal line can carry: media bytes as their size, long text cut, big lists and objects shortened, nothing that is not data. */
function plain(value: unknown, depth: number): JsonValue | undefined {
  if (value === null || typeof value === 'boolean') return value
  if (typeof value === 'number') return Number.isFinite(value) ? value : null
  if (typeof value === 'string') return value.length > STRING_MAX ? `${value.slice(0, STRING_MAX - 1)}…` : value
  if (value instanceof Uint8Array || value instanceof ArrayBuffer) return { bytes: value.byteLength }
  if (typeof Blob !== 'undefined' && value instanceof Blob) return { bytes: value.size }
  if (depth >= DEPTH_MAX) return null
  if (Array.isArray(value)) return value.slice(0, ITEMS_MAX).map((item) => plain(item, depth + 1) ?? null)
  if (isObject(value)) {
    const out: JsonObject = {}
    for (const [key, item] of Object.entries(value).slice(0, KEYS_MAX)) {
      const kept = plain(item, depth + 1)
      if (kept !== undefined && typeof item !== 'function') out[key] = kept
    }
    return out
  }
  return undefined
}

/** A call's arguments as the journal keeps them (`JournalEntry.args`): plain JSON, bounded, without media bytes. */
export function plainArgs(args: Record<string, unknown> | undefined): JsonObject {
  const kept = plain(args ?? {}, 0)
  return kept !== null && typeof kept === 'object' && !Array.isArray(kept) ? kept : {}
}
