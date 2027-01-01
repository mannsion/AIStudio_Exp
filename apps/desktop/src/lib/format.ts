/**
 * The one set of text formatters for the UI. Import from here instead of keeping a local copy:
 *  - `errorMessage(cause)`  replaces every `errorText` / `cause instanceof Error ? cause.message : String(cause)`.
 *  - `plural(3, 'picture')` replaces each local `plural` (pass the plural as a third argument when it is not `word + 's'`).
 *  - `duration(ms)`         replaces `formatElapsed` (run-progress), `formatDuration` (models-gate, takes seconds: pass `seconds * 1000`)
 *                           and the Video `clock(ms)` where it means "how long a run took" ("45s", "1m 05s", "1h 02m").
 *  - `clock(seconds)`       is only for a position in media ("1:05", "1:05.250" with `{ ms: true }`); the Video `clock(ms)` and
 *                           `secondsText` that mean a media position become `clock(ms / 1000)`.
 *                           `{ tenths: true }` adds one decimal ("1:05.2").
 *  - `compactNumber(n)`     is a short count: 950, "1.2k", "3M", "1.5B".
 *  - `ago(at)` / `dateTime(at)` replace the Video Scratch `ago` / `dayTime` and the Hero Designer `age`.
 *  - `bytes(n)`             is `formatBytes` from `~/lib/utils` under its short name (both keep working).
 * Pure functions: no state, safe to call during render.
 */
import { formatBytes } from './utils'

export { formatBytes as bytes }

/** The message of anything thrown: an Error's message, a string as it is, else a sentence. */
export function errorMessage(cause: unknown): string {
  if (cause instanceof Error && cause.message) return cause.message
  if (typeof cause === 'string' && cause) return cause
  return 'Something went wrong.'
}

/** "1 picture" / "3 pictures". */
export function plural(count: number, word: string, pluralWord = `${word}s`): string {
  return `${count} ${count === 1 ? word : pluralWord}`
}

/** A length of time: "45s", "1m 05s", "1h 02m". */
export function duration(ms: number): string {
  const total = Math.max(0, Math.floor((Number.isFinite(ms) ? ms : 0) / 1000))
  const pad = (value: number) => String(value).padStart(2, '0')
  if (total >= 3600) return `${Math.floor(total / 3600)}h ${pad(Math.floor((total % 3600) / 60))}m`
  if (total >= 60) return `${Math.floor(total / 60)}m ${pad(total % 60)}s`
  return `${total}s`
}

/** A position in media: "1:05", "1:05.250" with `ms`, "1:05.2" with `tenths`, and "1:02:05" past an hour. */
export function clock(seconds: number, { ms = false, tenths = false }: { ms?: boolean; tenths?: boolean } = {}): string {
  const value = Math.max(0, Number.isFinite(seconds) ? seconds : 0)
  const whole = Math.floor(value)
  const pad = (number: number) => String(number).padStart(2, '0')
  const hours = Math.floor(whole / 3600)
  const minutes = Math.floor((whole % 3600) / 60)
  const text = hours ? `${hours}:${pad(minutes)}:${pad(whole % 60)}` : `${minutes}:${pad(whole % 60)}`
  if (ms) return `${text}.${String(Math.floor((value - whole) * 1000)).padStart(3, '0')}`
  return tenths ? `${text}.${Math.floor((value - whole) * 10)}` : text
}

/** A short count: 950, "1.2k", "12k", "3M", "1.5B" (one decimal below 10 of a unit, none above). */
export function compactNumber(value: number): string {
  if (!Number.isFinite(value)) return '0'
  const sign = value < 0 ? '-' : ''
  const abs = Math.abs(value)
  if (abs < 999.5) return `${sign}${Math.round(abs)}`
  const units = ['k', 'M', 'B']
  let scaled = abs / 1000
  let unit = 0
  const shown = (number: number) => number < 10 ? Math.round(number * 10) / 10 : Math.round(number)
  // 999.6k rounds to 1000k: it is 1M instead
  while (shown(scaled) >= 1000 && unit < units.length - 1) { scaled /= 1000; unit += 1 }
  return `${sign}${shown(scaled)}${units[unit]}`
}

/** "just now", "5 min ago", "3 h ago", "yesterday", then the date. */
export function ago(at: number, now = Date.now()): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000))
  if (seconds < 45) return 'just now'
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))} min ago`
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`
  if (seconds < 172800) return 'yesterday'
  return new Date(at).toLocaleDateString()
}

/** A date and time for a record: "Oct 15, 2026, 3:04 PM". */
export function dateTime(at: number): string {
  return new Date(at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}
