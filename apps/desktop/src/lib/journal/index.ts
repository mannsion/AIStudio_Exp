import type { JournalEntry } from './types'

/**
 * The journal's pure side: an entry as one line for people and agents, and the search an agent's
 * `history` runs over entries. `src/server/journal/` appends and reads the files.
 */
export type { JournalEntry } from './types'

/** The most characters of an entry's arguments a line shows. */
const ARGS_CHARS = 140

/** Everything an entry says, lowercase, as one string to search. */
function haystack(entry: JournalEntry): string {
  return [entry.action, entry.target ?? '', entry.area ?? '', entry.by, entry.result ?? '', JSON.stringify(entry.args ?? {})].join(' ').toLowerCase()
}

/** Whether every word of `query` appears somewhere in the entry (action, target, area, who, result, arguments); an empty query matches all. */
export function matchesJournal(entry: JournalEntry, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return true
  const text = haystack(entry)
  return words.every((word) => text.includes(word))
}

/** One argument in a few characters: text cut short, a list as its length, an object as its keys. */
function argText(value: unknown): string {
  if (typeof value === 'string') return value.length > 40 ? `${value.slice(0, 39)}…` : value
  if (Array.isArray(value)) return `[${value.length}]`
  if (value && typeof value === 'object') return `{${Object.keys(value).slice(0, 4).join(',')}}`
  return String(value)
}

/** "2026-10-17 19:41 agent shots · shot.render shot-3 {preset=draft count=2} → 2 takes queued": one entry in a line. Times are UTC. */
export function journalLine(entry: JournalEntry): string {
  const stamp = new Date(entry.at).toISOString().slice(0, 16).replace('T', ' ')
  const args = Object.entries(entry.args ?? {}).map(([key, value]) => `${key}=${argText(value)}`).join(' ')
  const shown = args.length > ARGS_CHARS ? `${args.slice(0, ARGS_CHARS - 1)}…` : args
  return [
    stamp, entry.by, entry.area ? `${entry.area} ·` : '·', entry.action, entry.target ?? '', shown ? `{${shown}}` : '', entry.result ? `→ ${entry.result}` : '',
  ].filter(Boolean).join(' ')
}
