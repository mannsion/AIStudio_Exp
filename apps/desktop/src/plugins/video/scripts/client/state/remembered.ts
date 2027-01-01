import type { PluginHost } from '~/lib/plugins/host/contracts'

/**
 * A session's remembered view state (the open view, the selected shot, the World's tab and entity, the Shots size, the Timeline
 * zoom, the Outline's folds): the plugin's remembered values are one flat list with a hard cap on entries and on each value's
 * length (policies `ui.remembered`), shared by the whole app, so a session keeps all of its choices in ONE entry, `scripts:<session>`:
 * a JSON object of key → JSON text. Reading a key redraws only the part that reads it (hooks.ts compares that key's text), writing
 * moves the key to the end, and when the entry would pass its length the oldest keys go. Only the newest sessions keep an entry.
 */
const SESSIONS = 24
/** A little under `ui.remembered.valueChars`' default of 16,384. */
const LIMIT = 15_000
const INDEX = 'scripts:sessions'
const entryKey = (sessionId: string) => `scripts:${sessionId}`

type Entry = Readonly<Record<string, string>>
const NOTHING: Entry = {}
const parsed = new Map<string, Entry>()

function entryOf(text: string): Entry {
  if (!text) return NOTHING
  const known = parsed.get(text)
  if (known) return known
  let entry: Entry = NOTHING
  try {
    const value: unknown = JSON.parse(text)
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      entry = Object.fromEntries(Object.entries(value).filter((pair): pair is [string, string] => typeof pair[1] === 'string'))
    }
  } catch { /* an unreadable entry reads as empty */ }
  if (parsed.size >= 32) parsed.delete(parsed.keys().next().value!)
  parsed.set(text, entry)
  return entry
}

/** The JSON text remembered under `key` for a session, or undefined. */
export function readSessionKey(host: PluginHost, sessionId: string, key: string): string | undefined {
  return entryOf(host.state.get(entryKey(sessionId), ''))[key]
}

/** Remembers the JSON text of `key` for a session (undefined forgets it). A value too long to keep is not kept. */
export function writeSessionKey(host: PluginHost, sessionId: string, key: string, text: string | undefined) {
  const name = entryKey(sessionId)
  const before = host.state.get(name, '')
  const entry: Record<string, string> = { ...entryOf(before) }
  delete entry[key]
  if (text !== undefined) entry[key] = text
  let json = JSON.stringify(entry)
  const names = Object.keys(entry)
  // the oldest choices go first, never the one just written (it is last)
  while (json.length > LIMIT && names.length > 1) {
    delete entry[names.shift()!]
    json = JSON.stringify(entry)
  }
  if (json.length > LIMIT) return
  const next = Object.keys(entry).length ? json : ''
  if (next === before) return
  host.state.remember(name, next)
  keepNewest(host, sessionId)
}

/** The sessions that keep an entry, newest first: the 25th forgets its choices. */
function keepNewest(host: PluginHost, sessionId: string) {
  let order: string[] = []
  try {
    const value: unknown = JSON.parse(host.state.get(INDEX, '[]'))
    if (Array.isArray(value)) order = value.filter((id): id is string => typeof id === 'string')
  } catch { /* start the list again */ }
  if (order[0] === sessionId) return
  const next = [sessionId, ...order.filter((id) => id !== sessionId)]
  for (const old of next.slice(SESSIONS)) host.state.remember(entryKey(old), '')
  host.state.remember(INDEX, JSON.stringify(next.slice(0, SESSIONS)))
}

/** The JSON text parsed, or `fallback` when there is none or it does not read. */
export function parseRemembered<T>(text: string | undefined, fallback: T): T {
  if (!text) return fallback
  try { return JSON.parse(text) as T } catch { return fallback }
}

/**
 * A remembered value read back in the shape of its fallback: a list for a list, an object (the fallback's fields under the stored
 * ones) for an object, the same kind of value otherwise; anything else (a value kept by an older page, or edited) reads as the
 * fallback. A null fallback takes any value but an object or a list.
 */
export function rememberedShape<T>(value: unknown, fallback: T): T {
  if (fallback === null) return (value === null || typeof value !== 'object' ? value : fallback) as T
  if (Array.isArray(fallback)) return (Array.isArray(value) ? value : fallback) as T
  if (typeof fallback === 'object') {
    return (value !== null && typeof value === 'object' && !Array.isArray(value) ? { ...fallback, ...value } : fallback) as T
  }
  return (typeof value === typeof fallback ? value : fallback) as T
}
