import { mkdirSync } from 'node:fs'
import { DatabaseSync } from 'node:sqlite'
import { dirname } from 'node:path'

/**
 * What the server's own SQLite files share (the source cache, the research notes): opened with their folder made and
 * write-ahead logging, so a search reading the file never waits for an answer being stored; a layout version a newer
 * weightroom may have raised; transactions; and full-text queries made from a person's words.
 */

/** Opens `path`; a file whose `user_version` is above `schema` (a newer weightroom wrote it) is refused with `newer`'s message. */
export function openSqlite(path: string, schema: number, newer: (version: number) => string): DatabaseSync {
  mkdirSync(dirname(path), { recursive: true })
  const db = new DatabaseSync(path)
  db.exec('pragma journal_mode = wal')
  db.exec('pragma synchronous = normal')
  db.exec('pragma busy_timeout = 5000')
  const version = (db.prepare('pragma user_version').get() as { user_version: number }).user_version
  if (version > schema) {
    db.close()
    throw new Error(newer(version))
  }
  return db
}

/** Runs `work` in one transaction: all of it is written, or nothing when it throws. */
export function transaction<T>(db: DatabaseSync, work: () => T): T {
  db.exec('begin')
  try {
    const result = work()
    db.exec('commit')
    return result
  } catch (error) {
    db.exec('rollback')
    throw error
  }
}

/** An FTS5 query matching every word as a prefix ("painterly fantasy" → `"painterly"* "fantasy"*`); null without words. */
export function ftsQuery(text: string): string | null {
  const words = text.split(/[^\p{L}\p{N}_-]+/u).map((word) => word.trim()).filter(Boolean)
  return words.length ? words.map((word) => `"${word.replaceAll('"', '""')}"*`).join(' ') : null
}
