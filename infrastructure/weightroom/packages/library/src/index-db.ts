import { rmSync } from 'node:fs'
import { mkdir, stat } from 'node:fs/promises'
import { DatabaseSync } from 'node:sqlite'
import type { ModelRecord } from '../../core/mod.ts'
import { indexPath } from './paths.ts'
import { readAllRecords } from './records.ts'
import { buildSummary, recordNsfw, searchTextFor } from './summary.ts'

/** Bumped whenever the stored summary changes shape, so an older index is rebuilt from `records/`. 2: `sourceRef`. 3: `nsfw` is the effective flag (override, source, terms). */
export const INDEX_SCHEMA_VERSION = 5

const SCHEMA = `
CREATE TABLE IF NOT EXISTS schema_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS records (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,
  family TEXT,
  format TEXT NOT NULL,
  source TEXT NOT NULL,
  nsfw INTEGER NOT NULL,
  size INTEGER NOT NULL,
  sha256 TEXT,
  searchText TEXT NOT NULL,
  createdAt TEXT NOT NULL,
  updatedAt TEXT NOT NULL,
  summaryJson TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS record_tags (recordId TEXT NOT NULL, tag TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS record_links (recordId TEXT NOT NULL, view TEXT NOT NULL, folder TEXT NOT NULL, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS view_entries (view TEXT NOT NULL, entryPath TEXT NOT NULL, recordId TEXT NOT NULL, PRIMARY KEY (view, entryPath));
CREATE INDEX IF NOT EXISTS idx_records_kind ON records(kind);
CREATE INDEX IF NOT EXISTS idx_records_family ON records(family);
CREATE INDEX IF NOT EXISTS idx_records_source ON records(source);
CREATE INDEX IF NOT EXISTS idx_record_tags_tag ON record_tags(tag);
CREATE INDEX IF NOT EXISTS idx_record_tags_id ON record_tags(recordId);
CREATE INDEX IF NOT EXISTS idx_records_sha256 ON records(sha256);
`

export class IndexDb {
  constructor(public readonly db: DatabaseSync) {}

  close() {
    this.db.close()
  }

  deleteRecord(id: string) {
    this.db.prepare('DELETE FROM records WHERE id = ?').run(id)
    this.db.prepare('DELETE FROM record_tags WHERE recordId = ?').run(id)
    this.db.prepare('DELETE FROM record_links WHERE recordId = ?').run(id)
    // `view_entries` is NOT touched here: it is syncViews' own bookkeeping of what it created on
    // disk, and syncViews (called right after remove()) needs the old rows to notice this record's
    // links are no longer desired and clean them up. See setViewEntries/listViewEntries.
  }

  upsertRecord(record: ModelRecord) {
    this.deleteRecord(record.id)
    const sha256 = record.files.find((f) => f.sha256)?.sha256 ?? null
    const summary = JSON.stringify(buildSummary(record))
    this.db.prepare(
      `INSERT INTO records (id, name, kind, family, format, source, nsfw, size, sha256, searchText, createdAt, updatedAt, summaryJson)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      record.id,
      record.name,
      record.classification.kind,
      record.classification.family,
      record.classification.format,
      record.source.type,
      recordNsfw(record) ? 1 : 0,
      record.files.reduce((sum, f) => sum + f.size, 0),
      sha256,
      searchTextFor(record),
      record.createdAt,
      record.updatedAt,
      summary,
    )
    const tagStmt = this.db.prepare('INSERT INTO record_tags (recordId, tag) VALUES (?, ?)')
    for (const tag of record.tags ?? []) tagStmt.run(record.id, tag.toLowerCase())
    const linkStmt = this.db.prepare('INSERT INTO record_links (recordId, view, folder, name) VALUES (?, ?, ?, ?)')
    for (const link of record.links ?? []) {
      linkStmt.run(record.id, link.view, link.folder, link.name)
    }
  }

  findBySha256(sha256: string): string | null {
    const row = this.db.prepare('SELECT id FROM records WHERE sha256 = ? LIMIT 1').get(sha256) as
      | { id: string }
      | undefined
    return row?.id ?? null
  }

  /** `view_entries` is syncViews' own bookkeeping of what it created last time (not touched by upsertRecord). */
  listViewEntries(view: string): { entryPath: string; recordId: string }[] {
    return this.db.prepare('SELECT entryPath, recordId FROM view_entries WHERE view = ?').all(view) as unknown as {
      entryPath: string
      recordId: string
    }[]
  }

  setViewEntries(view: string, entries: { entryPath: string; recordId: string }[]) {
    this.db.exec('BEGIN')
    try {
      this.db.prepare('DELETE FROM view_entries WHERE view = ?').run(view)
      const stmt = this.db.prepare('INSERT INTO view_entries (view, entryPath, recordId) VALUES (?, ?, ?)')
      for (const e of entries) stmt.run(view, e.entryPath, e.recordId)
      this.db.exec('COMMIT')
    } catch (err) {
      this.db.exec('ROLLBACK')
      throw err
    }
  }
}

export function openIndexDb(home: string): IndexDb {
  const db = new DatabaseSync(indexPath(home))
  db.exec(SCHEMA)
  const row = db.prepare('SELECT value FROM schema_info WHERE key = ?').get('version') as
    | { value: string }
    | undefined
  if (!row) {
    db.prepare('INSERT INTO schema_info (key, value) VALUES (?, ?)').run('version', String(INDEX_SCHEMA_VERSION))
  }
  return new IndexDb(db)
}

/** Opens the index, rebuilding it from `records/` when the file is missing or its schema is outdated. */
export async function openOrRebuildIndex(home: string): Promise<IndexDb> {
  let needsRebuild = false
  try {
    await stat(indexPath(home))
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') needsRebuild = true
    else throw err
  }
  if (!needsRebuild) {
    const probe = openIndexDb(home)
    const row = probe.db.prepare('SELECT value FROM schema_info WHERE key = ?').get('version') as
      | { value: string }
      | undefined
    if (!row || Number(row.value) !== INDEX_SCHEMA_VERSION) needsRebuild = true
    if (!needsRebuild) return probe
    probe.close()
  }
  return await rebuildIndex(home)
}

export async function rebuildIndex(home: string): Promise<IndexDb> {
  await mkdir(home, { recursive: true })
  // Start from a clean file so a corrupt or outdated index never lingers.
  try {
    rmSync(indexPath(home))
  } catch (err) {
    if (!((err as NodeJS.ErrnoException)?.code === 'ENOENT')) throw err
  }
  const indexDb = openIndexDb(home)
  const records = await readAllRecords(home)
  indexDb.db.exec('BEGIN')
  try {
    for (const record of records) indexDb.upsertRecord(record)
    indexDb.db.exec('COMMIT')
  } catch (err) {
    indexDb.db.exec('ROLLBACK')
    throw err
  }
  return indexDb
}
