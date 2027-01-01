import { ulid } from 'ulid'
import { familiesWithin } from '../../core/src/families.ts'
import { checkedNote } from '../../core/src/research.ts'
import type { Kind, NotesQuery, NotesSummary, ResearchNote, ResearchNoteInput, ResearchVerdict, SourceId } from '../../core/src/types.ts'
import { ftsQuery, openSqlite, transaction } from './sqlite.ts'

/**
 * What was concluded about remote models, kept for every later look by any app or agent: research notes in
 * `<home>/state/research.sqlite` (state, not cache: deleting the source cache keeps them). One note per model, author
 * and topic; writing the same topic again replaces it. Each note keeps the model's name, kind, family and NSFW flag as
 * its page showed them when the note was written, so notes stay searchable by family and kind (and scoped) after the
 * source cache let the model go. Notes are full-text searchable over topic, text and prompting.
 */

const SCHEMA_VERSION = 1

/** The model a note is about, as its page shows it now (the server reads the page before it keeps a note). */
export type NotedModel = { id: string; name: string; kind: Kind | null; family: string | null; nsfw: boolean }

/** A notes search without its paging (the server pages after the scope is applied). */
export type NotesFilter = Omit<NotesQuery, 'limit' | 'offset'>

export type ResearchStore = {
  /** Keeps a note about `model` (its id replaces the input's), replacing the one with the same model, author and topic. */
  save(input: ResearchNoteInput, model: NotedModel): ResearchNote
  /** Deletes one note; false when there is no such note. */
  remove(id: string): boolean
  /** One model's notes, newest first. */
  forModel(source: SourceId, modelId: string): ResearchNote[]
  /** Per model (`source:id`): how many notes, by verdict; models without notes are left out. */
  summaries(models: readonly { source: SourceId; id: string }[]): Map<string, NotesSummary>
  /** Every note matching the filter: best match first with words, else newest first. */
  find(filter: NotesFilter): ResearchNote[]
  close(): void
}

type Row = {
  id: string; source: SourceId; model_id: string; version_id: string | null; model_name: string; kind: Kind | null; family: string | null; nsfw: number
  author: string; topic: string; verdict: ResearchVerdict; text: string; prompting: string | null; strength: number | null; created_at: number; updated_at: number
}

const COLUMNS = ['id', 'source', 'model_id', 'version_id', 'model_name', 'kind', 'family', 'nsfw', 'author', 'topic', 'verdict', 'text', 'prompting', 'strength', 'created_at', 'updated_at']

const noteOf = (row: Row): ResearchNote => ({
  id: row.id, source: row.source, modelId: row.model_id, versionId: row.version_id, modelName: row.model_name, kind: row.kind, family: row.family,
  nsfw: row.nsfw === 1, author: row.author, topic: row.topic, verdict: row.verdict, text: row.text, prompting: row.prompting, strength: row.strength,
  createdAt: new Date(row.created_at).toISOString(), updatedAt: new Date(row.updated_at).toISOString(),
})

export function openResearch(path: string, now: () => number = Date.now): ResearchStore {
  const db = openSqlite(path, SCHEMA_VERSION, (version) => `The research notes ${path} were written by a newer weightroom (schema ${version}).`)
  db.exec(`
    create table if not exists notes (
      row integer primary key,
      id text not null unique,
      source text not null,
      model_id text not null,
      version_id text,
      model_name text not null,
      kind text,
      family text,
      nsfw integer not null,
      author text not null,
      topic text not null,
      verdict text not null,
      text text not null,
      prompting text,
      strength real,
      created_at integer not null,
      updated_at integer not null,
      unique (source, model_id, author, topic)
    );
    create index if not exists notes_model on notes (source, model_id);
    create virtual table if not exists notes_text using fts5 (topic, text, prompting, tokenize = 'unicode61 remove_diacritics 2');
  `)
  db.exec(`pragma user_version = ${SCHEMA_VERSION}`)

  const selected = COLUMNS.map((column) => `n.${column}`).join(', ')
  const byKey = db.prepare('select row from notes where source = ? and model_id = ? and author = ? and topic = ?')
  const insert = db.prepare(`insert into notes (${COLUMNS.join(', ')}) values (${COLUMNS.map(() => '?').join(', ')})`)
  const update = db.prepare(`update notes set version_id = ?, model_name = ?, kind = ?, family = ?, nsfw = ?, verdict = ?, text = ?, prompting = ?, strength = ?,
    updated_at = ? where row = ?`)
  const byRow = db.prepare(`select ${selected} from notes n where n.row = ?`)
  const byId = db.prepare('select row from notes where id = ?')
  const ofModel = db.prepare(`select ${selected} from notes n where n.source = ? and n.model_id = ? order by n.updated_at desc, n.row desc`)
  const verdicts = db.prepare('select verdict, count(*) as count, max(updated_at) as updated from notes where source = ? and model_id = ? group by verdict')
  const deleteNote = db.prepare('delete from notes where row = ?')
  const deleteText = db.prepare('delete from notes_text where rowid = ?')
  const insertText = db.prepare('insert into notes_text (rowid, topic, text, prompting) values (?, ?, ?, ?)')

  return {
    save(input, model) {
      const note = checkedNote(input)
      return transaction(db, () => {
        const at = now()
        const existing = byKey.get(note.source, model.id, note.author, note.topic) as { row: number } | undefined
        const facts = [model.name, model.kind, model.family, model.nsfw ? 1 : 0] as const
        let row: number
        if (existing) {
          row = existing.row
          update.run(note.versionId ?? null, ...facts, note.verdict, note.text, note.prompting ?? null, note.strength ?? null, at, row)
        } else {
          row = Number(insert.run(
            ulid(), note.source, model.id, note.versionId ?? null, ...facts, note.author, note.topic, note.verdict, note.text, note.prompting ?? null,
            note.strength ?? null, at, at,
          ).lastInsertRowid)
        }
        deleteText.run(row)
        insertText.run(row, note.topic, note.text, note.prompting ?? '')
        return noteOf(byRow.get(row) as Row)
      })
    },

    remove(id) {
      return transaction(db, () => {
        const found = byId.get(id) as { row: number } | undefined
        if (!found) return false
        deleteText.run(found.row)
        deleteNote.run(found.row)
        return true
      })
    },

    forModel: (source, modelId) => (ofModel.all(source, modelId) as Row[]).map(noteOf),

    summaries(models) {
      const result = new Map<string, NotesSummary>()
      for (const { source, id } of models) {
        const key = `${source}:${id}`
        if (result.has(key)) continue
        const rows = verdicts.all(source, id) as { verdict: ResearchVerdict; count: number; updated: number }[]
        if (!rows.length) continue
        const count = (verdict: ResearchVerdict) => rows.find((row) => row.verdict === verdict)?.count ?? 0
        result.set(key, {
          notes: rows.reduce((total, row) => total + row.count, 0), recommended: count('recommended'), promising: count('promising'), rejected: count('rejected'),
          updatedAt: new Date(Math.max(...rows.map((row) => row.updated))).toISOString(),
        })
      }
      return result
    },

    find(filter) {
      const where: string[] = []
      const args: (string | number)[] = []
      const text = filter.q ? ftsQuery(filter.q) : null
      if (text) { where.push('notes_text match ?'); args.push(text) }
      if (filter.source) { where.push('n.source = ?'); args.push(filter.source) }
      if (filter.model) { where.push('n.model_id = ?'); args.push(filter.model) }
      if (filter.author) { where.push('n.author = ?'); args.push(filter.author) }
      const listed = (column: string, values: readonly string[] | undefined) => {
        if (!values?.length) return
        where.push(`${column} in (${values.map(() => '?').join(', ')})`)
        args.push(...values)
      }
      listed('n.verdict', filter.verdict)
      listed('n.kind', filter.kind)
      if (filter.family?.length) listed('n.family', filter.lineage === false ? filter.family : familiesWithin(filter.family))
      const from = text ? 'notes n join notes_text on notes_text.rowid = n.row' : 'notes n'
      const order = text ? 'bm25(notes_text, 3.0, 1.0, 1.0), n.updated_at desc, n.row desc' : 'n.updated_at desc, n.row desc'
      const rows = db.prepare(`select ${selected} from ${from}${where.length ? ` where ${where.join(' and ')}` : ''} order by ${order}`).all(...args) as Row[]
      return rows.map(noteOf)
    },

    close: () => db.close(),
  }
}
