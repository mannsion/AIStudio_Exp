import type { ModelRecord } from '../../core/src/types.ts'
import { openSqlite } from './sqlite.ts'

/**
 * When a host last asked for each model (`POST /api/ensure` answered an item with that record): one row per record in
 * `<home>/state/usage.sqlite`, so Storage can say which models nothing has asked for in a long time. `since` is when tracking
 * began (the store's first creation; for a store from before it was kept, its oldest stamp): "not asked for in 90 days" means
 * nothing before then.
 */
export type Usage = ReturnType<typeof openUsage>

export function openUsage(path: string) {
  const db = openSqlite(path, 1, (version) => `${path} is from a newer weightroom (layout ${version}).`)
  db.exec('create table if not exists usage (model_id text primary key, last_asked_at text not null)')
  db.exec('create table if not exists meta (key text primary key, value text not null)')
  db.prepare("insert or ignore into meta (key, value) select 'since', coalesce((select min(last_asked_at) from usage), ?)").run(new Date().toISOString())
  db.exec('pragma user_version = 1')
  const upsert = db.prepare('insert into usage (model_id, last_asked_at) values (?, ?) on conflict (model_id) do update set last_asked_at = excluded.last_asked_at')
  const all = db.prepare('select model_id, last_asked_at from usage')
  const began = (db.prepare("select value from meta where key = 'since'").get() as { value: string }).value
  return {
    /** when tracking began */
    since(): string {
      return began
    },
    touch(ids: string[], at = new Date().toISOString()) {
      for (const id of ids) upsert.run(id, at)
    },
    lastAsked(): Map<string, string> {
      return new Map((all.all() as { model_id: string; last_asked_at: string }[]).map((row) => [row.model_id, row.last_asked_at]))
    },
    close() {
      db.close()
    },
  }
}

/** A name a ComfyUI workflow loads a model by (`flux1-dev.safetensors`, `loras/x.safetensors`) as the path under a ComfyUI models folder, `/`-separated. */
const loaded = (name: string) => name.replaceAll('\\', '/').replace(/^\/+/, '')

/**
 * The records a host's workflows loaded, by the file names they used: a record with a comfyui link whose name equals a name, or whose
 * `folder/name` ends with it at a path boundary (`illustrious/foo.safetensors` is `checkpoints/illustrious/foo.safetensors`). A converted
 * copy that matched brings its source too (the copy is a cache of it). Names no record loads by are ignored.
 */
export function recordsLoaded(records: Pick<ModelRecord, 'id' | 'links' | 'origin'>[], names: string[]): string[] {
  const wanted = new Set(names.map(loaded).filter(Boolean))
  const hit = new Set<string>()
  for (const record of records) {
    const matches = record.links.some((link) => {
      if (link.view !== 'comfyui') return false
      const full = loaded(`${link.folder}/${link.name}`)
      for (const name of wanted) if (name === link.name || full === name || full.endsWith(`/${name}`)) return true
      return false
    })
    if (!matches) continue
    hit.add(record.id)
    if (record.origin.via === 'convert') hit.add(record.origin.from)
  }
  return [...hit]
}
