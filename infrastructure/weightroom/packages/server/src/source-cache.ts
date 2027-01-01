import { createHash } from 'node:crypto'
import { plainText } from '../../core/src/digest.ts'
import { familiesWithin } from '../../core/src/families.ts'
import type { Source, Sources } from '../../core/src/ports.ts'
import type {
  CacheInfo, CatalogItem, CatalogPage, CatalogQuery, Kind, ModelDetail, SearchHit, SearchPage, SourceCallOptions, SourceId,
} from '../../core/src/types.ts'
import { ftsQuery, openSqlite, transaction } from './sqlite.ts'

/**
 * Weightroom's source cache: every answer Civitai and the Hugging Face Hub give a search, a model page (detail) or a
 * vocabulary request, kept on disk in `<home>/cache/sources.sqlite` with the time the source gave it. While an answer
 * is younger than `ttlMs` (12 hours unless WEIGHTROOM_SOURCE_CACHE_HOURS says otherwise) the same request is answered
 * from disk, also after a restart; an older one is asked for again and replaces it, and `refresh` always asks again.
 * When the source fails while a fresh answer is due, the last stored answer is served marked `cache.stale` with the
 * error; with nothing stored the error stands. One request asks the source once however many callers wait for it, and
 * the source call is stopped only when every caller stopped waiting. Answers given with the user's own key are kept
 * apart from keyless ones (a key can show more).
 *
 * Every model a search hit or a page mentions also lands in the local catalog (`catalog`, GET /api/catalog): its newest
 * hit, when it was last seen and, once its page was read, its description, searchable by words, tags, family, kind and
 * content without asking any source. Answers and models not seen within `retainMs` (30 days) are deleted. Resolving
 * versions, file bytes and the pages kept with installed records are never cached: installs and resyncs always ask.
 */

export type SourceCacheOptions = {
  /** the database file, `<home>/cache/sources.sqlite` */
  path: string
  /** answers younger than this are served from disk; 0 always asks the source (answers are still stored) */
  ttlMs: number
  /** answers and catalog models older than this are deleted */
  retainMs: number
  /** per source: whether its calls carry the user's own key, so keyed and keyless answers never mix */
  keyed?: Partial<Record<SourceId, boolean>>
  now?: () => number
  /** where a stale answer served after a failed source call is reported (never with request details beyond source and kind) */
  log?: (message: string) => void
}

/** What the catalog's scope check reads of a model (the configured scope's `allowsItem`). */
export type CatalogScopeItem = { source: SourceId; kind: Kind | null; family: string | null; nsfw: boolean }

export type SourceCache = {
  /** The same sources, with search, detail and vocabulary answered through the cache; everything else untouched. */
  wrap(sources: Sources): Sources
  /** The local catalog: models seen in answers, those `allows` lets through, paged after the scope is applied. */
  catalog(query: CatalogQuery, allows: (item: CatalogScopeItem) => boolean): CatalogPage
  /** What the catalog holds of these models, by `source:id` (no scope applied); models it never saw, or no longer keeps, are left out. */
  items(models: readonly { source: SourceId; id: string }[]): Map<string, CatalogItem>
  /** Delete answers and models older than `retainMs`; returns how many rows went. */
  prune(): number
  close(): void
}

type AnswerKind = 'search' | 'detail' | 'vocabulary'
type Flight = { promise: Promise<{ body: unknown; at: number }>; controller: AbortController; waiting: number; settled: boolean }

const SCHEMA_VERSION = 1
const PRUNE_EVERY_MS = 60 * 60_000
/** The description characters the catalog returns with an item; the whole page text stays searchable. */
const EXCERPT_CHARS = 600
const DEFAULT_LIMIT = 50
const MAX_LIMIT = 500

/** Lists of words (types, base models, tags) mean the same in any order; everything else keeps its shape. */
function canonical(value: unknown): unknown {
  if (Array.isArray(value)) {
    const items = value.map(canonical)
    return items.every((item) => typeof item === 'string') ? [...items as string[]].sort() : items
  }
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>
    return Object.fromEntries(Object.keys(record).sort().filter((key) => record[key] !== undefined).map((key) => [key, canonical(record[key])]))
  }
  return value
}

const sha256 = (text: string) => createHash('sha256').update(text).digest('hex')

/** A search hit made from a model page, for a model the catalog first meets through its page. */
function hitFromDetail(detail: ModelDetail): SearchHit {
  const latest = detail.versions[0]
  const thumbnail = latest?.images.find((image) => image.kind === 'image')
  const base = {
    id: detail.id, name: detail.name, kind: detail.kind, family: detail.family, tags: detail.tags, nsfw: detail.nsfw,
    ...(latest?.baseModel ? { baseModel: latest.baseModel } : {}), ...(detail.creator ? { creator: detail.creator } : {}),
    ...(detail.stats ? { stats: detail.stats } : {}), ...(thumbnail ? { thumbnail } : {}),
    ...(latest?.publishedAt ? { updatedAt: latest.publishedAt } : {}), ...(latest?.id ? { latest: latest.id } : {}),
  }
  if (detail.source === 'civitai') {
    const baseModels = [...new Set(detail.versions.flatMap((version) => version.baseModel ? [version.baseModel] : []))]
    return { ...base, source: 'civitai', civitai: detail.civitai ?? { type: '', baseModels } }
  }
  if (detail.source === 'modelscope') {
    return { ...base, source: 'modelscope', modelscope: detail.modelscope ?? { libraries: [], quantizations: [], dtypes: [], gated: false } }
  }
  return { ...base, source: 'hf', hf: detail.hf ?? { quantizations: [], dtypes: [], gated: false, baseModels: [] } }
}

type ItemRow = { hit: string; seen_at: number; detail_at: number | null; description: string | null }

/** A catalog row as the API shows it: the stored hit, when it was seen and its page read, and a description excerpt. */
function itemOf(row: ItemRow): CatalogItem {
  return {
    hit: JSON.parse(row.hit) as SearchHit, seenAt: new Date(row.seen_at).toISOString(), detailAt: row.detail_at === null ? null : new Date(row.detail_at).toISOString(),
    ...(row.description ? { description: row.description.length > EXCERPT_CHARS ? `${row.description.slice(0, EXCERPT_CHARS - 1)}…` : row.description } : {}),
  }
}

/** Resolves with `promise`, or rejects when `signal` aborts first (the promise itself keeps going). */
function untilAborted<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) return Promise.reject(signal.reason)
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    signal.addEventListener('abort', abort, { once: true })
    promise.then(
      (value) => { signal.removeEventListener('abort', abort); resolve(value) },
      (error) => { signal.removeEventListener('abort', abort); reject(error) },
    )
  })
}

export function openSourceCache(options: SourceCacheOptions): SourceCache {
  const now = options.now ?? Date.now
  const log = options.log ?? ((message: string) => console.error(`[weightroom] ${message}`))
  const db = openSqlite(options.path, SCHEMA_VERSION, (version) => `The source cache ${options.path} was written by a newer weightroom (schema ${version}); delete it to rebuild.`)
  db.exec(`
    create table if not exists answers (
      key text primary key,
      kind text not null,
      source text not null,
      request text not null,
      body text not null,
      fetched_at integer not null
    );
    create index if not exists answers_age on answers (fetched_at);
    create table if not exists models (
      row integer primary key,
      source text not null,
      id text not null,
      name text not null,
      kind text,
      family text,
      creator text,
      tags text not null,
      nsfw integer not null,
      downloads integer,
      likes integer,
      rating real,
      updated_at text,
      hit text not null,
      description text,
      seen_at integer not null,
      detail_at integer,
      unique (source, id)
    );
    create index if not exists models_scope on models (source, family, kind);
    create index if not exists models_seen on models (seen_at);
    create virtual table if not exists models_text using fts5 (name, tags, creator, description, tokenize = 'unicode61 remove_diacritics 2');
  `)
  db.exec(`pragma user_version = ${SCHEMA_VERSION}`)

  const selectAnswer = db.prepare('select body, fetched_at from answers where key = ?')
  const upsertAnswer = db.prepare(`insert into answers (key, kind, source, request, body, fetched_at) values (?, ?, ?, ?, ?, ?)
    on conflict (key) do update set request = excluded.request, body = excluded.body, fetched_at = excluded.fetched_at`)
  const selectModel = db.prepare('select row, hit, description from models where source = ? and id = ?')
  const insertModel = db.prepare(`insert into models (source, id, name, kind, family, creator, tags, nsfw, downloads, likes, rating, updated_at, hit, description, seen_at, detail_at)
    values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
  const updateModel = db.prepare(`update models set name = ?, kind = ?, family = ?, creator = ?, tags = ?, nsfw = ?, downloads = ?, likes = ?, rating = ?,
    updated_at = ?, hit = ?, description = ?, seen_at = ?, detail_at = ? where row = ?`)
  const selectDetailAt = db.prepare('select detail_at from models where row = ?')
  const deleteText = db.prepare('delete from models_text where rowid = ?')
  const insertText = db.prepare('insert into models_text (rowid, name, tags, creator, description) values (?, ?, ?, ?, ?)')
  const selectItemByRow = db.prepare('select hit, seen_at, detail_at, description from models where row = ?')
  const selectItem = db.prepare('select hit, seen_at, detail_at, description from models where source = ? and id = ?')

  const flights = new Map<string, Flight>()
  let prunedAt = 0

  /** Insert or refresh one model of the catalog from a hit; a page (`detail`) also brings its description. */
  function rememberModel(hit: SearchHit, at: number, detail: { description: string } | null) {
    const existing = selectModel.get(hit.source, hit.id) as { row: number; hit: string; description: string | null } | undefined
    // a page's hit is poorer than a search's (no thumbnail of the search's choice, Civitai's own facts): a search hit
    // replaces it, a page only refreshes the facts both have
    const stored: SearchHit = existing && detail ? { ...JSON.parse(existing.hit) as SearchHit, name: hit.name, tags: hit.tags, nsfw: hit.nsfw, kind: hit.kind, family: hit.family, ...(hit.stats ? { stats: hit.stats } : {}) } as SearchHit : hit
    const description = detail ? detail.description : existing?.description ?? null
    const values = [
      stored.name, stored.kind, stored.family, stored.creator?.name ?? null, JSON.stringify(stored.tags), stored.nsfw ? 1 : 0,
      stored.stats?.downloads ?? null, stored.stats?.likes ?? null, stored.stats?.rating ?? null, stored.updatedAt ?? null, JSON.stringify(stored), description,
    ] as const
    let row: number
    if (existing) {
      row = existing.row
      const detailAt = detail ? at : (selectDetailAt.get(row) as { detail_at: number | null }).detail_at
      updateModel.run(...values, at, detailAt, row)
    } else {
      row = Number(insertModel.run(hit.source, hit.id, ...values, at, detail ? at : null).lastInsertRowid)
    }
    deleteText.run(row)
    insertText.run(row, stored.name, stored.tags.join(' '), stored.creator?.name ?? '', description ?? '')
  }

  function store(key: string, kind: AnswerKind, source: SourceId, request: string, body: unknown, at: number) {
    transaction(db, () => {
      upsertAnswer.run(key, kind, source, request, JSON.stringify(body), at)
      if (kind === 'search') for (const hit of (body as SearchPage).hits) rememberModel(hit, at, null)
      if (kind === 'detail') {
        const detail = body as ModelDetail
        rememberModel(hitFromDetail(detail), at, { description: plainText(detail.card ?? detail.description ?? '') })
      }
    })
    if (at - prunedAt > PRUNE_EVERY_MS) prune()
  }

  function prune(): number {
    prunedAt = now()
    const cutoff = prunedAt - options.retainMs
    let removed = 0
    transaction(db, () => {
      removed += Number(db.prepare('delete from answers where fetched_at < ?').run(cutoff).changes)
      db.prepare('delete from models_text where rowid in (select row from models where seen_at < ?)').run(cutoff)
      removed += Number(db.prepare('delete from models where seen_at < ?').run(cutoff).changes)
    })
    return removed
  }

  /** One source call per request at a time; it is stopped only when nobody waits for it any more. */
  async function ask(key: string, kind: AnswerKind, source: SourceId, request: string, call: (signal: AbortSignal) => Promise<unknown>, signal?: AbortSignal) {
    let flight = flights.get(key)
    if (!flight) {
      const controller = new AbortController()
      const started: Flight = { controller, waiting: 0, settled: false, promise: Promise.resolve(null as never) }
      started.promise = call(controller.signal).then((body) => {
        const at = now()
        store(key, kind, source, request, body, at)
        return { body, at }
      }).finally(() => {
        started.settled = true
        if (flights.get(key) === started) flights.delete(key)
      })
      flights.set(key, started)
      flight = started
    }
    flight.waiting++
    try {
      return await untilAborted(flight.promise, signal)
    } finally {
      flight.waiting--
      if (flight.waiting === 0 && !flight.settled && signal?.aborted) flight.controller.abort(signal.reason)
    }
  }

  /** An answer through the cache: fresh from disk, else from the source (stored), else the last stored one marked stale. */
  async function answer<T>(kind: AnswerKind, sourceId: SourceId, request: unknown, call: (signal: AbortSignal) => Promise<T>, signal?: AbortSignal, callOptions?: SourceCallOptions): Promise<{ body: T; cache: CacheInfo }> {
    const requestText = JSON.stringify(canonical({ request, keyed: Boolean(options.keyed?.[sourceId]) }))
    const key = `${kind}:${sourceId}:${sha256(requestText)}`
    const stored = selectAnswer.get(key) as { body: string; fetched_at: number } | undefined
    if (stored && !callOptions?.refresh && options.ttlMs > 0 && now() - stored.fetched_at < options.ttlMs) {
      return { body: JSON.parse(stored.body) as T, cache: { at: new Date(stored.fetched_at).toISOString() } }
    }
    try {
      const fresh = await ask(key, kind, sourceId, requestText, call, signal)
      return { body: fresh.body as T, cache: { at: new Date(fresh.at).toISOString() } }
    } catch (error) {
      if (signal?.aborted) throw error
      const last = selectAnswer.get(key) as { body: string; fetched_at: number } | undefined
      if (!last) throw error
      const message = error instanceof Error ? error.message : String(error)
      log(`${sourceId} ${kind}: the source failed (${message}); serving the answer stored ${new Date(last.fetched_at).toISOString()}`)
      return { body: JSON.parse(last.body) as T, cache: { at: new Date(last.fetched_at).toISOString(), stale: true, error: message } }
    }
  }

  function wrapSource(source: Source): Source {
    const search: Source['search'] = async (query, signal, callOptions) => {
      const { body, cache } = await answer('search', source.id, query, (inner) => source.search(query, inner), signal, callOptions)
      return { ...body, cache }
    }
    const detail: Source['detail'] = async (id, signal, callOptions) => {
      const { body, cache } = await answer('detail', source.id, { id }, (inner) => source.detail(id, inner), signal, callOptions)
      return { ...body, cache }
    }
    const vocabulary: NonNullable<Source['vocabulary']> = async (signal, callOptions) =>
      (await answer('vocabulary', source.id, {}, (inner) => source.vocabulary!(inner), signal, callOptions)).body
    // everything else (resolve, bytes, page, …) is the source's own, including members added later, called on the
    // source itself so a class with private fields works the same
    const bound = new Map<PropertyKey, unknown>()
    return new Proxy(source, {
      get(target, property) {
        if (property === 'search') return search
        if (property === 'detail') return detail
        if (property === 'vocabulary') return target.vocabulary ? vocabulary : undefined
        const value = Reflect.get(target, property, target)
        if (typeof value !== 'function') return value
        if (!bound.has(property)) bound.set(property, value.bind(target))
        return bound.get(property)
      },
    })
  }

  function catalog(query: CatalogQuery, allows: (item: CatalogScopeItem) => boolean): CatalogPage {
    const where: string[] = []
    const args: (string | number)[] = []
    const text = query.q ? ftsQuery(query.q) : null
    if (text) { where.push('models_text match ?'); args.push(text) }
    if (query.source) { where.push('m.source = ?'); args.push(query.source) }
    if (query.family?.length) {
      const families = query.lineage === false ? query.family : familiesWithin(query.family)
      where.push(`m.family in (${families.map(() => '?').join(', ')})`)
      args.push(...families)
    }
    if (query.kind?.length) {
      where.push(`m.kind in (${query.kind.map(() => '?').join(', ')})`)
      args.push(...query.kind)
    }
    if (query.content === 'sfw') where.push('m.nsfw = 0')
    else if (query.content === 'nsfw') where.push('m.nsfw = 1')
    for (const tag of query.tags ?? []) {
      where.push('exists (select 1 from json_each(m.tags) where lower(json_each.value) = lower(?))')
      args.push(tag)
    }
    if (query.seenWithinHours !== undefined) { where.push('m.seen_at >= ?'); args.push(now() - query.seenWithinHours * 3_600_000) }
    const sort = query.sort ?? (text ? 'match' : 'downloads')
    const order = {
      match: text ? 'bm25(models_text, 5.0, 3.0, 1.0, 1.0)' : 'm.downloads is null, m.downloads desc',
      downloads: 'm.downloads is null, m.downloads desc',
      rating: 'm.rating is null, m.rating desc',
      likes: 'm.likes is null, m.likes desc',
      updated: 'm.updated_at is null, m.updated_at desc',
      seen: 'm.seen_at desc',
    }[sort]
    const from = text ? 'models m join models_text on models_text.rowid = m.row' : 'models m'
    const rows = db.prepare(`select m.row, m.source, m.kind, m.family, m.nsfw from ${from}${where.length ? ` where ${where.join(' and ')}` : ''} order by ${order}, m.row`)
      .all(...args) as { row: number; source: SourceId; kind: Kind | null; family: string | null; nsfw: number }[]
    // the scope is applied to every match before paging, so the total and the pages are what the caller may see
    const visible = rows.filter((row) => allows({ source: row.source, kind: row.kind, family: row.family, nsfw: row.nsfw === 1 }))
    const limit = Math.min(Math.max(1, query.limit ?? DEFAULT_LIMIT), MAX_LIMIT)
    const offset = Math.max(0, query.offset ?? 0)
    const page = visible.slice(offset, offset + limit)
    return { items: page.map(({ row }) => itemOf(selectItemByRow.get(row) as ItemRow)), total: visible.length, next: offset + limit < visible.length ? offset + limit : null }
  }

  function items(models: readonly { source: SourceId; id: string }[]): Map<string, CatalogItem> {
    const found = new Map<string, CatalogItem>()
    for (const { source, id } of models) {
      const key = `${source}:${id}`
      if (found.has(key)) continue
      const row = selectItem.get(source, id) as ItemRow | undefined
      if (row) found.set(key, itemOf(row))
    }
    return found
  }

  prune()
  return {
    wrap: (sources) => Object.fromEntries(Object.entries(sources).map(([id, source]) => [id, source ? wrapSource(source as Source) : source])) as Sources,
    catalog,
    items,
    prune,
    close: () => db.close(),
  }
}
