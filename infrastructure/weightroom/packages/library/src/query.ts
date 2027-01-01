import { fitsFor, matchesFamilyFilter } from '../../core/mod.ts'
import type { Facets, Kind, LibraryPage, LibraryQuery, ModelSummary } from '../../core/mod.ts'
import type { IndexDb } from './index-db.ts'

type Row = { id: string; summaryJson: string; family: string | null; kind: string; source: string }

type SqlParam = string | number | bigint | Uint8Array | null

export function listSummaries(indexDb: IndexDb, query: LibraryQuery): LibraryPage {
  const clauses: string[] = []
  const params: SqlParam[] = []

  if (query.kind) {
    clauses.push('r.kind = ?')
    params.push(query.kind)
  }
  if (query.source) {
    clauses.push('r.source = ?')
    params.push(query.source)
  }
  if (query.q) {
    clauses.push('r.searchText LIKE ?')
    params.push(`%${query.q.toLowerCase()}%`)
  }
  if (query.tag) {
    clauses.push('r.id IN (SELECT recordId FROM record_tags WHERE tag = ?)')
    params.push(query.tag.toLowerCase())
  }
  if (query.view) {
    clauses.push('r.id IN (SELECT recordId FROM record_links WHERE view = ?)')
    params.push(query.view)
  }
  if (query.family && !query.lineage) {
    clauses.push('r.family = ?')
    params.push(query.family)
  }

  const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : ''
  const rows = indexDb.db.prepare(`SELECT id, summaryJson, family, kind, source FROM records r ${where}`).all(
    ...params,
  ) as unknown as Row[]

  let summaries: ModelSummary[] = rows.map((r) => JSON.parse(r.summaryJson) as ModelSummary)

  if (query.family && query.lineage) {
    summaries = summaries.filter((s) => matchesFamilyFilter({ kind: s.kind as Kind, family: s.family }, query.family!, query.compatible ?? false))
  }

  if (query.target) {
    summaries = summaries.filter((s) => {
      const fit = fitsFor({ kind: s.kind as Kind, family: s.family, format: s.format })
      return fit.some((f) => f.target === query.target && f.level !== 'incompatible')
    })
  }

  const facets: Facets = { kinds: {}, families: {}, sources: {} }
  for (const s of summaries) {
    facets.kinds[s.kind] = (facets.kinds[s.kind] ?? 0) + 1
    if (s.family) facets.families[s.family] = (facets.families[s.family] ?? 0) + 1
    facets.sources[s.source] = (facets.sources[s.source] ?? 0) + 1
  }

  summaries = sortSummaries(summaries, query.sort)

  const total = summaries.length
  const offset = query.offset ?? 0
  const limit = query.limit ?? total
  const items = summaries.slice(offset, offset + limit)

  return { items, total, facets }
}

function sortSummaries(summaries: ModelSummary[], sort: LibraryQuery['sort']): ModelSummary[] {
  const copy = [...summaries]
  switch (sort) {
    case 'name':
      return copy.sort((a, b) => a.name.localeCompare(b.name))
    case 'size':
      return copy.sort((a, b) => b.size - a.size)
    case 'newest':
    default:
      return copy.sort((a, b) => b.createdAt.localeCompare(a.createdAt))
  }
}
