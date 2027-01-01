import { HF_PARAMETER_BUCKETS, HF_RELATIONS, HF_SORTS } from '../../core/mod.ts'
import type { HfSearchQuery } from '../../core/mod.ts'
import { parseNextLink } from './pagination.ts'

const SORTS = new Set<string>(HF_SORTS.map((sort) => sort.id))
const RELATIONS = new Set<string>(HF_RELATIONS.map((relation) => relation.id))

/** What a search listing asks the Hub to include per repo: what the cards show (no README — that's the detail's). */
export const HF_SEARCH_EXPAND = [
  'author', 'cardData', 'createdAt', 'downloads', 'gated', 'gguf', 'lastModified', 'library_name', 'likes', 'pipeline_tag', 'safetensors',
  'sha', 'siblings', 'tags', 'trendingScore',
]

/**
 * The Hub's `GET /api/models` parameters for an `HfSearchQuery`. Libraries, licenses, base-model
 * relations and extra tags are all `filter` tags (ANDed): `diffusers`, `license:mit`,
 * `base_model:quantized:<repo>` (or `base_model:<repo>` for any relation). Parameter buckets
 * become `num_parameters=min:…,max:…`. The Hub sorts descending only; trending is its default.
 */
export function buildHfSearchParams(query: HfSearchQuery): URLSearchParams {
  const params = new URLSearchParams()
  if (query.q?.trim()) params.set('search', query.q.trim())
  if (query.author?.trim()) params.set('author', query.author.trim())
  if (query.task?.trim()) params.set('pipeline_tag', query.task.trim())
  const filters: string[] = []
  if (query.library?.trim()) filters.push(query.library.trim())
  const baseModel = query.baseModel?.trim()
  if (baseModel) filters.push(query.relation && RELATIONS.has(query.relation) ? `base_model:${query.relation}:${baseModel}` : `base_model:${baseModel}`)
  if (query.license?.trim()) filters.push(`license:${query.license.trim()}`)
  for (const tag of query.tags ?? []) if (tag.trim()) filters.push(tag.trim())
  for (const filter of new Set(filters)) params.append('filter', filter)
  const bucket = HF_PARAMETER_BUCKETS.find((item) => item.id === query.parameters)
  if (bucket) params.set('num_parameters', [bucket.min && `min:${bucket.min}`, bucket.max && `max:${bucket.max}`].filter(Boolean).join(','))
  params.set('sort', query.sort && SORTS.has(query.sort) ? query.sort : 'trendingScore')
  params.set('direction', '-1')
  if (query.limit != null) params.set('limit', String(query.limit))
  for (const field of HF_SEARCH_EXPAND) params.append('expand[]', field)
  if (query.cursor) params.set('cursor', query.cursor)
  return params
}

/** The next page's cursor from the Hub's `Link: <…&cursor=…>; rel="next"` header — the opaque value only, never a URL to fetch. */
export function hfCursorFromLink(link: string | null): string | null {
  const next = parseNextLink(link)
  if (!next) return null
  try {
    return new URL(next).searchParams.get('cursor')
  } catch {
    return null
  }
}
