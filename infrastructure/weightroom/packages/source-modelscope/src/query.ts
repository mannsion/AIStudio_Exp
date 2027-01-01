import { MODELSCOPE_SORTS } from '../../core/mod.ts'
import type { ModelScopeSearchQuery, ModelScopeSort } from '../../core/mod.ts'

export const DEFAULT_MODELSCOPE_LIMIT = 20
export const MAX_MODELSCOPE_LIMIT = 50

const VALID_SORTS = new Set<string>(MODELSCOPE_SORTS.map((entry) => entry.id))

export type ModelScopeCriterion = {
  category: 'tasks' | 'libraries' | 'license' | 'tags'
  predicate: 'contains'
  values: string[]
}

export type ModelScopeSearchBody = {
  PageSize: number
  PageNumber: number
  SortBy: ModelScopeSort
  Name?: string
  Criterion?: ModelScopeCriterion[]
}

export function msPageFromCursor(query: ModelScopeSearchQuery): number {
  const parsed = query.cursor ? Number(query.cursor) : NaN
  return Number.isInteger(parsed) && parsed >= 1 ? parsed : 1
}

export function msCursorNext(_query: ModelScopeSearchQuery, page: number, pageSize: number, count: number, total?: number): string | null {
  if (count === 0 || count < pageSize) return null
  if (total !== undefined && page * pageSize >= total) return null
  return String(page + 1)
}

export function buildModelScopeSearchBody(query: ModelScopeSearchQuery): ModelScopeSearchBody {
  const pageSize = Math.max(1, Math.min(MAX_MODELSCOPE_LIMIT, query.limit ?? DEFAULT_MODELSCOPE_LIMIT))
  const pageNumber = msPageFromCursor(query)
  const sortBy: ModelScopeSort = query.sort && VALID_SORTS.has(query.sort) ? query.sort : 'DownloadsCount'
  const criteria: ModelScopeCriterion[] = []
  if (query.task?.trim()) criteria.push({ category: 'tasks', predicate: 'contains', values: [query.task.trim()] })
  if (query.library?.trim()) criteria.push({ category: 'libraries', predicate: 'contains', values: [query.library.trim()] })
  if (query.license?.trim()) criteria.push({ category: 'license', predicate: 'contains', values: [query.license.trim()] })
  if (query.tags?.length) {
    const clean = query.tags.map((tag) => tag.trim()).filter(Boolean)
    if (clean.length) criteria.push({ category: 'tags', predicate: 'contains', values: clean })
  }
  const body: ModelScopeSearchBody = {
    PageSize: pageSize,
    PageNumber: pageNumber,
    SortBy: sortBy,
  }
  if (query.q?.trim()) body.Name = query.q.trim()
  if (criteria.length) body.Criterion = criteria
  return body
}
