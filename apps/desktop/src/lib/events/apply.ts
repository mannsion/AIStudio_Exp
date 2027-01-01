import type { Query, QueryClient } from '@tanstack/react-query'
import type { HubEvent } from './contract'
import { changedBy, reads } from './resources'

/**
 * Applies one event to a query cache. Every query whose `meta.reads` matches what the event changed is
 * brought up to date by its own `meta.apply` when it can be; the others are returned to refetch.
 */
export function applyEvent(client: QueryClient, event: HubEvent): Query[] {
  const changed = changedBy(event)
  const stale: Query[] = []
  for (const query of client.getQueryCache().getAll()) {
    if (!reads(query.meta?.reads, changed)) continue
    const apply = query.meta?.apply
    const data = query.state.data
    if (apply && data !== undefined) {
      const next = apply(data, event)
      if (next !== undefined) { if (next !== data) client.setQueryData(query.queryKey, next); continue }
    }
    stale.push(query)
  }
  return stale
}
