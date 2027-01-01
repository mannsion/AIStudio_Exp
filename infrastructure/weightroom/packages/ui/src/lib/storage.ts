import type { RemovalRequest, StorageBucket, StorageLeftover, StorageRecord } from '../../../core/src/storage.ts'
import type { ViewLink } from '../../../core/src/types.ts'

/** The family filter value for records that have no family. */
export const NO_FAMILY = '(none)'

export type StorageSortKey = 'name' | 'kind' | 'family' | 'source' | 'size' | 'added' | 'asked' | 'uses'
export type SortDirection = 'asc' | 'desc'

/** A view placement as the path a loader uses it by (`comfyui/loras/x.safetensors`). */
export function linkPath(link: ViewLink): string {
  return `${link.view}/${link.folder}/${link.name}`
}

export function familyValue(record: StorageRecord): string {
  return record.family ?? NO_FAMILY
}

/** Sizes, dates and use counts start with the biggest; text columns start A to Z. */
export function defaultDirection(key: StorageSortKey): SortDirection {
  return key === 'size' || key === 'added' || key === 'asked' || key === 'uses' ? 'desc' : 'asc'
}

function compareText(a: string | null, b: string | null): number {
  return (a ?? '').localeCompare(b ?? '', undefined, { sensitivity: 'base', numeric: true })
}

/** A new array, sorted; ties fall back to the name, and a missing date ("never asked") always sorts last. */
export function sortRecords(records: readonly StorageRecord[], key: StorageSortKey, direction: SortDirection): StorageRecord[] {
  const sign = direction === 'asc' ? 1 : -1
  const dated = (value: string | null) => value === null ? null : Date.parse(value)
  return [...records].sort((a, b) => {
    let order = 0
    switch (key) {
      case 'name': order = compareText(a.name, b.name) || compareText(a.version, b.version); break
      case 'kind': order = compareText(a.kind, b.kind); break
      case 'family': order = compareText(a.familyLabel ?? a.family, b.familyLabel ?? b.family); break
      case 'source': order = compareText(a.source, b.source) || compareText(a.origin, b.origin); break
      case 'size': order = a.bytes - b.bytes; break
      case 'uses': order = a.uses.length - b.uses.length; break
      case 'added': order = (dated(a.createdAt) ?? 0) - (dated(b.createdAt) ?? 0); break
      case 'asked': {
        const x = dated(a.lastAskedAt)
        const y = dated(b.lastAskedAt)
        if (x === null || y === null) return x === y ? compareText(a.name, b.name) : x === null ? 1 : -1
        order = x - y
        break
      }
    }
    return order * sign || compareText(a.name, b.name)
  })
}

export type BucketGroups = { shown: StorageBucket[]; rest: StorageBucket[]; restBytes: number; restCount: number }

/** The biggest `limit` buckets (by bytes) plus any `keepIds` (an active filter stays visible); the others are `rest`, shown as "Other (n)". */
export function groupBuckets(buckets: readonly StorageBucket[], limit = 8, keepIds: readonly (string | null)[] = []): BucketGroups {
  const sorted = [...buckets].sort((a, b) => b.bytes - a.bytes)
  const shown = sorted.filter((bucket, index) => index < limit || keepIds.includes(bucket.id))
  const rest = sorted.filter((bucket) => !shown.includes(bucket))
  // a lone leftover bucket is shown as itself: "Other (1)" saves nothing
  if (rest.length === 1) return { shown: [...shown, rest[0]], rest: [], restBytes: 0, restCount: 0 }
  return { shown, rest, restBytes: rest.reduce((sum, bucket) => sum + bucket.bytes, 0), restCount: rest.reduce((sum, bucket) => sum + bucket.count, 0) }
}

/** The filter value a bucket stands for (a family bucket without a family is `NO_FAMILY`). */
export function bucketValue(bucket: StorageBucket): string {
  return bucket.id ?? NO_FAMILY
}

export function isPinned(record: StorageRecord): boolean {
  return record.uses.some((use) => use.pinned)
}

export type SelectionTotals = { count: number; ownBytes: number; pinned: number; unused: number }

/** What a selection is worth before the server's plan arrives: own bytes only (shared blobs depend on who else stays). */
export function selectionTotals(records: readonly StorageRecord[], selected: ReadonlySet<string>): SelectionTotals {
  const totals: SelectionTotals = { count: 0, ownBytes: 0, pinned: 0, unused: 0 }
  for (const record of records) {
    if (!selected.has(record.id)) continue
    totals.count++
    totals.ownBytes += record.bytes
    if (isPinned(record)) totals.pinned++
    if (record.uses.length === 0) totals.unused++
  }
  return totals
}

/** A removal request for a selection: sorted so the same selection is the same cache key. */
export function removalRequest(ids: Iterable<string>, leftovers: Iterable<string> = [], force = false): RemovalRequest {
  const request: RemovalRequest = {}
  const sortedIds = [...ids].sort()
  const sortedLeftovers = [...leftovers].sort()
  if (sortedIds.length) request.ids = sortedIds
  if (sortedLeftovers.length) request.leftovers = sortedLeftovers
  if (force) request.force = true
  return request
}

export function isEmptyRequest(request: RemovalRequest): boolean {
  return !request.ids?.length && !request.leftovers?.length
}

export const LEFTOVER_GROUPS: { kind: StorageLeftover['kind']; label: string; hint: string }[] = [
  { kind: 'transfer', label: 'Partial downloads', hint: 'Files of downloads that stopped or were cancelled.' },
  { kind: 'inbox', label: 'Inbox (unsaved forge and merge outputs)', hint: 'Models made in AIStudio that were never saved to the library.' },
  { kind: 'cache', label: 'Caches', hint: 'Copies of web pages and images weightroom can fetch again.' },
  { kind: 'orphan', label: 'Orphaned files', hint: 'Files in the library folder that no model uses.' },
  { kind: 'broken-link', label: 'Broken view links', hint: 'Links in the ComfyUI or LLM folders that point at nothing.' },
]

export type LeftoverGroup = { kind: StorageLeftover['kind']; label: string; hint: string; items: StorageLeftover[]; bytes: number; removableBytes: number }

/** Leftovers by kind, in a fixed order, each biggest first; kinds with nothing in them are left out. */
export function groupLeftovers(leftovers: readonly StorageLeftover[]): LeftoverGroup[] {
  return LEFTOVER_GROUPS.map((group) => {
    const items = leftovers.filter((item) => item.kind === group.kind).sort((a, b) => b.bytes - a.bytes)
    return {
      ...group,
      items,
      bytes: items.reduce((sum, item) => sum + item.bytes, 0),
      removableBytes: items.filter((item) => item.removable).reduce((sum, item) => sum + item.bytes, 0),
    }
  }).filter((group) => group.items.length > 0)
}

/** The rows of a fixed-height list to draw for a scroll position: `[start, end)` with a margin above and below. */
export function windowRange(scrollTop: number, viewportHeight: number, rowHeight: number, count: number, overscan = 8): { start: number; end: number } {
  const start = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan)
  const end = Math.min(count, Math.ceil((scrollTop + viewportHeight) / rowHeight) + overscan)
  return { start: Math.min(start, end), end }
}

const SOURCE_LABELS: Record<string, string> = { civitai: 'Civitai', hf: 'Hugging Face', local: 'Local' }

export function sourceLabel(source: string): string {
  return SOURCE_LABELS[source] ?? source
}

const ORIGIN_LABELS: Record<StorageRecord['origin'], string | null> = { download: null, convert: 'Converted copy', forge: 'Forged', merge: 'Merged' }

/** The badge for how a record came to be; `null` for a plain download. */
export function originLabel(origin: StorageRecord['origin']): string | null {
  return ORIGIN_LABELS[origin]
}
