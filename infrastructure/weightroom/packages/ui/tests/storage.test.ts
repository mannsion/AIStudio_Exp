import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import type { StorageBucket, StorageLeftover, StorageRecord } from '../../core/src/storage.ts'
import {
  groupBuckets, groupLeftovers, removalRequest, selectionTotals, sortRecords, windowRange,
} from '../src/lib/storage.ts'

function record(id: string, patch: Partial<StorageRecord> = {}): StorageRecord {
  return {
    id, name: id, version: null, kind: 'lora', family: 'sdxl', familyLabel: 'SDXL', source: 'civitai', origin: 'download', sourceRef: null,
    createdAt: '2026-01-01T00:00:00Z', lastAskedAt: null, bytes: 100, sharedBytes: 0, sharedWith: [], duplicateOf: [], extraBytes: 0,
    links: [], uses: [], copies: [], copyOf: null, variant: null, parents: [], children: [], hostWants: true, folder: null, missingFiles: 0, ...patch,
  }
}

test('sorting by size and by last asked (never asked always last)', () => {
  const records = [
    record('small', { bytes: 1, lastAskedAt: '2026-02-01T00:00:00Z' }),
    record('big', { bytes: 9 }),
    record('mid', { bytes: 5, lastAskedAt: '2026-03-01T00:00:00Z' }),
  ]
  assertEquals(sortRecords(records, 'size', 'desc').map((r) => r.id), ['big', 'mid', 'small'])
  assertEquals(sortRecords(records, 'size', 'asc').map((r) => r.id), ['small', 'mid', 'big'])
  assertEquals(sortRecords(records, 'asked', 'desc').map((r) => r.id), ['mid', 'small', 'big'])
  assertEquals(sortRecords(records, 'asked', 'asc').map((r) => r.id), ['small', 'mid', 'big'])
  assertEquals(sortRecords(records, 'name', 'asc').map((r) => r.id), ['big', 'mid', 'small'])
})

test('buckets: the biggest few, an active filter kept, a lone leftover not hidden behind "Other"', () => {
  const buckets: StorageBucket[] = [1, 2, 3, 4, 5].map((n) => ({ id: `f${n}`, label: `F${n}`, bytes: n * 10, count: n }))
  const two = groupBuckets(buckets, 3)
  assertEquals(two.shown.map((b) => b.id), ['f5', 'f4', 'f3'])
  assertEquals([two.restCount, two.restBytes], [3, 30])
  assertEquals(groupBuckets(buckets, 2, ['f1']).shown.map((b) => b.id), ['f5', 'f4', 'f1'])
  assertEquals(groupBuckets(buckets, 4).rest, [])
})

test('selection totals count own bytes, pinned and unused', () => {
  const records = [
    record('a', { bytes: 10, uses: [{ by: 'AIStudio', pinned: true }] }),
    record('b', { bytes: 20 }),
    record('c', { bytes: 40 }),
  ]
  assertEquals(selectionTotals(records, new Set(['a', 'b'])), { count: 2, ownBytes: 30, pinned: 1, unused: 1 })
  assertEquals(removalRequest(new Set(['b', 'a']), ['x'], true), { ids: ['a', 'b'], leftovers: ['x'], force: true })
  assertEquals(removalRequest([]), {})
})

test('leftovers group by kind in a fixed order with totals', () => {
  const item = (kind: StorageLeftover['kind'], bytes: number, removable = true): StorageLeftover => ({ kind, path: `${kind}/${bytes}`, bytes, modifiedAt: null, note: '', removable })
  const groups = groupLeftovers([item('cache', 5), item('transfer', 7, false), item('transfer', 3)])
  assertEquals(groups.map((g) => g.kind), ['transfer', 'cache'])
  assertEquals([groups[0].bytes, groups[0].removableBytes, groups[0].items[0].bytes], [10, 3, 7])
})

test('window range covers the viewport with a margin and stays inside the list', () => {
  assertEquals(windowRange(0, 500, 50, 1000, 2), { start: 0, end: 12 })
  assertEquals(windowRange(5000, 500, 50, 1000, 2), { start: 98, end: 112 })
  assertEquals(windowRange(99999, 500, 50, 10, 2), { start: 10, end: 10 })
})
