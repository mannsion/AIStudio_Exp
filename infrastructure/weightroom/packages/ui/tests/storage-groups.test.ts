import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import type { StorageLeftover, StorageRecord } from '../../core/src/storage.ts'
import {
  buildContext, buildGroups, chipCounts, displayRows, dropImpliedCopies, duplicateExtras, filterGroups, filterRecords, findDuplicates, groupBytes, groupSummary,
  howMade, normalizeFilters, NO_FILTERS, questionInfo, QUESTIONS, removedBytes, suggestCleanups, unusedCopies,
} from '../src/lib/storage-groups.ts'
import { NO_FAMILY } from '../src/lib/storage.ts'

const NOW = Date.parse('2026-06-30T00:00:00Z')
const daysAgo = (days: number) => new Date(NOW - days * 86_400_000).toISOString()

function record(id: string, patch: Partial<StorageRecord> = {}): StorageRecord {
  return {
    id, name: id, version: null, kind: 'checkpoint', family: 'sdxl', familyLabel: 'SDXL', source: 'civitai', origin: 'download', sourceRef: null,
    createdAt: '2026-01-01T00:00:00Z', lastAskedAt: null, bytes: 100, sharedBytes: 0, sharedWith: [], duplicateOf: [], extraBytes: 0,
    links: [], uses: [], copies: [], copyOf: null, variant: null, parents: [], children: [], hostWants: true, folder: null, missingFiles: 0, ...patch,
  }
}
const copy = (id: string, of: string, patch: Partial<StorageRecord> = {}) =>
  record(id, { origin: 'convert', copyOf: of, variant: { recipe: 'int8', label: 'int8' }, bytes: 40, ...patch })
const merge = (id: string, parents: { id: string | null; name: string; role: string }[], patch: Partial<StorageRecord> = {}) =>
  record(id, { origin: 'merge', source: 'local', parents, ...patch })
const SINCE = daysAgo(200)
const ids = (list: { id: string }[]) => list.map((item) => item.id)

test('groups: an original with its copies and the merges made from it; merges with missing parents stand alone', () => {
  const records = [
    record('a', { copies: ['a1', 'a2'] }), copy('a1', 'a'), copy('a2', 'a'),
    merge('m', [{ id: 'x', name: 'X', role: 'other' }, { id: 'a', name: 'a', role: 'base' }]), copy('m1', 'm'),
    merge('gone', [{ id: null, name: 'Gone', role: 'base' }]),
    record('plain'),
    record('lora', { kind: 'lora', origin: 'forge', parents: [{ id: 'a', name: 'a', role: 'lora' }] }),
    record('x'),
  ]
  const groups = buildGroups(records)
  assertEquals(groups.map((group) => group.id), ['a', 'gone', 'plain', 'x'])
  // the merge is the base's, not the first listed parent's (x); its own copy goes with it
  assertEquals(ids(groups[0].members.map((member) => member.record)), ['a', 'a1', 'a2', 'lora', 'm', 'm1'])
  assertEquals(groups[0].members.map((member) => [member.relation, member.depth]), [['root', 0], ['copy', 1], ['copy', 1], ['made', 1], ['made', 1], ['copy', 2]])
  assertEquals(groups[0].bytes, 100 + 40 + 40 + 100 + 40 + 100)
  assertEquals(groups[1].members.length, 1)
  assertEquals(groups[3].members.length, 1)
})

test('groups: a copy whose original is gone, and a parent cycle, still land somewhere once', () => {
  const orphan = copy('c', 'missing')
  const a = merge('a', [{ id: 'b', name: 'b', role: 'base' }])
  const b = merge('b', [{ id: 'a', name: 'a', role: 'base' }])
  const groups = buildGroups([orphan, a, b])
  assertEquals(groups.flatMap((group) => ids(group.members.map((member) => member.record))).sort(), ['a', 'b', 'c'])
})

test('group size counts a blob shared inside the group once and leaves out blobs shared with outsiders', () => {
  const a = record('a', { bytes: 10, sharedBytes: 60, sharedWith: ['b'] })
  const b = record('b', { bytes: 20, sharedBytes: 60, sharedWith: ['a'] })
  const c = record('c', { bytes: 5, sharedBytes: 99, sharedWith: ['outside'] })
  assertEquals(groupBytes([a, b]), 10 + 20 + 30 + 30)
  assertEquals(groupBytes([c]), 5)
})

test('summary in words', () => {
  const records = [
    record('a'), copy('a1', 'a', { uses: [{ by: 'AIStudio · image', pinned: false }] }), copy('a2', 'a', { lastAskedAt: daysAgo(3) }), copy('a3', 'a', { lastAskedAt: daysAgo(40) }),
    merge('m1', [{ id: 'a', name: 'a', role: 'base' }]), merge('m2', [{ id: 'a', name: 'a', role: 'base' }]), record('f', { origin: 'forge', parents: [{ id: 'a', name: 'a', role: 'lora' }] }),
    record('solo'),
  ]
  const groups = buildGroups(records)
  assertEquals(groupSummary(groups[0], NOW), 'original + 3 converted copies, 2 in use · 2 merges and 1 forged LoRA made from it')
  assertEquals(groupSummary(groups[1], NOW), '')
  assertEquals(groupSummary(buildGroups([record('b'), copy('b1', 'b')])[0], NOW), 'original + 1 converted copy, none in use')
})

test('unused copies: none when the group is used or anything in it was asked for since tracking began (at most 90 days back)', () => {
  const unused = (records: StorageRecord[], since: string | null) => {
    const context = buildContext(records, NOW, since)
    return buildGroups(records).map((group) => ids(unusedCopies(group, context)))
  }
  assertEquals(unused([record('a'), copy('a1', 'a'), copy('a2', 'a')], SINCE), [['a1', 'a2']])
  assertEquals(unused([record('a', { uses: [{ by: 'AIStudio · image', pinned: false }] }), copy('a1', 'a')], SINCE), [[]])
  assertEquals(unused([record('a', { lastAskedAt: daysAgo(40) }), copy('a1', 'a')], SINCE), [[]], 'the original was asked for')
  assertEquals(unused([record('a'), copy('a1', 'a', { lastAskedAt: daysAgo(3) })], SINCE), [[]])
  assertEquals(unused([record('a', { lastAskedAt: daysAgo(100) }), copy('a1', 'a')], SINCE), [['a1']], 'older than the 90 day look-back')
  assertEquals(unused([record('a', { lastAskedAt: daysAgo(10) }), copy('a1', 'a')], daysAgo(12)), [[]], 'tracking is 12 days old: any ask in it counts')
  assertEquals(unused([record('a'), merge('m', [{ id: 'a', name: 'a', role: 'base' }], { lastAskedAt: daysAgo(5) }), copy('a1', 'a')], SINCE), [[]], 'something made from the original was asked for')
})

test('the "not asked" questions and the stale suggestion wait until tracking is as old as their window', () => {
  const info = (id: string, since: string | null) => questionInfo(QUESTIONS.find((item) => item.id === id)!, { now: NOW, usageSince: since === null ? null : Date.parse(since) })
  const young = daysAgo(10)
  assertEquals(info('asked30', young).available, false)
  assertEquals(info('asked30', young).hint, 'Tracking began 2026-06-20; available from 2026-07-20.')
  assertEquals(info('asked90', daysAgo(60)).available, false)
  assertEquals(info('asked30', daysAgo(30)).available, true)
  assertEquals(info('asked90', daysAgo(90)).available, true)
  assertEquals(info('asked90', null).available, false)
  assertEquals(info('unused', young).label, 'Not pinned or used by AIStudio')
  assertEquals(info('unused', young).available, true)
  assertEquals(info('unused', young).hint.includes('since 2026-06-20'), true)
  const records = [record('a', { lastAskedAt: daysAgo(100) }), record('b')]
  const f = (since: string | null) => filterRecords(records, buildContext(records, NOW, since), { ...NO_FILTERS, questions: ['asked30'] })
  assertEquals(ids(f(young)), [], 'nothing can be called not asked before tracking is 30 days old')
  assertEquals(ids(f(SINCE)), ['a', 'b'])
  const stale = (since: string | null) => suggestCleanups(records, [], buildContext(records, NOW, since)).map((item) => item.id)
  assertEquals(stale(daysAgo(89)), [])
  assertEquals(stale(daysAgo(90)), ['stale'])
  assertEquals(stale(null), [])
})

test('display rows: a group of one has no members row; an open group lists its members after it', () => {
  const groups = buildGroups([record('a'), copy('a1', 'a'), record('solo')])
  assertEquals(displayRows(groups, new Set()).map((row) => row.key), ['a', 'solo'])
  assertEquals(displayRows(groups, new Set(['a', 'solo'])).map((row) => row.key), ['a', 'a>a1', 'solo'])
})

test('how a record was made, with its parents to link to', () => {
  const names = new Map([['a', 'Base A']])
  assertEquals(howMade(copy('c', 'a'), names), { lead: 'converted copy (int8) of', parents: [{ id: 'a', name: 'Base A', role: 'original' }] })
  assertEquals(howMade(merge('m', [{ id: 'a', name: 'Base A', role: 'base' }, { id: null, name: 'Away', role: 'other' }]), names).lead, 'merge of')
  assertEquals(howMade(record('f', { origin: 'forge' }), names), { lead: 'forged here', parents: [] })
  assertEquals(howMade(record('d', { source: 'hf' }), names).lead, 'downloaded from Hugging Face')
  assertEquals(howMade(record('l', { source: 'local' }), names).lead, 'added from disk')
})

test('duplicates: identical files and same name and size from other sources; a converted copy is never one', () => {
  const records = [
    record('a', { name: 'Model', bytes: 500 }), record('b', { name: 'model', bytes: 500, source: 'hf' }),
    record('c', { name: 'Sha', duplicateOf: ['d'] }), record('d', { name: 'Sha2', duplicateOf: ['c'] }),
    record('same-source', { name: 'Model', bytes: 500 }),
    record('orig', { name: 'Orig', bytes: 40 }), copy('orig-copy', 'orig', { name: 'Orig', bytes: 40, duplicateOf: ['orig'] }),
  ]
  const flags = findDuplicates(records)
  assertEquals([...flags.keys()].sort(), ['a', 'b', 'c', 'd', 'same-source'])
  assertEquals(flags.get('a'), { kind: 'same-name', others: ['b'], frees: 500 })
  assertEquals(flags.get('c')?.kind, 'identical')
  assertEquals(flags.get('c')?.frees, 100)
})

test('duplicate clean-up keeps the one in use and never picks a used record', () => {
  const records = [
    record('old', { name: 'M', bytes: 9, createdAt: '2026-01-01T00:00:00Z', source: 'civitai' }),
    record('new', { name: 'M', bytes: 9, createdAt: '2026-03-01T00:00:00Z', source: 'hf' }),
    record('used', { name: 'M', bytes: 9, createdAt: '2026-05-01T00:00:00Z', source: 'local', uses: [{ by: 'AIStudio', pinned: false }] }),
    record('p', { name: 'P', bytes: 7, duplicateOf: ['q'], uses: [{ by: 'AIStudio', pinned: true }] }), record('q', { name: 'Q', bytes: 7, duplicateOf: ['p'], uses: [{ by: 'AIStudio', pinned: false }] }),
  ]
  const flags = findDuplicates(records)
  assertEquals(duplicateExtras(records, flags), ['new', 'old'])
})

test('filters combine; "not used" looks at the whole group over 90 days', () => {
  const records = [
    record('a', { kind: 'lora', hostWants: false }), copy('a1', 'a', { kind: 'lora', lastAskedAt: daysAgo(10) }),
    record('b', { kind: 'vae', family: null, source: 'hf' }), record('c', { kind: 'controlnet', bytes: 11 * 1024 ** 3, lastAskedAt: daysAgo(100) }),
    record('d', { kind: 'detector', folder: 'ultralytics' }), record('e', { kind: 'other', folder: null }),
  ]
  const context = buildContext(records, NOW, SINCE)
  const f = (patch: Partial<typeof NO_FILTERS>) => ids(filterRecords(records, context, { ...NO_FILTERS, ...patch }))
  assertEquals(f({ kinds: ['lora'] }), ['a', 'a1'])
  assertEquals(f({ kinds: ['control'], questions: ['large'] }), ['c'])
  assertEquals(f({ kinds: ['other'] }), ['d', 'e'])
  assertEquals(f({ kinds: ['other'], folders: ['ultralytics'] }), ['d'])
  assertEquals(f({ families: [NO_FAMILY] }), ['b'])
  assertEquals(f({ sources: ['hf'] }), ['b'])
  assertEquals(f({ sources: ['converted'] }), ['a1'])
  assertEquals(f({ questions: ['copies'] }), ['a1'])
  // a is in the same group as a1, which was asked for 10 days ago: neither counts as unused
  assertEquals(f({ questions: ['unused'] }), ['b', 'c', 'd', 'e'])
  assertEquals(f({ questions: ['asked90'] }), ['a', 'b', 'c', 'd', 'e'])
  assertEquals(f({ questions: ['asked30'], kinds: ['lora'] }), ['a'])
  assertEquals(f({ questions: ['notHost'] }), ['a'])
  assertEquals(f({ query: ' A1 ' }), ['a1'])
  const shown = filterGroups(context, { ...NO_FILTERS, questions: ['copies'] })
  assertEquals([ids(shown.groups), [...shown.matching]], [['a'], ['a1']])
})

test('chip counts: each chip counts against every other chosen filter, not its own', () => {
  const records = [
    record('a', { kind: 'lora', bytes: 10 }), record('b', { kind: 'lora', source: 'hf', bytes: 20 }), record('c', { kind: 'vae', bytes: 40 }),
    record('d', { kind: 'detector', folder: 'ultralytics', bytes: 80 }), record('e', { kind: 'other', folder: 'sams', bytes: 160 }),
  ]
  const context = buildContext(records, NOW)
  const filters = { ...NO_FILTERS, kinds: ['lora'], sources: ['hf'] }
  const counts = chipCounts(records, context, filters)
  // kinds are counted with only the source filter applied, sources with only the kind filter
  assertEquals(counts.kinds.get('lora'), { count: 1, bytes: 20 })
  assertEquals(counts.kinds.get('vae'), undefined)
  assertEquals(counts.sources.get('civitai'), { count: 1, bytes: 10 })
  assertEquals(counts.sources.get('hf'), { count: 1, bytes: 20 })
  const other = chipCounts(records, context, { ...NO_FILTERS, kinds: ['other'], folders: ['sams'] })
  assertEquals([...other.folders.entries()].sort(), [['sams', { count: 1, bytes: 160 }], ['ultralytics', { count: 1, bytes: 80 }]])
  assertEquals(other.kinds.get('other'), { count: 2, bytes: 240 })
  const asked = chipCounts(records, context, { ...NO_FILTERS, kinds: ['lora'], questions: ['asked30', 'large'] })
  assertEquals(asked.questions.get('asked30'), undefined) // none is large
  assertEquals(asked.questions.get('large'), undefined)
})

test('implied copies drop out of a removal and their bytes count with the original', () => {
  const records = [record('a', { copies: ['a1'], bytes: 100 }), copy('a1', 'a', { bytes: 40 }), record('b', { bytes: 7 })]
  assertEquals(dropImpliedCopies(records, ['a1', 'a', 'b']), ['a', 'b'])
  assertEquals(dropImpliedCopies(records, ['a1']), ['a1'])
  assertEquals(removedBytes(records, ['a']), 140)
  assertEquals(removedBytes(records, ['a', 'a1', 'zzz']), 140)
})

test('suggestions: computed from the records, empty ones left out', () => {
  const partial = (path: string, bytes: number, removable = true): StorageLeftover => ({ kind: 'transfer', path, bytes, modifiedAt: null, note: '', removable })
  const records = [
    record('a', { copies: ['a1'], bytes: 100 }), copy('a1', 'a', { bytes: 40 }),
    record('b', { copies: ['b1'], uses: [{ by: 'AIStudio', pinned: false }] }), copy('b1', 'b', { bytes: 30 }),
    record('l', { kind: 'lora', hostWants: false, bytes: 5 }),
    record('d1', { name: 'D', bytes: 50, source: 'civitai' }), record('d2', { name: 'D', bytes: 50, source: 'hf', createdAt: '2026-02-01T00:00:00Z' }),
  ]
  const context = buildContext(records, NOW, SINCE)
  const list = suggestCleanups(records, [partial('t1', 7), partial('t2', 3, false)], context)
  const by = Object.fromEntries(list.map((item) => [item.id, item]))
  assertEquals(list.map((item) => item.id), ['copies', 'duplicates', 'partials', 'loras', 'stale'])
  assertEquals([by.copies.ids, by.copies.bytes], [['a1'], 40])
  assertEquals([by.duplicates.ids, by.duplicates.bytes], [['d2'], 50])
  assertEquals([by.partials.leftovers, by.partials.bytes], [['t1'], 7])
  assertEquals(by.loras.ids, ['l'])
  // the stale list is everything unused in a group nothing asked for: a, a1, l, d1, d2 (not b with b1)
  assertEquals([...by.stale.ids].sort(), ['a', 'a1', 'd1', 'd2', 'l'])
  assertEquals(by.stale.bytes, 100 + 40 + 5 + 50 + 50)
  assertEquals(suggestCleanups([record('x', { uses: [{ by: 'P', pinned: false }] })], [], buildContext([record('x', { uses: [{ by: 'P', pinned: false }] })], NOW, SINCE)), [])
})

test('saved filters from an older page are made whole', () => {
  assertEquals(normalizeFilters(undefined), NO_FILTERS)
  assertEquals(normalizeFilters({ query: 'x', kinds: ['lora', 'bogus'], onlyUnused: true, questions: ['unused', 'nope'] }), { ...NO_FILTERS, query: 'x', kinds: ['lora'], questions: ['unused'] })
})
