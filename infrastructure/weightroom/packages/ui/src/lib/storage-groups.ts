import type { StorageLeftover, StorageRecord } from '../../../core/src/storage.ts'
import { familyValue, linkPath, NO_FAMILY, sourceLabel } from './storage.ts'

/**
 * What the Storage page works out from the records: groups (an original with its converted copies and the
 * merges made from it), duplicates, the filter chips with live counts, and the suggested clean-ups. Nothing
 * here deletes anything; it only says what is what and picks what to review.
 */

const DAY = 86_400_000
/** a model counts as in use when AIStudio asked for it in this many days */
export const RECENT_DAYS = 30
/** "not used by AIStudio" and the stale clean-ups look this far back */
export const STALE_DAYS = 90
export const LARGE_BYTES = 10 * 1024 ** 3

export function askedWithin(record: StorageRecord, days: number, now: number): boolean {
  if (!record.lastAskedAt) return false
  const at = Date.parse(record.lastAskedAt)
  return Number.isFinite(at) && now - at <= days * DAY
}

/** A model AIStudio uses: a stage or consumer names it, or AIStudio asked for it lately. */
export function memberInUse(record: StorageRecord, now: number, days = RECENT_DAYS): boolean {
  return record.uses.length > 0 || askedWithin(record, days, now)
}

// ---- groups -------------------------------------------------------------------------------------------------

export type GroupMember = {
  record: StorageRecord
  /** the group's root, a converted copy, or a merge or forged LoRA made from something in the group */
  relation: 'root' | 'copy' | 'made'
  /** 0 for the root, 1 for what hangs off it, 2 for the copies of a merge */
  depth: number
}

export type StorageGroup = {
  /** the root's id */
  id: string
  root: StorageRecord
  /** the root first, then its copies, then each merge made from it with its own copies */
  members: GroupMember[]
  /** the members' own bytes; a blob shared only inside the group is counted once */
  bytes: number
}

function parentInLibrary(record: StorageRecord, byId: ReadonlyMap<string, StorageRecord>): string | null {
  if (record.copyOf) return byId.has(record.copyOf) ? record.copyOf : null
  const present = record.parents.filter((parent) => parent.id !== null && byId.has(parent.id))
  const base = record.origin === 'merge' ? present.find((parent) => /base/i.test(parent.role)) : undefined
  return (base ?? present[0])?.id ?? null
}

/**
 * One group per root. A root is a record that is not a converted copy and whose first parent in the library
 * (the base of a merge first) is missing; copies and merges attach to their parent's group, and a merge's
 * own copies with it. A record with no relations is a group of one.
 */
export function buildGroups(records: readonly StorageRecord[]): StorageGroup[] {
  const byId = new Map(records.map((record) => [record.id, record]))
  const parent = new Map(records.map((record) => [record.id, parentInLibrary(record, byId)]))
  const rootOf = new Map<string, string>()
  const resolve = (id: string): string => {
    const seen = new Set<string>()
    let at = id
    while (!seen.has(at)) {
      seen.add(at)
      const cached = rootOf.get(at)
      if (cached) return cached
      const next = parent.get(at)
      if (!next) return at
      at = next
    }
    return at // a cycle: the record where it closed
  }
  const members = new Map<string, StorageRecord[]>()
  for (const record of records) {
    const root = resolve(record.id)
    rootOf.set(record.id, root)
    members.set(root, [...(members.get(root) ?? []), record])
  }
  const byName = (a: StorageRecord, b: StorageRecord) => a.name.localeCompare(b.name, undefined, { numeric: true }) || a.id.localeCompare(b.id)
  const groups: StorageGroup[] = []
  for (const [rootId, all] of members) {
    const root = byId.get(rootId)!
    const kids = new Map<string, StorageRecord[]>()
    for (const record of all) {
      const up = parent.get(record.id)
      if (record.id !== rootId && up) kids.set(up, [...(kids.get(up) ?? []), record])
    }
    const ordered: GroupMember[] = []
    const seen = new Set<string>()
    const walk = (record: StorageRecord, depth: number) => {
      if (seen.has(record.id)) return
      seen.add(record.id)
      ordered.push({ record, relation: depth === 0 ? 'root' : record.copyOf ? 'copy' : 'made', depth })
      const below = (kids.get(record.id) ?? []).sort((a, b) => Number(Boolean(b.copyOf)) - Number(Boolean(a.copyOf)) || byName(a, b))
      for (const child of below) walk(child, depth + 1)
    }
    walk(root, 0)
    for (const record of all) walk(record, 1) // only a cycle leaves anything over
    groups.push({ id: rootId, root, members: ordered, bytes: groupBytes(ordered.map((member) => member.record)) })
  }
  return groups
}

/** Own bytes of the members; a blob shared only among them counts once (each sharer holds its share of it). */
export function groupBytes(members: readonly StorageRecord[]): number {
  const ids = new Set(members.map((member) => member.id))
  let total = 0
  for (const member of members) {
    total += member.bytes
    if (member.sharedBytes > 0 && member.sharedWith.length > 0 && member.sharedWith.every((id) => ids.has(id))) total += member.sharedBytes / (member.sharedWith.length + 1)
  }
  return Math.round(total)
}

export function groupInUse(group: StorageGroup, now: number, days = RECENT_DAYS): boolean {
  return group.members.some((member) => memberInUse(member.record, now, days))
}

/**
 * The copies of a group that nothing uses and that were not asked for since tracking began (looking back at most STALE_DAYS):
 * neither the copy, nor its original, nor anything made from it. These are the ones "Select unused copies" picks.
 */
export function unusedCopies(group: StorageGroup, context: StorageContext): StorageRecord[] {
  if (group.members.some((member) => member.record.uses.length > 0 || askedWithin(member.record, context.lookbackDays, context.now))) return []
  return group.members.filter((member) => member.relation === 'copy').map((member) => member.record)
}

const plural = (count: number, one: string, many: string) => `${count} ${count === 1 ? one : many}`

/** "original + 3 converted copies, 1 in use · 2 merges made from it"; empty for a model with no relations. */
export function groupSummary(group: StorageGroup, now: number): string {
  const copies = group.members.filter((member) => member.relation === 'copy')
  const made = group.members.filter((member) => member.relation === 'made')
  const parts: string[] = []
  if (copies.length) {
    const root = group.root.origin === 'merge' ? 'merge' : group.root.origin === 'forge' ? 'forged LoRA' : 'original'
    const inUse = copies.filter((member) => memberInUse(member.record, now)).length
    parts.push(`${root} + ${plural(copies.length, 'converted copy', 'converted copies')}, ${inUse ? `${inUse} in use` : 'none in use'}`)
  }
  if (made.length) {
    const merges = made.filter((member) => member.record.origin !== 'forge').length
    const forged = made.length - merges
    const what = forged === 0 ? plural(merges, 'merge', 'merges') : merges === 0 ? plural(forged, 'forged LoRA', 'forged LoRAs') : `${plural(merges, 'merge', 'merges')} and ${plural(forged, 'forged LoRA', 'forged LoRAs')}`
    parts.push(`${what} made from it`)
  }
  return parts.join(' · ')
}

export type Parent = { id: string | null; name: string; role: string }
export type HowMade = { lead: string; parents: Parent[] }

/** How a record came to be, in words; the parents are named so the page can link to their rows. */
export function howMade(record: StorageRecord, names: ReadonlyMap<string, string>): HowMade {
  if (record.origin === 'convert' || record.copyOf) {
    const made = record.variant ? `converted copy (${record.variant.label})` : 'converted copy'
    return record.copyOf ? { lead: `${made} of`, parents: [{ id: record.copyOf, name: names.get(record.copyOf) ?? 'its original', role: 'original' }] } : { lead: made, parents: [] }
  }
  if (record.origin === 'merge') return { lead: record.parents.length ? 'merge of' : 'merged here', parents: record.parents }
  if (record.origin === 'forge') return { lead: record.parents.length ? 'forged from' : 'forged here', parents: record.parents }
  if (record.source === 'local') return { lead: 'added from disk', parents: [] }
  return { lead: `downloaded from ${sourceLabel(record.source)}`, parents: [] }
}

/** One row of the flat list the table draws: every row the same height, so the window arithmetic holds. */
export type DisplayRow =
  | { kind: 'group'; key: string; group: StorageGroup; open: boolean }
  | { kind: 'member'; key: string; group: StorageGroup; member: GroupMember }

/** The groups as rows: a group of one is a single row; an open group is followed by its members (the root among them). */
export function displayRows(groups: readonly StorageGroup[], expanded: ReadonlySet<string>): DisplayRow[] {
  const rows: DisplayRow[] = []
  for (const group of groups) {
    const open = group.members.length > 1 && expanded.has(group.id)
    rows.push({ kind: 'group', key: group.id, group, open })
    if (open) for (const member of group.members.slice(1)) rows.push({ kind: 'member', key: `${group.id}>${member.record.id}`, group, member })
  }
  return rows
}

/** A record standing for its whole group in the sort: the group's size, the latest ask, every use. */
export function groupSortRecord(group: StorageGroup): StorageRecord {
  const records = group.members.map((member) => member.record)
  const asked = records.map((record) => record.lastAskedAt).filter((at): at is string => at !== null).sort()
  return { ...group.root, bytes: group.bytes, lastAskedAt: asked.length ? asked[asked.length - 1] : null, uses: records.flatMap((record) => record.uses) }
}

// ---- duplicates ---------------------------------------------------------------------------------------------

export type DuplicateFlag = {
  /** `identical`: the same file contents stored twice; `same-name`: the same name and size from different sources */
  kind: 'identical' | 'same-name'
  others: string[]
  /** what dropping this one frees */
  frees: number
}

const isCopy = (record: StorageRecord) => record.copyOf !== null || record.origin === 'convert'

/** Records with another that is the same model stored twice. A converted copy is never a duplicate of its original. */
export function findDuplicates(records: readonly StorageRecord[]): Map<string, DuplicateFlag> {
  const real = records.filter((record) => !isCopy(record))
  const ids = new Set(real.map((record) => record.id))
  const keyed = new Map<string, StorageRecord[]>()
  for (const record of real) {
    if (record.bytes <= 0) continue
    const key = `${record.name.toLowerCase()}|${record.version ?? ''}|${record.bytes}`
    keyed.set(key, [...(keyed.get(key) ?? []), record])
  }
  const flags = new Map<string, DuplicateFlag>()
  for (const record of real) {
    const identical = record.duplicateOf.filter((id) => ids.has(id))
    const same = record.bytes > 0 ? (keyed.get(`${record.name.toLowerCase()}|${record.version ?? ''}|${record.bytes}`) ?? []).filter((other) => other.id !== record.id && other.source !== record.source && !identical.includes(other.id)).map((other) => other.id) : []
    if (identical.length || same.length) flags.set(record.id, { kind: identical.length ? 'identical' : 'same-name', others: [...identical, ...same], frees: record.bytes })
  }
  return flags
}

/**
 * The records of each duplicate cluster to drop: all but the one worth keeping (the one in use, else the one
 * asked for last, else the oldest). A record anything uses is never picked.
 */
export function duplicateExtras(records: readonly StorageRecord[], flags: ReadonlyMap<string, DuplicateFlag>): string[] {
  const byId = new Map(records.map((record) => [record.id, record]))
  const cluster = new Map<string, string>()
  const find = (id: string): string => {
    let at = id
    while (cluster.get(at) !== at) at = cluster.get(at) ?? at
    return at
  }
  for (const id of flags.keys()) cluster.set(id, id)
  for (const [id, flag] of flags) for (const other of flag.others) if (cluster.has(other)) cluster.set(find(id), find(other))
  const clusters = new Map<string, StorageRecord[]>()
  for (const id of flags.keys()) clusters.set(find(id), [...(clusters.get(find(id)) ?? []), byId.get(id)!])
  const extras: string[] = []
  for (const members of clusters.values()) {
    const ranked = [...members].sort((a, b) =>
      b.uses.length - a.uses.length || (Date.parse(b.lastAskedAt ?? '') || 0) - (Date.parse(a.lastAskedAt ?? '') || 0) ||
      (Date.parse(a.createdAt) || 0) - (Date.parse(b.createdAt) || 0) || a.id.localeCompare(b.id)
    )
    for (const record of ranked.slice(1)) if (record.uses.length === 0) extras.push(record.id)
  }
  return extras.sort()
}

// ---- filters ------------------------------------------------------------------------------------------------

export type QuestionId = 'unused' | 'copies' | 'merges' | 'duplicates' | 'large' | 'asked30' | 'asked90' | 'notHost'

export const QUESTIONS: { id: QuestionId; label: string; hint: string }[] = [
  { id: 'unused', label: 'Not pinned or used by AIStudio', hint: `No stage or engine default that AIStudio declares names it, and no run of AIStudio reported it, or any model grouped with it, in ${STALE_DAYS} days.` },
  { id: 'copies', label: 'Converted copies', hint: 'Copies made from another model. AIStudio makes one again when an engine needs it.' },
  { id: 'merges', label: 'Merges', hint: 'Models merged in AIStudio.' },
  { id: 'duplicates', label: 'Duplicates', hint: 'The same model stored twice: identical file contents, or the same name and size from different sources.' },
  { id: 'large', label: 'Large (over 10 GB)', hint: 'Models whose own files are over 10 GB.' },
  { id: 'asked30', label: 'Not asked for in 30 days', hint: 'AIStudio did not ask for this model, or run it, in 30 days.' },
  { id: 'asked90', label: 'Not asked for in 90 days', hint: 'AIStudio did not ask for this model, or run it, in 90 days.' },
  { id: 'notHost', label: "Not for AIStudio's engines", hint: "No engine of AIStudio can load this kind and family." },
]

/** The kinds each chip stands for; every kind not listed is "Other". */
export const KIND_CHIPS: { id: string; label: string; kinds: string[] }[] = [
  { id: 'checkpoint', label: 'Checkpoints', kinds: ['checkpoint'] },
  { id: 'diffusion-model', label: 'Diffusion models', kinds: ['diffusion-model'] },
  { id: 'lora', label: 'LoRAs', kinds: ['lora'] },
  { id: 'vae', label: 'VAEs', kinds: ['vae'] },
  { id: 'text-encoder', label: 'Text encoders', kinds: ['text-encoder'] },
  { id: 'upscaler', label: 'Upscalers', kinds: ['upscaler'] },
  { id: 'control', label: 'Control', kinds: ['controlnet', 'model-patch', 'ipadapter', 'style-model', 'gligen', 'photomaker'] },
  { id: 'other', label: 'Other', kinds: [] },
]

export function kindChip(record: StorageRecord): string {
  return KIND_CHIPS.find((chip) => chip.kinds.includes(record.kind))?.id ?? 'other'
}

export const NO_FOLDER = '(no folder)'
export const folderValue = (record: StorageRecord) => record.folder ?? NO_FOLDER

export const SOURCE_CHIPS: { id: string; label: string }[] = [
  { id: 'civitai', label: 'Civitai' },
  { id: 'hf', label: 'Hugging Face' },
  { id: 'converted', label: 'Converted here' },
  { id: 'merged', label: 'Merged here' },
  { id: 'forged', label: 'Forged here' },
  { id: 'local', label: 'Added from disk' },
]

export function sourceChip(record: StorageRecord): string {
  return record.origin === 'convert' ? 'converted' : record.origin === 'merge' ? 'merged' : record.origin === 'forge' ? 'forged' : record.source
}

export type StorageFilters = {
  query: string
  kinds: string[]
  /** ComfyUI folders, narrowing the "Other" kind chip */
  folders: string[]
  families: string[]
  sources: string[]
  questions: QuestionId[]
}

export const NO_FILTERS: StorageFilters = { query: '', kinds: [], folders: [], families: [], sources: [], questions: [] }

/** Saved filters from an older page or a hand-edited store: every field present, nothing unknown kept. */
export function normalizeFilters(saved: unknown): StorageFilters {
  const source = (saved && typeof saved === 'object' ? saved : {}) as Record<string, unknown>
  const list = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
  const known = new Set<string>(QUESTIONS.map((question) => question.id))
  return {
    query: typeof source.query === 'string' ? source.query : '',
    kinds: list(source.kinds).filter((kind) => KIND_CHIPS.some((chip) => chip.id === kind)),
    folders: list(source.folders),
    families: list(source.families),
    sources: list(source.sources).filter((value) => SOURCE_CHIPS.some((chip) => chip.id === value)),
    questions: list(source.questions).filter((id): id is QuestionId => known.has(id)),
  }
}

export function hasFilters(filters: StorageFilters): boolean {
  return Boolean(filters.query.trim()) || filters.kinds.length > 0 || filters.families.length > 0 || filters.sources.length > 0 || filters.questions.length > 0
}

/** Has tracking run for at least this many days (so "not asked for in N days" can be said)? */
export const trackedFor = (context: Pick<StorageContext, 'now' | 'usageSince'>, days: number) => context.usageSince !== null && context.now - context.usageSince >= days * DAY

const dayText = (at: number) => new Date(at).toISOString().slice(0, 10)

/** What a question can say now: the "not asked" ones only once tracking is as old as their window, the "unused" one says what weightroom knows. */
export function questionInfo(item: { id: QuestionId; label: string; hint: string }, context: Pick<StorageContext, 'now' | 'usageSince'>): { label: string; hint: string; available: boolean } {
  const days = item.id === 'asked30' ? 30 : item.id === 'asked90' ? 90 : 0
  const since = context.usageSince
  const began = since === null ? 'Tracking has not begun' : `Tracking began ${dayText(since)}`
  if (days && !trackedFor(context, days)) {
    return { label: item.label, hint: since === null ? `${began}; this answer is not available yet.` : `${began}; available from ${dayText(since + days * DAY)}.`, available: false }
  }
  if (item.id === 'unused') {
    const known = since === null ? '' : ` Weightroom has recorded the models AIStudio's runs loaded since ${dayText(since)}.`
    return { label: item.label, hint: `${item.hint} Weightroom only knows the stages and engine defaults AIStudio declares and the models its runs reported; a model you pick yourself and nothing has run since is not known.${known}`, available: true }
  }
  return { label: item.label, hint: item.hint, available: true }
}

/** What the filters need to know about the whole library; built once per report. */
export type StorageContext = {
  now: number
  /** when weightroom began recording which models were asked for (ms); null when it did not say */
  usageSince: number | null
  /** how far back "asked for" is looked at: STALE_DAYS, or less when tracking is younger (nothing is stamped before it began) */
  lookbackDays: number
  groups: StorageGroup[]
  groupOf: ReadonlyMap<string, StorageGroup>
  duplicates: ReadonlyMap<string, DuplicateFlag>
  /** is this group in use within N days (memoised) */
  inUse: (group: StorageGroup, days: number) => boolean
}

export function buildContext(records: readonly StorageRecord[], now: number, usageSince: string | null = null): StorageContext {
  const began = usageSince === null ? NaN : Date.parse(usageSince)
  const since = Number.isFinite(began) ? began : null
  const groups = buildGroups(records)
  const groupOf = new Map<string, StorageGroup>()
  for (const group of groups) for (const member of group.members) groupOf.set(member.record.id, group)
  const memo = new Map<string, boolean>()
  const inUse = (group: StorageGroup, days: number) => {
    const key = `${group.id}/${days}`
    let value = memo.get(key)
    if (value === undefined) memo.set(key, value = groupInUse(group, now, days))
    return value
  }
  const lookbackDays = since === null ? STALE_DAYS : Math.min(STALE_DAYS, Math.max(0, (now - since) / DAY))
  return { now, usageSince: since, lookbackDays, groups, groupOf, duplicates: findDuplicates(records), inUse }
}

function question(id: QuestionId, record: StorageRecord, context: StorageContext): boolean {
  switch (id) {
    case 'unused': return !context.inUse(context.groupOf.get(record.id)!, STALE_DAYS)
    case 'copies': return record.copyOf !== null
    case 'merges': return record.origin === 'merge'
    case 'duplicates': return context.duplicates.has(record.id)
    case 'large': return record.bytes > LARGE_BYTES
    // nothing is stamped before tracking began, so "not asked" says nothing until tracking is as old as the window
    case 'asked30': return trackedFor(context, 30) && !askedWithin(record, 30, context.now)
    case 'asked90': return trackedFor(context, 90) && !askedWithin(record, 90, context.now)
    case 'notHost': return !record.hostWants
  }
}

/** A part of the filters to leave out, to count a chip against everything else that is chosen. */
export type Skip = 'kinds' | 'folders' | 'families' | 'sources' | QuestionId | undefined

export function matchesFilters(record: StorageRecord, context: StorageContext, filters: StorageFilters, skip?: Skip): boolean {
  if (skip !== 'kinds' && filters.kinds.length) {
    const chip = kindChip(record)
    if (!filters.kinds.includes(chip)) return false
    if (chip === 'other' && skip !== 'folders' && filters.folders.length && !filters.folders.includes(folderValue(record))) return false
  }
  if (skip !== 'families' && filters.families.length && !filters.families.includes(familyValue(record))) return false
  if (skip !== 'sources' && filters.sources.length && !filters.sources.includes(sourceChip(record))) return false
  for (const id of filters.questions) if (id !== skip && !question(id, record, context)) return false
  const needle = filters.query.trim().toLowerCase()
  if (needle) {
    const haystack = [record.name, record.version ?? '', ...record.links.map(linkPath)].join('\n').toLowerCase()
    if (!haystack.includes(needle)) return false
  }
  return true
}

export function filterRecords(records: readonly StorageRecord[], context: StorageContext, filters: StorageFilters): StorageRecord[] {
  return records.filter((record) => matchesFilters(record, context, filters))
}

/** The groups with at least one model that passes the filters, and the ids of the members that do pass. */
export function filterGroups(context: StorageContext, filters: StorageFilters): { groups: StorageGroup[]; matching: Set<string> } {
  if (!hasFilters(filters)) {
    return { groups: context.groups, matching: new Set(context.groups.flatMap((group) => group.members.map((member) => member.record.id))) }
  }
  const matching = new Set<string>()
  const groups = context.groups.filter((group) => {
    let any = false
    for (const member of group.members) if (matchesFilters(member.record, context, filters)) { matching.add(member.record.id); any = true }
    return any
  })
  return { groups, matching }
}

export type Tally = { count: number; bytes: number }
export type ChipCounts = {
  kinds: Map<string, Tally>
  folders: Map<string, Tally>
  families: Map<string, Tally>
  sources: Map<string, Tally>
  questions: Map<QuestionId, Tally>
}

function add(map: Map<string, Tally>, key: string, record: StorageRecord) {
  const tally = map.get(key) ?? { count: 0, bytes: 0 }
  tally.count++
  tally.bytes += record.bytes
  map.set(key, tally)
}

/** For each chip: the models (and their own bytes) that pass every other chosen filter and are in the chip. */
export function chipCounts(records: readonly StorageRecord[], context: StorageContext, filters: StorageFilters): ChipCounts {
  const counts: ChipCounts = { kinds: new Map(), folders: new Map(), families: new Map(), sources: new Map(), questions: new Map() }
  for (const record of records) {
    if (matchesFilters(record, context, filters, 'kinds')) add(counts.kinds, kindChip(record), record)
    if (kindChip(record) === 'other' && matchesFilters(record, context, filters, 'folders')) add(counts.folders, folderValue(record), record)
    if (matchesFilters(record, context, filters, 'families')) add(counts.families, familyValue(record), record)
    if (matchesFilters(record, context, filters, 'sources')) add(counts.sources, sourceChip(record), record)
    for (const { id } of QUESTIONS) {
      if (question(id, record, context) && matchesFilters(record, context, filters, id)) add(counts.questions as Map<string, Tally>, id, record)
    }
  }
  return counts
}

export function tallyOf(map: ReadonlyMap<string, Tally>, key: string): Tally {
  return map.get(key) ?? { count: 0, bytes: 0 }
}

/** The family's label for a filter value, for the active-filter chips. */
export function familyLabelOf(records: readonly StorageRecord[], value: string): string {
  return value === NO_FAMILY ? 'No family' : records.find((record) => record.family === value)?.familyLabel ?? value
}

// ---- selection ----------------------------------------------------------------------------------------------

/** The ids with the converted copies whose original is also chosen left out: the original takes its copies with it. */
export function dropImpliedCopies(records: readonly StorageRecord[], ids: Iterable<string>): string[] {
  const chosen = new Set(ids)
  const byId = new Map(records.map((record) => [record.id, record]))
  const implied = (id: string) => {
    const seen = new Set([id])
    let up = byId.get(id)?.copyOf ?? null
    while (up && !seen.has(up)) {
      if (chosen.has(up)) return true
      seen.add(up)
      up = byId.get(up)?.copyOf ?? null
    }
    return false
  }
  return [...chosen].filter((id) => !implied(id)).sort()
}

/** What removing these ids frees at least: their own bytes plus those of the converted copies that go with them. */
export function removedBytes(records: readonly StorageRecord[], ids: Iterable<string>): number {
  const byId = new Map(records.map((record) => [record.id, record]))
  const all = new Set<string>()
  const take = (id: string) => {
    if (all.has(id) || !byId.has(id)) return
    all.add(id)
    for (const copy of byId.get(id)!.copies) take(copy)
  }
  for (const id of ids) take(id)
  let total = 0
  for (const id of all) total += byId.get(id)!.bytes
  return total
}

// ---- suggested clean-ups ------------------------------------------------------------------------------------

export type Suggestion = {
  id: 'copies' | 'duplicates' | 'partials' | 'loras' | 'stale'
  label: string
  hint: string
  count: number
  bytes: number
  /** the models to select; the list shows them with `filters` applied */
  ids: string[]
  filters: StorageFilters
  /** removable leftovers to select (the page scrolls to them) */
  leftovers: string[]
}

/** Computed, never acted on: what the owner can review and remove through the usual confirm. Empty ones are left out. */
export function suggestCleanups(records: readonly StorageRecord[], leftovers: readonly StorageLeftover[], context: StorageContext): Suggestion[] {
  const make = (patch: Pick<Suggestion, 'id' | 'label' | 'hint' | 'filters'> & { ids?: string[]; leftovers?: string[]; bytes?: number }): Suggestion => {
    const ids = patch.ids ?? []
    return { ...patch, ids, leftovers: patch.leftovers ?? [], count: ids.length + (patch.leftovers?.length ?? 0), bytes: patch.bytes ?? removedBytes(records, ids) }
  }
  const copies = context.groups.flatMap((group) => unusedCopies(group, context)).map((record) => record.id)
  const extras = duplicateExtras(records, context.duplicates)
  const partials = leftovers.filter((item) => item.kind === 'transfer' && item.removable)
  const loraFilters: StorageFilters = { ...NO_FILTERS, kinds: ['lora'], questions: ['notHost', 'unused'] }
  const staleFilters: StorageFilters = { ...NO_FILTERS, questions: ['asked90', 'unused'] }
  const list = [
    make({
      id: 'copies', label: 'Unused converted copies', ids: copies, filters: { ...NO_FILTERS, questions: ['copies'] },
      hint: 'A copy is a cache: AIStudio makes it again when an engine needs it, which costs conversion time but no download. Left out: copies whose original, or anything made from it, is used by AIStudio or was asked for since tracking began.',
    }),
    make({
      id: 'duplicates', label: 'Duplicate files', ids: extras, filters: { ...NO_FILTERS, questions: ['duplicates'] },
      hint: 'The same model stored twice. One of each is kept (the one in use, else the one asked for last, else the oldest).',
    }),
    make({
      id: 'partials', label: 'Stale partial downloads', leftovers: partials.map((item) => item.path), bytes: partials.reduce((sum, item) => sum + item.bytes, 0), filters: NO_FILTERS,
      hint: 'Files of downloads that stopped or were cancelled and that nothing is waiting for.',
    }),
    make({
      id: 'loras', label: "Unused LoRAs AIStudio's engines can't load", ids: filterRecords(records, context, loraFilters).map((record) => record.id), filters: loraFilters,
      hint: "LoRAs for a family no engine of AIStudio loads, that no stage uses and AIStudio did not ask for or run since tracking began (at most 90 days back).",
    }),
    // only once tracking is 90 days old: before that "not asked in 90 days" would only mean "not asked yet"
    ...(trackedFor(context, STALE_DAYS)
      ? [make({
        id: 'stale', label: 'Not asked for in 90 days and not pinned or used by AIStudio', ids: filterRecords(records, context, staleFilters).map((record) => record.id), filters: staleFilters,
        hint: 'Weightroom only knows the stages and engine defaults AIStudio declares and the models its runs reported. Converted copies here are made again when needed.',
      })]
      : []),
  ]
  return list.filter((item) => item.count > 0)
}
