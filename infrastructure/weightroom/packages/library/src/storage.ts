import type { Stats } from 'node:fs'
import { lstat, readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { getFamily, getKind, referenceOf, scopeOf, variantRecipe } from '../../core/mod.ts'
import type {
  HostUse, WeightroomConfiguration, ModelRecord, RemovalPlan, RemovalPlanItem, StorageBucket, StorageLeftover, StorageRecord, StorageReport, StorageUse, ViewLink,
} from '../../core/mod.ts'
import type { LibraryApi } from '../../core/src/ports.ts'
import { readJson, removeQuiet } from './atomic.ts'
import { LAYOUT, resolvePath } from './paths.ts'

/**
 * Disk use of a home, measured the way `du` counts a whole tree: every file's allocated blocks, every inode once. A store file and
 * the view entries that hard-link it are one inode, so the walk records, per inode, who holds it (a record's store files and view
 * entries, its card/page/media, a leftover, or "metadata" that nothing may remove). What a removal frees is then arithmetic over
 * that map (`planRemoval`): an inode is freed when every holder is removed and no link outside the home keeps it.
 */

/** A request Storage refuses (a pinned model without `force`, a path that is not a listed leftover); the caller answers it as a 4xx. */
export class StorageRequestError extends Error {}

const METADATA = 'm'
const recordToken = (id: string) => `r:${id}`
const extraToken = (id: string) => `e:${id}`
const leftoverToken = (path: string) => `l:${path}`

/** One inode under the home and everyone who holds a path to it. */
export type MeasuredInode = {
  bytes: number
  /** holder tokens: `r:<record>` (store files, view entries), `e:<record>` (card, page, media), `l:<leftover path>`, `m` (what no one may remove) */
  owners: Set<string>
  /** links to it exist outside the home (its link count exceeds the ones found): removing every holder here frees nothing */
  outside: boolean
}

export type Measurement = {
  report: StorageReport
  inodes: MeasuredInode[]
  /** a leftover's token → the record whose folder it sits in (removed with that record) */
  nested: Map<string, string>
  /** what each record owns on disk for the breakdowns: its own and shared model bytes, first holder by id */
  attributed: Map<string, number>
}

export type MeasureOptions = {
  /** `LibraryApi.viewEntries()`: what the views were made of */
  viewEntries: { view: ViewLink['view']; entryPath: string; recordId: string }[]
  /** the host's uses (`WeightroomConfiguration.uses`) */
  uses?: HostUse[]
  /** the host's configuration (`library.config.hostConfiguration`): what its scope takes is `hostWants` */
  configuration?: WeightroomConfiguration | null
  /** `usage.lastAsked()` */
  lastAsked?: Map<string, string>
  /** `usage.since()`: when asking began to be recorded */
  usageSince?: string
  /** record ids of downloads not finished (queued, running, paused) and their state: their partials and folders stay */
  downloads?: Map<string, 'queued' | 'running' | 'paused'>
  /** another job that writes into the store is open (a conversion, a registration): an orphan folder may be its work */
  busy?: boolean
  now?: () => number
}

const SOURCE_LABELS: Record<string, string> = { civitai: 'Civitai', hf: 'Hugging Face', local: 'Made here', url: 'Web address' }

// --- formatting -------------------------------------------------------------------------------

function sizeText(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`
  if (bytes >= 1e3) return `${Math.round(bytes / 1e3)} KB`
  return `${bytes} B`
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
function dayText(ms: number, now: number): string {
  const date = new Date(ms)
  const year = date.getUTCFullYear() === new Date(now).getUTCFullYear() ? '' : ` ${date.getUTCFullYear()}`
  return `${date.getUTCDate()} ${MONTHS[date.getUTCMonth()]}${year}`
}

// --- disk -------------------------------------------------------------------------------------

/** Total and free bytes of the disk `dir` is on (`df`); null when it cannot be read. */
export async function diskSpace(dir: string): Promise<{ total: number; free: number } | null> {
  try {
    const proc = Bun.spawn(['df', '-B1', '--output=size,avail', dir], { stdout: 'pipe', stderr: 'ignore' })
    const [stdout, code] = await Promise.all([new Response(proc.stdout).text(), proc.exited])
    if (code !== 0) return null
    const lines = stdout.trim().split('\n')
    const [total, free] = (lines[lines.length - 1] ?? '').trim().split(/\s+/).map(Number)
    return Number.isFinite(total) && Number.isFinite(free) ? { total, free } : null
  } catch {
    return null
  }
}

// --- the walk ---------------------------------------------------------------------------------

type Entry = { rel: string; abs: string; key: string; bytes: number; nlink: number; dir: boolean; symlink: boolean; mtime: number }

/** Every path under `home` (lstat only: nothing is read, symlinks are not followed), a few at a time. */
async function walkHome(home: string): Promise<Entry[]> {
  const entries: Entry[] = []
  let active = 0
  const waiting: (() => void)[] = []
  const slot = async <T>(work: () => Promise<T>): Promise<T> => {
    while (active >= 64) await new Promise<void>((resume) => waiting.push(resume))
    active++
    try {
      return await work()
    } finally {
      active--
      waiting.shift()?.()
    }
  }
  async function visit(abs: string, rel: string): Promise<void> {
    let info: Stats
    try {
      info = await slot(() => lstat(abs))
    } catch {
      return // gone while walking
    }
    const dev = info.dev
    const ino = info.ino
    entries.push({
      rel, abs, key: ino != null && dev != null ? `${dev}:${ino}` : `path:${rel}`, bytes: info.blocks != null ? info.blocks * 512 : info.size,
      nlink: info.nlink ?? 1, dir: info.isDirectory(), symlink: info.isSymbolicLink(), mtime: info.mtime?.getTime() ?? 0,
    })
    if (!info.isDirectory()) return
    let names: string[] = []
    try {
      names = await slot(() => readdir(abs))
    } catch {
      return
    }
    await Promise.all(names.map((name) => visit(join(abs, name), rel ? `${rel}/${name}` : name)))
  }
  await visit(home, '')
  return entries
}

type LeftoverDef = { kind: StorageLeftover['kind']; path: string; note: string; removable: boolean; mtime: number; entries: Entry[] }

/** The partial a transfer group names (`<id>.state.json`'s `dest`) → the record folder it is filling. */
function recordOfDest(home: string, dest: string): string | null {
  const norm = dest.replaceAll('\\', '/')
  const root = `${home.replaceAll('\\', '/').replace(/\/+$/, '')}/${LAYOUT.store}/`
  const inside = norm.startsWith(root) ? norm.slice(root.length) : (norm.match(/\/store\/([^/]+)\//)?.[0].slice('/store/'.length) ?? null)
  return inside ? inside.split('/')[0] : null
}

type TransferState = { dest?: string; size?: number | null; rangeSize?: number; ranges?: boolean[]; mode?: string }

// --- measuring --------------------------------------------------------------------------------

export async function measureStorage(home: string, records: ModelRecord[], options: MeasureOptions): Promise<Measurement> {
  const now = options.now ?? Date.now
  const started = performance.now()
  const entries = await walkHome(home)
  const recordById = new Map(records.map((record) => [record.id, record]))
  const paths = new Set(entries.map((entry) => entry.rel))
  const claims = new Map<string, string>()
  for (const item of options.viewEntries) if (recordById.has(item.recordId)) claims.set(`${item.view}/${item.entryPath}`, item.recordId)
  const listed = new Map(records.map((record) => [record.id, record.files.map((file) => file.path)]))
  const downloads = options.downloads ?? new Map()

  const leftovers = new Map<string, LeftoverDef>()
  const nested = new Map<string, string>()
  const inodes = new Map<string, MeasuredInode & { found: number; nlink: number; dir: boolean }>()

  const define = (token: string, entry: Entry, def: Omit<LeftoverDef, 'mtime' | 'entries'>) => {
    let found = leftovers.get(token)
    if (!found) leftovers.set(token, found = { ...def, mtime: 0, entries: [] })
    found.mtime = Math.max(found.mtime, entry.mtime)
    found.entries.push(entry)
    return token
  }
  const orphanBusy = (id: string) => downloads.has(id) || options.busy === true
  const orphanNote = (what: string, id: string) =>
    downloads.has(id) ? 'A download is writing here now.' : options.busy ? 'A conversion or registration is open and may be writing here.' : what

  async function owner(entry: Entry): Promise<string> {
    const parts = entry.rel.split('/')
    const top = parts[0]
    if (parts.length === 1) return METADATA // the home itself and its top-level files and folders
    switch (top) {
      case LAYOUT.store: {
        const id = parts[1]
        const record = recordById.get(id)
        if (!record) {
          return define(leftoverToken(`store/${id}`), entry, {
            kind: 'orphan', path: `store/${id}`, removable: !orphanBusy(id), note: orphanNote('A model folder whose record is gone.', id),
          })
        }
        if (parts.length === 2 || entry.dir) return recordToken(id)
        if (listed.get(id)!.some((path) => entry.rel === path || entry.rel.startsWith(`${path}/`))) return recordToken(id)
        const token = define(leftoverToken(entry.rel), entry, {
          kind: 'orphan', path: entry.rel, removable: !orphanBusy(id),
          note: orphanNote(`In the folder of ${record.name}, but not one of its files.`, id),
        })
        nested.set(token, id)
        return token
      }
      case LAYOUT.views: {
        const view = parts[1]
        if ((view !== 'comfyui' && view !== 'llm') || parts.length < 3) return METADATA
        let claimed: string | undefined
        for (let at = 3; at <= parts.length && !claimed; at++) claimed = claims.get(`${view}/${parts.slice(2, at).join('/')}`)
        if (claimed) return recordToken(claimed)
        if (entry.dir) return METADATA // folders stay: ComfyUI lists them and fails when one disappears
        let note = 'No model uses this file; it is not a link the library made.'
        if (entry.symlink) {
          const alive = await stat(entry.abs).then(() => true, () => false)
          note = alive ? 'No model uses this link.' : 'A link to a file that is gone.'
        }
        return define(leftoverToken(entry.rel), entry, { kind: 'broken-link', path: entry.rel, removable: true, note })
      }
      case LAYOUT.cards:
      case LAYOUT.pages: {
        const id = parts[1]?.replace(/\.[^.]+$/, '')
        if (parts.length !== 2 || entry.dir) return METADATA
        if (recordById.has(id)) return extraToken(id)
        return define(leftoverToken(entry.rel), entry, {
          kind: 'orphan', path: entry.rel, removable: !options.busy, note: `The ${top === LAYOUT.cards ? 'card' : 'page'} of a model that is no longer in the library.`,
        })
      }
      case LAYOUT.media: {
        const id = parts[1]
        if (recordById.has(id)) return extraToken(id)
        return define(leftoverToken(`media/${id}`), entry, {
          kind: 'orphan', path: `media/${id}`, removable: !options.busy, note: 'Pictures of a model that is no longer in the library.',
        })
      }
      case LAYOUT.transfers: {
        if (parts.length !== 2 || entry.dir) return METADATA
        // a transfer's id may itself hold dots (`<record>.<file name>.partial`): only the group's own suffix is cut
        const id = parts[1].replace(/\.(partial|state\.json|lock)$/, '')
        const path = `transfers/${id}.partial`
        return define(leftoverToken(path), entry, { kind: 'transfer', path, removable: true, note: '' })
      }
      case LAYOUT.inbox: {
        if ((parts[1] !== 'forge' && parts[1] !== 'merge') || parts.length < 3 || entry.dir) return METADATA
        return define(leftoverToken(entry.rel), entry, {
          kind: 'inbox', path: entry.rel, removable: true,
          note: `Made in AIStudio (${parts[1]}) and never saved to the library; Save would add it, removing it loses it.`,
        })
      }
      case LAYOUT.cache: {
        if (parts[1] === 'thumbs' && parts.length > 2) {
          return define(leftoverToken('cache/thumbs'), entry, {
            kind: 'cache', path: 'cache/thumbs', removable: true, note: 'Pictures of search results; they are fetched again when needed.',
          })
        }
        if (parts[1]?.startsWith('sources.sqlite') && parts.length === 2) {
          return define(leftoverToken('cache/sources.sqlite'), entry, {
            kind: 'cache', path: 'cache/sources.sqlite', removable: false,
            note: 'The search and model page cache: an open database, kept. It drops old answers by itself.',
          })
        }
        return METADATA
      }
      default:
        return METADATA
    }
  }

  for (const entry of entries) {
    const token = await owner(entry)
    let inode = inodes.get(entry.key)
    if (!inode) inodes.set(entry.key, inode = { bytes: entry.bytes, owners: new Set(), outside: false, found: 0, nlink: entry.nlink, dir: entry.dir })
    inode.owners.add(token)
    if (!entry.dir) inode.found++
  }
  for (const inode of inodes.values()) inode.outside = !inode.dir && inode.nlink > inode.found

  // --- leftovers: bytes freed by removing just this one, notes, transfers ---
  const aloneBytes = new Map<string, number>()
  for (const inode of inodes.values()) {
    if (inode.owners.size !== 1 || inode.outside) continue
    const [token] = inode.owners
    if (token.startsWith('l:')) aloneBytes.set(token, (aloneBytes.get(token) ?? 0) + inode.bytes)
  }
  const found: StorageLeftover[] = []
  for (const [token, def] of leftovers) {
    let { note, removable } = def
    const bytes = aloneBytes.get(token) ?? 0
    if (def.kind === 'transfer') {
      const id = def.path.slice('transfers/'.length, -'.partial'.length)
      const state = await readJson<TransferState>(join(home, LAYOUT.transfers, `${id}.state.json`)).catch(() => null)
      const record = state?.dest ? recordOfDest(home, state.dest) : null
      const job = record ? downloads.get(record) : undefined
      const size = state?.size ?? null
      const done = size !== null && state?.ranges && state.rangeSize
        ? Math.min(size, state.ranges.filter(Boolean).length * state.rangeSize)
        : null
      const progress = size !== null && done !== null ? `${sizeText(done)} of ${sizeText(size)}` : size !== null ? `${sizeText(size)} when finished` : `${sizeText(bytes)} so far`
      if (job) {
        removable = false
        note = job === 'running' ? `Downloading now, ${progress}.` : job === 'paused' ? `Paused download keeps this, ${progress}.` : `A queued download keeps this, ${progress}.`
      } else if (!state && downloads.size > 0) {
        removable = false
        note = 'A download is open and this partial has no state to tell whose it is.'
      } else {
        note = `Partial download, ${progress}, untouched since ${dayText(def.mtime, now())}.`
      }
    }
    found.push({ kind: def.kind, path: def.path, bytes, modifiedAt: def.mtime ? new Date(def.mtime).toISOString() : null, note, removable })
  }
  found.sort((a, b) => b.bytes - a.bytes || a.path.localeCompare(b.path))

  // --- records ---
  const norm = (token: string) => (token.startsWith('l:') && nested.has(token) ? recordToken(nested.get(token)!) : token)
  const unique = new Map<string, number>()
  const shared = new Map<string, number>()
  const sharedWith = new Map<string, Set<string>>()
  const extra = new Map<string, number>()
  const attributed = new Map<string, number>()
  let models = 0
  for (const inode of inodes.values()) {
    const tokens = new Set([...inode.owners].map(norm))
    const holders = [...tokens].filter((token) => token.startsWith('r:')).map((token) => token.slice(2)).sort()
    for (const token of tokens) if (token.startsWith('e:')) extra.set(token.slice(2), (extra.get(token.slice(2)) ?? 0) + inode.bytes)
    if (!holders.length) continue
    models += inode.bytes
    attributed.set(holders[0], (attributed.get(holders[0]) ?? 0) + inode.bytes)
    // held by someone else besides these records (another leftover, metadata, or a link outside the home): nothing here frees it
    const alone = holders.length === 1 && !inode.outside && [...tokens].every((token) => token.startsWith('r:') || token.startsWith('e:'))
    for (const id of holders) {
      if (alone) unique.set(id, (unique.get(id) ?? 0) + inode.bytes)
      else {
        shared.set(id, (shared.get(id) ?? 0) + inode.bytes)
        const others = sharedWith.get(id) ?? new Set<string>()
        for (const other of holders) if (other !== id) others.add(other)
        sharedWith.set(id, others)
      }
    }
  }

  const inodeOfPath = new Map(entries.map((entry) => [entry.rel, entry.key]))
  const bySha = new Map<string, Map<string, Set<string>>>() // sha → inode → record ids
  for (const record of records) {
    for (const file of record.files) {
      const key = file.sha256 ? inodeOfPath.get(file.path) : undefined
      if (!file.sha256 || !key) continue
      const byInode = bySha.get(file.sha256) ?? new Map<string, Set<string>>()
      const ids = byInode.get(key) ?? new Set<string>()
      ids.add(record.id)
      bySha.set(file.sha256, byInode.set(key, ids))
    }
  }
  const copiesOf = new Map<string, string[]>()
  for (const record of records) if (record.origin.via === 'convert') copiesOf.set(record.origin.from, [...(copiesOf.get(record.origin.from) ?? []), record.id])

  const uses = options.uses ?? []
  const scope = scopeOf(options.configuration)
  const childrenOf = new Map<string, Set<string>>()
  for (const record of records) {
    if (record.origin.via !== 'merge' && record.origin.via !== 'forge') continue
    for (const parent of record.origin.parents) {
      if (parent.record && recordById.has(parent.record) && parent.record !== record.id) {
        childrenOf.set(parent.record, (childrenOf.get(parent.record) ?? new Set()).add(record.id))
      }
    }
  }
  const outRecords: StorageRecord[] = records.map((record) => {
    const duplicates = new Set<string>()
    const own = new Set(record.files.map((file) => inodeOfPath.get(file.path)))
    for (const file of record.files) {
      if (!file.sha256) continue
      for (const [key, ids] of bySha.get(file.sha256) ?? []) if (!own.has(key)) for (const id of ids) duplicates.add(id)
    }
    const matched: StorageUse[] = uses
      .filter((use) => (use.sha256 && record.files.some((file) => file.sha256 === use.sha256))
        || (use.link && record.links.some((link) => link.view === use.link!.view && link.folder === use.link!.folder && link.name === use.link!.name)))
      .map((use) => ({ by: use.by, pinned: use.pinned }))
    const family = record.overrides.family ?? record.classification.family
    const kind = record.overrides.kind ?? record.classification.kind
    const origin = record.origin
    const folder = record.links.find((link) => link.view === 'comfyui')?.folder.split(/[\\/]/)[0] || null
    return {
      id: record.id,
      name: record.name,
      version: record.version ?? null,
      kind,
      family,
      familyLabel: family ? getFamily(family)?.label ?? family : null,
      source: record.source.type,
      origin: record.origin.via,
      sourceRef: referenceOf(record.source),
      createdAt: record.createdAt,
      lastAskedAt: options.lastAsked?.get(record.id) ?? null,
      bytes: unique.get(record.id) ?? 0,
      sharedBytes: shared.get(record.id) ?? 0,
      sharedWith: [...(sharedWith.get(record.id) ?? [])].sort(),
      duplicateOf: [...duplicates].sort(),
      extraBytes: extra.get(record.id) ?? 0,
      links: record.links,
      uses: matched,
      copies: (copiesOf.get(record.id) ?? []).sort(),
      copyOf: record.origin.via === 'convert' ? record.origin.from : null,
      variant: origin.via === 'convert' ? { recipe: origin.recipe, label: variantRecipe(origin.recipe)?.label ?? origin.recipe } : null,
      parents: origin.via === 'merge'
        ? origin.parents.map((parent) => ({ id: parent.record && recordById.has(parent.record) ? parent.record : null, name: parent.name, role: parent.role }))
        : origin.via === 'forge'
        ? origin.parents.map((parent) => ({ id: parent.record && recordById.has(parent.record) ? parent.record : null, name: parent.name, role: 'lora' }))
        : [],
      children: [...(childrenOf.get(record.id) ?? [])].sort(),
      hostWants: scope.allowsItem({
        kind,
        family,
        format: record.classification.format,
        source: record.source.type === 'civitai' || record.source.type === 'hf' || record.source.type === 'modelscope' ? record.source.type : undefined,
      }),
      folder,
      missingFiles: record.files.filter((file) => !paths.has(file.path)).length,
    }
  })
  outRecords.sort((a, b) => b.bytes + b.sharedBytes - (a.bytes + a.sharedBytes) || a.name.localeCompare(b.name))

  let homeBytes = 0
  for (const inode of inodes.values()) homeBytes += inode.bytes
  const leftoverBytes = found.reduce((sum, item) => sum + item.bytes, 0)
  const disk = await diskSpace(home)

  const measurement: Measurement = {
    report: {
      measuredAt: new Date(now()).toISOString(),
      usageSince: options.usageSince ?? null,
      durationMs: Math.round(performance.now() - started),
      home,
      disk,
      totals: { home: homeBytes, models, metadata: Math.max(0, homeBytes - models - leftoverBytes), leftovers: leftoverBytes },
      byKind: [], byFamily: [], bySource: [],
      records: outRecords,
      hidden: { count: 0, bytes: 0 },
      leftovers: found,
    },
    // a held-by-metadata-only inode can never be freed, so only inodes someone removable holds matter to a plan
    inodes: [...inodes.values()].filter((inode) => [...inode.owners].some((token) => token !== METADATA)).map(({ bytes, owners, outside }) => ({ bytes, owners, outside })),
    nested,
    attributed,
  }
  return scopeReport(measurement, () => true)
}

/** The report for the records `keep` allows: they alone are listed and in the breakdowns; the others are counted in `hidden`. Totals stay the whole home. */
export function scopeReport(measurement: Measurement, keep: (id: string) => boolean): Measurement {
  const { report, attributed } = measurement
  const listed = report.records.filter((record) => keep(record.id))
  const weight = (record: StorageRecord) => (attributed.get(record.id) ?? 0) + record.extraBytes
  const bucket = (id: (record: StorageRecord) => string | null, label: (id: string | null) => string): StorageBucket[] => {
    const buckets = new Map<string | null, StorageBucket>()
    for (const record of listed) {
      const key = id(record)
      const item = buckets.get(key) ?? { id: key, label: label(key), bytes: 0, count: 0 }
      item.bytes += weight(record)
      item.count++
      buckets.set(key, item)
    }
    return [...buckets.values()].sort((a, b) => b.bytes - a.bytes || a.label.localeCompare(b.label))
  }
  const hidden = report.records.filter((record) => !keep(record.id))
  return {
    ...measurement,
    report: {
      ...report,
      records: listed,
      byKind: bucket((record) => record.kind, (id) => getKind(id as never)?.label ?? String(id)),
      byFamily: bucket((record) => record.family, (id) => (id ? getFamily(id)?.label ?? id : 'Unknown')),
      bySource: bucket((record) => record.source, (id) => SOURCE_LABELS[id ?? ''] ?? String(id)),
      hidden: { count: hidden.length, bytes: hidden.reduce((sum, record) => sum + weight(record), 0) },
    },
  }
}

// --- planning ---------------------------------------------------------------------------------

/** What removing these records (`source` is the whole measurement, not a scoped one: a hidden record still holds its share) (with their converted copies) and leftovers frees, over the measured inodes; throws a `StorageRequestError` for a leftover that is not listed or may not go. */
export function planRemoval(source: Measurement, ids: string[], leftoverPaths: string[]): RemovalPlan {
  const records = new Map(source.report.records.map((record) => [record.id, record]))
  const unknown: string[] = []
  const wanted: string[] = []
  for (const id of new Set(ids)) (records.has(id) ? wanted : unknown).push(id)
  // a copy named beside its source is part of that source's item
  const withSource = new Set(wanted.filter((id) => records.get(id)!.copyOf && wanted.includes(records.get(id)!.copyOf!)))
  const itemIds = wanted.filter((id) => !withSource.has(id))

  const tokenItem = new Map<string, number>()
  const items: RemovalPlanItem[] = itemIds.map((id, index) => {
    const record = records.get(id)!
    const group = [record, ...record.copies.map((copy) => records.get(copy)).filter((copy): copy is StorageRecord => copy !== undefined)]
    for (const member of group) {
      tokenItem.set(recordToken(member.id), index)
      tokenItem.set(extraToken(member.id), index)
      for (const [token, owner] of source.nested) if (owner === member.id) tokenItem.set(token, index)
    }
    return {
      id,
      name: record.name,
      version: record.version,
      copies: group.slice(1).map((copy) => ({ id: copy.id, name: copy.name })),
      frees: 0,
      keeps: 0,
      uses: group.flatMap((member) => member.uses),
      pinned: group.some((member) => member.uses.some((use) => use.pinned)),
      links: group.flatMap((member) => member.links),
    }
  })

  const chosen: StorageLeftover[] = []
  const listed = new Map(source.report.leftovers.map((item) => [item.path, item]))
  for (const path of new Set(leftoverPaths)) {
    const item = listed.get(path)
    if (!item) throw new StorageRequestError(`${path} is not something Storage lists as a leftover.`)
    if (!item.removable) throw new StorageRequestError(`${path} cannot be removed now: ${item.note}`)
    chosen.push(item)
    if (!tokenItem.has(leftoverToken(path))) tokenItem.set(leftoverToken(path), -1)
  }

  let frees = 0
  for (const inode of source.inodes) {
    const held = [...inode.owners].map((token) => tokenItem.get(token)).filter((index): index is number => index !== undefined)
    if (!held.length) continue
    const freed = !inode.outside && [...inode.owners].every((token) => tokenItem.has(token))
    const record = held.filter((index) => index >= 0).sort((a, b) => a - b)[0]
    if (freed) frees += inode.bytes
    if (record === undefined) continue
    if (freed) items[record].frees += inode.bytes
    else items[record].keeps += inode.bytes
  }
  return { items, leftovers: chosen, frees, pinned: items.filter((item) => item.pinned).map((item) => item.id), unknown }
}

// --- removing ---------------------------------------------------------------------------------

export type RemovalProgress = { current: string; itemsDone: number; itemsTotal: number; bytesDone: number; bytesTotal: number }

/**
 * Removes records through the library's own removal (each with its copies, views synced once), then leftovers. `measurement` is a fresh
 * one: a leftover path is removed only when it lists it as removable (and it stays inside the home), never an arbitrary path.
 */
export async function removeStorage(
  home: string,
  library: Pick<LibraryApi, 'removeAll'>,
  measurement: Measurement,
  request: { ids?: string[]; leftovers?: string[]; force?: boolean },
  options: { progress?: (progress: RemovalProgress) => void; signal?: AbortSignal; removed?: (ids: string[]) => void } = {},
): Promise<{ plan: RemovalPlan; freed: number; removedIds: string[] }> {
  const plan = planRemoval(measurement, request.ids ?? [], request.leftovers ?? [])
  if (plan.pinned.length && !request.force) {
    const names = plan.items.filter((item) => item.pinned).map((item) => item.name).join(', ')
    throw new StorageRequestError(`The host needs ${names}; removal is refused unless forced.`)
  }
  for (const item of plan.leftovers) resolvePath(home, item.path)
  const itemsTotal = plan.items.length + plan.leftovers.length
  let itemsDone = 0
  let bytesDone = 0
  const report = (current: string) => options.progress?.({ current, itemsDone, itemsTotal, bytesDone, bytesTotal: plan.frees })
  report('')
  const byId = new Map(plan.items.map((item) => [item.id, item]))
  const removedIds: string[] = []
  await library.removeAll(plan.items.map((item) => item.id), {
    signal: options.signal,
    each: (record) => {
      const item = byId.get(record.id)
      report(record.name)
      if (item) {
        itemsDone++
        bytesDone += item.frees
        removedIds.push(record.id, ...item.copies.map((copy) => copy.id))
        options.removed?.([record.id, ...item.copies.map((copy) => copy.id)])
      }
    },
  })
  for (const item of plan.leftovers) {
    options.signal?.throwIfAborted()
    report(item.path)
    await removeLeftover(home, item)
    itemsDone++
    bytesDone += item.bytes
  }
  report('')
  return { plan, freed: bytesDone, removedIds }
}

async function removeLeftover(home: string, item: StorageLeftover): Promise<void> {
  const abs = resolvePath(home, item.path)
  if (item.kind === 'transfer') {
    // every file of the group (`<id>.partial`, `.state.json`, `.lock`)
    const id = item.path.slice('transfers/'.length, -'.partial'.length)
    const dir = resolvePath(home, LAYOUT.transfers)
    const names = new Set([`${id}.partial`, `${id}.state.json`, `${id}.lock`])
    for (const entry of await readdir(dir, { withFileTypes: true })) if (entry.isFile() && names.has(entry.name)) await removeQuiet(join(dir, entry.name))
  } else if (item.path === 'cache/thumbs') {
    // the folder stays: the thumbnail cache writes into it
    for (const name of await readdir(abs)) await removeQuiet(join(abs, name), { recursive: true })
  } else {
    await removeQuiet(abs, { recursive: true })
  }
}
