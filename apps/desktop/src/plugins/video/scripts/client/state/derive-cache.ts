import type { ScriptsItem, ScriptsSession } from '../../contracts/types'
import { type DeriveOptions, type DerivedShot, deriveShot, drawingStale } from '../../domain/derive'
import { scriptStates, type ShotStates } from '../../domain/state'

/**
 * The page's caches over the pure derivation (domain/derive.ts), so a run moving from queued to running to ready derives again only
 * the shots that read that item, and a drawing's staleness is worked out once per change of what it reads. Results are always what
 * `deriveScript` and `drawingStale` give for the same session and items; nothing here changes what they say.
 */

// ---- Shots ----------------------------------------------------------------------------------------------------------

/** The item's keys were listed (a spread, a copy): all of it counts. */
const WHOLE = Symbol('whole')

/** What one shot's derivation read of the pool: per item, the item as it was then and the fields it read. */
type Reads = Map<string, { item: ScriptsItem; fields: Set<PropertyKey> }>
type Entry = { shot: DerivedShot; reads: Reads }

/** The reads of the shot being derived now (derivation is synchronous, so one at a time). */
let recording: Reads | null = null

function note(item: ScriptsItem, field: PropertyKey) {
  if (!recording) return
  let read = recording.get(item.id)
  if (!read) recording.set(item.id, read = { item, fields: new Set() })
  read.fields.add(field)
}

/** Each item behind a proxy that notes what is read of it while a shot is derived (its id is its identity, so never noted). */
const READS: ProxyHandler<ScriptsItem> = {
  get(target, field, receiver) {
    if (recording && field !== 'id') note(target, field)
    return Reflect.get(target, field, receiver)
  },
  has(target, field) {
    note(target, field)
    return Reflect.has(target, field)
  },
  ownKeys(target) {
    note(target, WHOLE)
    return Reflect.ownKeys(target)
  },
  getOwnPropertyDescriptor(target, field) {
    note(target, field)
    return Reflect.getOwnPropertyDescriptor(target, field)
  },
}

/** Two values read from items are the same: the same object, or the same JSON (the view's items are plain JSON). */
const same = (a: unknown, b: unknown) =>
  a === b || (typeof a === 'object' && a !== null && typeof b === 'object' && b !== null && JSON.stringify(a) === JSON.stringify(b))

/** Whether everything a shot read is still as it was; what passes is kept as the current object, so the next check is quick. */
function unchanged(reads: Reads, byId: ReadonlyMap<string, ScriptsItem>): boolean {
  for (const [id, read] of reads) {
    const now = byId.get(id)
    if (!now) return false
    if (now === read.item) continue
    if (read.fields.has(WHOLE)) {
      if (!same(read.item, now)) return false
    } else {
      const was = read.item as unknown as Record<PropertyKey, unknown>
      const is = now as unknown as Record<PropertyKey, unknown>
      for (const field of read.fields) if (!same(was[field], is[field])) return false
    }
    read.item = now
  }
  return true
}

/** The shots' ids in story order, as `deriveScript` walks them: scenes in order, each scene's shots in order. */
function storyOrder(session: ScriptsSession): string[] {
  const out: string[] = []
  for (const scene of session.scenes) for (const shot of session.shots) if (shot.scene === scene.id) out.push(shot.id)
  return out
}

const sameShots = (a: ReadonlyMap<string, DerivedShot>, b: ReadonlyMap<string, DerivedShot>) => {
  if (a.size !== b.size) return false
  const left = [...a]
  const right = [...b]
  return left.every(([id, shot], at) => right[at]![0] === id && right[at]![1] === shot)
}

/**
 * `deriveScript`, shot by shot, keeping each shot's derivation while nothing it read changed. A shot depends on the whole session
 * (any new session object derives every shot again: the view keeps the same object while nothing in it changed), the options, the
 * pool's membership and order, and the fields it read of each item; a run changing an item's state derives only the shots that read
 * that item's state. The map is the same object when no shot changed.
 */
export class DeriveCache {
  private session: ScriptsSession | null = null
  private adult = false
  private ids = ''
  private states: Map<string, ShotStates> | null = null
  private entries = new Map<string, Entry>()
  private last: Map<string, DerivedShot> | null = null

  derive(session: ScriptsSession, items: readonly ScriptsItem[], options: DeriveOptions = {}): Map<string, DerivedShot> {
    const adult = options.adult === true
    const ids = items.map((item) => item.id).join('\n')
    if (session !== this.session || adult !== this.adult || ids !== this.ids) {
      this.session = session
      this.adult = adult
      this.ids = ids
      this.states = null
      this.entries = new Map()
    }
    const byId = new Map(items.map((item) => [item.id, item]))
    let watched: ScriptsItem[] | null = null
    const out = new Map<string, DerivedShot>()
    for (const shotId of storyOrder(session)) {
      const kept = this.entries.get(shotId)
      if (kept && unchanged(kept.reads, byId)) {
        out.set(shotId, kept.shot)
        continue
      }
      watched ??= items.map((item) => new Proxy(item, READS))
      this.states ??= scriptStates(session)
      const reads: Reads = new Map()
      recording = reads
      let shot: DerivedShot
      try {
        shot = deriveShot(session, watched, shotId, this.states, options)
      } finally {
        recording = null
      }
      this.entries.set(shotId, { shot, reads })
      out.set(shotId, shot)
    }
    if (this.last && sameShots(this.last, out)) return this.last
    this.last = out
    return out
  }
}

// ---- The pool's index -----------------------------------------------------------------------------------------------

export type ItemIndex = {
  byId: ReadonlyMap<string, ScriptsItem>
  /** each shot's takes, in pool order */
  takesByShot: ReadonlyMap<string, readonly ScriptsItem[]>
}

/** The items by id and each shot's takes, made once per list of items so a block never scans the pool. */
export function indexItems(items: readonly ScriptsItem[]): ItemIndex {
  const byId = new Map<string, ScriptsItem>()
  const takesByShot = new Map<string, ScriptsItem[]>()
  for (const item of items) {
    // the first of a repeated id wins, as `items.find` would
    if (!byId.has(item.id)) byId.set(item.id, item)
    const shot = item.kind === 'take' ? item.for?.shot : null
    if (!shot) continue
    const list = takesByShot.get(shot)
    if (list) list.push(item)
    else takesByShot.set(shot, [item])
  }
  return { byId, takesByShot }
}

// ---- Drawings out of date -------------------------------------------------------------------------------------------

/** A drawing's last answer: valid while the session, the front it was drawn from and that front's own answer are the same. */
type StaleHit = { session: ScriptsSession; front: ScriptsItem | null; frontStale: string | null; result: string | null }
const staleHits = new WeakMap<ScriptsItem, StaleHit>()

/** The front a view was drawn from (`recipe.made` 'view'), as `drawingStale` finds it, or null. */
function frontOf(item: ScriptsItem, byId: ReadonlyMap<string, ScriptsItem>): ScriptsItem | null {
  if ((item.recipe as Record<string, unknown> | null)?.made !== 'view') return null
  const source = item.inputs?.find((one) => one.as === 'source')
  return source ? byId.get(source.item) ?? null : null
}

/**
 * `drawingStale` for the open session and pool, remembered per item: an item keeps its answer while it is the same object (the view
 * keeps the objects of items that did not change), the session is the same and the front it was drawn from is the same with the same
 * answer. A drawing that cannot be worked out (a front that loops back to itself) reads as up to date, never as a crash.
 */
export function staleDrawings(session: ScriptsSession, items: readonly ScriptsItem[], byId: ReadonlyMap<string, ScriptsItem>): (item: ScriptsItem) => string | null {
  const seen = new Map<ScriptsItem, string | null>()
  const visiting = new Set<ScriptsItem>()
  const of = (item: ScriptsItem): string | null => {
    if (item.kind !== 'drawing' || item.state !== 'ready') return null
    const known = seen.get(item)
    if (known !== undefined) return known
    if (visiting.has(item)) return null
    visiting.add(item)
    try {
      const front = frontOf(item, byId)
      const frontStale = front ? of(front) : null
      const hit = staleHits.get(item)
      let result: string | null
      if (hit && hit.session === session && hit.front === front && hit.frontStale === frontStale) {
        result = hit.result
      } else {
        try {
          result = drawingStale(session, items, item)
        } catch (error) {
          console.error('[scripts] could not tell whether a drawing is out of date', item.id, error)
          result = null
        }
        staleHits.set(item, { session, front, frontStale, result })
      }
      seen.set(item, result)
      return result
    } finally {
      visiting.delete(item)
    }
  }
  return of
}
