/** One part of a change the view shows, which Bit performs: it commits its own part of the change at the moment Bit performs it. */
export type Beat<S> = {
  /** stable per change, e.g. `rack+:<sha>` */
  id: string
  /** what is acted out; `sync` is a change with nothing to act out (a deletion, a reorder, a label): it lands as soon as the
   * beats before it did */
  kind: string
  /** applies just this beat's part to what is shown; `progress` (0…1, default 1) lets a beat land in steps */
  commit: (shown: S, progress?: number) => S
  /** extra time the beat may take to perform before it commits itself, ms */
  budgetMs: number
}

export type StageOptions = {
  /** a change shows on screen within this long, ms: a beat that was not performed by then commits itself */
  maxLagMs: number
  /** more pending beats than this and the queue collapses (everything commits) */
  queueMax: number
}

export type StageOrigin = 'agent' | 'user' | 'load'

type Entry<B> = { beat: B; deadline: number; claimed: boolean }
type Event = 'shown' | 'beats' | 'flush'

/** Whether two staged states hold the same values field by field (the same arrays, not just equal ones). */
export function sameStaged(a: object, b: object): boolean {
  const x = a as Record<string, unknown>, y = b as Record<string, unknown>
  const keys = Object.keys(x)
  return keys.length === Object.keys(y).length && keys.every((key) => x[key] === y[key])
}

/**
 * A view's staged copy of a live state. `shown` is what the view renders, `target` the latest live state. A change the agent
 * made is diffed into beats (the adapter's `diff`), which Bit performs one by one; each beat commits its own part of the change
 * at the moment Bit performs it. A later update re-diffs against `shown` plus the beats still pending, so nothing is lost or
 * repeated. Guarantees: a beat commits itself `maxLagMs` after it is created (or started), the user's changes and the first load
 * show at once, `flush` commits everything, a queue past `queueMax` beats collapses, and once no beat is pending the view shows
 * the live state itself (whatever order the beats landed in). Pure: no React, no timers (the owner calls `expire` at
 * `nextDeadline`).
 */
export class Stage<S, B extends Beat<S> = Beat<S>> {
  shown: S
  target: S
  private entries: Entry<B>[] = []
  private listeners: Record<Event, Set<() => void>> = { shown: new Set(), beats: new Set(), flush: new Set() }

  constructor(initial: S, private diff: (a: S, b: S) => B[], private options: () => StageOptions, private now: () => number = Date.now) {
    this.shown = initial
    this.target = initial
  }

  /** The beats still to land, in order. */
  get pending(): B[] { return this.entries.map((entry) => entry.beat) }

  on(event: Event, listener: () => void): () => void {
    this.listeners[event].add(listener)
    return () => { this.listeners[event].delete(listener) }
  }
  private emit(event: Event) { for (const listener of [...this.listeners[event]]) listener() }

  /** Takes the latest live state. 'agent' changes become beats; 'user' and 'load' show at once (and drop the pending beats). */
  update(target: S, origin: StageOrigin) {
    this.target = target
    if (origin !== 'agent') { this.land(); return }
    const beats = this.diff(this.project(), target)
    if (!beats.length) { if (!this.entries.length) this.shown = target; return }
    const at = this.now(), { maxLagMs, queueMax } = this.options()
    for (const beat of beats) this.entries.push({ beat, deadline: at + maxLagMs + beat.budgetMs, claimed: false })
    if (this.entries.length > queueMax) { this.land(); return }
    this.drain()
    this.emit('beats')
  }

  /** What the view would show once every pending beat landed. */
  project(): S { return this.entries.reduce((shown, entry) => entry.beat.commit(shown), this.shown) }

  /** Commits everything now: the view shows the live state. */
  flush() {
    this.land()
    this.emit('shown')
  }
  private land() {
    const had = this.entries.length > 0
    this.entries = []
    this.shown = this.target
    if (had) this.emit('flush')
  }

  /** Beats nobody has taken yet. */
  unclaimed(): B[] { return this.entries.filter((entry) => !entry.claimed).map((entry) => entry.beat) }
  /** Marks beats as taken by the director (they stay pending until they commit). */
  claim(beats: B[]) { for (const entry of this.entries) if (beats.includes(entry.beat)) entry.claimed = true }
  /** Bit starts performing `beat`: it gets a fresh `maxLagMs` from now. */
  start(beat: B) {
    const entry = this.entries.find((item) => item.beat === beat)
    if (entry) entry.deadline = Math.max(entry.deadline, this.now() + this.options().maxLagMs + beat.budgetMs)
  }

  /** Applies `beat`'s part of the change. With `progress` below 1 it applies a step of it and stays pending. Idempotent once done. */
  commit(beat: B, progress = 1) {
    const index = this.entries.findIndex((entry) => entry.beat === beat)
    if (index < 0) return
    this.shown = beat.commit(this.shown, progress)
    if (progress >= 1) { this.entries.splice(index, 1); this.drain() }
    this.emit('shown')
  }

  /** Commits the beats that are overdue; returns how many. */
  expire(): number {
    const at = this.now()
    const late = this.entries.filter((entry) => entry.deadline <= at).map((entry) => entry.beat)
    for (const beat of late) this.commit(beat)
    return late.length
  }
  /** When the next beat is overdue (a timestamp), null with none pending. */
  nextDeadline(): number | null { return this.entries.length ? Math.min(...this.entries.map((entry) => entry.deadline)) : null }

  /** Beats with nothing to act out land as soon as the ones before them did; with none left the view is the live state. */
  private drain() {
    while (this.entries.length && this.entries[0].beat.kind === 'sync') {
      const [{ beat }] = this.entries.splice(0, 1)
      this.shown = beat.commit(this.shown)
    }
    if (!this.entries.length) this.shown = this.target
  }
}
