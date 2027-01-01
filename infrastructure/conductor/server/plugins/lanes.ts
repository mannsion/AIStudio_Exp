import type { LaneHooks, LaneInfo, LaneOutcome, MiddlewarePlugin } from '../../contracts/plugins.ts'

/**
 * The one lane primitive shared by the proxy request queue (`queue.ts`) and
 * the execution-job store (`jobs/store.ts`): strictly first come, first
 * served admission into a bounded number of running slots. Capacity comes
 * from the lane's derived settings (provider plugin + pushed provider
 * config); registered middleware may hold admission (429 backoff) or
 * narrow concurrency (adaptive headroom), and observes every settled attempt
 * (accounting). A local engine's relayed requests and its jobs share the same
 * lane, so an engine never runs two things at once. Memory only.
 */

export type LaneSettings = Omit<LaneInfo, 'id'>

export type LaneView = LaneInfo & {
  /** Effective concurrency after middleware (≤ capacity). */
  limit: number
  running: number
  queued: number
  /** Milliseconds admission is currently held for (429 backoff), 0 when open. */
  heldMs: number
}

export type Lane = {
  readonly id: string
  /**
   * Queues `ticket`; `start` runs when it is admitted (possibly synchronously). `group` is what it needs loaded (a request's model):
   * on a one-model lane it is admitted only beside running tickets of the same group.
   */
  enqueue(ticket: string, start: () => void, group?: string): void
  /** Removes a still-waiting ticket. Returns false when it was not waiting. */
  withdraw(ticket: string): boolean
  /** Frees a running ticket's slot and reports its final outcome to middleware. */
  settle(ticket: string, outcome: LaneOutcome): void
  /** Reports an intermediate attempt (e.g. a 429 that will be retried) without freeing the slot. */
  report(outcome: LaneOutcome): void
  waiting(): readonly string[]
  isRunning(ticket: string): boolean
  running(): number
  info(): LaneInfo
  view(): LaneView
  pump(): void
}

export type LaneRegistry = {
  /** Returns the lane, creating it on first use; `settings` (re)binds how its capacity is derived. */
  ensure(id: string, settings: () => LaneSettings | null): Lane
  get(id: string): Lane | undefined
  views(): LaneView[]
  /** Called after any lane admits, settles or changes, including timer-driven admissions. */
  onChange(listener: () => void): () => void
  pumpAll(): void
  dispose(): void
}

type Schedule = (callback: () => void, ms: number) => () => void

const defaultSchedule: Schedule = (callback, ms) => {
  const timer = setTimeout(callback, ms)
  return () => clearTimeout(timer)
}

export function createLaneRegistry(options: { middleware: () => MiddlewarePlugin[]; now?: () => number; schedule?: Schedule }): LaneRegistry {
  const now = options.now ?? (() => Date.now())
  const schedule = options.schedule ?? defaultSchedule
  const lanes = new Map<string, Lane & { dispose(): void }>()
  const listeners = new Set<() => void>()

  function notify() {
    for (const listener of listeners) { try { listener() } catch { /* a broken subscriber must not break lanes */ } }
  }

  function hooks(): LaneHooks[] {
    return options.middleware().map((plugin) => plugin.hooks)
  }

  function guarded<T>(fallback: T, run: () => T): T {
    try { return run() } catch { return fallback }
  }

  function createLane(id: string, initial: () => LaneSettings | null) {
    let settings = initial
    const queue: { ticket: string; start: () => void; group: string | undefined }[] = []
    // running tickets and the group each needs loaded
    const active = new Map<string, string | undefined>()
    let cancelTimer: (() => void) | null = null
    let timerAt = 0
    let pumping = false

    function info(): LaneInfo {
      const current = settings()
      return current ? { id, ...current } : { id, capacity: 0, adaptive: false, local: false }
    }

    function limit(lane: LaneInfo): number {
      let value = lane.capacity
      for (const hook of hooks()) if (hook.limit) value = Math.min(value, guarded(value, () => hook.limit!(lane, value)))
      return Math.max(0, value)
    }

    function held(lane: LaneInfo, at: number): number {
      let wait = 0
      for (const hook of hooks()) if (hook.delay) wait = Math.max(wait, guarded(0, () => hook.delay!(lane, at)))
      return wait
    }

    function arm(ms: number) {
      const at = now() + ms
      if (cancelTimer && timerAt <= at) return
      cancelTimer?.()
      timerAt = at
      cancelTimer = schedule(() => { cancelTimer = null; lane.pump() }, ms)
    }

    const lane = {
      id,
      enqueue(ticket: string, start: () => void, group?: string) {
        queue.push({ ticket, start, group })
        lane.pump()
      },
      withdraw(ticket: string) {
        const index = queue.findIndex((item) => item.ticket === ticket)
        if (index < 0) return false
        queue.splice(index, 1)
        notify()
        return true
      },
      settle(ticket: string, outcome: LaneOutcome) {
        if (!active.delete(ticket)) return
        const current = info()
        for (const hook of hooks()) if (hook.onSettle) guarded(undefined, () => hook.onSettle!(current, { ...outcome, final: true }, now()))
        lane.pump()
      },
      report(outcome: LaneOutcome) {
        const current = info()
        for (const hook of hooks()) if (hook.onSettle) guarded(undefined, () => hook.onSettle!(current, { ...outcome, final: false }, now()))
        notify()
      },
      waiting: () => queue.map((item) => item.ticket),
      isRunning: (ticket: string) => active.has(ticket),
      running: () => active.size,
      info,
      view(): LaneView {
        const current = info()
        return { ...current, limit: limit(current), running: active.size, queued: queue.length, heldMs: held(current, now()) }
      },
      pump() {
        if (pumping) return
        pumping = true
        try {
          const current = info()
          if (current.groupLimit) {
            let index = 0
            while (index < queue.length) {
              const wait = held(current, now())
              if (wait > 0) { arm(wait); break }
              const item = queue[index]!
              const group = current.normalizeGroup ? current.normalizeGroup(item.group) : item.group
              const maxForGroup = Math.max(1, current.groupLimit(group))
              let runningForGroup = 0
              for (const activeGroup of active.values()) if (activeGroup === group) runningForGroup++
              if (runningForGroup >= maxForGroup) { index++; continue }
              queue.splice(index, 1)
              active.set(item.ticket, group)
              for (const hook of hooks()) if (hook.onAdmit) guarded(undefined, () => hook.onAdmit!(current, now()))
              item.start()
              // If start() settled synchronously, re-scan from the front so an earlier waiting group isn't skipped.
              if (!active.has(item.ticket)) index = 0
            }
          } else {
            while (queue.length > 0 && active.size < limit(current)) {
              const wait = held(current, now())
              if (wait > 0) { arm(wait); break }
              // one model at a time: the next request waits, and nothing passes it, while requests for another model run
              const next = queue[0]!.group
              if (current.oneModel && next !== undefined && [...active.values()].some((group) => group !== undefined && group !== next)) break
              const item = queue.shift()!
              active.set(item.ticket, item.group)
              for (const hook of hooks()) if (hook.onAdmit) guarded(undefined, () => hook.onAdmit!(current, now()))
              item.start()
            }
          }
        } finally {
          pumping = false
        }
        notify()
      },
      rebind(next: () => LaneSettings | null) {
        settings = next
      },
      dispose() {
        cancelTimer?.()
        cancelTimer = null
      },
    }
    return lane
  }

  return {
    ensure(id, settings) {
      let lane = lanes.get(id) as ReturnType<typeof createLane> | undefined
      if (lane) lane.rebind(settings)
      else { lane = createLane(id, settings); lanes.set(id, lane) }
      return lane
    },
    get: (id) => lanes.get(id),
    views: () => [...lanes.values()].map((lane) => lane.view()),
    onChange(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    pumpAll() {
      for (const lane of lanes.values()) lane.pump()
    },
    dispose() {
      for (const lane of lanes.values()) lane.dispose()
    },
  }
}
