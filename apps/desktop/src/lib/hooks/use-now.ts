/**
 * `useNow(active)`: the current time, re-rendering every `policies.polling.elapsedMs` while `active`, for elapsed-time labels.
 * Replaces a per-component `setInterval` + `useState(Date.now())`: every user of the same period shares ONE interval
 * (a module-level ticker read through useSyncExternalStore), which runs only while someone is subscribed.
 *
 *   const now = useNow(job.running)
 *   const elapsed = now - job.startedAt
 *
 * `createTicker` is the logic without React or real timers, for tests.
 */
import { useCallback, useState, useSyncExternalStore } from 'react'
import { usePolicies } from '~/lib/policies/context'

export type Ticker = {
  /** Calls `listener` every `periodMs` (one shared timer per period); returns the unsubscribe. */
  subscribe: (periodMs: number, listener: () => void) => () => void
  /** The time of the last tick for a period (stable between ticks). */
  snapshot: (periodMs: number) => number
  /** How many timers are running now. */
  timers: () => number
}

type Slot = { listeners: Set<() => void>; now: number; timer: unknown }

export function createTicker(
  clock: () => number,
  start: (tick: () => void, periodMs: number) => unknown,
  stop: (timer: unknown) => void,
): Ticker {
  const slots = new Map<number, Slot>()
  const slotOf = (periodMs: number) => {
    let slot = slots.get(periodMs)
    if (!slot) { slot = { listeners: new Set(), now: clock(), timer: null }; slots.set(periodMs, slot) }
    return slot
  }
  return {
    subscribe(periodMs, listener) {
      const slot = slotOf(periodMs)
      slot.listeners.add(listener)
      if (slot.listeners.size === 1) {
        // a slot nobody watched holds an old time: refresh it before the timer starts
        slot.now = clock()
        slot.timer = start(() => {
          slot.now = clock()
          for (const each of [...slot.listeners]) each()
        }, periodMs)
      }
      return () => {
        slot.listeners.delete(listener)
        if (slot.listeners.size === 0 && slot.timer !== null) { stop(slot.timer); slot.timer = null }
      }
    },
    snapshot: (periodMs) => slotOf(periodMs).now,
    timers: () => [...slots.values()].filter((slot) => slot.timer !== null).length,
  }
}

const shared = createTicker(Date.now, (tick, periodMs) => setInterval(tick, periodMs), (timer) => clearInterval(timer as ReturnType<typeof setInterval>))
const never = () => () => {}

/** Re-renders every period while `active`, for elapsed-time labels. Inactive, it holds the time it had. */
export function useNow(active: boolean) {
  const periodMs = usePolicies().polling.elapsedMs
  const [frozen] = useState(() => Date.now())
  const subscribe = useCallback((listener: () => void) => active ? shared.subscribe(periodMs, listener) : never(), [active, periodMs])
  const snapshot = useCallback(() => active ? shared.snapshot(periodMs) : frozen, [active, periodMs, frozen])
  return useSyncExternalStore(subscribe, snapshot, snapshot)
}
