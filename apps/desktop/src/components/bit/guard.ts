/**
 * The lock on a view while its agent works, as a pure state machine plus the words Bit uses. The view reacts to any click or key
 * by holding it and asking; the answer decides whether it is dropped (keep going) or replayed once the agent has stopped (stop
 * and hand it over). What a held interaction is about (its topic) and Bit's question come from the plugin's adapter. No DOM
 * here, so the machine is testable.
 */

/** How a held interaction can be replayed: a click clicks again, a key is dispatched again, a drag only points at its element. */
export type HeldKind = 'click' | 'drag' | 'key'

/** `topic` is what the held interaction was about (the adapter's `lock.topic`), which picks Bit's question. */
export type Held = { ref: number; kind: HeldKind; topic: string }

export type GuardState =
  | { phase: 'idle' }
  /** the question is open; `shake` counts the extra attempts made while it was (the card shakes) */
  | { phase: 'asking'; held: Held; shake: number }
  /** the agent is being stopped; the held interaction replays when its turn is over */
  | { phase: 'stopping'; held: Held }
  /** after Keep going: further attempts only bounce (`bounce` counts them) until `until` */
  | { phase: 'cooldown'; until: number; bounce: number }

export type GuardEvent =
  | { type: 'intercept'; held: Held; now: number }
  | { type: 'keep'; now: number }
  | { type: 'stop' }
  /** the turn is over (or three seconds passed): the held interaction replays */
  | { type: 'released' }
  /** the turn ended by itself while asking */
  | { type: 'reset' }
  | { type: 'tick'; now: number }

export const COOLDOWN_MS = 3000
export const STOP_WAIT_MS = 3000

export const IDLE: GuardState = { phase: 'idle' }

/** Whether an attempt at `now` opens the question (so the caller keeps what it holds). */
export function opensQuestion(state: GuardState, now: number): boolean {
  return state.phase === 'idle' || (state.phase === 'cooldown' && now >= state.until)
}

export function guardReduce(state: GuardState, event: GuardEvent): GuardState {
  switch (event.type) {
    case 'intercept':
      if (opensQuestion(state, event.now)) return { phase: 'asking', held: event.held, shake: 0 }
      if (state.phase === 'asking') return { ...state, shake: state.shake + 1 }
      if (state.phase === 'cooldown') return { ...state, bounce: state.bounce + 1 }
      return state
    case 'keep': return state.phase === 'asking' ? { phase: 'cooldown', until: event.now + COOLDOWN_MS, bounce: 0 } : state
    case 'stop': return state.phase === 'asking' ? { phase: 'stopping', held: state.held } : state
    case 'released': return state.phase === 'stopping' ? IDLE : state
    case 'reset': return state.phase === 'asking' || state.phase === 'stopping' ? IDLE : state
    case 'tick': return state.phase === 'cooldown' && event.now >= state.until ? IDLE : state
  }
}

/** The lock's words besides the question itself. */
export type LockPhrases = {
  /** the question card's two answers */
  stop: string
  keep: string
  /** what Bit says after Keep going (one of them, in turn) and after Stop */
  keepLines: readonly string[]
  stopLine: string
  /** the pill in the locked view's corner (up a few seconds when the lock starts and when an interaction is held), and the question card's name */
  strip: string
  label: string
}

/** Bit's own words for the lock; an adapter's `lock.phrases` replaces any of them. */
export const PHRASES: LockPhrases = {
  stop: 'Stop and hand it over',
  keep: 'Keep going',
  keepLines: ['Thanks — almost there.', 'Got it, carrying on.', 'Okay, back to it.'],
  stopLine: 'It\'s yours.',
  strip: 'Bit is working here. Talk to him in the agent panel; look around freely, and change anything to take over.',
  label: 'Bit is working here',
}

/** Bit's line after Keep going; `n` varies it. */
export const keepLine = (lines: readonly string[], n: number): string => lines[Math.abs(n) % lines.length]

/** The part of an element a topic lookup needs. */
export type Probe = { closest(selector: string): Probe | null; getAttribute(name: string): string | null; textContent: string | null }
