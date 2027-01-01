import type { BitState } from './avatar'
import type { GearId } from './gear'
import type { HatId } from './hats'

/** A tool call of the agent's live turn, as Bit plays it; the questions a tool puts to the model come as entries named `ask`. */
export type ToolEntry = { id: string; name: string; input: unknown; output: unknown; running: boolean }

/** The name of the entries that are a question a tool put to the model (a rating, an attribution), not a call. */
export const ASK = 'ask'

export type PresenceActionKind = 'fly' | 'drag' | 'twist' | 'press' | 'scan' | 'look' | 'pin' | 'judge' | 'toss' | 'cheer' | 'mint' | 'flash' | 'shrug' | 'clap' | 'shout' | 'stamp' | 'watch'

/** What the player acts out, on the view's elements: a target is the value of the adapter's attribute (`data-forge`) on one. */
export type PresenceStep = {
  action: PresenceActionKind
  /** the element to act on (`[<attribute>="<target>"]`) */
  target: string
  /** a drag's source (`target` is where it lands) */
  from?: string
  /** what a drag carries; a toss's chip, a cheer's line, a clap's call (default "Action!"), a shout's words, a stamp's verdict word */
  label?: string
  /** a target to use when `target` is not on screen */
  fallback?: string
  /** the prop to switch to when the step starts; a clap, a shout, a stamp and a watch bring their own unless it names one */
  gear?: GearId | null
  /** the hat for the step's duration; undefined keeps the choreography's */
  hat?: HatId | null
  /** judge and stamp: the score to reveal (null = unscored) */
  score?: number | null
  /** stamp: whether the verdict is a good one (default: a score of 6 or more; a word alone is good) */
  good?: boolean
  /** judge: `inspect` stops after the thinking beat, `verdict` is the score reveal and reaction alone, `full` (default) is all of it */
  stage?: 'inspect' | 'verdict' | 'full'
  /** judge: a shorter pass, for the later renders of a batch */
  brief?: boolean
  /** the step starts (its beat may now take its full time before it commits itself) */
  onStart?: () => void
  /** the change this step shows lands now: fired exactly at the drop, toss, press, flash, stamp, paint, snap or when the sound
   * waves arrive; a twist fires it in several increments, `progress` 1 being the last. A step whose target is not on screen, or
   * that is cut short, fires it at once. */
  onCommit?: (progress: number) => void
}

export type Choreography = {
  id: string
  steps: PresenceStep[]
  /** the prop to carry from the start; undefined keeps the one in hand */
  gear?: GearId | null
  /** the hat while it plays; undefined: the view's own (the adapter's `hat`) */
  hat?: HatId | null
  state: BitState
  /** Bit's first-person line, null for none */
  line: string | null
}

export type Rec = Record<string, unknown>
export const record = (value: unknown): Rec => {
  if (typeof value === 'string') { try { return record(JSON.parse(value)) } catch { return {} } }
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Rec : {}
}
export const text = (value: unknown): string | null => typeof value === 'string' && value.trim() ? value.trim() : null
export const num = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null
export const short = (value: string, max = 28): string => value.length > max ? `${value.slice(0, max - 1)}…` : value
export const scoreText = (value: number): string => Number.isInteger(value) ? String(value) : value.toFixed(1)
