import type { BitState } from './avatar'
import { record, type Choreography, type PresenceStep, type Rec, type ToolEntry } from './choreography'
import type { GearId } from './gear'
import type { LockPhrases, Probe } from './guard'
import type { HatId } from './hats'
import type { Beat, Stage } from './stage'

/**
 * How a plugin plugs Bit into a view: mark the view's targets with `attribute`, stage its state with `useStage(adapter, …)`,
 * mount `<PresenceLayer adapter={…} />` in the view's root and put `<BitSwitch />` and `<BitDock />` at the right end of its
 * toolbar. The adapter says what the state is and how it changes (the diff into beats), how each beat is acted out, what the
 * agent's calls carry and say, what the questions its tools put to the model are about, the lock's words and Bit's hat there; the
 * module does everything else: where Bit stands (beside each target, never on it), his dock and his trips to and from it.
 */
export type BitAdapter<S, B extends Beat<S> = Beat<S>> = {
  /** the attribute the view's targets carry (`data-forge`): a step's target `render:1` is `[data-forge="render:1"]` */
  attribute: string
  /** what changed from `a` (what the view shows, plus the beats still to land) to `b` (the live state), as beats in the order
   * Bit performs them; a `sync` beat has nothing to act out */
  diff: (a: S, b: S) => B[]
  /** whether `next` is performed together with `first`, the first beat of a run that arrived together (a batch of scores judged
   * in one trip) */
  together?: (first: B, next: B) => boolean
  /** how a beat (or beats performed together) is acted out: spread `cue.lands(beat)` onto the step whose moment shows it.
   * Null lands them at once. */
  perform: (beats: B[], cue: Cue<S, B>) => Choreography | null
  /** what each tool call carries and says when it starts, and where it looks, by tool name */
  acts: Record<string, Act<S, B>>
  /** calls that take a while: Bit works in his dock while they run and nothing else is going on */
  long?: ReadonlySet<string>
  /** the questions a tool puts to the model (`ask` entries) and their verdicts */
  study?: StudyHooks<S, B>
  /** the lock on the view while the agent's turn runs */
  lock: LockHooks
  /** Bit's hat in this view (a choreography or step may wear another for its duration) */
  hat?: HatId | null
}

/** What the adapter's hooks are told when they decide: the stage, the agent's running call and what Bit has studied. */
export type Cue<S, B extends Beat<S>> = {
  /** the staged state: `target` is the live state, `project()` what the view shows once the pending beats landed */
  stage: Stage<S, B>
  /** the agent's latest call, its input as a record; null between turns */
  tool: { name: string; input: Rec } | null
  /** targets lately put up for judging (`StudyHooks.subjects`), oldest first */
  recent: readonly string[]
  /** targets a question was already about */
  studied: ReadonlySet<string>
  /** whether Bit already studied `target` for the running call (its question's thinking played), so its verdict plays alone;
   * true once, then it is used up */
  inspected: (target: string) => boolean
  /** what to spread onto the step whose moment shows `beat`: the beat's time starts with the step and it lands there */
  lands: (beat: B) => Pick<PresenceStep, 'onStart' | 'onCommit'>
}

/** A tool call that is not a state change by itself: what Bit carries, wears and says when it starts, and where it looks.
 * Whatever the call changes is shown by the beats, never decided here. `step` makes Bit act for calls that change nothing the
 * view shows (a look at the shelf, a trace in progress). */
export type Act<S, B extends Beat<S>> = {
  gear: GearId | null
  /** the hat while the call's opening plays and Bit works on it (undefined: the view's own) */
  hat?: HatId | null
  /** Bit's line when the call starts (an agent panel can show it too, `lineFor`); null says nothing, and without a step does nothing */
  line: (input: Rec) => string | null
  step?: (input: Rec, cue: Cue<S, B>) => PresenceStep | null
  /** Bit's pose while the step plays out (default idle) */
  state?: BitState
  /** a call that studies a target itself (a rating of an old render): that target, whose verdict then plays alone; null forgets
   * the last one */
  studies?: (input: Rec, cue: Cue<S, B>) => string | null
}

/** What a question to the model is about: the target Bit studies until its verdict lands. */
export type Study = {
  target: string
  /** a target to use when `target` is not on screen */
  fallback?: string
  /** `study` (default): glasses on, leaning in over it (a picture); `watch`: seated beside it with popcorn (a take) */
  how?: 'study' | 'watch'
  /** the hat meanwhile (undefined: the running call's, else the view's own) */
  hat?: HatId | null
  /** Bit's line as he starts (default: "Judging it…" for a rating, else "Let me look…" or "Let me watch…") */
  line?: string | null
}

export type StudyHooks<S, B extends Beat<S>> = {
  /** what a question a tool puts to the model (an `ask` entry: a rating, an attribution) is about; null lets it pass */
  about: (entry: ToolEntry, cue: Cue<S, B>) => Study | null
  /** whether the view already shows what is judged (default true); if not, Bit studies it right after the beat that `reveals` it */
  shown?: (study: Study, cue: Cue<S, B>) => boolean
  /** whether `beat` brings what `target` shows on screen (a finished render's flash) */
  reveals?: (beat: B, target: string) => boolean
  /** whether `beat` is the verdict on `target` (its score): the study ends as it plays */
  verdict: (beat: B, target: string) => boolean
  /** the targets `beat` puts up for judging later (renders queued), which `cue.recent` lists */
  subjects?: (beat: B) => string[]
}

/** The lock on the view while the agent's turn runs: what a held click or key concerns and what Bit asks about it. */
export type LockHooks = {
  /** what a held click (its element) or key concerns: the topic of Bit's question */
  topic: (element: Probe | null, key?: string) => string
  /** Bit's question about `topic`; `task` says the agent's longer task runs (a search, between its calls too), `calls` are the
   * turn's tool calls */
  question: (topic: string, cue: { task: boolean; calls: readonly ToolEntry[] }) => string
  /** controls that are dragged, not clicked (besides sliders and draggables): a held one is focused again, never replayed */
  drag?: string
  /** view-only controls that stay free while the view is locked (playing, opening a picture, folds, tabs); native video and
   * audio, and anything marked `data-bit-free`, always are. Bit never stands on any of them. */
  free?: string
  /** the lock's words that differ from Bit's own (guard.ts `PHRASES`) */
  phrases?: Partial<LockPhrases>
  /** true: the view is never locked while the agent works (Video › Scratch) */
  off?: boolean
}

/** What Bit says when a tool call starts, for an agent panel to show the same line; null for a call with none (and questions). */
export function lineFor(adapter: { acts: Record<string, { line: (input: Rec) => string | null }> }, entry: ToolEntry): string | null {
  return Object.hasOwn(adapter.acts, entry.name) ? adapter.acts[entry.name].line(record(entry.input)) : null
}
