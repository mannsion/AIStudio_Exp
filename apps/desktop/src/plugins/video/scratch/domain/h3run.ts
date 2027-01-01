import type { AskedCount } from '~/lib/video/asked'
import type { H3RecipeId, TakeState } from '../contracts/types'

/**
 * H3Test's Auto run: a plan of videos carried forward one at a time, kept beside the session (`run.json`) so a restart picks it up
 * where it stood. This is the deterministic core: what is owed, what step comes next, whether the step taken has landed, and what a
 * replan from video N throws away. The driver (server/h3run.ts) reads the session, asks these functions, acts, and saves the run.
 *
 * Order is strict: the first video that owes something is the only one worked on (its words, then its render), because every video
 * after the first starts on the last frame of the one above it. Only when every video is finished does the run continue the last one
 * into a new video, until it has `shots` videos (or until switched off when `shots` is null).
 */

/** How many times one step (a video's words, its render, a continuation) is tried before the run pauses with the reason. */
export const RUN_TRIES = 3
/** How long a step may take to show up before it counts as not having happened (the agent idle, the prompt unchanged). */
export const RUN_GRACE_MS = 8_000
/** A failed step waits this long, doubled per try, before it is tried again. */
export const RUN_BACKOFF_MS = 5_000
/** A take that ended because the app or the workspace stopped, not because it failed: tried again without counting. */
const INTERRUPTED = ['Interrupted by a restart.', 'Interrupted before it finished.', 'The workspace closed.']

export type H3RunStep =
  | { kind: 'words'; rowId: string; was: string; at: number }
  | { kind: 'take'; rowId: string; takeId: string; at: number }
  | { kind: 'video'; fromRowId: string; rows: number; at: number }

/**
 * `continue`: each new video carries on from the last one's final frame, inventing the next beat of the concept as instructed.
 * `fresh`: each new video is an original of its own from the same start picture and references (a batch of pictures: one each).
 */
export type H3LoopMode = 'continue' | 'fresh'

export type H3Run = {
  /** Auto is on: the driver advances the run on every signal. */
  on: boolean
  /** How a new video comes from the ones before (absent on runs saved before modes: `continue`). */
  mode?: H3LoopMode
  /** What the user wants the run to make, in their words. */
  goal: string
  /** How many videos the run makes in all (null: it goes on until switched off). */
  shots: number | null
  /** The plan: one beat per video, by position (video 1 is `beats[0]`); a missing one is the agent's to invent. */
  beats: string[]
  recipe: H3RecipeId
  /** What each video's reference picture is, by row id (a picture sent from Make: the prompt it was drawn from and what the user asked). */
  notes?: Record<string, string>
  /** The user's steering words, sent with every prompt written again until the chain is whole. */
  feedback: string
  /** What each video still owes, by row id: its words written (again), a fresh render. */
  owed: Record<string, { words?: true; take?: true }>
  /** Failed tries of the current step per `<kind>:<rowId>`. */
  tries: Record<string, number>
  /** The step taken that has not landed yet. */
  step: H3RunStep | null
  /** No step before this time (a failed step's backoff). */
  waitUntil: number
  /** Why the last look could not go on (the app's agent or store unreachable): shown while it is retried; cleared by the next good look. */
  problem?: string | null
  /** What the loop waits on while it cannot step (Bit busy, a render running); null otherwise. */
  waiting?: string | null
  /** Why the run paused (on false); null while it runs or after it finished. */
  error: string | null
  /** Set when the run made every video it planned. */
  finishedAt: number | null
  updatedAt: number
}

/** A video as the run sees it: its prompt and whether it has a finished output. */
export type RunRow = { id: string; prompt: string; done: boolean }
export type RunTake = { id: string; rowId: string | null; state: TakeState; error: string | null }
export type RunWorld = {
  rows: readonly RunRow[]
  takes: readonly RunTake[]
  /** The agent has a turn running or requests waiting. */
  agentBusy: boolean
  /** A take of the session is queued or rendering. */
  rendering: boolean
  now: number
}

/**
 * How many videos `start_auto` runs to: the number of videos the user's request states (lib/video/asked.ts) whatever Bit passed
 * (`more`: on top of the `rows` there are; "at most": a ceiling on what he passed), never fewer than the `beats` given; without
 * one, what he passed.
 */
export function runShots(asked: AskedCount | null, passed: number | undefined, beats: number, rows: number): number | undefined {
  if (!asked) return passed
  const stated = asked.more ? rows + asked.count : asked.atMost ? Math.min(passed ?? asked.count, asked.count) : asked.count
  return Math.max(stated, beats)
}

export const modeOf = (run: H3Run): H3LoopMode => run.mode ?? 'continue'

/** Where a run stands, for the chat's Loop card: videos finished, the video being worked on, how many in all. */
export function runProgress(run: H3Run, rows: readonly { id: string; done: boolean }[]): { done: number; at: number | null; total: number | null } {
  const done = rows.filter((row) => row.done && !run.owed[row.id]).length
  const step = run.step
  const at = !step ? null : step.kind === 'video' ? rows.length + 1 : rows.findIndex((row) => row.id === step.rowId) + 1 || null
  return { done, at, total: run.shots }
}

export type RunAction =
  | { kind: 'none' }
  | { kind: 'wait'; until: number | null }
  | { kind: 'words'; index: number; rowId: string }
  | { kind: 'take'; index: number; rowId: string }
  | { kind: 'video'; index: number; rowId: string }
  | { kind: 'finish' }

export function newRun(input: { goal?: string; shots?: number | null; beats?: readonly string[]; recipe: H3RecipeId; mode?: H3LoopMode; now: number }): H3Run {
  return {
    on: false, mode: input.mode ?? 'continue', goal: (input.goal ?? '').trim(), shots: input.shots ?? null, beats: cleanBeats(input.beats ?? []), recipe: input.recipe, feedback: '',
    owed: {}, tries: {}, step: null, waitUntil: 0, error: null, finishedAt: null, updatedAt: input.now,
  }
}

const cleanBeats = (beats: readonly string[]) => beats.map((beat) => beat.trim()).slice(0, 200)
const key = (kind: string, rowId: string) => `${kind}:${rowId}`

/** Switches the run on (or off), clearing a pause; `plan` replaces what it gives (goal, shots, beats, recipe). */
export function switchRun(run: H3Run, on: boolean, now: number, plan: { goal?: string; shots?: number | null; beats?: readonly string[]; recipe?: H3RecipeId; mode?: H3LoopMode; notes?: Record<string, string> } = {}): H3Run {
  return {
    ...run, on, error: null, waitUntil: 0, updatedAt: now,
    ...on ? { finishedAt: null, tries: {} } : { step: null },
    ...plan.goal !== undefined ? { goal: plan.goal.trim() } : {},
    ...plan.shots !== undefined ? { shots: plan.shots } : {},
    ...plan.beats !== undefined ? { beats: cleanBeats(plan.beats) } : {},
    ...plan.recipe !== undefined ? { recipe: plan.recipe } : {},
    ...plan.mode !== undefined ? { mode: plan.mode } : {},
    ...plan.notes !== undefined ? { notes: plan.notes } : {},
  }
}

/** Paused with the reason: nothing more happens until it is switched on again. */
export function pauseRun(run: H3Run, error: string, now: number): H3Run {
  return { ...run, on: false, step: null, error, updatedAt: now }
}

/**
 * Replans from video `from` (0-based) to `to` (inclusive, default the last): each owes a fresh render, and its words written again
 * when `rewrite` (always when there is feedback). Videos above `from` keep their finished work. `beats` replace the plan from `from`
 * on. A step working on a video in the range is dropped; `cancel` names its take so the driver stops that render.
 */
export function replanRun(run: H3Run, rows: readonly RunRow[], input: { from: number; to?: number; feedback?: string; rewrite?: boolean; beats?: readonly string[] }, now: number): { run: H3Run; cancel: string | null } {
  if (input.from < 0 || input.from >= rows.length) throw new Error(`There is no video ${input.from + 1}: the run has ${rows.length}.`)
  const to = Math.min(input.to ?? rows.length - 1, rows.length - 1)
  if (to < input.from) throw new Error(`Video ${to + 1} comes before video ${input.from + 1}.`)
  const feedback = (input.feedback ?? '').trim()
  const rewrite = input.rewrite ?? Boolean(feedback)
  const owed = { ...run.owed }
  const tries = { ...run.tries }
  const range = new Set(rows.slice(input.from, to + 1).map((row) => row.id))
  for (const id of range) {
    owed[id] = { ...rewrite ? { words: true as const } : owed[id]?.words ? { words: true as const } : {}, take: true }
    delete tries[key('words', id)]
    delete tries[key('take', id)]
  }
  const step = run.step
  const hit = step && step.kind !== 'video' && range.has(step.rowId)
  const beats = input.beats === undefined ? run.beats : [...run.beats.slice(0, input.from), ...cleanBeats(input.beats)]
  return {
    run: {
      ...run, on: true, error: null, finishedAt: null, waitUntil: 0, updatedAt: now, owed, tries, beats,
      feedback: feedback || (rewrite ? run.feedback : ''),
      step: hit || step?.kind === 'video' ? null : step,
    },
    cancel: hit && step.kind === 'take' ? step.takeId : null,
  }
}

/** Drops what the run owes for videos that no longer exist. */
export function pruneRun(run: H3Run, rows: readonly RunRow[]): H3Run {
  const ids = new Set(rows.map((row) => row.id))
  const owed = Object.fromEntries(Object.entries(run.owed).filter(([id]) => ids.has(id)))
  const tries = Object.fromEntries(Object.entries(run.tries).filter(([name]) => ids.has(name.slice(name.indexOf(':') + 1))))
  const gone = run.step && run.step.kind !== 'video' && !ids.has(run.step.rowId)
  if (Object.keys(owed).length === Object.keys(run.owed).length && Object.keys(tries).length === Object.keys(run.tries).length && !gone) return run
  return { ...run, owed, tries, step: gone ? null : run.step }
}

/** A failed try of `name`: backoff, or a pause with `why` once it has had its tries. */
function failed(run: H3Run, name: string, why: string, now: number): H3Run {
  const count = (run.tries[name] ?? 0) + 1
  if (count >= RUN_TRIES) return pauseRun({ ...run, tries: { ...run.tries, [name]: 0 } }, `${why} (tried ${count} times)`, now)
  return { ...run, step: null, tries: { ...run.tries, [name]: count }, waitUntil: now + RUN_BACKOFF_MS * 2 ** (count - 1), updatedAt: now }
}

function cleared(run: H3Run, rowId: string, what: 'words' | 'take', now: number): H3Run {
  const owed = { ...run.owed }
  const left = { ...owed[rowId] }
  delete left[what]
  if (left.words || left.take) owed[rowId] = left
  else delete owed[rowId]
  const tries = { ...run.tries }
  delete tries[key(what, rowId)]
  return { ...run, owed, tries, step: null, updatedAt: now }
}

/**
 * Settles the step taken against the session as it is now: landed (its debt is cleared), still under way (unchanged), or did not
 * happen (a counted try, or a pause once tries run out). A render the app's restart interrupted is tried again without counting.
 */
export function settleRun(run: H3Run, world: RunWorld): H3Run {
  const step = run.step
  if (!step) return run
  const { now } = world
  if (step.kind === 'video') {
    if (world.rows.length > step.rows) {
      // the new videos carry a copy of the words they continue: each writes its own before it renders
      const owed = { ...run.owed }
      for (const row of world.rows.slice(step.rows)) owed[row.id] = { words: true, take: true }
      const tries = { ...run.tries }
      delete tries[key('video', step.fromRowId)]
      return { ...run, owed, tries, step: null, feedback: '', updatedAt: now }
    }
    return now - step.at > RUN_GRACE_MS ? failed(run, key('video', step.fromRowId), 'The next video could not be made', now) : run
  }
  const index = world.rows.findIndex((row) => row.id === step.rowId)
  if (index < 0) return { ...run, step: null, updatedAt: now }
  if (step.kind === 'words') {
    if (world.rows[index]!.prompt !== step.was) return cleared(run, step.rowId, 'words', now)
    if (world.agentBusy || now - step.at <= RUN_GRACE_MS) return run
    return failed(run, key('words', step.rowId), `Bit did not write video ${index + 1}'s prompt`, now)
  }
  const take = world.takes.find((one) => one.id === step.takeId)
  // the user stopped it (a stopped render is removed): the run pauses rather than fight them
  if (!take) return pauseRun(run, `Video ${index + 1}'s render was stopped.`, now)
  if (take.state === 'ready') return cleared(run, step.rowId, 'take', now)
  if (take.state === 'queued' || take.state === 'running') return run
  if (take.error && INTERRUPTED.includes(take.error)) return { ...run, step: null, updatedAt: now }
  return failed(run, key('take', step.rowId), `Video ${index + 1} failed to render${take.error ? `: ${take.error}` : ''}`, now)
}

/** The one step owed now, or why there is none. */
export function nextRunAction(run: H3Run, world: RunWorld): RunAction {
  if (!run.on) return { kind: 'none' }
  if (run.step) return { kind: 'wait', until: run.step.kind === 'take' ? null : run.step.at + RUN_GRACE_MS + 1 }
  if (world.agentBusy || world.rendering) return { kind: 'wait', until: null }
  if (run.waitUntil > world.now) return { kind: 'wait', until: run.waitUntil }
  if (!world.rows.length) return { kind: 'finish' }
  for (const [index, row] of world.rows.entries()) {
    const owed = run.owed[row.id]
    if (!row.prompt.trim() || owed?.words) return { kind: 'words', index, rowId: row.id }
    if (!row.done || owed?.take) return { kind: 'take', index, rowId: row.id }
  }
  if (run.shots !== null && world.rows.length >= run.shots) return { kind: 'finish' }
  const index = world.rows.length - 1
  return { kind: 'video', index, rowId: world.rows[index]!.id }
}

/** Marks the step just taken (it is saved before the driver acts, so a restart in between settles it). */
export function stepRun(run: H3Run, step: H3RunStep, now: number): H3Run {
  return { ...run, step, updatedAt: now }
}

export function finishRun(run: H3Run, now: number): H3Run {
  return { ...run, on: false, step: null, error: null, feedback: '', finishedAt: now, updatedAt: now }
}

/** What the run asks Bit for: the whole prompt of video `index` (0-based), carrying the concept, its beat and the user's steering. */
export function wordsRequest(run: H3Run, index: number, total: number, rowId?: string): string {
  const video = index + 1
  const of = run.shots ? `video ${video} of ${run.shots}` : `video ${video}`
  const fresh = modeOf(run) === 'fresh'
  const lines = [`Auto loop (${fresh ? 'original videos' : 'continuing'}), ${of}: write video ${video}'s prompt. Auto renders it and asks you for the next one; you only write.`]
  if (run.goal) lines.push(fresh
    ? `The user's instructions: "${run.goal}"`
    : `The concept, in the user's words: "${run.goal}"${index > 0 ? ' — carry it forward: the next beat it leads to, somewhere it has not been yet.' : ' — video 1 opens it.'}`)
  const note = rowId ? run.notes?.[rowId] : undefined
  if (note) lines.push(`Video ${video}'s reference picture: ${note}`)
  const beat = run.beats[index]
  if (beat) lines.push(`Video ${video}'s planned beat: ${beat}`)
  const next = run.beats[index + 1]
  if (next && !fresh) lines.push(`(Video ${video + 1} will be: ${next} — leave room for it, do not show it yet.)`)
  if (run.feedback) lines.push(`The user steered the loop, in their words: "${run.feedback}". Put that right in this video; keep everything they did not name.`)
  if (fresh) {
    lines.push(`Video ${video} is an original of its own: its reference pictures guide who and what is seen (they are not frames it opens on), and it continues nothing. read_scratch(video=${video}) for its pictures, references, length and canvas, then write_prompt(video=${video}, prompt=…): the whole prompt in MiniMax H3's format, one shot that stands on its own and fills its whole length at natural speed.${index > 0 ? ' Make it different from the videos before it: another action, another moment, another camera.' : ''}`)
  } else {
    lines.push(index === 0
      ? `read_scratch(video=1) for its pictures, references, length and canvas, then write_prompt(video=1, prompt=…): the whole prompt in MiniMax H3's format.`
      : `It starts on the last frame of video ${index}, with its references and look. read_scratch(video=${index}) and read_scratch(video=${video}), then write_prompt(video=${video}, prompt=…): the whole prompt, opening where video ${index} ends, one new beat caused by what came before, the same subjects by the same names. Never re-enact what video ${index} showed.`)
    if (total > video) lines.push(`Videos ${video + 1} to ${total} follow and are rewritten after this one renders.`)
  }
  lines.push('Then stop and say in one short sentence what happens in it.')
  return lines.join('\n')
}
