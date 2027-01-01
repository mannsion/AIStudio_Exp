import {
  LAYERS, STAGES, stageBadge, UPSTREAM,
  type Brief, type Character, type CharacterSummary, type FileRef, type Gate, type Metric, type Run, type RunFile, type StageId, type StageState, type Step,
} from '../contracts/types'

/**
 * A character's record as data: a new one, a stored one checked structurally on read, its summary, and the rules for picking and
 * removing runs. Pure.
 */

export const DEFAULT_BRIEF: Brief = { description: '', heightCm: 165, adult: true, style: '', engine: '', plan: 'human' }

export const emptyStages = (): Record<StageId, StageState> =>
  Object.fromEntries(STAGES.map((stage) => [stage, { runs: [], picked: null }])) as unknown as Record<StageId, StageState>

export function newCharacter(id: string, name: string, brief: Partial<Brief>, now: number): Character {
  return { id, name, createdAt: now, updatedAt: now, brief: withBrief(DEFAULT_BRIEF, brief), stages: emptyStages() }
}

/** A brief with a patch applied. */
export function withBrief(brief: Brief, patch: Partial<Brief>): Brief {
  const next: Brief = { ...brief, ...patch, plan: 'human' }
  if (!Number.isFinite(next.heightCm) || next.heightCm < 30 || next.heightCm > 400) throw new Error('The height must be between 30 and 400 cm.')
  return next
}

// ---- Structural checks ----------------------------------------------------------------------------------------------------------

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)
const isText = (value: unknown): value is string => typeof value === 'string'
const isTime = (value: unknown): value is number | null => value === null || (typeof value === 'number' && Number.isFinite(value))
const RUN_STATUSES: readonly string[] = ['queued', 'running', 'done', 'failed', 'cancelled']
const LANES: readonly string[] = ['app', 'comfyui', 'engine', 'anatomy', 'vision']
const KINDS: readonly string[] = ['image', 'mesh', 'data']

const isStep = (value: unknown): value is Step => isRecord(value) && isText(value.id) && isText(value.label) && LANES.includes(value.lane as string) &&
  RUN_STATUSES.includes(value.status as string) && isTime(value.startedAt) && isTime(value.endedAt) && (value.progress === null || typeof value.progress === 'number') &&
  isText(value.note) && (value.jobId === null || isText(value.jobId)) && Array.isArray(value.log) && value.log.every(isText) && (value.error === null || isText(value.error))

const isFile = (value: unknown): value is RunFile => isRecord(value) && isText(value.path) && KINDS.includes(value.kind as string) && isText(value.role) &&
  isText(value.label) && typeof value.bytes === 'number' && (value.layer === null || (LAYERS as readonly unknown[]).includes(value.layer)) && (value.view === null || isText(value.view))

const isMetric = (value: unknown): value is Metric => isRecord(value) && isText(value.id) && isText(value.label) && typeof value.value === 'number' && isText(value.unit) && isText(value.group)
const isGate = (value: unknown): value is Gate => isRecord(value) && isText(value.id) && isText(value.label) && typeof value.ok === 'boolean' &&
  typeof value.value === 'number' && typeof value.limit === 'number' && isText(value.unit) && (value.comparison === '<=' || value.comparison === '>=') && isText(value.hint)

function isRun(value: unknown, stage: StageId): value is Run {
  return isRecord(value) && isText(value.id) && value.stage === stage && RUN_STATUSES.includes(value.status as string) && (value.by === 'user' || value.by === 'bit') &&
    typeof value.createdAt === 'number' && isTime(value.startedAt) && isTime(value.endedAt) && isRecord(value.params) && isRecord(value.from) &&
    Object.entries(value.from).every(([key, id]) => (STAGES as readonly string[]).includes(key) && isText(id)) &&
    Array.isArray(value.steps) && value.steps.every(isStep) && Array.isArray(value.files) && value.files.every(isFile) &&
    Array.isArray(value.metrics) && value.metrics.every(isMetric) && Array.isArray(value.gates) && value.gates.every(isGate) && (value.error === null || isText(value.error))
}

/** A stored record as a character, or the reason it is not one. A stage missing from an older record is added empty. */
export function parseCharacter(value: unknown): { ok: true; character: Character } | { ok: false; reason: string } {
  if (!isRecord(value)) return { ok: false, reason: 'not an object' }
  if (!isText(value.id) || !isText(value.name) || typeof value.createdAt !== 'number' || typeof value.updatedAt !== 'number') return { ok: false, reason: 'no id, name or times' }
  const brief = value.brief
  if (!isRecord(brief) || !isText(brief.description) || typeof brief.heightCm !== 'number' || typeof brief.adult !== 'boolean' || !isText(brief.style) || !isText(brief.engine) || brief.plan !== 'human') {
    return { ok: false, reason: 'the brief is not one' }
  }
  if (!isRecord(value.stages)) return { ok: false, reason: 'no stages' }
  const stages = emptyStages()
  for (const stage of STAGES) {
    const state = value.stages[stage]
    if (state === undefined) continue
    if (!isRecord(state) || !Array.isArray(state.runs) || !(state.picked === null || isText(state.picked))) return { ok: false, reason: `the ${stage} stage is not one` }
    const bad = state.runs.findIndex((run) => !isRun(run, stage))
    if (bad >= 0) return { ok: false, reason: `run ${bad + 1} of the ${stage} stage is not one` }
    const runs = state.runs as Run[]
    stages[stage] = { runs, picked: state.picked !== null && runs.some((run) => run.id === state.picked) ? state.picked : null }
  }
  return { ok: true, character: { id: value.id, name: value.name, createdAt: value.createdAt, updatedAt: value.updatedAt, brief: brief as unknown as Brief, stages } }
}

// ---- Summary --------------------------------------------------------------------------------------------------------------------

const ended = (run: Run) => run.endedAt ?? run.startedAt ?? run.createdAt

/**
 * The picture a character is shown by: the design in use (its body picture: the character as drawn, the same shape on every card),
 * else the newest design picture, else the newest contact sheet of any stage (a brought-in sculpt has no design).
 */
export function thumbnailOf(character: Character): FileRef | null {
  const design = character.stages.design
  const concept = (run: Run) => run.files.findLast((item) => item.kind === 'image' && item.role === 'concept')
  const picked = design.runs.find((run) => run.id === design.picked)
  const drawn = [...picked ? [picked] : [], ...[...design.runs].sort((a, b) => ended(b) - ended(a))].find((run) => concept(run))
  if (drawn) return { characterId: character.id, stage: 'design', runId: drawn.id, path: concept(drawn)!.path }
  let best: { at: number; ref: FileRef } | null = null
  for (const stage of STAGES) {
    for (const run of character.stages[stage].runs) {
      const file = run.files.findLast((item) => item.kind === 'image' && item.role === 'look')
      if (!file) continue
      const at = ended(run)
      if (!best || at >= best.at) best = { at, ref: { characterId: character.id, stage, runId: run.id, path: file.path } }
    }
  }
  return best?.ref ?? null
}

export function summarize(character: Character): CharacterSummary {
  return {
    id: character.id, name: character.name, updatedAt: character.updatedAt,
    stages: Object.fromEntries(STAGES.map((stage) => [stage, stageBadge(character, stage)])) as CharacterSummary['stages'],
    thumbnail: thumbnailOf(character),
  }
}

// ---- Rules ----------------------------------------------------------------------------------------------------------------------

export const findRun = (character: Character, stage: StageId, runId: string) => character.stages[stage].runs.find((run) => run.id === runId) ?? null

/** The stages that read `stage` (directly). */
export const DOWNSTREAM: Record<StageId, StageId[]> = Object.fromEntries(STAGES.map((stage) => [stage, STAGES.filter((other) => UPSTREAM[other].includes(stage))])) as Record<StageId, StageId[]>

/**
 * The stages of `later` (in run order) that read `failed`, directly or through a stage between that is itself left out: they cannot
 * run once it failed. The others go on (a failed paint leaves the hair to run).
 */
export function blockedBy(failed: StageId, later: readonly StageId[]): Set<StageId> {
  const out = new Set<StageId>([failed])
  for (const stage of later) if (UPSTREAM[stage].some((above) => out.has(above))) out.add(stage)
  out.delete(failed)
  return out
}

/** Why the run cannot be removed, or null. A run working or waiting is cancelled first; a picked run another stage's pick was made from stays. */
export function removalBlock(character: Character, stage: StageId, runId: string): string | null {
  const run = findRun(character, stage, runId)
  if (!run) return 'That run no longer exists.'
  if (run.status === 'running' || run.status === 'queued') return 'Stop this run before removing it.'
  if (character.stages[stage].picked !== runId) return null
  for (const below of DOWNSTREAM[stage]) {
    const picked = character.stages[below].runs.find((item) => item.id === character.stages[below].picked)
    if (picked?.from[stage] === runId) return `The picked ${below} run was made from this run. Pick or remove that one first.`
  }
  return null
}

/** The character without the run; a removed pick passes to the newest other finished run of the stage. */
export function withoutRun(character: Character, stage: StageId, runId: string): Character {
  const runs = character.stages[stage].runs.filter((run) => run.id !== runId)
  const picked = character.stages[stage].picked === runId ? runs.findLast((run) => run.status === 'done')?.id ?? null : character.stages[stage].picked
  return { ...character, stages: { ...character.stages, [stage]: { runs, picked } } }
}

/** Why the run cannot be picked, or null: only a finished run is picked. */
export function pickBlock(character: Character, stage: StageId, runId: string): string | null {
  const run = findRun(character, stage, runId)
  if (!run) return 'That run no longer exists.'
  return run.status === 'done' ? null : 'Only a finished run can be picked.'
}

/** Runs left working or waiting by a process that is gone (not in `known`), marked failed with `reason`; the same object when none. */
export function interrupted(character: Character, known: ReadonlySet<string>, reason: string, now: number): Character {
  let changed = false
  const stages = { ...character.stages }
  for (const stage of STAGES) {
    const state = character.stages[stage]
    if (!state.runs.some((run) => (run.status === 'running' || run.status === 'queued') && !known.has(run.id))) continue
    changed = true
    stages[stage] = {
      ...state,
      runs: state.runs.map((run) => (run.status !== 'running' && run.status !== 'queued') || known.has(run.id) ? run : {
        ...run, status: 'failed', endedAt: now, error: reason,
        steps: run.steps.map((step) => step.status === 'running' || step.status === 'queued' ? { ...step, status: 'failed', endedAt: now, error: reason } : step),
      }),
    }
  }
  return changed ? { ...character, stages } : character
}
