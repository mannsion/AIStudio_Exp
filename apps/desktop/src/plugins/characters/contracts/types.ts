/**
 * Characters: one character is designed, drawn from known cameras, sculpted, and then grown as anatomy is: a skeleton placed inside
 * the sculpt, muscle and fat grown on it inside a body boundary fitted to the sculpt, the skin as the last layer over them, paint,
 * hair drawn by the hair model, a rig, and motion carried onto it from a motion model
 * (infrastructure/anatomy/docs/grow.md).
 * These are the shapes the server stores, the client shows and the agent reads. Nothing here is computed by a model.
 */

import type { JsonValue } from '~/lib/json'

export type Json = JsonValue

/** The stages in the order they run and are shown. */
export const STAGES = ['design', 'views', 'sculpt', 'skeleton', 'flesh', 'skin', 'paint', 'hair', 'rig', 'motion'] as const
export type StageId = (typeof STAGES)[number]

/**
 * The stages that make the character: Run all and the home page's chain end at the rig. Motion needs words (or a video) to move the
 * character by, so it runs when asked, never in a chain.
 */
export const CHARACTER_STAGES: readonly StageId[] = STAGES.slice(0, STAGES.indexOf('rig') + 1)

/**
 * The stages whose files each stage reads. A run records the upstream runs it read; when a pick upstream changes, it is stale.
 * A sculpt may be brought in as a file, so it can stand without views, and paint without views gives the skin one tone. The hair
 * reads the design's picture, the skin (whose sculpted hair says whether there is any, and whose head the drawn hair is fitted to)
 * and the skeleton the skin was made from (the head's joint); the rig takes the hair stage's hair. The flesh is grown inside a body
 * boundary it fits to the sculpt itself, so it reads the sculpt and the skeleton; the skin is the last layer over the flesh. The motion
 * moves the rigged character (the picked rig run's file; the hair it moves is the hair run that rig was made from).
 */
export const UPSTREAM: Record<StageId, readonly StageId[]> = {
  design: [],
  views: ['design'],
  sculpt: ['views'],
  skeleton: ['sculpt'],
  flesh: ['sculpt', 'skeleton'],
  skin: ['sculpt', 'skeleton', 'flesh'],
  paint: ['views', 'sculpt', 'skin'],
  hair: ['design', 'skeleton', 'skin'],
  rig: ['skeleton', 'skin', 'paint', 'hair'],
  motion: ['rig'],
}

/** Event hub topics. `changed` says a character's stored record changed (re-read it); `live` carries its LiveState. */
export const CHARACTERS_CHANGED = 'characters.changed'
export const CHARACTERS_LIVE = 'characters.live'
export interface CharactersChanged {
  characterId: string
  /** True when the character was deleted. */
  removed: boolean
}

export const STAGE_LABELS: Record<StageId, string> = {
  design: 'Design',
  views: 'Views',
  sculpt: 'Sculpt',
  skeleton: 'Skeleton',
  flesh: 'Muscle and fat',
  skin: 'Skin',
  paint: 'Paint',
  hair: 'Hair',
  rig: 'Rig',
  motion: 'Motion',
}

/** One sentence under each stage's name: what it makes, in plain words. */
export const STAGE_SUMMARIES: Record<StageId, string> = {
  design: 'The character as a picture: a bare body standing in a T pose, drawn from the brief.',
  views: 'The same body drawn from ten known cameras.',
  sculpt: 'A 3D sculpt of the views. It is evidence of the skin, never kept as geometry.',
  skeleton: 'Landmarks measured on the sculpt and a skeleton placed inside it.',
  flesh: 'A body boundary fitted to the sculpt, then bones, muscle sized to fill it and fat as what is left.',
  skin: 'The skin over the fat: solved against the sculpt, followed where the sculpt is trusted, held to the body where it is not.',
  paint: 'Colour from the views on the skin.',
  hair: 'Hair made on its own by the hair model: cards and spring chains on the head.',
  rig: 'Joints, weights, face shapes, eyes and test motion in one file.',
  motion: 'The character given a motion made from words or a video: a clip added to its file.',
}

export type BodyPlan = 'human'

export interface Brief {
  /** The user's words for the character. */
  description: string
  /** Standing height. The sculpt is scaled to it. */
  heightCm: number
  adult: boolean
  /** The look's style words (anime, realistic, clay…), free text. */
  style: string
  /** The image engine the design is drawn on (an app/catalog engine id). Empty: the workspace's default. */
  engine: string
  plan: BodyPlan
}

export type RunStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
export type Lane = 'app' | 'comfyui' | 'engine' | 'anatomy' | 'vision'

/** One unit of work inside a run that the user can watch: a job on a lane, or work the app does itself. */
export interface Step {
  id: string
  label: string
  lane: Lane
  status: RunStatus
  startedAt: number | null
  endedAt: number | null
  /** 0–1 when the work reports progress, else null (shown as running without a bar). */
  progress: number | null
  /** What it is doing now, in words ("Solving the skin · pass 3 of 6"). */
  note: string
  /** Conductor's job id when the step is a job. */
  jobId: string | null
  /** The last lines the work printed (bounded). */
  log: string[]
  error: string | null
}

export type FileKind = 'image' | 'mesh' | 'data'

/** A viewer layer a mesh file belongs to. The grow plays them in this order. */
export const LAYERS = ['mold', 'skeleton', 'bones', 'muscles', 'fat', 'skin', 'hair', 'paint', 'character'] as const
export type LayerId = (typeof LAYERS)[number]

export interface RunFile {
  /** Path inside the run's folder. */
  path: string
  kind: FileKind
  /** What it is: 'concept', 'view', 'guide', 'sculpt', 'mold', 'proxy', 'skin', 'deviation', 'trust', 'layers', 'albedo', 'look', 'character'… */
  role: string
  label: string
  bytes: number
  /** Mesh files only: the layer the viewer puts it in. */
  layer: LayerId | null
  /** View pictures only: the camera's id (domain/cameras). */
  view: string | null
}

export interface Metric {
  id: string
  label: string
  value: number
  unit: string
  group: string
}

/** A measured check. A measurement against a limit: a missed one is shown with its numbers and never fails the run. */
export interface Gate {
  id: string
  label: string
  ok: boolean
  value: number
  limit: number
  unit: string
  comparison: '<=' | '>='
  hint: string
}

export interface Run {
  id: string
  stage: StageId
  status: RunStatus
  by: 'user' | 'bit'
  createdAt: number
  startedAt: number | null
  endedAt: number | null
  /** The stage's own settings for this run (each stage's params are in domain/params). */
  params: Record<string, Json>
  /** The upstream runs this one was made from, by stage. */
  from: Partial<Record<StageId, string>>
  steps: Step[]
  files: RunFile[]
  metrics: Metric[]
  gates: Gate[]
  error: string | null
}

export interface StageState {
  /** Every run of the stage, oldest first. Nothing is overwritten: a rerun is a new run. */
  runs: Run[]
  /** The run the stages below read. The newest finished run is picked; the user or Bit may pick another. */
  picked: string | null
}

export interface Character {
  id: string
  name: string
  createdAt: number
  updatedAt: number
  brief: Brief
  stages: Record<StageId, StageState>
}

export interface CharacterSummary {
  id: string
  name: string
  updatedAt: number
  /** Per stage: 'empty' | 'running' | 'done' | 'failed' | 'stale'. */
  stages: Record<StageId, StageBadge>
  /** A picture to show for it: the newest look or concept, as a file reference. */
  thumbnail: FileRef | null
}

export type StageBadge = 'empty' | 'queued' | 'running' | 'done' | 'failed' | 'stale'

export interface FileRef {
  characterId: string
  stage: StageId
  runId: string
  path: string
}

/** What is happening now for a character, pushed as it changes. Never stored. */
export interface LiveState {
  characterId: string
  /** The run that is working, if any, with its steps as they are now. */
  run: Run | null
  /** Runs waiting behind it, in order. */
  queued: { runId: string; stage: StageId }[]
  /** A picture or mesh the working step shows while it works (a sampler preview, a part of the mesh as it is solved). */
  preview: { kind: FileKind; url: string; label: string; layer: LayerId | null; seq: number } | null
}

export interface NewCharacter {
  name: string
  brief: Partial<Brief>
}

/** The plugin's server functions. The client module `client/api.ts` binds these names one to one. */
export interface CharactersApi {
  list(): Promise<CharacterSummary[]>
  get(id: string): Promise<Character>
  create(input: NewCharacter): Promise<Character>
  rename(id: string, name: string): Promise<Character>
  /** Stops its work, then deletes its folder. The client confirms first. */
  remove(id: string): Promise<void>
  setBrief(id: string, patch: Partial<Brief>): Promise<Character>
  /**
   * Queues a run of `stage`. With `through`, also every later stage up to and including it, in order; a failure cancels only the
   * stages that read the failed one, and a stop ends the chain. A run that
   * succeeds becomes its stage's pick; the stages below made from the old pick show as out of date until they run again.
   */
  run(id: string, stage: StageId, params?: Record<string, Json>, through?: StageId): Promise<{ runIds: string[] }>
  /** Cancels one run, or everything queued and running for the character. */
  cancel(id: string, runId?: string): Promise<void>
  pick(id: string, stage: StageId, runId: string): Promise<Character>
  /** Deletes one run and its files. The picked run of a stage cannot be removed while a later stage's picked run was made from it. */
  removeRun(id: string, stage: StageId, runId: string): Promise<Character>
  live(id: string): Promise<LiveState>
}

/**
 * Whether a run was made in the old order of the stages (the skin before the muscle and fat): a flesh run that read a skin, or a
 * skin run that read no flesh. It is out of date: the skin is now the last layer over the flesh.
 */
export function madeInOldOrder(run: Run): boolean {
  if (Object.keys(run.from).some((stage) => !(UPSTREAM[run.stage] as readonly string[]).includes(stage))) return true
  return run.stage === 'skin' && run.from.flesh === undefined
}

/** Is a finished run out of date: was any stage it read picked differently since, or was it made in the old order? */
export function isStale(character: Character, run: Run): boolean {
  if (madeInOldOrder(run)) return true
  for (const stage of UPSTREAM[run.stage]) {
    const picked = character.stages[stage].picked
    if (picked !== null && run.from[stage] !== undefined && run.from[stage] !== picked) return true
  }
  return false
}

export function pickedRun(character: Character, stage: StageId): Run | null {
  const state = character.stages[stage]
  return state.runs.find((run) => run.id === state.picked) ?? null
}

export function stageBadge(character: Character, stage: StageId): StageBadge {
  const state = character.stages[stage]
  const active = state.runs.find((run) => run.status === 'running') ?? state.runs.find((run) => run.status === 'queued')
  if (active) return active.status === 'running' ? 'running' : 'queued'
  const picked = pickedRun(character, stage)
  if (picked) return isStale(character, picked) ? 'stale' : 'done'
  const last = state.runs.at(-1)
  return last && last.status === 'failed' ? 'failed' : 'empty'
}
