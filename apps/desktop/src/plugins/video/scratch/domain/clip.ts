import { h3Frames, h3Problems, h3TaskOf, h3Warnings } from '~/lib/video/h3'
import { type H3LoraFact, loraWarnings } from '~/lib/h3/notes'
import { renderH3Prompt } from '~/lib/video/h3-prompt'
import type { H3Clip, H3Task, H3Tuning, H3Words } from '~/lib/video/types'
import type { ScratchCheckpoint, ScratchMode, ScratchSession, ScratchVideo } from '../contracts/types'
import { blockingCheckpointProblems, checkpointProblems, checkpointSteps } from './checkpoints'

/** What a take is made from, read off the session's draft: the clip, its words, the exact prompt sent, its frames and what is wrong with it (`warnings`: what renders but may come out worse: `h3Warnings`, a checkpoint that may do little). */
export type PlannedClip = { clip: H3Clip; words: H3Words; prompt: string; frames: number; problems: string[]; warnings: string[] }

/** What the draft's checkpoint choice is checked against: the installed checkpoints and the engine's modes (whether each adds a LoRA per task, and its steps). */
export type CheckpointFacts = { checkpoints: readonly ScratchCheckpoint[]; modes: readonly Pick<ScratchMode, 'id' | 'lora' | 'steps'>[]
  /** The installed H3 LoRAs' pages: strength range, recipe steps, turbo warnings (what the session's LoRAs are checked against). */
  loras?: readonly H3LoraFact[] }

/**
 * The draft as a clip. With `facts` (the installed checkpoints and the modes), the problems also say what is wrong with the
 * checkpoint chosen for the clip's task: one no longer installed, a turbo merge under a mode that adds a LoRA, a full-step
 * checkpoint left at a few-step mode's steps (they keep the draft from rendering); one made for the other task only warns.
 */
export function plannedClip(session: Pick<ScratchSession, 'video' | 'draft'>, facts?: CheckpointFacts): PlannedClip {
  const { video, draft } = session
  const clip: H3Clip = { ...draft.parts, task: h3TaskOf(draft.parts), seconds: video.seconds, width: video.size.width, height: video.size.height }
  const words = structuredClone(draft.words)
  const input = facts ? checkpointInput(video, clip.task, facts) : null
  return {
    clip, words, prompt: renderH3Prompt(clip, words), frames: h3Frames(video.seconds),
    problems: [...h3Problems(clip, words), ...input ? blockingCheckpointProblems(input) : []],
    warnings: [...h3Warnings(clip, words), ...input ? checkpointProblems(input).filter((text) => !blockingCheckpointProblems(input).includes(text)) : [], ...facts?.loras ? sessionLoraWarnings(video, clip.task, facts) : []],
  }
}

/** The modes that are a few-step recipe of their own (a distilled model or a turbo LoRA). */
const FEW_STEP_MODE = /(?<![a-z0-9])(?:turbo|fast)/i

/** What the session's LoRAs' pages say against how the take runs (strength outside the page's range, a recipe of more steps on a few-step mode, turbo warnings). */
export function sessionLoraWarnings(video: Pick<ScratchVideo, 'mode' | 'steps' | 'loras'>, task: H3Task, facts: CheckpointFacts): string[] {
  const mode = facts.modes.find((item) => item.id === video.mode)
  const steps = video.steps ?? mode?.steps[task] ?? null
  return loraWarnings(video.loras, facts.loras ?? [], { steps, fewStep: FEW_STEP_MODE.test(video.mode) || (mode?.lora[task] === true && steps !== null && steps <= 8), mode: mode ? `the ${video.mode} mode` : undefined })
}

/** The checkpoint choice for a task as `checkpointProblems` takes it. */
export function checkpointInput(video: Pick<ScratchVideo, 'mode' | 'checkpoints' | 'steps'>, task: H3Task, facts: CheckpointFacts) {
  const name = video.checkpoints?.[task] ?? null
  return { name, checkpoint: facts.checkpoints.find((item) => item.name === name), mode: facts.modes.find((item) => item.id === video.mode), task, steps: video.steps }
}

/**
 * The session's H3 settings as one take's tuning (the seed is the take's own): the checkpoint chosen for the clip's task, and
 * the steps resolved with it (the session's own, else the checkpoint's, else 8 for a turbo merge, else the mode's).
 */
export function tuningOf(video: ScratchVideo, seed: number, task: H3Task, checkpoints: readonly ScratchCheckpoint[] = []): H3Tuning {
  const checkpoint = video.checkpoints?.[task] ?? null
  return {
    mode: video.mode, quality: 'final', steps: checkpointSteps(video, checkpoint ? checkpoints.find((item) => item.name === checkpoint) : undefined), sampler: video.sampler, scheduler: video.scheduler, shift: video.shift,
    attention: video.attention, sparse: video.sparse, refDetail: video.refDetail, ...video.sound ? { sound: { ...video.sound } } : {}, loras: video.loras.map((lora) => ({ ...lora })), seed, checkpoint,
  }
}

/**
 * Takes' media keys: a bin item's id, or `take:<id>` for a take's clip (a continuation). The id of the take a key names, or null.
 */
export const TAKE_KEY = 'take:'
export const takeKey = (takeId: string) => `${TAKE_KEY}${takeId}`
export const takeOfKey = (key: string): string | null => key.startsWith(TAKE_KEY) ? key.slice(TAKE_KEY.length) : null

/** Every media key a clip reads (bin ids and take keys), once each. */
export function clipKeys(clip: H3Clip): string[] {
  const keys = [clip.first, clip.last, ...clip.guides.map((guide) => guide.key), clip.continueFrom?.key, clip.audioAt?.key, ...clip.pictures.map((item) => item.key), ...clip.videos.map((item) => item.key), ...clip.audios.map((item) => item.key)]
  const control = clip.control
  if (control?.source.kind === 'video') keys.push(control.source.key)
  if (control?.type === 'inpaint') keys.push(control.mask)
  return [...new Set(keys.filter((key): key is string => Boolean(key)))]
}
