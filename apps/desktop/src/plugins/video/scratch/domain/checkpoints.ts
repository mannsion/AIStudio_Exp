import type { H3Task } from '~/lib/video/types'
import type { ScratchCheckpoint, ScratchMode, ScratchVideo } from '../contracts/types'

/**
 * The H3 checkpoints a session can choose per task (MiniMax H3 models from Civitai or the Hub, in place of a mode's own): which
 * task a page's words say one was made for, the steps it runs at, and what is wrong with the choice. Pure; the server builds the
 * checkpoint list from the model library (server/options.ts), the page and Bit show these sentences as they are.
 */

/** The steps a few-step (turbo, distilled) merge runs at when neither the session nor its page gives any. */
export const TURBO_STEPS = 8

/** The task's words in a sentence. */
export const taskWords = (task: H3Task): string => task === 'frames' ? 'first and last frames (FL2VA)' : 'references (Ref2VA)'

/** A letter or digit cannot sit next to a keyword: file names join words with "_" and "-". */
const word = (pattern: string) => new RegExp(`(?<![a-z0-9])(?:${pattern})(?![a-z0-9])`, 'i')
const FRAMES = word('fl2va|fl2v|flf2v|i2v|first[\\s_-]*(?:and[\\s_-]*)?last[\\s_-]*frames?')
const REFERENCES = word('ref2va|ref2v|references?')

/** The task a checkpoint's name or page says it was made for: references (Ref2VA), frames (FL2VA, I2V, first/last frame), else null (it says none, or both). */
export function checkpointTask(text: string): H3Task | null {
  const frames = FRAMES.test(text)
  const references = REFERENCES.test(text)
  return frames === references ? null : frames ? 'frames' : 'references'
}

/** The steps a take runs at: the session's own, else the checkpoint's (its page or recipe), else 8 for a turbo merge, else null (the mode's). */
export function checkpointSteps(video: Pick<ScratchVideo, 'steps'>, checkpoint: Pick<ScratchCheckpoint, 'steps' | 'turbo'> | undefined): number | null {
  return video.steps ?? checkpoint?.steps ?? (checkpoint?.turbo ? TURBO_STEPS : null)
}

/** A checkpoint choice with what is wrong with it; `blocks` when the render must be refused (the others only warn). */
export type CheckpointIssue = { text: string; blocks: boolean }

export type CheckpointInput = {
  /** The chosen loader name for the clip's task (`video.checkpoints[task]`), null for the mode's own. */
  name: string | null
  /** The installed checkpoint of that name, undefined when it is not (or the list is not known). */
  checkpoint: ScratchCheckpoint | undefined
  /** The session's mode, undefined when the engine no longer has it. */
  mode: Pick<ScratchMode, 'lora' | 'steps'> | undefined
  task: H3Task
  /** The session's own steps (`video.steps`), null or left out for the mode's. */
  steps?: number | null
}

/**
 * What is wrong with the choice, in plain sentences: gone from the library, a turbo merge under a mode that adds a LoRA, a
 * full-step checkpoint at the few steps of a mode whose speed is its own distilled model (Fast's FastH3: the checkpoint takes
 * its place, so nothing makes those steps enough), made for the other task. Nothing for the mode's own model.
 */
export function checkpointIssues(input: CheckpointInput): CheckpointIssue[] {
  const { name, checkpoint, mode, task } = input
  if (name === null) return []
  if (!checkpoint) return [{ text: `The checkpoint "${name.split('/').pop()}" is not installed any more: pick another checkpoint or the mode's own in /config.`, blocks: true }]
  const title = checkpoint.title || name.split('/').pop() || name
  const issues: CheckpointIssue[] = []
  if (checkpoint.turbo && mode?.lora[task]) issues.push({ text: `${title} is a turbo merge: the mode's turbo LoRA goes on top of it as you set it.`, blocks: false })
  if (!checkpoint.turbo && mode && !mode.lora[task] && mode.steps[task] <= TURBO_STEPS && checkpointSteps({ steps: input.steps ?? null }, checkpoint) === null) {
    issues.push({ text: `${title} needs its full steps: this mode's ${mode.steps[task]} come from its own distilled model, which the checkpoint replaces. Pick the Quality mode or a mode with a turbo LoRA, or set the steps in /config.`, blocks: false })
  }
  if (checkpoint.task && checkpoint.task !== task) issues.push({ text: `${title} was made for ${taskWords(checkpoint.task)}: it may do little on this clip.`, blocks: false })
  return issues
}

/** Every sentence `checkpointIssues` has (the warnings too). */
export const checkpointProblems = (input: CheckpointInput): string[] => checkpointIssues(input).map((issue) => issue.text)

/** The sentences that keep a draft from rendering (the warnings left out). */
export const blockingCheckpointProblems = (input: CheckpointInput): string[] => checkpointIssues(input).filter((issue) => issue.blocks).map((issue) => issue.text)
