import type { H3Clip } from '~/lib/video/types'
import type { ScratchCheckpoint, ScratchMode, ScratchRow, ScratchSession, ScratchTake } from '../../contracts/types'
import { plannedClip } from '../../domain/clip'
import { rowDraft, rowProblems } from '../../domain/rows'

/** What a row will be made from, as the server plans it: its clip, the exact prompt, and what keeps it from rendering. */
export type RowPlan = { clip: H3Clip; prompt: string; frames: number; problems: string[]; warnings: string[]; waiting: string | null }

/** The files a mode needs for a task, as a problem (the server refuses a row whose mode is not downloaded). */
function modeProblems(mode: ScratchMode | undefined, task: H3Clip['task']): string[] {
  if (!mode) return []
  const files = mode.files[task]
  const model = task === 'frames' ? 'the first/last-frame' : 'the reference'
  if (files === 'missing') return [`The ${mode.label} mode's files for ${model} model are not downloaded: pick another mode or download them in /config.`]
  if (files === 'downloading') return [`The ${mode.label} mode's files for ${model} model are still downloading (${Math.round((mode.progress ?? 0) * 100)}%).`]
  return []
}

/** The row as a draft the session's planner renders: the row's words and length over the session's H3 settings. */
export function planRow(session: ScratchSession, row: ScratchRow, takes: ScratchTake[], facts: { checkpoints: readonly ScratchCheckpoint[]; modes: readonly ScratchMode[] }): RowPlan {
  const planned = plannedClip({ video: { ...session.video, seconds: row.seconds }, draft: rowDraft(session, row, takes) }, facts)
  // waiting for the row above's take keeps it from rendering, but nothing is wrong with the row itself
  const waiting = rowProblems(session, row, takes)[0] ?? null
  return {
    clip: planned.clip, prompt: planned.prompt, frames: planned.frames, warnings: planned.warnings, waiting,
    problems: [...waiting ? [waiting] : [], ...planned.problems, ...modeProblems(facts.modes.find((mode) => mode.id === session.video.mode), planned.clip.task)],
  }
}

/** Equal when two plans say the same (a run's progress redraws nothing). */
export const planEqual = (a: RowPlan, b: RowPlan) =>
  a.prompt === b.prompt && a.frames === b.frames && a.waiting === b.waiting && a.problems.join('\n') === b.problems.join('\n') && a.warnings.join('\n') === b.warnings.join('\n') && JSON.stringify(a.clip) === JSON.stringify(b.clip)
