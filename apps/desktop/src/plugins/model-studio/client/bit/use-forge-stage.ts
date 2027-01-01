import { useMemo } from 'react'
import { type Stage, useStage } from '~/components/bit'
import type { ForgeMode, ForgeRenderSummary, ForgeSession, RackLora } from '~/plugins/model-studio/contracts/types'
import { FORGE_BIT } from './adapter'
import type { ForgeBeat, ForgeStaged } from './diff'

const EMPTY_RACK: RackLora[] = []
const EMPTY_RENDERS: ForgeRenderSummary[] = []
const EMPTY_IDS: string[] = []

/** The render id of the explore task's best (the running task, else the last one). */
function bestOf(session: Pick<ForgeSession, 'task' | 'lastTask'>): string | null {
  const task = [session.task, session.lastTask].find((item) => item?.kind === 'explore')
  return task?.kind === 'explore' ? task.best?.render ?? null : null
}

export type StageView = {
  stage: Stage<ForgeStaged, ForgeBeat> | null
  rack: RackLora[]
  mode: ForgeMode
  renders: ForgeRenderSummary[]
  best: string | null
  /** the ids of the drafts that have appeared on screen */
  drafts: string[]
}

/**
 * The session as the view shows it: a staged copy of its rack, mode, renders, best render and drafts (`useStage`). While the
 * forge agent's turn runs (and shortly after), a change the agent made appears as Bit performs it; the user's own edits, the
 * first load and a switched-off avatar (or reduced motion) show every change at once.
 */
export function useForgeStage(sessionId: string, session: ForgeSession | undefined, renders: ForgeRenderSummary[] | undefined, options: { agentRunning: boolean; animate: boolean }): StageView {
  const draftIds = useMemo(() => session?.drafts.map((draft) => draft.id) ?? EMPTY_IDS, [session?.drafts])
  const live: ForgeStaged | null = session ? { rack: session.rack ?? EMPTY_RACK, mode: session.mode, renders: renders ?? EMPTY_RENDERS, best: bestOf(session), drafts: draftIds } : null
  const { stage, shown } = useStage(FORGE_BIT, sessionId, live, options)
  return { stage, rack: shown?.rack ?? EMPTY_RACK, mode: shown?.mode ?? 'explore', renders: shown?.renders ?? EMPTY_RENDERS, best: shown?.best ?? null, drafts: shown?.drafts ?? EMPTY_IDS }
}
