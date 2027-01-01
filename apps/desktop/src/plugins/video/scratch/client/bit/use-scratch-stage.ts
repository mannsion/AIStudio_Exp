import { useMemo } from 'react'
import { type Stage, useStage } from '~/components/bit'
import type { ScratchView } from '../../contracts/types'
import { SCRATCH_BIT } from './adapter'
import type { ScratchBeat, ScratchStaged } from './diff'

/**
 * The scratch session as its page shows it: a staged copy of the session (its draft, video settings and selected take), its bin
 * and its takes (`useStage`), with the live runs (`jobs`, the progress of everything being made) always as they are. While
 * Bit's turn runs (and shortly after), a change he made appears as he performs it; the user's own changes (`markUserEdit`), the
 * first load and a switched-off Bit (or reduced motion) show at once.
 */
export function useScratchStage(sessionId: string, view: ScratchView | null, options: { agentRunning: boolean; animate: boolean }): { stage: Stage<ScratchStaged, ScratchBeat> | null; view: ScratchView | null } {
  const staged: ScratchStaged | null = view ? { session: view.session, media: view.media, takes: view.takes } : null
  const { stage, shown } = useStage(SCRATCH_BIT, sessionId, staged, options)
  const jobs = view?.jobs
  const shownView = useMemo(() => shown && jobs ? { ...shown, jobs } : null, [shown, jobs])
  return { stage, view: shownView }
}
