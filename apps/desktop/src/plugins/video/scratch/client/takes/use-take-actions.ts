import { useMemo } from 'react'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { scratchCalls } from '../calls'
import { useScratchActions } from '../state/scratch-context'

/**
 * What the page does with a take (cards and the discard question share it). Every one is the user's own change: it goes through
 * the context's `run`, which marks it, runs it in order and reads the session again. One identity for the page's life.
 */
export function useTakeActions() {
  const actions = useScratchActions()
  return useMemo(() => {
    const { sessionId, run, notify } = actions
    return {
      discard: (take: ScratchTake) => run(async () => {
        await scratchCalls.deleteTake(sessionId, take.id)
        notify(`${takeName(take)} discarded`)
      }),
      cancel: (take: ScratchTake) => run(() => scratchCalls.cancelTake(sessionId, take.id)),
    }
  }, [actions])
}
