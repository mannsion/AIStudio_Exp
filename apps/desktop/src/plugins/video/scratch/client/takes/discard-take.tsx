import { useCallback, useMemo } from 'react'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { useTakeActions } from './use-take-actions'

/** Discarding a take happens at once, no question (the user wants it fast): `ask(take)` discards it; `dialog` is nothing. One identity for the page's life. */
export function useDiscardTake() {
  const actions = useTakeActions()
  const ask = useCallback((take: ScratchTake) => { void actions.discard(take) }, [actions])
  return useMemo(() => ({ ask, dialog: null }), [ask])
}
