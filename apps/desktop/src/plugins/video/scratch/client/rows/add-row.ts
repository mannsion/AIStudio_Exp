import { useCallback } from 'react'
import type { H3Words } from '~/lib/video/types'
import { useScratchActions } from '../state/scratch-context'
import { revealRow } from './selection'
import { R } from './targets'

/** Puts the cursor in a row's prompt once the row is on screen (the rows view mounts it a frame or two after it scrolls there). */
export function focusRowPrompt(rowId: string, frames = 90): void {
  const field = document.querySelector<HTMLTextAreaElement>(`[data-scratch="${R.prompt(rowId)}"]`)
  if (field) { field.focus({ preventScroll: true }); return }
  if (frames > 0) requestAnimationFrame(() => focusRowPrompt(rowId, frames - 1))
}

/** Adds a row (after `after`, else at the end; `words` to start from), selects it, brings it into view and puts the cursor in its prompt. */
export function useAddRow() {
  const { addRow } = useScratchActions()
  return useCallback(async (after?: string | null, words?: Partial<H3Words>) => {
    const made = await addRow(after, words)
    if (made) { revealRow(made); focusRowPrompt(made) }
    return made
  }, [addRow])
}
