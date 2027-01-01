import { useCallback } from 'react'
import { useScratchActions } from '../state/scratch-context'
import { selectRow } from './selection'

/**
 * Deletes a row at once, no question (the user wants it fast): the row below it follows the one above it from then on, its
 * takes stay in the session, and the selection moves to the row that takes its place. The string keeps at least one row, so
 * deleting the only one leaves a new empty row 1 (selected).
 */
export function useDeleteRow(): (rowId: string) => Promise<void> {
  const { removeRow, read } = useScratchActions()
  return useCallback(async (doomed: string) => {
    const rows = read().session.rows
    const at = rows.findIndex((row) => row.id === doomed)
    const neighbour = rows[at + 1]?.id ?? rows[at - 1]?.id ?? null
    if (!await removeRow(doomed)) return
    const next = neighbour ?? read().session.rows[0]?.id ?? null
    if (next) selectRow(next)
  }, [removeRow, read])
}
