import { useSyncExternalStore } from 'react'
import { errorMessage } from '~/lib/format'
import { deleteEditStacks } from '~/plugins/image-edit/client/api'

/**
 * Deleting pictures without a question: they leave the gallery at once, an Undo bar shows for `UNDO_MS`, and only then
 * are they deleted for good (their work is stopped first, by the server). Leaving the board meanwhile still deletes them;
 * closing the app before then keeps them, which is the safe way to fail. One delete is pending per board at a time: a
 * second one makes the first final at once.
 */
export const UNDO_MS = 6000

type Pending = { id: number; stackIds: string[]; label: string; timer: ReturnType<typeof setTimeout> }
type BoardDeletes = { pending: Pending | null; hidden: ReadonlySet<string>; error: string | null }

const boards = new Map<string, BoardDeletes>()
const listeners = new Set<() => void>()
const EMPTY: BoardDeletes = { pending: null, hidden: new Set(), error: null }
let next = 1

function write(boardId: string, value: BoardDeletes) {
  boards.set(boardId, value)
  for (const listener of listeners) listener()
}

/** Deletes now what is pending on the board (the Undo time ran out, or another delete came). */
async function commit(boardId: string, pending: Pending, onDone?: () => void) {
  clearTimeout(pending.timer)
  const current = boards.get(boardId) ?? EMPTY
  if (current.pending?.id === pending.id) write(boardId, { ...current, pending: null })
  try {
    await deleteEditStacks({ data: { boardId, stackIds: pending.stackIds } })
    const after = boards.get(boardId) ?? EMPTY
    write(boardId, { ...after, hidden: new Set([...after.hidden].filter((id) => !pending.stackIds.includes(id))) })
  } catch (cause) {
    // they come back, with why
    const after = boards.get(boardId) ?? EMPTY
    write(boardId, { ...after, hidden: new Set([...after.hidden].filter((id) => !pending.stackIds.includes(id))), error: errorMessage(cause) })
  }
  onDone?.()
}

/** Takes the pictures out of the gallery now and deletes them once the Undo time is over. */
export function deleteWithUndo(boardId: string, stackIds: readonly string[], label: string, onDone?: () => void) {
  if (!stackIds.length) return
  const current = boards.get(boardId) ?? EMPTY
  if (current.pending) void commit(boardId, current.pending, onDone)
  const id = next++
  const pending: Pending = { id, stackIds: [...stackIds], label, timer: setTimeout(() => void commit(boardId, pending, onDone), UNDO_MS) }
  const after = boards.get(boardId) ?? EMPTY
  write(boardId, { pending, hidden: new Set([...after.hidden, ...stackIds]), error: null })
}

/** Brings back the pictures of the pending delete. */
export function undoDelete(boardId: string) {
  const current = boards.get(boardId) ?? EMPTY
  if (!current.pending) return
  clearTimeout(current.pending.timer)
  const back = current.pending.stackIds
  write(boardId, { pending: null, hidden: new Set([...current.hidden].filter((id) => !back.includes(id))), error: null })
}

export function dismissDeleteError(boardId: string) {
  const current = boards.get(boardId) ?? EMPTY
  if (current.error) write(boardId, { ...current, error: null })
}

const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }

/** The board's pending delete (its Undo bar), the pictures hidden meanwhile, and a delete that failed. */
export function usePendingDeletes(boardId: string): BoardDeletes {
  return useSyncExternalStore(subscribe, () => boards.get(boardId) ?? EMPTY, () => EMPTY)
}
