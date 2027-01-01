import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { useSelector } from '@tanstack/react-store'
import { Store } from '@tanstack/store'
import { useCallback } from 'react'
import { errorMessage } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { deleteSessionImages } from '~/plugins/image-edit/make/client/api'
import { unselectImages } from '~/plugins/image-edit/make/client/viewer/viewer-store'

/** How long a deleted tile fades out before the images after it close up (its transition is a little shorter). */
export const LEAVE_MS = 120

/**
 * Images deleted from a gallery: `leaving` while their tile fades out, then `gone`. Every gallery list leaves a gone image
 * out at once, before the server has answered, and for good once the server deleted it (image ids are never reused); an
 * image the server refused comes back.
 */
export type DeletedImages = Readonly<Record<string, 'leaving' | 'gone'>>
const deletedStore = new Store<DeletedImages>({})

export const useDeletedImages = () => useSelector(deletedStore, (state) => state)
/** The deleted images now (an event handler's read, no subscription). */
export const deletedImages = () => deletedStore.state

/** `leaving` for images not deleted yet; `gone` only for those still leaving (one brought back meanwhile stays back). */
function setPhase(imageIds: readonly string[], phase: 'leaving' | 'gone') {
  deletedStore.setState((state) => {
    const ids = imageIds.filter((id) => phase === 'gone' ? state[id] === 'leaving' : state[id] === undefined)
    if (!ids.length) return state
    const next = { ...state }
    for (const id of ids) next[id] = phase
    return next
  })
}

/** Images the server did not delete: back in every gallery. */
function restore(imageIds: readonly string[]) {
  deletedStore.setState((state) => {
    if (!imageIds.some((id) => id in state)) return state
    const next = { ...state }
    for (const id of imageIds) delete next[id]
    return next
  })
}

/** Why the last deletion in a session brought images back; shown until the next deletion or Dismiss. */
const problemStore = new Store<Record<string, string>>({})

export const useDeleteProblem = (sessionId: string) => useSelector(problemStore, (state) => state[sessionId] ?? null)

export function dismissDeleteProblem(sessionId: string) {
  problemStore.setState((state) => {
    if (!(sessionId in state)) return state
    const { [sessionId]: _dropped, ...rest } = state
    return rest
  })
}

function setProblem(sessionId: string, problem: string) {
  problemStore.setState((state) => ({ ...state, [sessionId]: problem }))
}

/** Per session: the ids waiting for the next request, and whether one is on its way. */
const queues = new Map<string, { waiting: string[]; sending: boolean }>()

/**
 * Deletes images at once, without asking: their tiles fade out (`LEAVE_MS`) and leave every gallery, they leave the
 * selection, and the server deletes them in the background, one request at a time per session (at most `batchMax` ids;
 * ids deleted meanwhile go in the next one). An image the server refuses (one still being made), or every image of a
 * request that fails, comes back, with a short line saying why (`useDeleteProblem`). Moving the cursor on is the caller's.
 */
export function deleteImages(queryClient: QueryClient, sessionId: string, imageIds: readonly string[], batchMax: number) {
  const known = deletedStore.state
  const ids = [...new Set(imageIds)].filter((id) => !known[id])
  if (!sessionId || !ids.length) return
  dismissDeleteProblem(sessionId)
  unselectImages(sessionId, ids)
  setPhase(ids, 'leaving')
  setTimeout(() => setPhase(ids, 'gone'), LEAVE_MS)
  const queue = queues.get(sessionId) ?? { waiting: [], sending: false }
  queues.set(sessionId, queue)
  queue.waiting.push(...ids)
  if (!queue.sending) void send(queryClient, sessionId, queue, Math.max(1, batchMax))
}

async function send(queryClient: QueryClient, sessionId: string, queue: { waiting: string[]; sending: boolean }, batchMax: number) {
  queue.sending = true
  try {
    while (queue.waiting.length) {
      const batch = queue.waiting.splice(0, batchMax)
      try {
        const { session, refused } = await deleteSessionImages({ data: { sessionId, imageIds: batch } })
        queryClient.setQueryData(['image-session', sessionId], session)
        if (refused.length) {
          restore(refused)
          setProblem(sessionId, `${refused.length === 1 ? 'An image is' : `${refused.length} images are`} still being made: stop the run, then delete.`)
        }
      } catch (error) {
        restore(batch)
        setProblem(sessionId, `Not deleted: ${errorMessage(error)}`)
      }
    }
  } finally {
    queue.sending = false
  }
  // the lists and counts as the server has them now (the gone images stay out of them meanwhile)
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: ['scratch-images'] }),
    queryClient.invalidateQueries({ queryKey: ['image-sessions'] }),
  ])
}

/** `deleteImages` for one session (stable while the session is the same). */
export function useDeleteImages(sessionId: string) {
  const queryClient = useQueryClient()
  const batchMax = usePolicies().images.pageMax
  return useCallback((imageIds: readonly string[]) => deleteImages(queryClient, sessionId, imageIds, batchMax), [queryClient, sessionId, batchMax])
}
