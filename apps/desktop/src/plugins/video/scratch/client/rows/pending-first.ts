import { useSyncExternalStore } from 'react'

/**
 * A picture on its way to a row's first frame (dropped, uploaded, fetched from another site): shown in the row's box the moment
 * it is dropped, by a local address, until the stored picture takes its place. One per row; plain module state, since only the
 * page that dropped it shows it.
 */
const pending = new Map<string, string>()
const listeners = new Set<() => void>()
const notify = () => { for (const listener of listeners) listener() }
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }

/** Shows `url` in the row's box until `clear`; a blob address is released when it is cleared. */
export function showPendingFirst(rowId: string, url: string): () => void {
  pending.set(rowId, url)
  notify()
  return () => {
    if (pending.get(rowId) !== url) return
    pending.delete(rowId)
    if (url.startsWith('blob:')) URL.revokeObjectURL(url)
    notify()
  }
}

/** The picture on its way to this row's first frame, or null. */
export function usePendingFirst(rowId: string): string | null {
  return useSyncExternalStore(subscribe, () => pending.get(rowId) ?? null, () => null)
}
