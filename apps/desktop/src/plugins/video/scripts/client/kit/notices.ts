import { useSyncExternalStore } from 'react'

/**
 * The page's notices: a short title with an optional detail, shown in a stack in the bottom right corner (page/scripts-page.tsx).
 * A failed action says so here, in the error's own words. A notice leaves by itself after a few seconds, or when it is clicked.
 */
export type Notice = { id: number; title: string; detail: string | null }

const SHOWN_MS = 8000
const MAX_SHOWN = 4

let notices: readonly Notice[] = []
let counter = 0
const listeners = new Set<() => void>()

function publish(next: readonly Notice[]) {
  notices = next
  for (const listener of [...listeners]) listener()
}

/** Shows a notice; the same title again replaces the earlier one. */
export function notify(title: string, detail?: string | null) {
  const id = ++counter
  const kept = notices.filter((notice) => notice.title !== title).slice(-(MAX_SHOWN - 1))
  publish([...kept, { id, title, detail: detail ?? null }])
  setTimeout(() => dismissNotice(id), SHOWN_MS)
}

export function dismissNotice(id: number) {
  if (notices.some((notice) => notice.id === id)) publish(notices.filter((notice) => notice.id !== id))
}

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
const snapshot = () => notices

/** Every notice, oldest first. */
export function useNotices(): readonly Notice[] {
  return useSyncExternalStore(subscribe, snapshot, snapshot)
}
