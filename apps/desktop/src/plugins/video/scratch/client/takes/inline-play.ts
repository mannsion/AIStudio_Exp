import { useEffect, useSyncExternalStore } from 'react'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'

/**
 * The one take playing inline on the page (a row's chosen take, a tile of a row's takes), outside React state: starting one stops
 * the other, Escape stops it, and a thumbnail that leaves the screen stops its own. Only the thumbnail it names redraws.
 */
let playing: string | null = null
const listeners = new Set<() => void>()
const emit = () => { for (const listener of listeners) listener() }

export const inlinePlay = {
  get: () => playing,
  start(key: string) {
    if (playing === key) return
    playing = key
    emit()
  },
  stop(key?: string) {
    if (playing === null || (key !== undefined && playing !== key)) return
    playing = null
    emit()
  },
}

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

/** Whether `key` is the one playing; while it is, Escape stops it, and it stops when its thumbnail unmounts. */
export function useInlinePlaying(key: string): boolean {
  const on = useSyncExternalStore(subscribe, () => playing === key, () => false)
  useHotkeys({ Escape: () => inlinePlay.stop(key) }, { enabled: on, target: 'window', ignoreInputs: false })
  // scrolled away or gone: nothing plays where no one sees it
  useEffect(() => on ? () => inlinePlay.stop(key) : undefined, [on, key])
  return on
}
