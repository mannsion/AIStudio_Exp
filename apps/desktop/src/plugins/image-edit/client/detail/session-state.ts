import { useCallback, useMemo, useRef } from 'react'
import { usePluginRememberedJson } from '~/lib/plugins/host/context'

type Remembered = { selected?: string; shelf?: boolean; compare?: boolean; keep?: boolean; size?: string }
const REMEMBERED = 'edit.detail'
const REMEMBERED_SESSIONS = 40

const NONE: Record<string, Remembered> = {}
const isMap = (value: unknown): value is Record<string, Remembered> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/** One session's view state, remembered per session (the newest sessions' only): the version shown, the shelf, compare, Keep identity and the size. */
export function useDetailState(sessionId: string) {
  const [all, setAll] = usePluginRememberedJson(REMEMBERED, NONE, isMap)
  const mine = useMemo(() => all[sessionId] ?? {}, [all, sessionId])
  // the latest written map: two changes in one event must both land
  const latest = useRef(all)
  latest.current = all
  const remember = useCallback((patch: Remembered) => {
    const current = latest.current
    const entry = { ...current[sessionId], ...patch }
    const rest = Object.fromEntries(Object.entries(current).filter(([id]) => id !== sessionId))
    const next = Object.fromEntries(Object.entries({ ...rest, [sessionId]: entry }).slice(-REMEMBERED_SESSIONS))
    latest.current = next
    setAll(next)
  }, [setAll, sessionId])
  return {
    selected: mine.selected || null,
    shelf: mine.shelf ?? true,
    compare: mine.compare ?? false,
    keep: mine.keep ?? false,
    size: mine.size || 'same',
    setSelected: useCallback((versionId: string | null) => remember({ selected: versionId ?? '' }), [remember]),
    setShelf: useCallback((shelf: boolean) => remember({ shelf }), [remember]),
    setCompare: useCallback((compare: boolean) => remember({ compare }), [remember]),
    setKeep: useCallback((keep: boolean) => remember({ keep }), [remember]),
    setSize: useCallback((size: string) => remember({ size }), [remember]),
  }
}

export type DetailState = ReturnType<typeof useDetailState>
