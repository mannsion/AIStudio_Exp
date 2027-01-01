import { useCallback, useMemo, useRef, useSyncExternalStore } from 'react'
import { usePluginHostSelector, usePluginRememberedJson } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { BOARD_ROUTE } from '~/plugins/image-edit/contracts/paths'
import type { EditStackFilter } from '~/plugins/image-edit/contracts/types'

/** The board the route shows (/image/edit/bulk/$boardId), '' elsewhere. */

export function useCurrentBoardId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const id = BOARD_ROUTE.exec(pathname)?.[1]
  return id ? decodeURIComponent(id) : ''
}

export type SelectMode = 'single' | 'toggle' | 'range'

// ---- Selection: in memory only, per board -----------------------------------------------

const selections = new Map<string, readonly string[]>()
const anchors = new Map<string, string>()
const listeners = new Set<() => void>()
const NONE: readonly string[] = []

function writeSelection(boardId: string, next: readonly string[]) {
  if (next.length) selections.set(boardId, next)
  else selections.delete(boardId)
  for (const listener of listeners) listener()
}

const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }

// ---- Remembered view choices: the open stack, thumbnail size and filter, per board ------

type Remembered = { open?: string; size?: string; filter?: string }
const REMEMBERED = 'edit.boards'
const REMEMBERED_BOARDS = 40
const FILTERS: readonly EditStackFilter[] = ['all', 'file', 'library', 'split', 'edited', 'queued', 'failed']

const NO_BOARDS: Record<string, Remembered> = {}
const isMap = (value: unknown): value is Record<string, Remembered> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/**
 * One board's view state, shared by everything on its page: the stack open over the gallery, the selected stacks, the
 * thumbnail size and the filter. The open stack, size and filter are remembered per board (the newest boards' only); the
 * selection lives in memory and survives only while the app does.
 */
export function useBoardState(boardId: string) {
  const policies = usePolicies()
  const [all, setAll] = usePluginRememberedJson(REMEMBERED, NO_BOARDS, isMap)
  const mine = useMemo(() => all[boardId] ?? {}, [all, boardId])
  const selected = useSyncExternalStore(subscribe, () => selections.get(boardId) ?? NONE, () => NONE)

  // the latest written map: two changes in one event must both land
  const latest = useRef(all)
  latest.current = all
  const remember = useCallback((patch: Remembered) => {
    const current = latest.current
    const entry = { ...current[boardId], ...patch }
    const rest = Object.fromEntries(Object.entries(current).filter(([id]) => id !== boardId))
    const next = Object.fromEntries(Object.entries({ ...rest, [boardId]: entry }).slice(-REMEMBERED_BOARDS))
    latest.current = next
    setAll(next)
  }, [setAll, boardId])

  const setOpenStack = useCallback((stackId: string | null) => remember({ open: stackId ?? '' }), [remember])
  const setSizeLabel = useCallback((label: string) => remember({ size: label }), [remember])
  const setFilter = useCallback((filter: EditStackFilter) => remember({ filter }), [remember])
  const setSelected = useCallback((ids: readonly string[]) => {
    anchors.delete(boardId)
    const last = ids[ids.length - 1]
    if (last) anchors.set(boardId, last)
    writeSelection(boardId, ids)
  }, [boardId])
  const clearSelected = useCallback(() => setSelected(NONE), [setSelected])

  /** A click on a stack: alone, added to or removed from the selection, or everything from the last one clicked to it (`order` is the gallery's order). */
  const toggleSelected = useCallback((id: string, mode: SelectMode, order: readonly string[]) => {
    const current = selections.get(boardId) ?? NONE
    const anchor = anchors.get(boardId)
    if (mode === 'single') { writeSelection(boardId, [id]); anchors.set(boardId, id); return }
    if (mode === 'toggle') {
      writeSelection(boardId, current.includes(id) ? current.filter((item) => item !== id) : [...current, id])
      anchors.set(boardId, id)
      return
    }
    const from = anchor ? order.indexOf(anchor) : -1
    const to = order.indexOf(id)
    if (from < 0 || to < 0) { writeSelection(boardId, [id]); anchors.set(boardId, id); return }
    const range = order.slice(Math.min(from, to), Math.max(from, to) + 1)
    writeSelection(boardId, [...current.filter((item) => !range.includes(item)), ...range])
  }, [boardId])

  const filter = FILTERS.find((item) => item === mine.filter) ?? 'all'
  const sizeLabel = policies.ui.gallery.sizes.find((item) => item.label === mine.size)?.label ?? policies.ui.gallery.defaultSize
  return {
    openStack: mine.open || null, setOpenStack,
    selected, setSelected, toggleSelected, clearSelected,
    sizeLabel, setSizeLabel,
    filter, setFilter,
  }
}

export type BoardState = ReturnType<typeof useBoardState>
