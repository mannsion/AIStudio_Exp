import { useCallback, useMemo, useRef } from 'react'
import { usePluginHost, usePluginHostSelector, usePluginRemembered } from '~/lib/plugins/host/context'
import { H3TEST_ROUTE, SCRATCH_ROUTE } from '~/plugins/video/contracts/paths'

/** The session the route shows (a Scratch or an H3Test session), '' on their homes. */
export { SCRATCH_ROUTE }

export function useCurrentSessionId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const id = SCRATCH_ROUTE.exec(pathname)?.[1] ?? H3TEST_ROUTE.exec(pathname)?.[1]
  return id ? decodeURIComponent(id) : ''
}

/** The tabs of a row's Details, in the order they show (the exact prompt is always beside them). */
export const ROW_TABS = [
  { id: 'script', label: 'Script' }, { id: 'voices', label: 'Voices' }, { id: 'sound', label: 'Sound' },
  { id: 'look', label: 'Look' }, { id: 'takes', label: 'Takes' },
] as const
export type RowTab = (typeof ROW_TABS)[number]['id']

/** Tabs remembered from before Details had the prompt beside them: shots and the prompt are the script now, style the look. */
const OLD_TABS: Record<string, RowTab> = { shots: 'script', prompt: 'script', style: 'look' }

/** What one session remembers of how it is looked at (every field optional: a missing one takes its default). */
export type ScratchRemembered = {
  /** Each row's Details tab (`<rowId>`). */
  rowView?: Record<string, string>
  /** The row whose Details are open. */
  details?: string
  /** The selected row. */
  selected?: string
  scroll?: Record<string, number>
}

const REMEMBERED = 'video.scratch'
const REMEMBERED_SESSIONS = 40

function parseRemembered(text: string): Record<string, ScratchRemembered> {
  try {
    const value: unknown = JSON.parse(text)
    return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, ScratchRemembered> : {}
  } catch { return {} }
}

/**
 * One session's remembered view: each row's Details tab, the row whose Details are open, the selected row, and where the rows were scrolled.
 * Kept per session (the newest sessions' only). The selection and the scroll are read once, when the rows mount: saving them
 * never makes the view state new.
 */
export function useScratchState(sessionId: string) {
  const host = usePluginHost()
  const [text] = usePluginRemembered(REMEMBERED, '{}')
  const mine = useMemo(() => parseRemembered(text)[sessionId] ?? {}, [text, sessionId])

  const remember = useCallback((patch: (current: ScratchRemembered) => ScratchRemembered) => {
    // read at the moment of the change: another setter may have written since this render
    const all = parseRemembered(host.state.get(REMEMBERED, '{}'))
    const entry = patch(all[sessionId] ?? {})
    const rest = Object.fromEntries(Object.entries(all).filter(([id]) => id !== sessionId))
    host.state.remember(REMEMBERED, JSON.stringify(Object.fromEntries(Object.entries({ ...rest, [sessionId]: entry }).slice(-REMEMBERED_SESSIONS))))
  }, [host, sessionId])

  const saveScroll = useCallback((name: string, top: number) => remember((current) => ({ ...current, scroll: { ...current.scroll, [name]: Math.round(top) } })), [remember])
  const saveSelected = useCallback((rowId: string | null) => remember((current) => {
    const { selected: _selected, ...rest } = current
    return rowId ? { ...rest, selected: rowId } : rest
  }), [remember])
  const latest = useRef(mine)
  latest.current = mine
  const scrollOf = useCallback((name: string) => latest.current.scroll?.[name] ?? 0, [])
  const selectedOf = useCallback(() => latest.current.selected ?? null, [])

  const rowView = JSON.stringify(mine.rowView ?? {})
  const setRowView = useCallback((key: string, value: string) => remember((current) => {
    const views = { ...current.rowView }
    if (value) views[key] = value
    else delete views[key]
    return { ...current, rowView: views }
  }), [remember])
  const setRowTab = useCallback((rowId: string, tab: RowTab) => setRowView(rowId, tab === 'script' ? '' : tab), [setRowView])
  const details = mine.details ?? null
  const setDetails = useCallback((rowId: string | null) => remember((current) => {
    const { details: _details, ...rest } = current
    return rowId ? { ...rest, details: rowId } : rest
  }), [remember])
  return useMemo(() => {
    const views = JSON.parse(rowView) as Record<string, string>
    return {
      rowTab: (rowId: string): RowTab => {
        const saved = views[rowId] ?? ''
        return ROW_TABS.find((tab) => tab.id === saved)?.id ?? OLD_TABS[saved] ?? 'script'
      },
      details, scrollOf, saveScroll, selectedOf, saveSelected, setRowView, setRowTab, setDetails,
    }
  }, [rowView, details, scrollOf, saveScroll, selectedOf, saveSelected, setRowView, setRowTab, setDetails])
}

export type ScratchState = ReturnType<typeof useScratchState>
