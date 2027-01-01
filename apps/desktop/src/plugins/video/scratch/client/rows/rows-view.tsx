import { useVirtualizer } from '@tanstack/react-virtual'
import { Plus } from 'lucide-react'
import { type KeyboardEvent, memo, useCallback, useEffect, useRef } from 'react'
import type { ScratchRow } from '~/plugins/video/scratch/contracts/types'
import { PictureDropZone } from '~/components/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { shallowEqual, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { useAddRow } from './add-row'
import { useDeleteRow } from './delete-row'
import { ROW_HEIGHT, Row } from './row'
import { onRevealRow, selectRow, useSelectedRow } from './selection'
import { R } from './targets'

/** Rows mounted above and below the view. */
const OVERSCAN = 6
/** Fields that keep their own keys (the arrows move the cursor, Enter writes a line). */
const EDITABLE = 'input, textarea, select, [contenteditable="true"]'
/** Controls whose Enter is their own. */
const CONTROL = 'button, a, video, [role="tab"]'

/** The last line of the rows: one more row, continuing the string. */
function AddRowLine({ count }: { count: number }) {
  const addRow = useAddRow()
  return <button type="button" onClick={() => void addRow()} title="Add a row at the end"
    className="flex h-8 w-full items-center gap-1.5 pl-9 text-small text-muted-foreground outline-none hover:bg-muted/25 hover:text-foreground focus-visible:bg-muted/40">
    <Plus className="size-3.5" />Row {count + 1}<span className="text-[11px] text-muted-foreground/70">{count ? `continues row ${count}` : 'opens the string'}</span>
  </button>
}

/**
 * The string's rows, the page's one scroller: only the rows in view and a few around them are mounted (a thousand rows scroll as
 * smoothly as ten), each 137px. The scroll and the selection come back with the session. Keys while it has the focus: ↑/↓ (and
 * Home/End) select a row and keep it in view, Enter opens its Details, Ctrl+Enter renders it (also from inside its fields),
 * Delete asks to delete it. The timeline reveals a row through `revealRow`.
 */
export const RowsView = memo(function RowsView() {
  const actions = useScratchActions()
  const deleteRow = useDeleteRow()
  const idsOf = useRef<{ rows: readonly ScratchRow[]; ids: string[] } | null>(null)
  const ids = useScratchSelect((data) => {
    // made again only when the rows change, not on every run's progress
    const rows = data.session.rows
    if (idsOf.current?.rows === rows) return idsOf.current.ids
    const next = rows.map((row) => row.id)
    idsOf.current = { rows, ids: next }
    return next
  }, shallowEqual)
  const selected = useSelectedRow()
  const scroller = useRef<HTMLDivElement>(null)
  const latest = useRef({ ids, selected })
  latest.current = { ids, selected }

  const virtualizer = useVirtualizer({
    count: ids.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => ROW_HEIGHT,
    getItemKey: (index) => ids[index] ?? index,
    overscan: OVERSCAN,
    initialOffset: () => actions.read().state.scrollOf('rows'),
    directDomUpdates: true,
  })
  const items = virtualizer.getVirtualItems()

  // revealing a row: the timeline's click, a row just added (it may arrive with the next read of the session), the keys
  const pending = useRef<string | null>(null)
  const reveal = useCallback((rowId: string, align: 'center' | 'auto') => {
    const index = latest.current.ids.indexOf(rowId)
    if (index < 0) { pending.current = rowId; return }
    pending.current = null
    virtualizer.scrollToIndex(index, { align })
  }, [virtualizer])
  useEffect(() => onRevealRow((rowId) => reveal(rowId, 'center')), [reveal])
  const before = useRef(ids)
  useEffect(() => {
    const was = before.current
    before.current = ids
    if (pending.current && ids.includes(pending.current)) { reveal(pending.current, 'center'); return }
    // one row joining (Bit's too) comes into view
    if (ids.length === was.length + 1) {
      const known = new Set(was)
      const added = ids.find((id) => !known.has(id))
      if (added) reveal(added, 'auto')
    }
  }, [ids, reveal])

  // the selection comes back with the session, and is remembered as it moves
  useEffect(() => {
    const remembered = actions.read().state.selectedOf()
    selectRow(remembered && latest.current.ids.includes(remembered) ? remembered : null)
  }, [actions])
  useEffect(() => {
    if (actions.read().state.selectedOf() === selected) return
    const timer = window.setTimeout(() => actions.read().state.saveSelected(selected), 400)
    return () => window.clearTimeout(timer)
  }, [actions, selected])

  const scrollTimer = useRef(0)
  const onScroll = () => {
    window.clearTimeout(scrollTimer.current)
    scrollTimer.current = window.setTimeout(() => { const element = scroller.current; if (element) actions.read().state.saveScroll('rows', element.scrollTop) }, 300)
  }
  useEffect(() => () => window.clearTimeout(scrollTimer.current), [])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = event.target
    // keys in a menu or dialog a row opened (they are portals, but React events still pass through here) are theirs
    if (event.defaultPrevented || !(target instanceof Element) || !event.currentTarget.contains(target)) return
    const { ids, selected } = latest.current
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      const rowId = target.closest<HTMLElement>('[data-row]')?.dataset.row ?? selected
      if (!rowId) return
      event.preventDefault()
      void actions.render(rowId)
      return
    }
    if (target.closest(EDITABLE) || event.altKey || event.ctrlKey || event.metaKey) return
    const at = selected ? ids.indexOf(selected) : -1
    const go = (index: number) => {
      const id = ids[index]
      if (!id) return
      event.preventDefault()
      selectRow(id)
      virtualizer.scrollToIndex(index, { align: 'auto' })
      // the keys stay with the rows (a button of the row left behind would keep them otherwise)
      if (target !== event.currentTarget) event.currentTarget.focus({ preventScroll: true })
    }
    switch (event.key) {
      case 'ArrowDown': return go(at < 0 ? 0 : Math.min(ids.length - 1, at + 1))
      case 'ArrowUp': return go(at < 0 ? ids.length - 1 : Math.max(0, at - 1))
      case 'Home': return go(0)
      case 'End': return go(ids.length - 1)
      case 'Enter': {
        if (!selected || target.closest(CONTROL)) return
        event.preventDefault()
        actions.openDetails(selected)
        return
      }
      case 'Delete': {
        if (!selected || ids.length <= 1) return
        event.preventDefault()
        void deleteRow(selected)
        return
      }
    }
  }

  // a picture dropped anywhere on the rows (from Image › Import or any picture of the app) opens the string:
  // only row 1 takes a picture; the row source's own target takes drops on it first
  const first = ids[0] ?? null
  const onDrop = useCallback((items: DraggedPicture[]) => { if (first) void actions.setFirst(first, items) }, [actions, first])

  return <>
    <PictureDropZone onDrop={onDrop} disabled={!first} label="First frame of row 1" className="relative flex min-h-0 flex-1 flex-col">
    <div ref={scroller} data-scratch={R.rows} tabIndex={0} role="list" aria-label="Rows of the string" onKeyDown={onKeyDown} onScroll={onScroll}
      className="relative min-h-0 flex-1 overflow-x-hidden overflow-y-auto outline-none [overflow-anchor:none]">
      <div ref={virtualizer.containerRef} className="relative w-full">
        {items.map((item) => <div key={item.key} data-index={item.index} ref={virtualizer.measureElement} className="absolute top-0 left-0 w-full">
          <Row rowId={ids[item.index]!} index={item.index} />
        </div>)}
      </div>
      <AddRowLine count={ids.length} />
    </div>
    </PictureDropZone>
  </>
})
