import { type MouseEvent, type ReactNode, useCallback, useMemo, useRef, useState } from 'react'
import { useGridCursor, useGridKeys, VirtualGrid, type GridCell, type VirtualGridHandle } from '~/components/gallery/virtual-grid'
import type { ContextMenuItem } from '~/components/ui/context-menu'
import { TILE_BAR, TILE_GAP } from '~/lib/gallery/window'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import type { ImageJob } from '~/lib/image-runs/types'
import type { EditStackSummary } from '~/plugins/image-edit/contracts/types'
import { StackTile } from './stack-tile'

const stackKey = (stack: EditStackSummary) => stack.id
const NO_STACKS: readonly string[] = []

/**
 * A board's stacks: square tiles in the shared windowed `VirtualGrid`, with memoized tiles. It works like a file manager:
 * a click selects a stack, Ctrl-click adds or removes one, Shift-click selects a range, a double-click opens one; a drag on
 * empty space draws a box that selects what it touches (Ctrl or Shift adds to the selection), a click on empty space clears
 * it; a right-click opens `menu` for the selection (the stack clicked becomes the selection unless it is already in it).
 *
 * Keys (`useGridKeys`): arrows move the cursor (up and down by a row), Page Up/Down a view, Home/End the ends, Enter opens,
 * Space toggles the selection, Delete deletes the selection, Ctrl+A selects all, Esc clears the selection.
 */
export function StackGrid({ boardId, stacks, edge, selected, jobs, onOpen, onSelect, onSelectAll, onClear, onSetSelection, onDelete, menu, empty }: {
  boardId: string
  stacks: EditStackSummary[]
  /** The tile size asked for (S/M/L), px: rows are filled, so tiles come out a little bigger or smaller. */
  edge: number
  selected: readonly string[]
  /** Live runs by version id. */
  jobs: ReadonlyMap<string, ImageJob>
  onOpen(stackId: string): void
  onSelect(stackId: string, mode: 'single' | 'toggle' | 'range'): void
  /** Ctrl+A; without it the first stack is selected, then a range to the last. */
  onSelectAll?(): void
  /** Esc: drops the selection. */
  onClear?(): void
  /** The box drawn over the tiles, or a right-click on a stack outside the selection: exactly these stacks. */
  onSetSelection(stackIds: readonly string[]): void
  /** Delete (a tile's button, the Delete key, the menu): these stacks. */
  onDelete(stackIds: readonly string[]): void
  /** The right-click menu for these stacks (none: the menu of the empty space). */
  menu(stackIds: readonly string[]): ContextMenuItem[]
  empty?: ReactNode
}) {
  const grid = useRef<VirtualGridHandle>(null)
  const cursor = useGridCursor(stacks, stackKey)
  const { setKey: setCursorKey } = cursor
  const selectedSet = useMemo(() => new Set(selected), [selected])

  // the newest props, read by the callbacks below so they keep their identity
  const latest = useRef({ stacks, selected, onOpen, onSelect, onSelectAll, onClear, onSetSelection, onDelete })
  latest.current = { stacks, selected, onOpen, onSelect, onSelectAll, onClear, onSetSelection, onDelete }

  // --- tiles: stable callbacks, so a tile redraws only when its own props change -----------------------------------
  const onActivate = useCallback((stackId: string, mode: 'single' | 'toggle' | 'range' | 'open') => {
    setCursorKey(stackId)
    grid.current?.focus()
    if (mode === 'open') latest.current.onOpen(stackId)
    else latest.current.onSelect(stackId, mode)
  }, [setCursorKey])
  // a tile's Delete: the whole selection when the tile is in it, else that tile
  const onTileDelete = useCallback((stackId: string) => {
    const { selected: chosen, onDelete: remove } = latest.current
    remove(chosen.includes(stackId) ? chosen : [stackId])
  }, [])

  // --- keys ----------------------------------------------------------------------------------------------------------
  const onKeyDown = useGridKeys({
    grid, count: stacks.length, cursorIndex: cursor.index, onCursor: cursor.setIndex, hasSelection: selected.length > 0,
    onOpen: (index) => { const { selected: chosen, stacks: list } = latest.current; latest.current.onOpen(chosen.length === 1 ? chosen[0]! : list[index]!.id) },
    onToggle: (index) => latest.current.onSelect(latest.current.stacks[index]!.id, 'toggle'),
    onDelete: () => {
      const { selected: chosen, stacks: list } = latest.current
      const at = cursor.index === null ? undefined : list[cursor.index]
      if (chosen.length) latest.current.onDelete(chosen)
      else if (at) latest.current.onDelete([at.id])
    },
    onSelectAll: () => {
      const { stacks: list, onSelectAll: all, onSelect: select } = latest.current
      if (all) all()
      else if (list.length) { select(list[0]!.id, 'single'); select(list[list.length - 1]!.id, 'range') }
    },
    onClear: () => latest.current.onClear?.(),
  })

  // --- the box drawn on empty space: tiles it touches, from the grid's geometry (rows outside the window included) --
  const boxRef = useRef<HTMLDivElement | null>(null)
  const boxing = useRef<{ fromX: number; fromY: number; adding: readonly string[]; last: string } | null>(null)
  const touched = (left: number, top: number, right: number, bottom: number): string[] => {
    const element = grid.current?.element()
    const layout = grid.current?.layout()
    if (!element || !layout) return []
    const { columns, edge: side } = layout
    const stride = side + TILE_BAR + TILE_GAP
    const start = Math.max(0, (element.clientWidth - (columns * side + (columns - 1) * TILE_GAP)) / 2)
    return latest.current.stacks.filter((_, index) => {
      const x = start + (index % columns) * (side + TILE_GAP), y = TILE_GAP + Math.floor(index / columns) * stride
      return x < right && x + side > left && y < bottom && y + side + TILE_BAR > top
    }).map((stack) => stack.id)
  }
  const pointer = usePointerDrag({
    threshold: 4,
    onStart: (event) => {
      const element = grid.current?.element()
      if (!element || (event.target as HTMLElement).closest('[data-tile], button, a, input, textarea')) return false
      grid.current?.focus()
      const frame = element.getBoundingClientRect()
      const adding = event.ctrlKey || event.metaKey || event.shiftKey ? latest.current.selected : NO_STACKS
      boxing.current = { fromX: event.clientX - frame.left, fromY: event.clientY - frame.top + element.scrollTop, adding, last: '' }
    },
    onMove: ({ x, y }) => {
      const element = grid.current?.element()
      const state = boxing.current
      const box = boxRef.current
      if (!element || !state || !box) return
      // near an edge the view scrolls on, so a box can reach past it
      const frame = element.getBoundingClientRect()
      if (y < frame.top + 24) element.scrollTop -= 16
      else if (y > frame.bottom - 24) element.scrollTop += 16
      const toX = x - frame.left, toY = y - frame.top + element.scrollTop
      const left = Math.min(state.fromX, toX), top = Math.min(state.fromY, toY), right = Math.max(state.fromX, toX), bottom = Math.max(state.fromY, toY)
      // the box is drawn straight on the DOM; the selection changes only when the stacks it touches do
      box.style.display = 'block'
      box.style.left = `${left}px`
      box.style.top = `${top}px`
      box.style.width = `${right - left}px`
      box.style.height = `${bottom - top}px`
      const next = [...new Set([...state.adding, ...touched(left, top, right, bottom)])]
      const signature = next.join('\0')
      if (signature === state.last) return
      state.last = signature
      latest.current.onSetSelection(next)
    },
    onEnd: ({ moved }, { cancelled }) => {
      const state = boxing.current
      boxing.current = null
      if (boxRef.current) boxRef.current.style.display = 'none'
      // a click on empty space: nothing selected any more (unless it was meant to add)
      if (!moved && !cancelled && state && !state.adding.length) latest.current.onClear?.()
    },
  })

  // --- the right-click menu: for the selection, or the stack clicked when it is not in it ----------------------------
  const [menuFor, setMenuFor] = useState<readonly string[]>(NO_STACKS)
  const onContextMenu = useCallback((event: MouseEvent<HTMLDivElement>) => {
    const id = (event.target as HTMLElement).closest<HTMLElement>('[data-tile]')?.dataset.tile
    if (!id) { setMenuFor(NO_STACKS); return }
    setCursorKey(id)
    const { selected: chosen, onSetSelection: set } = latest.current
    if (chosen.includes(id)) setMenuFor(chosen)
    else { set([id]); setMenuFor([id]) }
  }, [setCursorKey])
  const items = useMemo(() => menu(menuFor), [menu, menuFor])

  const rootProps = useMemo(() => ({ onKeyDown, onPointerDown: pointer.onPointerDown, onContextMenu }), [onKeyDown, pointer.onPointerDown, onContextMenu])
  const renderItem = (stack: EditStackSummary, cell: GridCell) => <StackTile boardId={boardId} stack={stack} edge={cell.edge} thumb={cell.thumb} selected={selectedSet.has(stack.id)}
    cursor={cell.cursor} jobs={stack.queued > 0 ? jobs : undefined} onActivate={onActivate} onDelete={onTileDelete} />

  return <VirtualGrid items={stacks} getKey={stackKey} edge={edge} cursorKey={cursor.key} gridRef={grid} rootProps={rootProps} menu={items} empty={empty}
    className="select-none" renderItem={renderItem}>
    <div ref={boxRef} aria-hidden className="pointer-events-none absolute z-10 hidden rounded-sm border border-primary bg-primary/15" />
  </VirtualGrid>
}
