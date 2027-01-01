import { useVirtualizer } from '@tanstack/react-virtual'
import {
  Fragment, type HTMLAttributes, type KeyboardEvent, type ReactNode, type Ref, type RefObject, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState,
} from 'react'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { gridKeyIntent } from '~/lib/gallery/keys'
import {
  allKeys, clickMode, type GridItems, indexOfKey, keysBetween, NO_SELECTION, type Selection, selectKey, type SelectMode,
} from '~/lib/gallery/selection'
import { cursorTarget, firstImageOfRow, gridFit, rowOfImage, thumbnailEdge, TILE_BAR, TILE_GAP, visibleRows } from '~/lib/gallery/window'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'

/**
 * The windowed grid of square tiles every gallery shares: Image Scratchpad's `ScratchImageGrid`, Image › Bulk's `StackGrid`
 * and Image › Import's `ImportGrid` each carry a copy of it (measure, `gridFit`, @tanstack/react-virtual with positions
 * written to the DOM, rows filled across the width). Selection and keys are separate hooks below, so a gallery composes what
 * it needs; menus, drags, loading and deleting stay with the caller.
 *
 *   const grid = useRef<VirtualGridHandle>(null)
 *   const cursor = useGridCursor(items, getKey)                      // the keyboard cursor, by key
 *   const selection = useGridSelection({ items, getKey })            // click, Shift-range, Ctrl-toggle, select all
 *   const onKeyDown = useGridKeys({ grid, count: items.length, cursorIndex: cursor.index, onCursor: cursor.setIndex, onOpen, ... })
 *   <VirtualGrid items={items} getKey={getKey} edge={170} cursorKey={cursor.key} gridRef={grid}
 *     rootProps={{ onKeyDown }} renderItem={(item, cell) => <Tile key... item={item} edge={cell.edge} thumb={cell.thumb} cursor={cell.cursor} />} />
 *
 * `renderItem` must return a memoized tile whose props are stable (ids, booleans, callbacks held in a ref): the grid redraws
 * on a resize, a scroll into new rows or a new `cursorKey`, and a tile whose props did not change then costs nothing.
 *
 * Replaces: image-edit/make/client/gallery/image-grid.tsx (layout, window, `useRememberedPlaces`-style scroll memory stay with
 * it, built on `onTopRowChange`/the handle), image-edit/client/gallery/stack-grid.tsx and image-edit/client/import/import-grid.tsx.
 * To swap one in: pass `items` (an array, or `{ length, at }` for a list loaded a page at a time), `edge` (the size asked: the tiles
 * come out a little bigger or smaller so every row is filled), and move the old tile into `renderItem`.
 *
 * `onLayoutChange({ columns, edge, visibleRows, lead })` tells the owner when the columns, the tile size or the view's height change
 * (a page size to ask for, a keyboard step); `onFocusChange(focused)` when the grid gains or loses focus, so the cursor's visibility
 * is the owner's to follow too (`handle.focused()` reads it without a render).
 *
 * Rendering rules kept: no state changes on scroll (the top row goes to a ref and to `onTopRowChange` only when the row
 * changes), the height is a ref, and the width is state that React ignores when it is unchanged.
 */

/** What `renderItem` is told about the cell it draws. */
export type GridCell = {
  /** The item's index in `items` (not counting `lead` cells). */
  index: number
  /** The square's side, px. */
  edge: number
  /** The thumbnail size to ask for, px (the smallest `ui.gallery.thumbnails.edges` covering the tile at this screen's pixel ratio). */
  thumb: number
  /** The keyboard cursor is on this tile and the grid has focus. */
  cursor: boolean
}

/** What a grid's owner can ask of it, through `gridRef`. None of it causes a render. */
export type VirtualGridHandle = {
  /** Scrolls an item's row into view (`start`: to the top). */
  scrollToIndex(index: number, align?: 'auto' | 'start'): void
  scrollToTop(smooth?: boolean): void
  /** The scroll element (a listener of the owner's own, focus). */
  element(): HTMLDivElement | null
  focus(): void
  /** The index of the first item on the row at the top of the view. */
  topIndex(): number
  /** The current arrangement. */
  layout(): { columns: number; edge: number; visibleRows: number; lead: number }
  /** The grid has focus (the keyboard cursor shows). */
  focused(): boolean
}

export type GridLayout = { columns: number; edge: number; visibleRows: number; lead: number }

export type VirtualGridProps<T> = {
  /** What to draw; an item that reads `undefined` (not loaded yet) is drawn by `renderPending`. */
  items: GridItems<T>
  getKey(item: T): string
  /** The tile's side asked for, px. */
  edge: number
  /** The space between tiles and around them, px. */
  gap?: number
  /** The bar below each square, px. */
  bar?: number
  /** Cells before the first item that are not items (the picture being made): drawn by `renderLead`. */
  lead?: number
  renderLead?(cell: { edge: number }): ReactNode
  /** Draws one item. Return a memoized tile; the grid keys it. */
  renderItem(item: T, cell: GridCell): ReactNode
  /** A cell whose item is not loaded, and the cells shown while `loading`. */
  renderPending?(cell: { edge: number }): ReactNode
  /** The list is not known yet: two rows of pending cells. */
  loading?: boolean
  /** The key the keyboard cursor is on (`useGridCursor`). */
  cursorKey?: string | null
  /** Shown instead of the cells when there are none. */
  empty?: ReactNode
  /** Shown instead of the cells (an error). */
  notice?: ReactNode
  /** Rows drawn above and below the view; default `ui.gallery.overscanRows`. */
  overscanRows?: number
  /** The items drawn now, first to last (called when the drawn rows change): the pages to load. */
  onRangeChange?(first: number, last: number): void
  /** The row at the top of the view changed (never on every scroll event). */
  onTopRowChange?(row: number): void
  /** The columns, the tile size or the view's height changed (a layout effect or a resize, never a scroll). */
  onLayoutChange?(layout: GridLayout): void
  /** The grid gained or lost focus (the keyboard cursor shows while it has it). */
  onFocusChange?(focused: boolean): void
  gridRef?: Ref<VirtualGridHandle>
  /** A right-click menu for the grid (its owner decides which tile from `rootProps.onContextMenu`). */
  menu?: ContextMenuItem[]
  /** `aria-label` of the group. */
  label?: string
  className?: string
  /** Key, click, mouse and context-menu handlers of the scroll element. `onFocus` and `onBlur` run after the grid's own. */
  rootProps?: Omit<HTMLAttributes<HTMLDivElement>, 'children' | 'className' | 'role' | 'tabIndex'>
  /** Drawn inside the scroller after the rows (a selection box). */
  children?: ReactNode
}

export function VirtualGrid<T>({
  items, getKey, edge: asked, gap = TILE_GAP, bar = TILE_BAR, lead = 0, renderLead, renderItem, renderPending, loading = false, cursorKey = null, empty, notice,
  overscanRows, onRangeChange, onTopRowChange, onLayoutChange, onFocusChange, gridRef, menu, label = 'Pictures', className, rootProps, children,
}: VirtualGridProps<T>) {
  const policy = usePolicies().ui.gallery
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = useState(0)
  const height = useRef(0)
  useLayoutEffect(() => {
    const element = scrollRef.current
    if (!element) return
    const measure = () => {
      const changed = height.current !== element.clientHeight
      height.current = element.clientHeight
      setWidth(element.clientWidth)
      // a taller or shorter view changes how many rows show; the columns and tile size are reported by the effect below
      if (changed && reported.current) latest.current.onLayoutChange?.(layoutNow())
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  // rows are filled: the tiles come out a little bigger or smaller than the size asked, with even gaps to both sides
  const { columns, edge } = gridFit(width || asked + gap * 2, asked, gap)
  const stride = edge + bar + gap
  const [pixelRatio] = useState(() => typeof window === 'undefined' ? 1 : window.devicePixelRatio || 1)
  const thumb = thumbnailEdge(edge, pixelRatio, policy.thumbnails.edges)
  const pending = loading && items.length === 0
  const count = pending ? columns * 2 : lead + items.length
  const rows = Math.ceil(count / columns)

  const reported = useRef(false)
  const virtualizer = useVirtualizer({
    count: rows,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => edge + bar,
    gap,
    overscan: overscanRows ?? policy.overscanRows,
    paddingStart: gap,
    paddingEnd: gap,
    directDomUpdates: true,
  })
  const virtualRows = virtualizer.getVirtualItems()
  const firstRow = virtualRows[0]?.index ?? 0
  const lastRow = virtualRows.at(-1)?.index ?? 0

  const latest = useRef({ columns, lead, stride, edge, onRangeChange, onTopRowChange, onLayoutChange })
  latest.current = { columns, lead, stride, edge, onRangeChange, onTopRowChange, onLayoutChange }
  const layoutNow = (): GridLayout => ({ columns: latest.current.columns, edge: latest.current.edge, visibleRows: visibleRows(height.current, latest.current.stride), lead: latest.current.lead })
  useEffect(() => { reported.current = true; latest.current.onLayoutChange?.(layoutNow()) }, [columns, edge, lead]) // eslint-disable-line react-hooks/exhaustive-deps

  // the items the drawn rows show: told to the owner when they change
  const firstItem = firstImageOfRow(firstRow, lead, columns), lastItem = (lastRow + 1) * columns - 1 - lead
  useEffect(() => { latest.current.onRangeChange?.(firstItem, lastItem) }, [firstItem, lastItem])

  // the row at the top of the view: a ref, told to the owner only when it changes
  const topRow = useRef(0)
  useEffect(() => {
    const element = scrollRef.current
    if (!element) return
    const update = () => {
      const row = Math.max(0, Math.floor(element.scrollTop / latest.current.stride))
      if (row === topRow.current) return
      topRow.current = row
      latest.current.onTopRowChange?.(row)
    }
    element.addEventListener('scroll', update, { passive: true })
    return () => element.removeEventListener('scroll', update)
  }, [])

  const scrollToIndex = useCallback((index: number, align: 'auto' | 'start' = 'auto') => {
    virtualizer.scrollToIndex(rowOfImage(index, latest.current.lead, latest.current.columns), { align })
  }, [virtualizer])

  // another tile size or width rearranges the rows: the item at the top left stays at the top
  const layout = useRef({ columns, edge, anchor: 0 })
  layout.current.anchor = layout.current.columns === columns && layout.current.edge === edge ? firstImageOfRow(topRow.current, lead, columns) : layout.current.anchor
  useLayoutEffect(() => {
    const before = layout.current
    if (before.columns === columns && before.edge === edge) return
    layout.current = { columns, edge, anchor: before.anchor }
    // rows measured at the old size are measured again
    if (before.edge !== edge) virtualizer.measure()
    if (before.anchor > 0) scrollToIndex(before.anchor, 'start')
  }, [columns, edge, scrollToIndex, virtualizer])

  useImperativeHandle(gridRef, () => ({
    scrollToIndex,
    scrollToTop: (smooth = false) => scrollRef.current?.scrollTo({ top: 0, behavior: smooth ? 'smooth' : 'auto' }),
    element: () => scrollRef.current,
    focus: () => scrollRef.current?.focus({ preventScroll: true }),
    topIndex: () => firstImageOfRow(topRow.current, latest.current.lead, latest.current.columns),
    layout: () => layoutNow(),
    focused: () => focusedRef.current,
  }), [scrollToIndex]) // eslint-disable-line react-hooks/exhaustive-deps

  // the cursor shows only while the grid has focus
  const [active, setActive] = useState(false)
  const focusedRef = useRef(false)
  const onFocusChangeRef = useRef(onFocusChange)
  onFocusChangeRef.current = onFocusChange
  const setFocus = (focused: boolean) => {
    if (focusedRef.current === focused) return
    focusedRef.current = focused
    setActive(focused)
    onFocusChangeRef.current?.(focused)
  }

  const cellAt = (cell: number): ReactNode => {
    if (cell < lead) return <Fragment key="lead">{renderLead?.({ edge })}</Fragment>
    const index = cell - lead
    if (pending) return <Fragment key={`pending-${cell}`}>{renderPending?.({ edge })}</Fragment>
    if (index >= items.length) return null
    const item = items.at(index)
    if (item === undefined) return <Fragment key={`pending-${cell}`}>{renderPending?.({ edge })}</Fragment>
    const key = getKey(item)
    return <Fragment key={key}>{renderItem(item, { index, edge, thumb, cursor: active && key === cursorKey })}</Fragment>
  }

  const nothing = !pending && count === 0
  const hidden = Boolean(notice) || nothing
  const grid = <div
    {...rootProps}
    ref={scrollRef}
    tabIndex={0}
    role="group"
    aria-label={label}
    onFocus={(event) => { setFocus(true); rootProps?.onFocus?.(event) }}
    onBlur={(event) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFocus(false)
      rootProps?.onBlur?.(event)
    }}
    className={cn('gallery-grid relative min-h-0 flex-1 overflow-x-hidden overflow-y-auto outline-none [overflow-anchor:none]', className)}
  >
    {notice ?? (nothing ? empty ?? null : null)}
    <div ref={virtualizer.containerRef} className={cn('relative w-full', hidden && 'hidden')}>
      {virtualRows.map((row) => <div
        key={row.key}
        data-index={row.index}
        data-row=""
        ref={virtualizer.measureElement}
        className="absolute top-0 left-0 grid w-full justify-center"
        style={{ gridTemplateColumns: `repeat(${columns}, ${edge}px)`, columnGap: gap, height: edge + bar }}
      >
        {Array.from({ length: columns }, (_, column) => cellAt(row.index * columns + column))}
      </div>)}
    </div>
    {children}
  </div>
  return menu ? <ContextMenu items={menu}>{grid}</ContextMenu> : grid
}

// --- the keyboard cursor --------------------------------------------------------------------------------------------

/** A grid's keyboard cursor, by key (it survives the list changing under it). State changes only when a key or a click moves it. */
export function useGridCursor<T>(items: GridItems<T>, getKey: (item: T) => string) {
  const [key, setKey] = useState<string | null>(null)
  const index = useMemo(() => key === null ? null : indexOfKey(items, getKey, key), [items, getKey, key])
  const itemsRef = useRef(items)
  itemsRef.current = items
  const getKeyRef = useRef(getKey)
  getKeyRef.current = getKey
  const setIndex = useCallback((target: number) => {
    const item = itemsRef.current.at(target)
    if (item !== undefined) setKey(getKeyRef.current(item))
  }, [])
  // an index of -1 (the key left the list) reads as no cursor
  return { key, index: index !== null && index >= 0 ? index : null, setKey, setIndex }
}

// --- selection ------------------------------------------------------------------------------------------------------

/**
 * Click selection for a grid: a click selects a tile alone, Ctrl/⌘ adds or removes it, Shift selects from the anchor to it;
 * select all and clear. `selected` is a new Set only when the selection changes. `between` may answer a range the items do not
 * hold (a list loaded a page at a time); it returns the keys, or null to fall back to the tile alone. For a selection kept
 * elsewhere (a store shared with a toolbar) use the pure `selectKey` from lib/gallery/selection.ts and keep its state there.
 */
export function useGridSelection<T>({ items, getKey, between }: {
  items: GridItems<T>
  getKey(item: T): string
  between?(from: string, to: string): readonly string[] | null
}) {
  const [state, setState] = useState<Selection>(NO_SELECTION)
  const latest = useRef({ items, getKey, between, state })
  latest.current = { items, getKey, between, state }
  const select = useCallback((key: string, mode: SelectMode) => {
    const { items: list, getKey: keyOf, between: custom, state: current } = latest.current
    const range = mode === 'range' && current.anchor && current.anchor !== key
      ? custom?.(current.anchor, key) ?? keysBetween(list, keyOf, current.anchor, key)
      : null
    setState(selectKey(current, key, mode, range))
  }, [])
  /** A tile's click, from its event's modifier keys. */
  const click = useCallback((key: string, event: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }) => select(key, clickMode(event)), [select])
  const selectAll = useCallback(() => {
    const keys = allKeys(latest.current.items, latest.current.getKey)
    setState({ ids: new Set(keys), anchor: keys[0] ?? null })
  }, [])
  const clear = useCallback(() => setState((current) => current.ids.size ? NO_SELECTION : current), [])
  /** Replaces the selection (a box drawn over the tiles, a right-click on a tile outside it). */
  const set = useCallback((keys: Iterable<string>, anchor: string | null = null) => {
    const ids = new Set(keys)
    setState({ ids, anchor: anchor ?? ids.values().next().value ?? null })
  }, [])
  return useMemo(() => ({ selected: state.ids, anchor: state.anchor, select, click, selectAll, clear, set }), [state, select, click, selectAll, clear, set])
}

// --- keys -----------------------------------------------------------------------------------------------------------

const EDITABLE = 'input, textarea, select, [contenteditable="true"]'

export type GridKeysOptions = {
  grid: RefObject<VirtualGridHandle | null>
  /** The items in the list. */
  count: number
  /** The cursor's index, or null before a key or a click put it anywhere. */
  cursorIndex: number | null
  /** The cursor moved to this index (a key). The owner sets its cursor; the grid scrolls there. */
  onCursor(index: number): void
  /** Enter: the cursor's item (else the first in view). */
  onOpen?(index: number): void
  /** Space: the cursor's item, once it shows. */
  onToggle?(index: number): void
  /** Delete or Backspace, with a selection or a cursor to act on: the owner deletes the selection, else the cursor's item. */
  onDelete?(): void
  onSelectAll?(): void
  /** Esc with a selection. */
  onClear?(): void
  hasSelection?: boolean
  enabled?: boolean
  /** Also answer keys while nothing has focus (the page itself) when this grid is visible; it takes focus first. */
  global?: boolean
}

/**
 * The keys of a file-manager grid: arrows (↑/↓ by a row), Page Up/Down a view, Home/End the ends, Enter opens, Space toggles,
 * Ctrl+A selects all, Esc clears the selection (else leaves the grid), Delete deletes. The cursor moves and the view follows
 * it (the browser's own scrolling is never used). A key on an input stays the input's, and on an element marked `data-grid-own`
 * (a tile's own buttons) only the arrows work. Returns one stable `onKeyDown` for `rootProps`.
 */
export function useGridKeys(options: GridKeysOptions): (event: KeyboardEvent<HTMLElement>) => void {
  const latest = useRef(options)
  latest.current = options
  const onKeyDown = useCallback((event: KeyboardEvent<HTMLElement>) => {
    const { grid, count, cursorIndex, onCursor, onOpen, onToggle, onDelete, onSelectAll, onClear, hasSelection = false, enabled = true } = latest.current
    const handle = grid.current
    const origin = event.target as HTMLElement
    if (!enabled || !handle || !count || origin.closest?.(EDITABLE)) return
    const intent = gridKeyIntent(event.key, event.ctrlKey || event.metaKey)
    if (!intent) return
    const own = Boolean(origin.closest?.('[data-grid-own]'))
    const { columns, visibleRows: rows, lead } = handle.layout()
    // a cursor out of view (not loaded) starts again from the first item in view
    const shown = Math.min(count - 1, handle.topIndex())
    const index = cursorIndex ?? shown
    switch (intent) {
      case 'selectAll':
        if (own || !onSelectAll) return
        event.preventDefault()
        onSelectAll()
        return
      case 'delete':
        if (own || !onDelete || (!hasSelection && cursorIndex === null)) return
        event.preventDefault()
        onDelete()
        return
      case 'toggle':
        if (own || !onToggle) return
        event.preventDefault()
        if (cursorIndex !== null) onToggle(cursorIndex)
        return
      case 'open':
        if (own || !onOpen) return
        event.preventDefault()
        onOpen(index)
        return
      case 'clear':
        event.preventDefault()
        if (hasSelection && onClear) onClear()
        else handle.element()?.blur()
        return
      case 'move': {
        // keys move the cursor, and the cursor moves the view (never the browser's own scrolling)
        event.preventDefault()
        const target = cursorIndex === null && event.key !== 'Home' && event.key !== 'End' ? shown : cursorTarget(event.key, index, count, columns, rows, lead)
        if (target === null) return
        onCursor(target)
        handle.scrollToIndex(target)
        return
      }
    }
  }, [])
  const global = options.global === true
  useEffect(() => {
    if (!global) return
    const onDocumentKey = (event: globalThis.KeyboardEvent) => {
      if (event.defaultPrevented || event.target !== document.body) return
      const element = latest.current.grid.current?.element()
      if (!element || element.offsetParent === null) return
      // the grid takes focus, so its cursor shows and the next keys arrive through it
      element.focus({ preventScroll: true })
      onKeyDown(event as unknown as KeyboardEvent<HTMLElement>)
    }
    document.addEventListener('keydown', onDocumentKey)
    return () => document.removeEventListener('keydown', onDocumentKey)
  }, [global, onKeyDown])
  return onKeyDown
}
