import { type DragEvent, type MouseEvent, type ReactNode, useCallback, useMemo, useRef } from 'react'
import { type GridCell, useGridCursor, useGridKeys, VirtualGrid, type VirtualGridHandle } from '~/components/gallery/virtual-grid'
import type { ImportSummary } from '~/plugins/image-edit/contracts/import'
import { ImportTile, type TileMode } from './import-tile'

export const importKey = (item: ImportSummary) => item.id

/**
 * Imported pictures as square tiles in the shared windowed `VirtualGrid`, with memoized tiles, so a status change redraws one
 * tile. Click selects, Ctrl-click toggles, Shift-click selects a range, a double-click or Enter opens. Keys (`useGridKeys`):
 * arrows (up and down by a row), Page Up/Down, Home/End move the cursor, Space toggles it, Ctrl+A selects all, Esc clears,
 * Delete removes the selection. Every callback may change identity freely: the grid keeps the newest in a ref, so tiles never
 * redraw for them.
 */
export function ImportGrid({ items, edge, selected, onSelect, onOpen, onSelectAll, onClear, onDelete, onRetry, onDragStart, empty }: {
  items: readonly ImportSummary[]
  edge: number
  selected: ReadonlySet<string>
  onSelect(id: string, mode: Exclude<TileMode, 'open'>): void
  onOpen(id: string): void
  onSelectAll?(): void
  onClear?(): void
  /** Delete / a tile's remove button: the selection when the tile is in it, else that picture. */
  onDelete?(ids: readonly string[]): void
  onRetry?(id: string): void
  /** A drag from a tile; the caller decides what it carries (omit: tiles do not drag). */
  onDragStart?(id: string, event: DragEvent): void
  empty?: ReactNode
}) {
  const grid = useRef<VirtualGridHandle>(null)
  const cursor = useGridCursor(items, importKey)
  const { setKey: setCursorKey } = cursor
  const latest = useRef({ items, onSelect, onOpen, onClear, onDelete, onRetry, onDragStart, selected })
  latest.current = { items, onSelect, onOpen, onClear, onDelete, onRetry, onDragStart, selected }

  // stable callbacks for the memoized tiles
  const onActivate = useCallback((id: string, mode: TileMode) => {
    setCursorKey(id)
    grid.current?.focus()
    if (mode === 'open') latest.current.onOpen(id)
    else latest.current.onSelect(id, mode)
  }, [setCursorKey])
  const tileDelete = useCallback((id: string) => {
    const { selected: chosen, onDelete: remove } = latest.current
    remove?.(chosen.has(id) ? [...chosen] : [id])
  }, [])
  const tileRetry = useCallback((id: string) => latest.current.onRetry?.(id), [])
  const tileDrag = useCallback((id: string, event: DragEvent) => latest.current.onDragStart?.(id, event), [])

  const onKeyDown = useGridKeys({
    grid, count: items.length, cursorIndex: cursor.index, onCursor: cursor.setIndex, hasSelection: selected.size > 0,
    onOpen: (index) => latest.current.onOpen(latest.current.items[index]!.id),
    onToggle: (index) => latest.current.onSelect(latest.current.items[index]!.id, 'toggle'),
    onDelete: onDelete ? () => {
      const { selected: chosen, items: list } = latest.current
      const at = cursor.index === null ? undefined : list[cursor.index]
      if (chosen.size) latest.current.onDelete?.([...chosen])
      else if (at) latest.current.onDelete?.([at.id])
    } : undefined,
    onSelectAll, onClear,
  })
  // a press on the grid's own space (not a tile) drops the selection
  const onMouseDown = useCallback((event: MouseEvent<HTMLDivElement>) => {
    if (event.target === event.currentTarget || (event.target as HTMLElement).dataset.row !== undefined) latest.current.onClear?.()
  }, [])
  const rootProps = useMemo(() => ({ onKeyDown, onMouseDown }), [onKeyDown, onMouseDown])

  const renderItem = (item: ImportSummary, cell: GridCell) => <ImportTile item={item} edge={cell.edge} thumb={cell.thumb} selected={selected.has(item.id)} cursor={cell.cursor}
    onDragStart={onDragStart ? tileDrag : undefined} onActivate={onActivate} onRetry={onRetry ? tileRetry : undefined} onDelete={onDelete ? tileDelete : undefined} />

  return <VirtualGrid items={items} getKey={importKey} edge={edge} cursorKey={cursor.key} gridRef={grid} rootProps={rootProps} label="Imported pictures" empty={empty} renderItem={renderItem} />
}
