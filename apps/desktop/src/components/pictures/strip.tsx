import { type KeyboardEvent, type ReactNode, useEffect, useRef } from 'react'
import { cn } from '~/lib/utils'

/**
 * A scroller of tiles along one edge that keeps the selected tile in view: a version history under a viewer, a row's takes,
 * recent images beside a studio. It draws no tile of its own (`renderTile` does, and should return a memoized component with
 * stable props) and keeps its own state out of the render: selecting scrolls the strip, nothing re-renders for it.
 *
 *   <Strip items={versions} getKey={(version) => version.id} selectedKey={selectedId} onSelect={setSelectedId}
 *     renderTile={(version, { selected }) => <VersionTile version={version} selected={selected} />} />
 *
 * Replaces the hand-made strips: image-edit/client/detail/version-strip.tsx (`<div class="flex gap-2 overflow-x-auto">` and
 * the tile's own `scrollIntoView` effect), video/scratch/client/takes/takes-strip.tsx, the hero-designer studio's recent-images
 * strip (hero-studio.tsx) and image-edit/client/detail/references-shelf.tsx. The strip's arrows (← → in a row, ↑ ↓ in a column,
 * Home/End) call `onSelect` when focus is inside it; leave `onSelect` out where the page has keys of its own.
 */
export type StripCell = {
  index: number
  selected: boolean
}

export function Strip<T>({ items, getKey, selectedKey, onSelect, renderTile, orientation = 'row', label = 'Pictures', empty, className }: {
  items: readonly T[]
  getKey(item: T): string
  selectedKey?: string | null
  onSelect?(key: string): void
  renderTile(item: T, cell: StripCell): ReactNode
  orientation?: 'row' | 'column'
  /** `aria-label` of the list. */
  label?: string
  /** Shown when there are no items. */
  empty?: ReactNode
  className?: string
}) {
  const box = useRef<HTMLDivElement>(null)
  const latest = useRef({ items, getKey, onSelect, orientation })
  latest.current = { items, getKey, onSelect, orientation }

  // the selected tile comes into view when the selection moves (not on every render, and never scrolling the page)
  useEffect(() => {
    const container = box.current
    if (!container || !selectedKey) return
    const { items: list, getKey: keyOf, orientation: along } = latest.current
    const index = list.findIndex((item) => keyOf(item) === selectedKey)
    const tile = index >= 0 ? container.children[index] as HTMLElement | undefined : undefined
    if (!tile) return
    if (along === 'row') {
      const end = tile.offsetLeft + tile.offsetWidth
      if (tile.offsetLeft < container.scrollLeft) container.scrollLeft = tile.offsetLeft
      else if (end > container.scrollLeft + container.clientWidth) container.scrollLeft = end - container.clientWidth
    } else {
      const end = tile.offsetTop + tile.offsetHeight
      if (tile.offsetTop < container.scrollTop) container.scrollTop = tile.offsetTop
      else if (end > container.scrollTop + container.clientHeight) container.scrollTop = end - container.clientHeight
    }
  }, [selectedKey])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const { items: list, getKey: keyOf, onSelect: select, orientation: along } = latest.current
    if (!select || !list.length || (event.target as HTMLElement).closest?.('input, textarea, select, [contenteditable="true"]')) return
    const back = along === 'row' ? 'ArrowLeft' : 'ArrowUp', forward = along === 'row' ? 'ArrowRight' : 'ArrowDown'
    if (event.key !== back && event.key !== forward && event.key !== 'Home' && event.key !== 'End') return
    event.preventDefault()
    const at = selectedKey ? list.findIndex((item) => keyOf(item) === selectedKey) : -1
    const target = event.key === 'Home' ? 0 : event.key === 'End' ? list.length - 1
      : Math.min(list.length - 1, Math.max(0, at < 0 ? 0 : at + (event.key === forward ? 1 : -1)))
    select(keyOf(list[target]!))
  }

  return <div
    ref={box}
    role="list"
    aria-label={label}
    onKeyDown={onKeyDown}
    className={cn('relative flex gap-2', orientation === 'row' ? 'overflow-x-auto overflow-y-hidden pb-1' : 'flex-col overflow-y-auto overflow-x-hidden pr-1', className)}
  >
    {items.map((item, index) => {
      const key = getKey(item)
      return <div key={key} role="listitem" className="shrink-0">{renderTile(item, { index, selected: key === selectedKey })}</div>
    })}
    {items.length ? null : empty}
  </div>
}
