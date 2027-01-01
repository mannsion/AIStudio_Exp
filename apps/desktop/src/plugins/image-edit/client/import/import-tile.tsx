import { Check, LoaderCircle, Maximize2, RotateCcw, Trash2, TriangleAlert } from 'lucide-react'
import { type DragEvent, memo, type MouseEvent } from 'react'
import { TileTitle } from '~/components/gallery/tile-title'
import { TILE_BAR } from '~/lib/gallery/window'
import { cn } from '~/lib/utils'
import type { ImportSummary } from '~/plugins/image-edit/contracts/import'
import { importImageUrl } from './api'

export type TileMode = 'single' | 'toggle' | 'range' | 'open'

/** The judge's quality (0–10) as a colour: red under 4, amber under 7, else green. */
const qualityTone = (score: number) => score < 4 ? 'bg-destructive' : score < 7 ? 'bg-amber-500' : 'bg-emerald-600'

type Props = {
  item: ImportSummary
  edge: number
  thumb: number
  selected: boolean
  /** The keyboard cursor, while the grid has focus. */
  cursor: boolean
  /** Only imported pictures drag; the grid decides what a drag carries. */
  onDragStart?(id: string, event: DragEvent): void
  onActivate(id: string, mode: TileMode): void
  onRetry?(id: string): void
  onDelete?(id: string): void
}

/**
 * One imported picture: a square with the picture in it (shape kept), a status badge (Pending, Failed; nothing once
 * imported), the judge's quality score, a check while selected and, below, its name. Memoized: it redraws only when its
 * own summary, size or selection changes, never for a scroll or another tile.
 */
export const ImportTile = memo(function ImportTile({ item, edge, thumb, selected, cursor, onDragStart, onActivate, onRetry, onDelete }: Props) {
  const draggable = item.status === 'imported' && Boolean(onDragStart)
  const click = (event: MouseEvent) => onActivate(item.id, event.ctrlKey || event.metaKey ? 'toggle' : event.shiftKey ? 'range' : 'single')
  return <div
    data-tile={item.id}
    data-cursor={cursor ? 'true' : undefined}
    className={cn(
      'gallery-tile relative flex flex-col overflow-hidden rounded-lg border border-border bg-card shadow-xs transition-shadow duration-150 hover:shadow-md',
      'data-[cursor=true]:shadow-lg data-[cursor=true]:ring-2 data-[cursor=true]:ring-ring/50',
      selected && 'bg-primary/10 outline-2 outline-offset-1 outline-primary',
    )}
    style={{ width: edge }}
  >
    <button
      type="button"
      draggable={draggable}
      aria-label={`${item.name}, ${item.status}`}
      onDragStart={draggable ? (event) => onDragStart!(item.id, event) : undefined}
      onClick={click}
      onDoubleClick={() => onActivate(item.id, 'open')}
      className="relative block shrink-0 cursor-default bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      style={{ width: edge, height: edge }}
    >
      <img
        src={importImageUrl(item.id, thumb)}
        alt=""
        draggable={false}
        decoding="async"
        ref={(element) => { if (element?.complete && element.naturalWidth) element.dataset.loaded = 'true' }}
        onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
        className="pointer-events-none absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-150 data-[loaded=true]:opacity-100"
      />
      {item.status === 'pending'
        ? <span className="pointer-events-none absolute inset-x-0 bottom-0 flex h-6 items-center gap-1.5 bg-background/90 px-2 text-[11px]" role="status"><LoaderCircle className="size-3 shrink-0 animate-spin" />Pending</span>
        : null}
    </button>
    <span className="pointer-events-none absolute top-1.5 left-1.5 flex items-center gap-1">
      {item.status === 'failed' ? <span className="flex h-5 items-center gap-1 rounded bg-destructive px-1.5 text-[10px] font-medium text-white shadow" title={item.error ?? 'Failed'}><TriangleAlert className="size-3" />Failed</span> : null}
      {item.quality !== null ? <span className={cn('flex h-5 items-center rounded px-1.5 text-[10px] font-medium text-white tabular-nums shadow', qualityTone(item.quality))} title="Picture judge's quality score">{item.quality.toFixed(1)}</span> : null}
    </span>
    {selected ? <span className="pointer-events-none absolute right-1.5 bottom-[calc(28px+0.375rem)] flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow" aria-hidden><Check className="size-3.5" /></span> : null}
    <span className="tile-reveal absolute top-1.5 right-1.5 flex gap-1">
      <button type="button" aria-label={`Open ${item.name}`} title="Open (double-click, Enter)" onClick={() => onActivate(item.id, 'open')}
        className="flex size-6 items-center justify-center rounded-md bg-background/90 text-secondary-foreground shadow outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring"><Maximize2 className="size-3.5" /></button>
      {item.status === 'failed' && onRetry
        ? <button type="button" aria-label={`Retry ${item.name}`} title="Retry" onClick={() => onRetry(item.id)}
            className="flex size-6 items-center justify-center rounded-md bg-background/90 text-secondary-foreground shadow outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring"><RotateCcw className="size-3.5" /></button>
        : null}
      {onDelete
        ? <button type="button" aria-label={`Remove ${item.name}`} title="Remove (Del)" onClick={() => onDelete(item.id)}
            className="flex size-6 items-center justify-center rounded-md bg-background/90 text-destructive shadow outline-none hover:bg-destructive/10 focus-visible:ring-2 focus-visible:ring-ring"><Trash2 className="size-3.5" /></button>
        : null}
    </span>
    <div className="flex shrink-0 items-center gap-1.5 border-t border-border/70 px-2 text-[12px] leading-none" style={{ height: TILE_BAR }}>
      <TileTitle text={item.name} />
    </div>
  </div>
})
