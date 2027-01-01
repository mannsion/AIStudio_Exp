import { useQuery } from '@tanstack/react-query'
import { Check, Images, Maximize2, Sparkles, LoaderCircle, Split, Trash2, TriangleAlert, Upload } from 'lucide-react'
import { type CSSProperties, memo, type MouseEvent } from 'react'
import { startPictureDrag } from '~/components/pictures/drag'
import { TileTitle } from '~/components/gallery/tile-title'
import { Progress } from '~/components/ui/progress'
import { plural } from '~/lib/format'
import { TILE_BAR } from '~/lib/gallery/window'
import type { ImageJob } from '~/lib/image-runs/types'
import { cn } from '~/lib/utils'
import { editStackQuery } from '~/plugins/image-edit/client/api'
import { editImageUrl } from '~/plugins/image-edit/client/api'
import { editVersionDrag } from '~/plugins/image-edit/contracts/picture'
import type { EditStackSummary } from '~/plugins/image-edit/contracts/types'

const ORIGIN = {
  file: { icon: Upload, text: 'Dropped (before imports)' },
  library: { icon: Images, text: 'From another gallery' },
  picture: { icon: Images, text: 'From another picture' },
  split: { icon: Split, text: 'Split out of another stack' },
} as const

export type SelectMode = 'single' | 'toggle' | 'range'

/**
 * The queue's mark on a stack: a strip along the bottom of the square, flush with it, saying what waits, with a progress
 * line along its top (empty until a version runs), so every marked tile looks the same.
 */
function QueueMark({ boardId, stack, jobs }: { boardId: string; stack: EditStackSummary; jobs: ReadonlyMap<string, ImageJob> }) {
  // the stack summary does not name the running version; its document does (read only while something is queued)
  const document = useQuery(editStackQuery(boardId, stack.id)).data
  const running = document?.versions.find((version) => version.status === 'running')
  const job = running ? jobs.get(running.id) : undefined
  const fraction = job?.progress && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : null
  return <span className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col bg-background/90 text-[11px]" role="status">
    <Progress fraction={running ? fraction : 0} size="xs" className="rounded-none" />
    <span className="flex h-6 items-center gap-1.5 px-2"><LoaderCircle className="size-3 shrink-0 animate-spin" /><span className="truncate">{stack.queued} queued{job?.stage ? ` · ${job.stage}` : ''}</span></span>
  </span>
}

type TileProps = {
  boardId: string
  stack: EditStackSummary
  /** The square's side, px. */
  edge: number
  /** The thumbnail's size, px. */
  thumb: number
  selected: boolean
  /** The keyboard cursor, while the grid has focus. */
  cursor: boolean
  /** Live runs, passed only to a stack with work queued (so the others never redraw for a run). */
  jobs?: ReadonlyMap<string, ImageJob>
  onActivate(stackId: string, mode: SelectMode | 'open'): void
  onDelete(stackId: string): void
}

/**
 * One stack: a square with its pick in it (shape kept, centred), a bar below with its name (cut with an ellipsis; a
 * Ctrl-drag reads a long one), how many versions it has, where it came from, what is queued or failed, and a check while
 * selected.
 * As in a file manager: a click selects it, Ctrl-click adds or removes it, Shift-click selects up to it, a double-click
 * opens it; hovering shows Open and Delete. Dragging it carries the pick as a picture (an `edit-image` attachment for the agent's
 * composer). Memoized: a scroll or another tile's change never redraws it.
 */
export const StackTile = memo(function StackTile({ boardId, stack, edge, thumb, selected, cursor, jobs, onActivate, onDelete }: TileProps) {
  const Origin = ORIGIN[stack.origin].icon
  const onClick = (event: MouseEvent) => onActivate(stack.id, event.ctrlKey || event.metaKey ? 'toggle' : event.shiftKey ? 'range' : 'single')
  return <div
    data-tile={stack.id}
    data-cursor={cursor ? 'true' : undefined}
    className={cn(
      'gallery-tile relative flex flex-col overflow-hidden rounded-lg border border-border bg-card shadow-xs transition-[translate,box-shadow,outline-color] duration-150 hover:shadow-md',
      'data-[cursor=true]:-translate-y-0.5 data-[cursor=true]:shadow-lg',
      selected && 'bg-primary/10 outline-2 outline-offset-1 outline-primary',
    )}
    style={{ width: edge }}
  >
    <button
      type="button"
      draggable={Boolean(stack.face)}
      aria-label={`${stack.name}, ${plural(stack.versions, 'version')}`}
      onDragStart={(event) => { if (stack.face) startPictureDrag(event, [editVersionDrag({ boardId, stackId: stack.id, versionId: stack.face.versionId, label: stack.name, thumbnailUrl: editImageUrl(boardId, stack.id, stack.face.versionId, thumb) })]) }}
      onClick={onClick}
      onDoubleClick={() => onActivate(stack.id, 'open')}
      className="relative block shrink-0 cursor-default bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      style={{ width: edge, height: edge }}
    >
      {stack.face
        ? <img
            src={editImageUrl(boardId, stack.id, stack.face.versionId, thumb)}
            alt=""
            draggable={false}
            decoding="async"
            // shown once decoded: no half-drawn image, and a cached one shows at once
            ref={(element) => { if (element?.complete && element.naturalWidth) element.dataset.loaded = 'true' }}
            onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
            className="pointer-events-none absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-150 data-[loaded=true]:opacity-100"
          />
        : null}
      {stack.queued > 0 && jobs ? <QueueMark boardId={boardId} stack={stack} jobs={jobs} /> : null}
    </button>
    <span className="pointer-events-none absolute top-1.5 left-1.5 flex items-center gap-1">
      <span className="flex h-5 items-center gap-1 rounded bg-background/85 px-1.5 text-[10px] text-muted-foreground shadow" title={ORIGIN[stack.origin].text}><Origin className="size-3" /></span>
      {stack.versions > 1 ? <span className="flex h-5 items-center rounded bg-primary px-1.5 text-[10px] font-medium text-primary-foreground shadow" title={`${stack.versions} versions`}>{stack.versions}</span> : null}
      {stack.improved > 0 ? <span className="flex h-5 items-center gap-1 rounded bg-amber-500 px-1.5 text-[10px] font-medium text-white shadow" title={plural(stack.improved, 'improved version')}><Sparkles className="size-3" />{stack.improved}</span> : null}
      {stack.failed > 0 ? <span className="flex h-5 items-center gap-1 rounded bg-destructive px-1.5 text-[10px] font-medium text-white shadow" title={`${stack.failed} failed`}><TriangleAlert className="size-3" />{stack.failed}</span> : null}
    </span>
    {selected ? <span className="pointer-events-none absolute right-1.5 bottom-[calc(var(--tile-bar)+0.375rem)] flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow" style={{ '--tile-bar': `${TILE_BAR}px` } as CSSProperties} aria-hidden><Check className="size-3.5" /></span> : null}
    <span className="tile-reveal absolute top-1.5 right-1.5 flex gap-1">
      <button type="button" aria-label={`Open ${stack.name}`} title="Open (double-click, Enter)" onClick={() => onActivate(stack.id, 'open')}
        className="flex size-6 items-center justify-center rounded-md bg-background/90 text-secondary-foreground shadow outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring"><Maximize2 className="size-3.5" /></button>
      <button type="button" aria-label={`Delete ${stack.name}`} title="Delete (Del) · undo for a few seconds" onClick={() => onDelete(stack.id)}
        className="flex size-6 items-center justify-center rounded-md bg-background/90 text-destructive shadow outline-none hover:bg-destructive/10 focus-visible:ring-2 focus-visible:ring-ring"><Trash2 className="size-3.5" /></button>
    </span>
    <div className="flex shrink-0 items-center gap-1.5 border-t border-border/70 px-2 text-[12px] leading-none" style={{ height: TILE_BAR }}>
      <TileTitle text={stack.name} />
    </div>
  </div>
})
