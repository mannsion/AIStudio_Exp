import type { DragEvent } from 'react'
import { startPictureDrag } from '~/components/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { cn } from '~/lib/utils'

/**
 * A small square thumbnail for strips and pickers: the picture's shape is kept (it fits the square, nothing is cropped).
 * With `onOpen` it is a button; with `drag` it drags the pictures out (`startPictureDrag`). Size it with `className`
 * (default 56px).
 */
export function PictureThumb({ src, label, onOpen, drag, selected = false, className }: {
  src: string; label: string; onOpen?: () => void; drag?: DraggedPicture[] | null; selected?: boolean; className?: string
}) {
  const classes = cn('relative grid size-14 shrink-0 place-items-center overflow-hidden rounded border bg-muted/40', selected ? 'border-ring ring-1 ring-ring' : 'border-border', onOpen && 'cursor-pointer hover:border-ring', className)
  const image = <img src={src} alt={label} loading="lazy" draggable={false} className="max-h-full max-w-full object-contain" />
  const dragProps = drag?.length ? { draggable: true, onDragStart: (event: DragEvent) => startPictureDrag(event, drag) } : {}
  return onOpen
    ? <button type="button" title={label} aria-label={label} aria-pressed={selected} onClick={onOpen} className={classes} {...dragProps}>{image}</button>
    : <div title={label} className={classes} {...dragProps}>{image}</div>
}
