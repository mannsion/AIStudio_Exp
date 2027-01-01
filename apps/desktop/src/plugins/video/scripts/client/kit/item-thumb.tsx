import { ImageOff, TriangleAlert } from 'lucide-react'
import { memo } from 'react'
import { MakingFill } from '~/components/studio-kit/making-fill'
import { cn } from '~/lib/utils'
import type { ScriptsItem } from '../../contracts/types'
import { useJob, usePreview, useScripts } from '../state/hooks'
import { useOpenItem } from './item-viewer'
import { itemSrc } from './media'

/**
 * A picture of an item in a box of a fixed shape (16:9 unless `className` says another), the whole picture shown letterboxed so
 * nothing is cropped. While the item is being made the box fills with the run's real percent (a take shows its latest preview
 * frame behind it); a failed item shows why; no item shows an empty box. Only this part redraws as the run moves.
 */
export const ItemThumb = memo(function ItemThumb({ item, thumb = true, className, onOpen, open }: {
  item: ScriptsItem | null
  /** the small copy of a picture (default); false: the full file */
  thumb?: boolean
  className?: string
  onOpen?: () => void
  /** with no `onOpen`: a click opens the item large in the viewer */
  open?: boolean
}) {
  const { sessionId } = useScripts()
  const openItem = useOpenItem()
  const job = useJob(item?.id)
  const preview = usePreview(item?.id)
  const making = Boolean(job?.running) || item?.state === 'queued' || item?.state === 'running'
  const src = preview?.url ?? itemSrc(sessionId, item, thumb)
  const fraction = job?.progress && job.progress.unit !== 'bytes' && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : null
  const queued = job ? job.phase === 'queued' : item?.state === 'queued'
  const failed = item?.state === 'failed'
  const frame = cn('relative block aspect-video w-full overflow-hidden rounded-md bg-muted/40', className)
  const content = <>
    {src ? <img src={src} alt={item?.label ?? ''} draggable={false} className="absolute inset-0 size-full object-contain" /> : null}
    {making ? <MakingFill state={queued ? 'queued' : 'running'} fraction={fraction} stage={job?.stage} compact className={src ? 'bg-background/60' : undefined} /> : null}
    {failed
      ? <span className="absolute inset-0 flex flex-col items-center justify-center gap-1 px-2 text-center text-[10px] text-destructive" title={item?.error ?? undefined}>
        <TriangleAlert className="size-3.5" aria-hidden />Failed
      </span>
      : null}
    {!item || (!src && !making && !failed) ? <span className="absolute inset-0 flex items-center justify-center text-muted-foreground/50"><ImageOff className="size-4" aria-hidden /></span> : null}
  </>
  const click = onOpen ?? (open && item ? () => openItem(item.id) : undefined)
  return click
    ? <button type="button" onClick={click} aria-label={item ? `Open ${item.label}` : 'Open'} className={cn(frame, 'cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-ring/50')}>{content}</button>
    : <span className={frame}>{content}</span>
})
