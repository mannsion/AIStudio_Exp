/*
 * A shot's take at a watchable size, the first thing a shot block shows: the chosen take's poster (it plays muted while the
 * pointer is over it), the live preview frame with the real percent while a take renders, else the first frame, else a quiet
 * "No take yet". Pictures keep their shape (letterboxed). A click opens Shot focus.
 */
import { LoaderCircle, Play } from 'lucide-react'
import { memo, useState } from 'react'
import { cn } from '~/lib/utils'
import type { ScriptsItem } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { useOpenItem } from '../kit/item-viewer'
import { itemFileUrl, itemSrc, jobPercent, makingTake } from '../kit/media'
import { useJob, usePreview, useScripts } from '../state/hooks'

const NO_TAKES: readonly ScriptsItem[] = []

export const TakeTile = memo(function TakeTile({ derived, onOpen, className }: { derived: DerivedShot; onOpen: () => void; className?: string }) {
  const { sessionId, index } = useScripts()
  const [hover, setHover] = useState(false)
  const openItem = useOpenItem()
  const { shot } = derived
  const making = makingTake(index.takesByShot.get(shot.id) ?? NO_TAKES, shot.id)
  const job = useJob(making?.id)
  const preview = usePreview(making?.id)
  const chosen = shot.chosenTake ? index.byId.get(shot.chosenTake) : undefined
  const take = chosen?.state === 'ready' ? chosen : null
  const first: ScriptsItem | null = derived.first?.item ? index.byId.get(derived.first.item) ?? null : null
  const percent = jobPercent(job)
  const queued = job ? job.phase === 'queued' : making?.state === 'queued'
  const poster = making ? preview?.url ?? itemSrc(sessionId, take ?? first) : itemSrc(sessionId, take) ?? itemSrc(sessionId, first)
  return (
    <button
      type="button"
      aria-label={`Open shot ${derived.number}`}
      title="Double-click to view large"
      onClick={(event) => { event.stopPropagation(); onOpen() }}
      onDoubleClick={(event) => { event.stopPropagation(); const id = take?.id ?? first?.id; if (id) openItem(id, [id]) }}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      className={cn('relative block aspect-video w-full cursor-pointer overflow-hidden rounded-md bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-ring/50', className)}
    >
      {poster ? <img src={poster} alt="" draggable={false} className="absolute inset-0 size-full object-contain" /> : null}
      {take && hover && !making ? <video src={itemFileUrl(sessionId, take)} muted loop autoPlay playsInline className="absolute inset-0 size-full object-contain bg-black" /> : null}
      {!poster && !making ? <span className="absolute inset-0 flex items-center justify-center text-small text-muted-foreground">No take yet</span> : null}
      {take && !making && !hover
        ? <span className="absolute right-1.5 bottom-1.5 flex size-6 items-center justify-center rounded-full bg-background/80 text-foreground shadow-xs"><Play className="size-3 fill-current" aria-hidden /></span>
        : null}
      {making
        ? <>
          <span className="absolute top-1.5 left-1.5 flex items-center gap-1 rounded bg-background/80 px-1.5 py-0.5 text-[11px] tabular-nums">
            <LoaderCircle className={cn('size-3', !queued && 'animate-spin')} aria-hidden />
            {queued ? 'Waiting' : percent !== null ? `${percent}%` : 'Rendering'}
          </span>
          <span className="absolute inset-x-0 bottom-0 h-1 bg-background/60">
            <span className="block h-full bg-blue-500 transition-[width]" style={{ width: `${percent ?? 0}%` }} />
          </span>
        </>
        : null}
    </button>
  )
})
