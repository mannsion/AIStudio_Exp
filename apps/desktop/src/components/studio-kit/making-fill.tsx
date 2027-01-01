import { Hourglass } from 'lucide-react'
import { memo } from 'react'
import { ProgressRing } from '~/components/ui/progress'
import { cn } from '~/lib/utils'

/**
 * What a picture card shows in its space while the picture is being made: a slow light sweeping across (so it reads as alive, not
 * empty), a ring with the percent done (spinning while there is no measure yet) and what it is doing; queued, an hourglass and
 * "Queued". It fills its parent (absolute), so the card keeps its final size from the start.
 */
export const MakingFill = memo(function MakingFill({ state, fraction, stage, compact = false, className }: {
  state: 'queued' | 'running'
  /** share done, 0–1; null while there is no measure */
  fraction: number | null
  /** what the run is doing ("Sampling", "Encoding prompt"…) */
  stage?: string | null
  /** a small card: the ring only */
  compact?: boolean
  className?: string
}) {
  const queued = state === 'queued'
  const percent = fraction === null ? null : Math.round(Math.min(1, Math.max(0, fraction)) * 100)
  return <div aria-live="polite" className={cn('making-fill absolute inset-0 flex flex-col items-center justify-center gap-1.5 overflow-hidden', queued && 'making-fill-queued', className)}>
    {queued
      ? <>
          <Hourglass className={cn('text-muted-foreground motion-safe:animate-pulse', compact ? 'size-4' : 'size-5')} aria-hidden />
          {compact ? null : <span className="text-[12px] font-medium text-muted-foreground">Queued</span>}
        </>
      : <>
          <ProgressRing fraction={fraction} size={compact ? 28 : 44} label={stage || 'Making'} textSize={compact ? 9 : 11}>{percent === null ? null : `${percent}%`}</ProgressRing>
          {compact ? null : <span className="max-w-[90%] truncate text-[12px] font-medium text-foreground/80">{stage || 'Making'}</span>}
        </>}
    {queued ? null : <span className="absolute inset-x-0 bottom-0 h-1 bg-foreground/10"><span className="block h-full bg-primary transition-[width] duration-500 ease-out" style={{ width: `${percent ?? 0}%` }} /></span>}
  </div>
})
