import { LoaderCircle, Square } from 'lucide-react'
import { Button } from '~/components/ui/button'
import type { ImageJob } from '~/lib/image-runs/types'
import { cn, formatBytes } from '~/lib/utils'
import { useNow } from '~/lib/hooks/use-now'
import { duration } from '~/lib/format'
import { Progress } from '~/components/ui/progress'

const KIND_LABEL = { generate: 'Generating', edit: 'Editing', trace: 'Tracing', compose: 'Forging', features: 'Finding features' } as const

/** A run's progress in words: what a first run fetches or converts by size ("1.5 GB of 9.4 GB"), else its sampling step. */
export function progressText(progress: NonNullable<ImageJob['progress']>): string {
  return progress.unit === 'bytes' ? `${formatBytes(progress.value)} of ${formatBytes(progress.max)}` : `step ${progress.value} of ${progress.max}`
}

/** Splits a run's stage text into a short heading and an optional detail line for compact progress cards. */
export function runStageDisplay(kind: ImageJob['kind'], stage: string): { heading: string; detail: string | null } {
  const trimmed = stage.trim()
  const lower = trimmed.toLowerCase()
  if (lower.startsWith('downloading ')) return { heading: 'Downloading models', detail: trimmed.slice('Downloading '.length).trim() || null }
  if (lower.startsWith('converting ')) return { heading: 'Converting model', detail: trimmed.slice('Converting '.length).trim() || null }
  if (lower.startsWith(KIND_LABEL[kind].toLowerCase())) return { heading: trimmed, detail: null }
  return { heading: KIND_LABEL[kind], detail: trimmed || null }
}

/**
 * Live state of an image run (hero or scratchpad): stage, progress, elapsed time and a stop button. Inside a gallery
 * tile (`tile`), it renders frameless and pins the bar/footer to the bottom so nothing overflows or clips.
 */
export function RunProgress({ job, onCancel, cancelling, compact = false, tile = false, className }: {
  job: ImageJob
  onCancel?: () => void
  cancelling?: boolean
  compact?: boolean
  tile?: boolean
  className?: string
}) {
  const now = useNow(job.running)
  const elapsed = (job.finishedAt ?? now) - job.startedAt
  const fraction = job.progress && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : null
  const percent = fraction !== null && job.progress?.unit === 'bytes' ? `${Math.round(fraction * 100)}%` : null
  const { heading, detail } = runStageDisplay(job.kind, job.stage)
  const metrics = job.progress ? `${progressText(job.progress)}${percent ? ` (${percent})` : ''}` : tile ? 'Starting…' : ''

  if (tile) {
    return (
      <div role="status" aria-live="polite" className={cn('flex size-full min-h-0 min-w-0 flex-col justify-between gap-2 overflow-hidden text-foreground', className)}>
        <div className="flex shrink-0 items-center gap-1.5">
          <LoaderCircle className="size-3.5 shrink-0 animate-spin text-primary" />
          <span className="min-w-0 flex-1 truncate text-[12px] font-medium text-foreground" title={heading}>{heading}</span>
          {onCancel
            ? <Button size="icon-sm" variant="ghost" aria-label="Stop this run" disabled={cancelling} onClick={onCancel} className="size-6 shrink-0 text-muted-foreground hover:bg-primary/10 hover:text-primary"><Square className="size-3 fill-current" /></Button>
            : null}
        </div>
        {detail
          ? <div className="min-h-0 flex-1 overflow-hidden">
              <p title={detail} className="line-clamp-3 break-words text-[11px] leading-snug text-muted-foreground">{detail}</p>
            </div>
          : null}
        <div className="shrink-0 space-y-1.5">
          <Progress fraction={fraction} size="sm" label={heading} />
          <p className="flex items-center justify-between gap-1.5 font-mono text-[10px] leading-none text-muted-foreground tabular-nums">
            <span className="min-w-0 truncate">{metrics}</span>
            <span className="shrink-0">{duration(elapsed)}</span>
          </p>
        </div>
      </div>
    )
  }

  return (
    <div role="status" aria-live="polite" className={cn('min-w-0 overflow-hidden rounded-lg border border-primary/25 bg-primary/5 text-primary', compact ? 'p-2.5' : 'p-3.5', className)}>
      <div className="flex min-w-0 items-center gap-2">
        <LoaderCircle className="size-3.5 shrink-0 animate-spin" />
        <span className="min-w-0 flex-1 truncate text-small font-medium" title={heading}>{heading}</span>
        {onCancel
          ? <Button size="icon-sm" variant="ghost" aria-label="Stop this run" disabled={cancelling} onClick={onCancel} className="-my-1 shrink-0 text-primary hover:bg-primary/10"><Square className="size-3 fill-current" /></Button>
          : null}
      </div>
      {detail ? <p title={detail} className="mt-1 line-clamp-2 break-words text-[11px] leading-snug text-foreground/80">{detail}</p> : null}
      <Progress fraction={fraction} size="sm" label={heading} className="mt-2" />
      <p className="mt-1.5 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums opacity-80">
        <span className="min-w-0 truncate">{metrics}</span>
        <span className="shrink-0">{duration(elapsed)}</span>
      </p>
    </div>
  )
}
