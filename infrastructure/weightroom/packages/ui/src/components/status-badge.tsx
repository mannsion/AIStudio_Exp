import { CircleAlert, CircleCheck, CircleSlash, Clock, LoaderCircle, Pause } from 'lucide-react'
import type { ModelStatus } from '../../../core/src/status.ts'
import type { Job } from '../../../core/src/types.ts'
import { jobPhase, statusLabel } from '../lib/status.ts'
import { cn } from '../lib/utils.ts'
import { Badge, type BadgeProps } from '../primitives/badge.tsx'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

type Tone = { variant: BadgeProps['variant']; className?: string }

/** Badge looks shared by model statuses and job states (outline/muted get a solid fill so they read on images). */
const TONE = {
  installed: { variant: 'default' },
  queued: { variant: 'outline', className: 'bg-background' },
  downloading: { variant: 'secondary' },
  paused: { variant: 'muted' },
  failed: { variant: 'destructive' },
  done: { variant: 'muted' },
  // stopped on purpose: quiet and struck through, never mistaken for waiting (queued) or broken (failed)
  cancelled: { variant: 'muted', className: 'text-muted-foreground line-through decoration-muted-foreground/60' },
} satisfies Record<string, Tone>

const ICON = { installed: CircleCheck, queued: Clock, downloading: LoaderCircle, paused: Pause, failed: CircleAlert }

export type ModelStatusBadgeProps = { status: ModelStatus; className?: string }

/** Where a model stands, on a card: nothing while it is merely available. */
export function ModelStatusBadge({ status, className }: ModelStatusBadgeProps) {
  if (status.state === 'available') return null
  const tone: Tone = TONE[status.state]
  const Icon = ICON[status.state]
  return (
    <SimpleTooltip label={status.state === 'failed' ? status.job.error : undefined}>
      <Badge variant={tone.variant} className={cn(tone.className, className)}>
        <Icon className={cn(status.state === 'downloading' && 'animate-spin')} />
        {statusLabel(status)}
      </Badge>
    </SimpleTooltip>
  )
}

const JOB_TONE: Record<Job['state'], Tone> = {
  queued: TONE.queued, running: TONE.downloading, paused: TONE.paused, done: TONE.done, failed: TONE.failed, cancelled: TONE.cancelled,
}

const JOB_ICON: Record<Job['state'], typeof Clock> = {
  queued: Clock, running: LoaderCircle, paused: Pause, done: CircleCheck, failed: CircleAlert, cancelled: CircleSlash,
}

/** A job's state (its stage while running), in the same words, colors and icons as the model badges. */
export function JobStateBadge({ job, className }: { job: Job; className?: string }) {
  const tone = JOB_TONE[job.state]
  const Icon = JOB_ICON[job.state]
  return <Badge variant={tone.variant} className={cn(tone.className, className)}><Icon className={cn(job.state === 'running' && 'animate-spin')} />{jobPhase(job)}</Badge>
}
