import { memo } from 'react'
import { cn } from '~/lib/utils'
import type { shotStatus } from '../../domain/derive'

/** A shot's status as the derivation answers it (domain/derive.ts `shotStatus`). */
export type ShotStatus = ReturnType<typeof shotStatus>

export const STATUS_LABEL: Record<ShotStatus, string> = {
  blocked: 'Needs drawings',
  ready: 'Ready',
  rendering: 'Rendering',
  chosen: 'Take chosen',
  stale: 'Out of date',
}

const DOT: Record<ShotStatus, string> = {
  blocked: 'bg-muted-foreground/40 ring-1 ring-destructive',
  ready: 'bg-slate-400',
  rendering: 'bg-blue-500 motion-safe:animate-pulse',
  chosen: 'bg-emerald-500',
  stale: 'bg-amber-500',
}

const PILL: Record<ShotStatus, string> = {
  blocked: 'bg-muted text-muted-foreground',
  ready: 'bg-slate-500/15 text-slate-700 dark:text-slate-300',
  rendering: 'bg-blue-500/15 text-blue-700 dark:text-blue-300',
  chosen: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  stale: 'bg-amber-500/15 text-amber-700 dark:text-amber-300',
}

/** The status in words, with the real percent while it renders. */
export const statusLabel = (status: ShotStatus, percent?: number | null) =>
  status === 'rendering' && percent != null ? `${STATUS_LABEL[status]} ${percent}%` : STATUS_LABEL[status]

/** The stale mark: an amber stripe over the dot. */
const STRIPES = { backgroundImage: 'repeating-linear-gradient(45deg, rgb(245 158 11) 0 2px, rgb(120 53 15 / 0.55) 2px 4px)' }

/** One small dot for a shot's status (grey with a red ring: blocked; slate: ready; blue: rendering; emerald: chosen; striped amber: stale). */
export const StatusDot = memo(function StatusDot({ status, percent, className }: { status: ShotStatus; percent?: number | null; className?: string }) {
  const label = statusLabel(status, percent)
  return <span role="img" aria-label={label} title={label} className={cn('inline-block size-2 shrink-0 rounded-full', DOT[status], className)}
    style={status === 'stale' ? STRIPES : undefined} />
})

/** The status as a small labelled pill. */
export const StatusPill = memo(function StatusPill({ status, percent, className }: { status: ShotStatus; percent?: number | null; className?: string }) {
  return <span className={cn('inline-flex h-5 shrink-0 items-center gap-1.5 rounded-full px-2 text-[11px] font-medium whitespace-nowrap', PILL[status], className)}>
    <StatusDot status={status} className="size-1.5" />
    {statusLabel(status, percent)}
  </span>
})

/** The small amber mark of a shot whose chosen take was made for older words, pictures or settings. */
export const ChangedMark = memo(function ChangedMark({ className }: { className?: string }) {
  return <span role="img" aria-label="Changed since the take" title="Changed since the take" className={cn('inline-block size-1.5 shrink-0 rounded-full bg-amber-500 ring-2 ring-amber-500/30', className)} />
})
