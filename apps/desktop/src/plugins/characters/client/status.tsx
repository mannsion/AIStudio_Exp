import { memo } from 'react'
import { cn } from '~/lib/utils'
import { STAGE_LABELS, STAGES, type RunStatus, type StageBadge, type StageId } from '../contracts/types'
import { BADGE_LABELS, RUN_STATUS_LABELS } from '../domain/view'

/** The one look of a stage's or a run's state: a dot (empty is a ring), working pulses. */
const DOT: Record<StageBadge, string> = {
  empty: 'border border-muted-foreground/50 bg-transparent',
  queued: 'border border-sky-500 bg-sky-500/30',
  running: 'bg-sky-500 animate-pulse',
  done: 'bg-emerald-500',
  stale: 'bg-amber-500',
  failed: 'bg-destructive',
}

export const RUN_DOT: Record<RunStatus, StageBadge> = { queued: 'queued', running: 'running', done: 'done', failed: 'failed', cancelled: 'empty' }

export const StatusDot = memo(function StatusDot({ state, title, className }: { state: StageBadge; title?: string; className?: string }) {
  return <span role="img" aria-label={title ?? BADGE_LABELS[state]} title={title ?? BADGE_LABELS[state]}
    className={cn('inline-block size-2 shrink-0 rounded-full', DOT[state], className)} />
})

export function RunStatusDot({ status }: { status: RunStatus }) {
  return <StatusDot state={RUN_DOT[status]} title={RUN_STATUS_LABELS[status]} />
}

/** The ten stages as a strip of dots, in order, each titled with its stage and state. */
export const StageStrip = memo(function StageStrip({ stages, className }: { stages: Record<StageId, StageBadge>; className?: string }) {
  return <span className={cn('inline-flex items-center gap-1', className)}>
    {STAGES.map((stage) => <StatusDot key={stage} state={stages[stage]} title={`${STAGE_LABELS[stage]}: ${BADGE_LABELS[stages[stage]].toLowerCase()}`} />)}
  </span>
})

export const STATE_TEXT: Record<StageBadge, string> = {
  empty: 'text-muted-foreground', queued: 'text-sky-600 dark:text-sky-400', running: 'text-sky-600 dark:text-sky-400',
  done: 'text-emerald-700 dark:text-emerald-400', stale: 'text-amber-700 dark:text-amber-400', failed: 'text-destructive',
}
