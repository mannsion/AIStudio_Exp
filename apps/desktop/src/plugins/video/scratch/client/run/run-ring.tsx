import { useEffect, useMemo, useRef, useState } from 'react'
import { ProgressRing, type ProgressTone } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import type { ImageJob } from '~/lib/image-runs/types'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { estimateTake } from '../../domain/eta'

/** A run's pulse: how long since the engine last said anything, against the policy's two limits. */
export type Beat = { state: 'ok' | 'slow' | 'stalled' | 'waiting'; silentMs: number; pulse: number }

/**
 * The heartbeat of a run: a counter that goes up on every real update of the job (its stage, phase or progress changed), and how
 * long it has been silent. `warnMs` turns it amber, `stallMs` red; a queued job waits legitimately and never alarms.
 */
export function useHeartbeat(job: ImageJob | undefined, active: boolean): Beat {
  const policies = usePolicies().video.scratch.heartbeat
  const last = useRef(Date.now())
  const [pulse, setPulse] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  const signature = job ? `${job.phase}|${job.stage}|${job.progress?.value ?? ''}|${job.progress?.max ?? ''}` : 'none'
  useEffect(() => { last.current = Date.now(); setNow(last.current); setPulse((count) => count + 1) }, [signature])
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [active])
  const silentMs = Math.max(0, now - last.current)
  const waiting = !job || job.phase === 'queued' || job.phase === 'uploading'
  const state = waiting ? 'waiting' : silentMs >= policies.stallMs ? 'stalled' : silentMs >= policies.warnMs ? 'slow' : 'ok'
  return { state, silentMs, pulse }
}

/** Seconds a take should run, from the session's finished takes (null when none matches). */
export function useTakeEta(take: ScratchTake | undefined, takes: readonly ScratchTake[]): number | null {
  return useMemo(() => take ? estimateTake(takes, { mode: take.tuning.mode, task: take.clip.task, width: take.clip.width, height: take.clip.height, frames: take.frames, steps: take.recipe?.steps ?? take.tuning.steps }) : null, [take, takes])
}

const SIZES = { lg: 132, md: 64, sm: 30 } as const
const TONES: Record<Beat['state'], ProgressTone> = { ok: 'good', slow: 'warn', stalled: 'bad', waiting: 'primary' }
const DOTS = { ok: 'bg-emerald-400', slow: 'bg-amber-400', stalled: 'bg-red-500', waiting: 'bg-sky-400' } as const

/** The share of a run that is done (0–1), or null while it has no measure. */
export function runShare(job: ImageJob | undefined): number | null {
  const progress = job?.progress
  return progress && progress.max > 0 ? Math.min(1, progress.value / progress.max) : null
}

/** What a run is doing, in words: the job's stage, or what waiting looks like before there is one. */
export function runWords(job: ImageJob | undefined, state: ScratchTake['state'] | 'media'): string {
  if (job?.stage) return job.stage
  if (state === 'queued') return 'Waiting in the queue'
  return 'Starting'
}

/**
 * A run you can watch: a ring that fills with the share done (and turns while there is no measure), the stage in words, the step
 * count, time elapsed and left, a row of cells for the steps, and the heartbeat dot that pulses on every update and goes amber and
 * red when the engine goes quiet. Sizes: `lg` on the stage, `md` on a card, `sm` on a bin tile.
 */
export function RunRing({ job, startedAt, etaSeconds, words, size = 'md', className, label, scratch }: {
  job: ImageJob | undefined
  /** When the work was queued or started, for the elapsed time. */
  startedAt: number
  etaSeconds?: number | null
  words?: string
  size?: keyof typeof SIZES
  className?: string
  /** A short name above the words ("Take 3"). */
  label?: string
  scratch?: string
}) {
  const beat = useHeartbeat(job, true)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(id)
  }, [])
  const share = runShare(job)
  const pixels = SIZES[size]
  const elapsed = Math.max(0, now - (job?.startedAt || startedAt))
  const progress = job?.progress
  const steps = progress && progress.unit !== 'bytes' && progress.max > 1 && progress.max <= 80 ? progress : null
  // the time left: from the steps done once there are a few, else from this session's past takes
  const remaining = progress && progress.unit !== 'bytes' && progress.value >= 3 && progress.max > progress.value
    ? elapsed * (progress.max - progress.value) / progress.value
    : etaSeconds ? Math.max(0, etaSeconds * 1000 - elapsed) : null
  const late = etaSeconds && !progress && elapsed > etaSeconds * 1000 * 1.25
  const text = words ?? runWords(job, 'running')

  return <div data-scratch={scratch} role="status" aria-label={`${label ? `${label}: ` : ''}${text}`} className={cn('flex min-w-0 items-center gap-3', size === 'lg' && 'flex-col gap-2 text-center', className)}>
    <div className="relative shrink-0" style={{ width: pixels, height: pixels }}>
      <ProgressRing fraction={share} size={pixels} tone={TONES[beat.state]} textSize={size === 'lg' ? 18 : 12} label={text}>
        {size === 'sm' ? null
          : steps ? <span className="leading-tight font-semibold">{steps.value}<span className="text-muted-foreground">/{steps.max}</span>{size === 'lg' ? <span className="block text-[10px] font-normal text-muted-foreground">steps</span> : null}</span>
            : share !== null ? `${Math.round(share * 100)}%`
              : <span className="text-[10px] font-normal text-muted-foreground">{beat.state === 'waiting' ? 'waiting' : 'working'}</span>}
      </ProgressRing>
      <span className="absolute -top-0.5 -right-0.5 grid size-2.5 place-items-center" title={beat.state === 'stalled' ? 'No news from the engine' : 'Heartbeat'}>
        <span key={beat.pulse} className={cn('absolute inline-flex size-full rounded-full opacity-75 animate-[ping_900ms_cubic-bezier(0,0,0.2,1)_1]', DOTS[beat.state])} />
        <span className={cn('relative inline-flex size-2 rounded-full', DOTS[beat.state])} />
      </span>
    </div>
    {size !== 'sm'
      ? <div className={cn('min-w-0 space-y-1', size === 'lg' ? 'w-full max-w-md' : 'flex-1')}>
        {label ? <div className="truncate text-[10px] font-semibold tracking-wide text-muted-foreground uppercase">{label}</div> : null}
        <div className={cn('truncate font-medium', size === 'lg' ? 'text-ui' : 'text-small')}>{text}</div>
        {size === 'lg' && steps
          ? <div className="flex gap-px" aria-hidden>
            {Array.from({ length: steps.max }, (_, i) => <span key={i} className={cn('h-1.5 min-w-px flex-1 rounded-[1px] transition-colors', i < steps.value ? 'bg-primary' : i === steps.value ? 'animate-pulse bg-primary/60' : 'bg-muted')} />)}
          </div>
          : null}
        <div className="flex flex-wrap items-center gap-x-2 text-[10px] text-muted-foreground tabular-nums" style={size === 'lg' ? { justifyContent: 'center' } : undefined}>
          <span>{duration(elapsed)} elapsed</span>
          {remaining !== null ? <span>~{duration(remaining)} left</span> : late ? <span className="text-amber-500">longer than usual</span> : null}
        </div>
        {beat.state === 'slow' ? <div className="text-[10px] text-amber-500">No news for {duration(beat.silentMs)}: still working?</div> : null}
        {beat.state === 'stalled' ? <div className="text-[10px] font-medium text-red-500">No news for {duration(beat.silentMs)}. Check the engine.</div> : null}
      </div>
      : null}
  </div>
}
