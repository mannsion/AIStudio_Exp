/**
 * The one progress drawing. Replaces every hand-made bar and ring (a `h-1 overflow-hidden rounded-full bg-muted` box with a
 * width style inside, the SVG circles):
 *
 *   <Progress fraction={job.progress ? job.progress.value / job.progress.max : null} size="sm" />   // null = indeterminate
 *   <Progress fraction={0.4} size="xs" tone="warn" label="Downloading" />
 *   <ProgressRing fraction={share} size="sm" />                       // a small ring, turning while fraction is null
 *   <ProgressRing fraction={share} size="md">{pct}%</ProgressRing>   // children sit in the middle
 *   <ProgressRing fraction={share} size={36} tone="good" textSize={11}>{pct}</ProgressRing>   // `size` may be pixels; `textSize` is the centre text, px
 * Tones: primary, muted, warn, bad, good, foreground.
 *
 * Moves with CSS only (a width / dash-offset transition, a keyframe for the indeterminate state): no timers, no state.
 * Size the box with `className` (width, margins); the height comes from `size`.
 */
import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

export type ProgressSize = 'xs' | 'sm' | 'md'
export type ProgressTone = 'primary' | 'muted' | 'warn' | 'bad' | 'good' | 'foreground'

const BAR_HEIGHT: Record<ProgressSize, string> = { xs: 'h-0.5', sm: 'h-1', md: 'h-2' }
const FILL: Record<ProgressTone, string> = { primary: 'bg-primary', muted: 'bg-muted-foreground/60', warn: 'bg-amber-500', bad: 'bg-destructive', good: 'bg-emerald-500', foreground: 'bg-foreground' }
const TRACK: Record<ProgressTone, string> = { primary: 'bg-primary/15', muted: 'bg-muted', warn: 'bg-amber-500/15', bad: 'bg-destructive/15', good: 'bg-emerald-500/15', foreground: 'bg-foreground/15' }
const STROKE: Record<ProgressTone, string> = { primary: 'text-primary', muted: 'text-muted-foreground', warn: 'text-amber-500', bad: 'text-destructive', good: 'text-emerald-500', foreground: 'text-foreground' }

function clamp(fraction: number) { return Math.min(1, Math.max(0, Number.isFinite(fraction) ? fraction : 0)) }

export function Progress({ fraction, size, tone = 'primary', label, className }: {
  /** Share done, 0 to 1; null when there is no measure (a sliding bar). */
  fraction: number | null
  size: ProgressSize
  tone?: ProgressTone
  /** The accessible name ("Downloading Qwen-Image"). */
  label?: string
  className?: string
}) {
  const share = fraction === null ? null : clamp(fraction)
  return <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={share === null ? undefined : Math.round(share * 100)}
    className={cn('w-full overflow-hidden rounded-full', BAR_HEIGHT[size], TRACK[tone], className)}>
    {share === null
      ? <div className={cn('h-full w-1/3 animate-[indeterminate-progress_1.4s_ease-in-out_infinite] rounded-full motion-reduce:animate-none', FILL[tone])} />
      : <div className={cn('h-full rounded-full transition-[width] duration-500 ease-out', FILL[tone])} style={{ width: `${share === 0 ? 0 : Math.max(2, share * 100)}%` }} />}
  </div>
}

const RING_PIXELS: Record<ProgressSize, number> = { xs: 14, sm: 24, md: 48 }
const RING_STROKE: Record<ProgressSize, number> = { xs: 3.5, sm: 3.5, md: 5 }
const RADIUS = 10
const CIRCUMFERENCE = 2 * Math.PI * RADIUS

/** A ring that fills with `fraction` (turning while it is null); `children` sit in its middle (`md` is the size for text). */
export function ProgressRing({ fraction, size, tone = 'primary', label, textSize, className, children }: {
  fraction: number | null
  /** A named size, or the ring's side in pixels. */
  size: ProgressSize | number
  tone?: ProgressTone
  label?: string
  /** The centre text's size, px (default 10). */
  textSize?: number
  className?: string
  children?: ReactNode
}) {
  const share = fraction === null ? null : clamp(fraction)
  const pixels = typeof size === 'number' ? size : RING_PIXELS[size]
  const stroke = typeof size === 'number' ? (size < 32 ? 3.5 : 5) : RING_STROKE[size]
  return <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={share === null ? undefined : Math.round(share * 100)}
    className={cn('relative inline-grid shrink-0 place-items-center', className)} style={{ width: pixels, height: pixels }}>
    <svg viewBox="0 0 24 24" aria-hidden className={cn('absolute inset-0 size-full -rotate-90', STROKE[tone], share === null && 'animate-spin motion-reduce:animate-none')}>
      <circle cx="12" cy="12" r={RADIUS} fill="none" strokeWidth={stroke} className="stroke-muted-foreground/25" />
      <circle cx="12" cy="12" r={RADIUS} fill="none" strokeWidth={stroke} stroke="currentColor" strokeLinecap="round" strokeDasharray={CIRCUMFERENCE}
        strokeDashoffset={CIRCUMFERENCE * (1 - (share ?? 0.25))} className="transition-[stroke-dashoffset] duration-500 ease-out" />
    </svg>
    {children ? <span className="relative text-center text-[10px] leading-none font-semibold tabular-nums" style={textSize ? { fontSize: textSize } : undefined}>{children}</span> : null}
  </div>
}
