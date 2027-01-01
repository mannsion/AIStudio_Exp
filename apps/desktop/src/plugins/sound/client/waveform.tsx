import { memo, useCallback, useState, type MouseEvent } from 'react'
import { cn } from '~/lib/utils'
import type { SoundDialogueCue } from '../contracts/types'
import { formatAudioTime } from './audio-player'

/**
 * Interactive SVG waveform bar visualization for 128-bin normalized peaks (`[0..1]`).
 * Supports click-to-seek, played-progress highlight, hover hairline + timestamp tooltip,
 * and optional dialogue speaker cue ticks.
 */
export const Waveform = memo(function Waveform({
  peaks,
  duration = 0,
  progress = 0,
  active = false,
  height = 44,
  cues,
  onSeek,
  className,
}: {
  peaks: readonly number[]
  duration?: number
  /** 0..1 playback progress when this waveform's track is active. */
  progress?: number
  active?: boolean
  height?: number
  cues?: readonly SoundDialogueCue[]
  onSeek?: (fraction: number) => void
  className?: string
}) {
  const [hoverFrac, setHoverFrac] = useState<number | null>(null)
  const bars = peaks.length ? peaks : Array.from({ length: 64 }, () => 0.08)
  const clampedProgress = Math.max(0, Math.min(1, progress))

  const fractionOf = useCallback((event: MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return 0
    return Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width))
  }, [])

  const handleClick = useCallback((event: MouseEvent<HTMLDivElement>) => {
    if (!onSeek) return
    event.stopPropagation()
    onSeek(fractionOf(event))
  }, [fractionOf, onSeek])

  const handleMove = useCallback((event: MouseEvent<HTMLDivElement>) => {
    if (!onSeek) return
    setHoverFrac(fractionOf(event))
  }, [fractionOf, onSeek])

  const n = bars.length
  const barWidth = 100 / n
  const gap = barWidth * 0.28

  return (
    <div
      role={onSeek ? 'slider' : undefined}
      aria-label={onSeek ? 'Audio waveform' : undefined}
      aria-valuemin={onSeek ? 0 : undefined}
      aria-valuemax={onSeek ? 100 : undefined}
      aria-valuenow={onSeek ? Math.round(clampedProgress * 100) : undefined}
      onClick={handleClick}
      onMouseMove={handleMove}
      onMouseLeave={() => setHoverFrac(null)}
      style={{ height }}
      className={cn(
        'relative w-full select-none overflow-hidden rounded',
        onSeek && 'cursor-pointer',
        className,
      )}
    >
      <svg viewBox="0 0 100 40" preserveAspectRatio="none" className="block size-full">
        {bars.map((peak, index) => {
          const frac = (index + 0.5) / n
          const amp = Math.max(0.06, Math.min(1, peak))
          const barH = Math.max(2.5, amp * 36)
          const y = (40 - barH) / 2
          const played = active && frac <= clampedProgress
          const hovered = hoverFrac !== null && frac <= hoverFrac && !played
          return (
            <rect
              key={index}
              x={index * barWidth + gap / 2}
              y={y}
              width={Math.max(0.25, barWidth - gap)}
              height={barH}
              rx={0.3}
              className={cn(
                'transition-colors duration-75',
                played
                  ? 'fill-primary'
                  : hovered
                    ? 'fill-primary/45'
                    : active
                      ? 'fill-foreground/35'
                      : 'fill-muted-foreground/40',
              )}
            />
          )
        })}
        {cues && duration > 0 && cues.slice(1).map((cue) => {
          const x = Math.max(0, Math.min(100, (cue.startSec / duration) * 100))
          return <line key={cue.index} x1={x} y1={1} x2={x} y2={39} stroke="currentColor" strokeWidth={0.4} className="text-amber-500/70" />
        })}
      </svg>

      {active && clampedProgress > 0 && (
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-primary"
          style={{ left: `${clampedProgress * 100}%` }}
        />
      )}

      {hoverFrac !== null && (
        <>
          <div className="pointer-events-none absolute inset-y-0 w-px bg-foreground/40" style={{ left: `${hoverFrac * 100}%` }} />
          {duration > 0 && (
            <span
              className="pointer-events-none absolute top-0.5 -translate-x-1/2 rounded bg-popover/95 px-1 py-0.5 text-[10px] font-medium tabular-nums text-popover-foreground shadow"
              style={{ left: `${Math.max(8, Math.min(92, hoverFrac * 100))}%` }}
            >
              {formatAudioTime(duration * hoverFrac)}
            </span>
          )}
        </>
      )}
    </div>
  )
})
