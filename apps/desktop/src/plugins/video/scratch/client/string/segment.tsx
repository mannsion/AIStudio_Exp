import { memo } from 'react'
import { Progress } from '~/components/ui/progress'
import { cn } from '~/lib/utils'
import { revealRow } from '../rows/selection'
import { R } from '../rows/targets'
import { runShare } from '../run/run-ring'
import { useScratchJob } from '../state/scratch-context'
import { type Segment, type StringTake, takeSrc } from './model'

/** The lane's height: a segment's frames are this tall. */
export const LANE = 44
/** A segment at least this wide shows its take as a filmstrip; a narrower one is a block in its state's colour. */
const FILMSTRIP_MIN = 40
/** Below this a segment is a sliver (a long string fitted to the width): a flat colour, no hatch, joint or live sweep. */
const SLIVER = 8
/** The most frames one segment draws (a wider one stretches them). */
const TILES_MAX = 48
const HATCH = 'bg-[repeating-linear-gradient(135deg,transparent_0_4px,rgba(127,127,127,0.24)_4px_8px)]'

const BLOCK: Record<Segment['state'], string> = {
  ready: 'bg-emerald-600/55 dark:bg-emerald-500/40',
  running: cn(HATCH, 'bg-sky-500/10'),
  failed: cn(HATCH, 'bg-red-500/30'),
  empty: cn(HATCH, 'bg-muted/70'),
}
const FLAT: Record<Segment['state'], string> = {
  ready: 'bg-emerald-600/55 dark:bg-emerald-500/40',
  running: 'bg-sky-500/55',
  failed: 'bg-red-500/60',
  empty: 'bg-muted-foreground/20',
}
const NUMBER: Record<Segment['state'], string> = {
  ready: 'text-white/90',
  running: 'text-sky-700 dark:text-sky-300',
  failed: 'text-red-700 dark:text-red-300',
  empty: 'text-muted-foreground',
}

/** The chosen take as a strip of frames: its poster over and over, its last frame at the end when there is room for both. */
const Filmstrip = memo(function Filmstrip({ sessionId, take, width }: { sessionId: string; take: StringTake; width: number }) {
  const tile = Math.max(12, Math.round(LANE * take.aspect))
  const count = Math.min(TILES_MAX, Math.ceil(width / tile))
  const size = Math.max(tile, width / count)
  const poster = takeSrc(sessionId, take, 'poster')
  const last = take.last && width >= tile * 2 ? takeSrc(sessionId, take, 'last') : null
  return <span aria-hidden className="absolute inset-0 flex">
    {Array.from({ length: count }, (_, index) => <img key={index} src={poster} alt="" loading="lazy" decoding="async" draggable={false} className="h-full shrink-0 object-cover" style={{ width: size }} />)}
    {last ? <img src={last} alt="" loading="lazy" decoding="async" draggable={false} className="absolute inset-y-0 right-0 h-full border-l border-black/60 object-cover" style={{ width: tile }} /> : null}
  </span>
})

/** A take on its way: the share done fills the segment with a sweep running over it, or a bar along its foot over a chosen take. */
const RunFill = memo(function RunFill({ takeId, bar }: { takeId: string; bar: boolean }) {
  const share = runShare(useScratchJob(takeId))
  const width = `${(share ?? 0) * 100}%`
  if (bar) {
    return <Progress fraction={share ?? 0} size="xs" label="Render progress" className="absolute inset-x-0 bottom-0 rounded-none bg-black/55" />
  }
  return <span aria-hidden className="absolute inset-0 overflow-hidden">
    <span className="absolute inset-y-0 left-0 bg-sky-500/35 transition-[width] duration-500 ease-out" style={{ width }} />
    <span className="absolute inset-y-0 left-0 w-1/2 bg-gradient-to-r from-transparent via-sky-300/35 to-transparent motion-safe:animate-[indeterminate-progress_1.8s_ease-in-out_infinite]" />
  </span>
})

/**
 * One row of the string on the lane, `width` px wide at `left`: its chosen take's frames, or its state (not rendered, rendering,
 * failed) with its number. Its left edge is the joint with the row above: dark where it continues it (they share the frames the
 * string drops), amber when it continues a take that row no longer uses, a gap at a plain cut. A click shows the row in the rows
 * view; a double-click plays the string from it.
 */
export const SegmentView = memo(function SegmentView({ segment, left, width, first, sessionId, onPlay }: {
  segment: Segment
  left: number
  width: number
  first: boolean
  sessionId: string
  onPlay: (seconds: number) => void
}) {
  const { take, state, run } = segment
  const strip = take !== null && take.poster && width >= FILMSTRIP_MIN
  const sliver = width < SLIVER
  const numbered = width >= String(segment.number).length * 6 + 8
  return <button type="button" tabIndex={-1} data-segment data-bit-free data-scratch={R.segment(segment.rowId)} aria-label={segment.label}
    onClick={() => revealRow(segment.rowId)} onDoubleClick={() => onPlay(segment.start)}
    className={cn('absolute inset-y-0 cursor-default overflow-hidden outline-none', strip ? 'bg-black' : sliver ? FLAT[state] : BLOCK[state])} style={{ left, width }}>
    {strip && take ? <Filmstrip sessionId={sessionId} take={take} width={width} /> : null}
    {run && !sliver ? <RunFill takeId={run} bar={take !== null} /> : null}
    {numbered
      ? strip
        ? <span className="absolute bottom-0.5 left-1 rounded-sm bg-black/65 px-1 text-[9px] leading-3 font-medium text-white tabular-nums">{segment.number}</span>
        : <span className={cn('absolute inset-0 grid place-items-center text-[10px] font-medium tabular-nums', NUMBER[state])}>{segment.number}</span>
      : null}
    {first || sliver ? null : <span aria-hidden className={cn('absolute inset-y-0 left-0 w-px', segment.stale ? 'bg-amber-400' : segment.continued ? 'bg-black/80' : 'bg-background')} />}
  </button>
})
