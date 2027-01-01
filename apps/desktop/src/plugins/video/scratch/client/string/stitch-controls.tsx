import { Combine, Download, Play, TriangleAlert, X } from 'lucide-react'
import { memo } from 'react'
import { Button } from '~/components/ui/button'
import { ProgressRing } from '~/components/ui/progress'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import { scratchCalls } from '../calls'
import { R } from '../rows/targets'
import { runShare } from '../run/run-ring'
import { useScratchActions, useScratchJob, useScratchSelect } from '../state/scratch-context'
import { useOpenTakeViewer } from '../takes/take-viewer'
import { mediaSrc } from './model'
import { useStitch } from './use-stitch'

const ICON = 'grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50'

/** What keeps the string from stitching, short enough for a tooltip. */
const problemsText = (problems: readonly string[]) => problems.length > 6 ? `${problems.slice(0, 6).join(' ')} …and ${problems.length - 6} more.` : problems.join(' ')

/** A stitch on its way: its ring, "Stitching 42%" and the stop. Only this redraws with its progress. */
const StitchRun = memo(function StitchRun({ mediaId, onStop }: { mediaId: string; onStop: (mediaId: string) => void }) {
  const job = useScratchJob(mediaId)
  const share = runShare(job)
  return <span role="status" title={job?.stage || 'Stitching the string'} className="flex h-7 shrink-0 items-center gap-1.5 rounded-md bg-muted/70 pr-0.5 pl-2 text-small">
    <ProgressRing fraction={share} size="xs" label="Stitch progress" />
    <span className="whitespace-nowrap tabular-nums">{share === null ? 'Stitching…' : `Stitching ${Math.round(share * 100)}%`}</span>
    <button type="button" aria-label="Stop the stitch" title="Stop the stitch" onClick={() => onStop(mediaId)} className="grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground">
      <X className="size-3.5" />
    </button>
  </span>
})

/**
 * The toolbar's stitch group, 28 px tall: "Stitch N clips" (what keeps the string from stitching on its tooltip while it
 * cannot), the stitch's progress with a stop while one runs, and once a stitched video exists ▶ (it opens large in the take
 * viewer, with its sound, seek and frame steps) and ⤓ (download), with an amber dot when it was made of takes the rows no
 * longer use. The timeline's ▶ still plays it in the string's player when it holds the takes the rows use now.
 */
export const StitchControls = memo(function StitchControls() {
  const { sessionId, run } = useScratchActions()
  const openTake = useOpenTakeViewer()
  const stitch = useStitch()
  const test = useScratchSelect((data) => data.session.kind === 'test')
  const ready = stitch.ready
  const blocked = stitch.problems.length > 0
  const fresh = ready?.fresh ?? false
  const count = plural(stitch.rows, 'clip')

  const start = () => { void run(() => scratchCalls.stitch(sessionId)) }
  // the server stops work by its owner: the stitched video being made
  const stop = (mediaId: string) => { void run(() => scratchCalls.cancelTake(sessionId, mediaId)) }
  const play = () => { if (ready) openTake({ kind: 'stitch', sessionId, mediaId: ready.id }) }

  return <div data-scratch={R.stitch} className="flex h-7 shrink-0 items-center gap-0.5">
    {stitch.running
      ? <StitchRun mediaId={stitch.running} onStop={stop} />
      : <span title={blocked ? problemsText(stitch.problems) : fresh ? 'The stitched video already has these takes: stitch again anyway' : test ? 'Join every video\'s active output, in the list\'s order, into one video with its sound' : `Join every row's chosen take into one video with its sound`} className="flex">
        <Button size="sm" variant={fresh ? 'outline' : 'default'} disabled={blocked} onClick={start}><Combine className="size-3.5" />Stitch {count}</Button>
      </span>}
    {stitch.failed && !stitch.running
      ? <span role="img" aria-label="The last stitch failed" title={`The last stitch failed: ${stitch.failed}`} className="grid size-7 shrink-0 place-items-center text-destructive"><TriangleAlert className="size-3.5" /></span>
      : null}
    {ready
      ? <>
        <button type="button" data-bit-free onClick={play} aria-label="Play the stitched video large"
          title={fresh ? 'Play the stitched video large' : test ? 'Play the stitched video large (made of outputs that are no longer the active ones: stitch again for the current ones)' : 'Play the stitched video large (made of takes the rows no longer use: stitch again for the current ones)'} className={cn(ICON, 'relative')}>
          <Play className="size-3.5" />
          {fresh ? null : <span aria-hidden className="absolute top-1 right-1 size-1.5 rounded-full bg-amber-500" />}
        </button>
        <a data-bit-free href={mediaSrc(sessionId, ready.id, { download: true })} download aria-label="Download the stitched video" title="Download the stitched video" className={ICON}>
          <Download className="size-3.5" />
        </a>
      </>
      : null}
  </div>
})
