import { Expand, Film, Pause, Play } from 'lucide-react'
import { memo, type ReactNode, useRef, useState } from 'react'
import { Progress } from '~/components/ui/progress'
import { clock } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { scratchTakeSrc } from '../api'
import { runShare, runWords } from '../run/run-ring'
import { TakeRun } from '../run/take-run'
import { useScratchActions, useScratchJob } from '../state/scratch-context'
import { inlinePlay, useInlinePlaying } from './inline-play'

/**
 * A finished take in a 16:9 box: its poster whole on black (any canvas fits). A click opens it large (`onOpen`, the take viewer);
 * ▶ in the corner on hover plays it right there with its sound instead (the video exists only while it plays; a click on it
 * pauses or goes on, Escape or the end stops it, and the corner then opens it large). `children` sit over it (badges, buttons).
 */
export const TakeThumb = memo(function TakeThumb({ take, playKey, onOpen: open, scratch, className, dim, length = true, playCorner = 'left', children }: {
  take: ScratchTake
  /** Which inline player this is (a row's chosen take, a take's tile): one plays at a time. */
  playKey: string
  /** Opens the take large; while it plays here, at the second it had reached (it goes on playing there, and stops here). */
  onOpen: (at?: number) => void
  scratch?: string
  className?: string
  /** Dimmed: a new take is rendering over it. */
  dim?: boolean
  /** Its length in the top left corner. */
  length?: boolean
  /** The corner of the play button. */
  playCorner?: 'left' | 'right'
  children?: ReactNode
}) {
  const { sessionId } = useScratchActions()
  const playing = useInlinePlaying(playKey)
  const video = useRef<HTMLVideoElement>(null)
  const [paused, setPaused] = useState(false)
  const version = take.timings.finishedAt ?? undefined
  const poster = take.files.poster ? scratchTakeSrc(sessionId, take.id, 'poster', { version }) : undefined
  const name = takeName(take)
  // opening it large stops it here: one video plays in one place, carried on from where it was
  const onOpen = () => { const at = playing ? video.current?.currentTime : undefined; inlinePlay.stop(playKey); open(at) }
  const toggle = () => { const element = video.current; if (!element) return; if (element.paused) void element.play(); else element.pause() }
  const corner = playCorner === 'right' ? 'right-1' : 'left-1'
  // every control stays where it is whether it plays or not: open-large in the middle, play or pause in the corner
  return <div data-scratch={scratch} className={cn('group/thumb relative overflow-hidden rounded-sm bg-black', className)}>
    {poster
      ? <img src={poster} alt="" loading="lazy" draggable={false} className={cn('absolute inset-0 size-full object-contain', dim && 'opacity-50')} />
      : <span className="absolute inset-0 grid place-items-center text-white/40"><Film className="size-5" /></span>}
    {playing
      ? <video ref={video} src={scratchTakeSrc(sessionId, take.id, 'clip', { version })} poster={poster} autoPlay playsInline preload="auto" aria-label={`${name} playing`}
        onEnded={() => inlinePlay.stop(playKey)} onPlay={() => setPaused(false)} onPause={() => setPaused(true)}
        className="absolute inset-0 size-full bg-black object-contain" />
      : null}
    <button type="button" data-bit-free aria-label={`Open ${name} large`} title={`${name}: open it large`} onClick={onOpen}
      className="absolute inset-0 grid cursor-zoom-in place-items-center text-white outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
      {dim ? null : <span className="grid size-8 place-items-center rounded-full bg-black/55 opacity-0 transition-opacity group-hover/thumb:opacity-100"><Expand className="size-3.5" /></span>}
    </button>
    <button type="button" data-bit-free aria-label={playing && !paused ? `Pause ${name}` : `Play ${name} here`} title={playing && !paused ? 'Pause' : `Play ${name} here (Esc stops)`}
      onClick={() => { if (playing) toggle(); else { setPaused(false); inlinePlay.start(playKey) } }}
      className={cn('absolute bottom-1 z-10 grid size-6 place-items-center rounded-full bg-black/65 text-white opacity-0 outline-none transition-opacity group-hover/thumb:opacity-100 hover:bg-black/85 focus-visible:opacity-100', corner)}>
      {playing && !paused ? <Pause className="size-3 fill-current" /> : <Play className="ml-px size-3 fill-current" />}
    </button>
    {length && take.seconds ? <span className="pointer-events-none absolute top-1 left-1 rounded-sm bg-black/60 px-1 text-[10px] leading-3.5 text-white tabular-nums">{clock(take.seconds)}</span> : null}
    {children}
  </div>
})

/**
 * A take on its way, over its box: the run's ring with its heartbeat and a hairline of the share done; `detail` (a row's take box)
 * adds the take and its step count ("Take 4 · step 12/25") and what the engine is doing, else one small line at the foot.
 */
export const RunOverlay = memo(function RunOverlay({ take, detail = false }: { take: ScratchTake; detail?: boolean }) {
  const job = useScratchJob(take.id)
  const share = runShare(job)
  const progress = job?.progress
  const steps = progress && progress.unit !== 'bytes' && progress.max > 1 ? `${progress.value}/${progress.max}` : null
  const stage = runWords(job, take.state)
  const words = take.state === 'queued' ? 'queued' : steps ?? stage
  return <div title={job?.stage || (take.state === 'queued' ? 'Waiting in the queue' : 'Starting')} className="pointer-events-none absolute inset-0 bg-black/45 text-white">
    {detail
      ? <div className="absolute inset-0 flex flex-col items-center justify-center gap-1 px-3 text-center">
        <TakeRun take={take} size="sm" />
        <span className="mt-0.5 text-[11px] leading-4 font-medium tabular-nums">{takeName(take)} · {take.state === 'queued' ? 'queued' : steps ? `step ${steps}` : 'starting'}</span>
        <span className="max-w-full truncate text-[10px] leading-3.5 text-white/75">{stage}</span>
      </div>
      : <>
        <div className="absolute inset-0 grid place-items-center"><TakeRun take={take} size="sm" /></div>
        <span className="absolute inset-x-1 bottom-1 truncate text-[10px] leading-3 tabular-nums">{takeName(take)} · {words}</span>
      </>}
    {share !== null
      ? <Progress fraction={share} size="xs" label="Render progress" className="absolute inset-x-0 bottom-0 rounded-none" />
      : null}
  </div>
})
