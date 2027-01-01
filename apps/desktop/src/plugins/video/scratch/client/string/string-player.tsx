import { LoaderCircle, Volume2, VolumeX, X } from 'lucide-react'
import { memo, type MouseEvent, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import { plural } from '~/lib/format'
import type { MediaItem } from '~/plugins/video/scratch/contracts/types'
import { useScratchActions, useScratchSelect } from '../state/scratch-context'
import { createPlayerEngine, IDLE, type PlayClip, type PlayerEngine, type PlayerStatus } from './engine'
import { mediaSrc, segmentAt, type StringModel, takeSrc, useStringModel } from './model'
import { stringPlay, usePlay } from './play'
import { stitchStateOf } from './use-stitch'

type Plan = { clips: PlayClip[]; rowAt: (seconds: number) => string | null; total: number; mapped: boolean }
const NOWHERE = () => null

/**
 * What the player plays: the stitched video whole (its rows follow the time only when it holds the takes the rows use now), or
 * every row's chosen take at its place in the string, a continuation from past the frames it repeats.
 */
function planOf(sessionId: string, model: StringModel, stitchId: string | null, stitched: MediaItem | null, fresh: boolean): Plan {
  const rowAt = (seconds: number) => model.segments[segmentAt(model, seconds)]?.rowId ?? null
  if (stitchId !== null) {
    if (!stitched || stitched.state !== 'ready') return { clips: [], rowAt: NOWHERE, total: 0, mapped: false }
    const seconds = stitched.file?.seconds ?? model.total
    const clip: PlayClip = { rowId: null, src: mediaSrc(sessionId, stitched.id), poster: mediaSrc(sessionId, stitched.id, { thumb: true }), start: 0, length: seconds, trim: 0, whole: true }
    return { clips: [clip], rowAt: fresh ? rowAt : NOWHERE, total: seconds, mapped: fresh }
  }
  const clips = model.segments.flatMap((segment): PlayClip[] => segment.take
    ? [{
      rowId: segment.rowId, src: takeSrc(sessionId, segment.take, 'clip'), poster: segment.take.poster ? takeSrc(sessionId, segment.take, 'poster') : undefined,
      start: segment.start, length: segment.length, trim: segment.trim, whole: false,
    }]
    : [])
  return { clips, rowAt, total: model.total, mapped: true }
}

const toggle = () => {
  const state = stringPlay.get()
  if (state.playing) stringPlay.pause()
  else stringPlay.resume()
}

/** The open player: a slim bar (the row on screen, sound, close) over the picture, two videos taking turns under it. */
const PlayerWindow = memo(function PlayerWindow() {
  const { sessionId } = useScratchActions()
  const model = useStringModel()
  const source = usePlay((state) => state.source)
  const playing = usePlay((state) => state.playing)
  const muted = usePlay((state) => state.muted)
  const rowId = usePlay((state) => state.rowId)
  const stitchId = source.kind === 'stitch' ? source.mediaId : null
  const stitched = useScratchSelect((data) => stitchId === null ? null : data.media.get(stitchId) ?? null)
  const fresh = useScratchSelect((data) => {
    const ready = stitchId === null ? null : stitchStateOf(data).ready
    return ready !== null && ready.id === stitchId && ready.fresh
  })
  const first = useRef<HTMLVideoElement>(null)
  const second = useRef<HTMLVideoElement>(null)
  const engine = useRef<PlayerEngine | null>(null)
  const [status, setStatus] = useState<PlayerStatus>(IDLE)
  const plan = useMemo(() => planOf(sessionId, model, stitchId, stitched, fresh), [sessionId, model, stitchId, stitched, fresh])

  // React says what to play; the engine plays it and reports the time and the row itself
  useLayoutEffect(() => {
    if (!first.current || !second.current) return
    const made = createPlayerEngine(first.current, second.current, setStatus)
    engine.current = made
    return () => {
      made.dispose()
      engine.current = null
    }
  }, [])
  useLayoutEffect(() => {
    engine.current?.load(plan.clips, plan.rowAt, plan.total)
    stringPlay.setMapped(plan.mapped)
  }, [plan])
  useLayoutEffect(() => { engine.current?.setPlaying(playing) }, [playing])
  useLayoutEffect(() => { engine.current?.setMuted(muted) }, [muted])
  // a closed player leaves the playhead on the string
  useLayoutEffect(() => () => stringPlay.setMapped(true), [])

  const rows = model.segments.length
  const number = rowId === null ? 0 : (model.index.get(rowId) ?? -1) + 1
  const gap = status.gap === null ? 0 : (model.index.get(status.gap) ?? -1) + 1
  const label = !plan.mapped ? 'Stitched video · older takes' : number ? `Row ${number} / ${rows}` : plural(rows, 'row')
  const message = !plan.clips.length
    ? stitchId === null ? 'No row has a chosen take yet.' : 'The stitched video is not ready.'
    : status.failed ? 'This clip could not be played.' : gap ? `Row ${gap} has no take yet.` : null

  const fullscreen = (event: MouseEvent<HTMLDivElement>) => { void event.currentTarget.requestFullscreen?.().catch(() => undefined) }

  return <section aria-label="String player" onKeyDown={(event) => { if (event.key === 'Escape') { event.stopPropagation(); stringPlay.close() } }}
    className="absolute right-0 bottom-0 w-[360px] overflow-hidden rounded-lg border border-border bg-black shadow-2xl">
    <header className="flex h-6 items-center gap-1 border-b border-border bg-popover pr-0.5 pl-2 text-[11px] text-popover-foreground">
      <span className="min-w-0 flex-1 truncate font-medium tabular-nums">{label}</span>
      {stitchId !== null ? <span className="shrink-0 text-[10px] text-muted-foreground">stitched</span> : null}
      <button type="button" data-bit-free onClick={() => stringPlay.setMuted(!muted)} aria-pressed={muted} aria-label={muted ? 'Sound on' : 'Sound off'} title={muted ? 'Sound on' : 'Sound off'}
        className="grid size-5 shrink-0 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground">
        {muted ? <VolumeX className="size-3.5" /> : <Volume2 className="size-3.5" />}
      </button>
      <button type="button" data-bit-free onClick={() => stringPlay.close()} aria-label="Close the player" title="Close (Escape)"
        className="grid size-5 shrink-0 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground">
        <X className="size-3.5" />
      </button>
    </header>
    <div data-bit-free onClick={toggle} onDoubleClick={fullscreen} className="relative aspect-video cursor-pointer bg-black" title="Click to play or pause, double-click for full screen">
      <video ref={first} playsInline preload="auto" className="absolute inset-0 size-full object-contain" />
      <video ref={second} playsInline preload="auto" className="absolute inset-0 size-full object-contain" />
      {message ? <p className="absolute inset-0 z-10 grid place-items-center bg-black/75 p-4 text-center text-small text-white/85">{message}</p> : null}
      {status.buffering && !message ? <LoaderCircle aria-label="Loading" className="absolute top-1/2 left-1/2 z-10 size-6 -translate-x-1/2 -translate-y-1/2 animate-spin text-white/80" /> : null}
    </div>
  </section>
})

/**
 * The string's floating player, docked above the timeline's right end (it renders into the dock the timeline gives; mounted
 * anywhere inside the Scratch page). Play-through plays the chosen takes back to back with their sound, cutting from one to the
 * next without a gap, or the stitched video when it holds those very takes. The timeline's ▶, its playhead and Space, and the
 * stitch controls' ▶ all drive it (play.ts).
 */
export const StringPlayer = memo(function StringPlayer() {
  const open = usePlay((state) => state.open)
  const dock = useSyncExternalStore(stringPlay.onDock, stringPlay.dock, () => null)
  if (!open) return null
  const player = <PlayerWindow />
  return dock ? createPortal(player, dock) : <div className="fixed right-4 bottom-24 z-30">{player}</div>
})
