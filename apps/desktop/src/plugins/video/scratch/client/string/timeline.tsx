import { Pause, Play } from 'lucide-react'
import { AutoToggle, useAutoDriver } from './auto'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { plural } from '~/lib/format'
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react'
import { R } from '../rows/targets'
import { type ScratchData, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { clockText, stringOf, useStringModel } from './model'
import { type PlaySource, stringPlay, TAKES, usePlay } from './play'
import { LANE } from './segment'
import { TimeView } from './time-view'
import { GUTTER, Track } from './track'
import { stitchStateOf } from './use-stitch'

/** What ▶ plays: the stitched video when it holds the very takes the rows use now, else the chosen takes back to back. */
function preferredSource(data: ScratchData): PlaySource | null {
  const { ready } = stitchStateOf(data)
  const playable = stringOf(data).playable > 0
  if (ready && (ready.fresh || !playable)) return { kind: 'stitch', mediaId: ready.id }
  return playable ? TAKES : null
}

const selectCanPlay = (data: ScratchData) => stringOf(data).playable > 0 || stitchStateOf(data).ready !== null

/** Where Space is typed. */
const EDITABLE = 'input, textarea, select, [contenteditable=""], [contenteditable="true"], [role="textbox"]'
/** Focused controls elsewhere on the page that keep Space for themselves (the timeline's and the player's own play instead). */
const KEEPS_SPACE = 'button, a[href], summary, [role="button"], [role="slider"], [role="tab"], [role="switch"], [role="checkbox"], [role="radio"], [role="menuitem"], [role="option"], [role="combobox"], [role="listbox"]'

/** The timeline gives the player its dock: a point above its right end the player floats up from. */
const dockRef = (element: HTMLDivElement | null) => element ? stringPlay.attachDock(element) : undefined

/** The playhead's time, written straight into the page as it moves (nothing re-renders for it). */
const TimeNow = memo(function TimeNow({ tenths }: { tenths: boolean }) {
  const ref = useRef<HTMLSpanElement>(null)
  useLayoutEffect(() => {
    let shown = ''
    const write = (seconds: number) => {
      const text = clockText(seconds, { tenths })
      if (text === shown || !ref.current) return
      shown = text
      ref.current.textContent = text
    }
    write(stringPlay.time())
    return stringPlay.onTime(write)
  }, [tenths])
  return <span ref={ref} className="text-foreground" />
})

/** The left end: play and pause, the playhead's time over the string's length, the rows, and Fit while zoomed. */
const Transport = memo(function Transport({ total, rows, canPlay, view, onToggle }: { total: number; rows: number; canPlay: boolean; view: TimeView; onToggle: () => void }) {
  const playing = usePlay((state) => state.open && state.playing)
  const fit = useSyncExternalStore(view.subscribe, () => view.fit, () => true)
  // a long string drops the tenths (and a little size) to stay on one line
  const hours = total >= 3600
  return <div className="flex w-[120px] shrink-0 flex-col border-r border-border/70">
    <div className="flex items-center gap-1.5 pl-1.5" style={{ height: GUTTER + LANE, paddingTop: GUTTER }}>
      <button type="button" data-bit-free onClick={onToggle} disabled={!canPlay} aria-label={playing ? 'Pause the string' : 'Play the string'}
        title={canPlay ? (playing ? 'Pause (Space)' : 'Play the string (Space): the chosen takes back to back, or the stitched video when it is up to date') : 'No row has a chosen take yet'}
        className="grid size-6 shrink-0 place-items-center rounded-full bg-primary text-primary-foreground shadow-xs outline-none hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-ring/60 disabled:opacity-40">
        {playing ? <Pause className="size-3 fill-current" /> : <Play className="size-3 translate-x-px fill-current" />}
      </button>
      <span className={hours ? 'text-[10px] whitespace-nowrap tabular-nums' : 'text-[11px] whitespace-nowrap tabular-nums'}>
        <TimeNow tenths={!hours} />
        <span className="text-muted-foreground"> / {clockText(total, { round: true, tenths: total < 600 })}</span>
      </span>
    </div>
    <div className="flex min-h-0 flex-1 items-center gap-1 pr-1 pl-2 text-[10px] text-muted-foreground">
      <AutoToggle />
      <span className="min-w-0 flex-1 truncate tabular-nums">{plural(rows, 'row')}</span>
      {fit ? null : <button type="button" data-bit-free onClick={() => view.fitAll()} title="Show the whole string (or double-click the zoom bar)" className="rounded px-1 leading-4 hover:bg-accent hover:text-foreground">Fit</button>}
    </div>
  </div>
})

/**
 * The string timeline at the foot of the Scratch page, 72 px and never more: play and the time at the left, then every row of
 * the string as a segment as long as its clip (`Track`). It owns the string's playback for the page: Space plays and pauses
 * while the page is in front (never from a field, nor from a focused control elsewhere on the page), the floating player docks
 * above its right end, a hidden page stops playing and leaving the page closes the player.
 */
export const StringTimeline = memo(function StringTimeline() {
  const { sessionId, read } = useScratchActions()
  // Auto keeps Bit adding and rendering rows while its switch (beside play) is on
  useAutoDriver()
  const model = useStringModel()
  const canPlay = useScratchSelect(selectCanPlay)
  const section = useRef<HTMLElement>(null)
  const [view] = useState(() => new TimeView(sessionId))

  // the player belongs to this page: another session starts over, leaving the page stops it
  useEffect(() => {
    stringPlay.attach(sessionId)
    return () => stringPlay.close()
  }, [sessionId])

  const toggle = useCallback(() => {
    const state = stringPlay.get()
    if (state.open) {
      if (state.playing) stringPlay.pause()
      else stringPlay.resume()
      return
    }
    const source = preferredSource(read())
    if (source) stringPlay.start(source)
  }, [read])

  /** A double-clicked row: the string plays from its start. */
  const playFrom = useCallback((seconds: number) => {
    const source = preferredSource(read())
    if (source) stringPlay.start(source, seconds)
  }, [read])

  /** A seek on the ruler opens the player on the string (paused) to show the frame. */
  const scrubbed = useCallback(() => {
    const state = stringPlay.get()
    if (state.open && state.mapped) return
    const source = preferredSource(read())
    if (source) stringPlay.show(source)
  }, [read])

  // Space plays and pauses while this page is in front and nothing focused takes Space itself
  useHotkeys({
    Space: (event) => {
      if (event.repeat) return
      const element = section.current
      // a page behind another tab stays mounted, hidden
      if (!element || element.getClientRects().length === 0) return
      const target = event.target instanceof Element ? event.target : null
      const own = target !== null && element.contains(target)
      if (target?.closest(EDITABLE) || (!own && target?.closest(KEEPS_SPACE)) || document.querySelector('[role="dialog"]')) return
      const focus = document.activeElement
      if (focus && focus !== document.body && !element.parentElement?.contains(focus)) return
      event.preventDefault()
      toggle()
    },
  }, { target: 'window' })

  // a page hidden behind another tab stops playing
  useEffect(() => {
    const element = section.current
    if (!element || typeof IntersectionObserver !== 'function') return
    const observer = new IntersectionObserver(([entry]) => { if (entry && !entry.isIntersecting && stringPlay.get().playing) stringPlay.pause() })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return <section ref={section} data-scratch={R.timeline} aria-label="String timeline" className="relative flex h-[72px] shrink-0 border-t border-border bg-background">
    <Transport total={model.total} rows={model.segments.length} canPlay={canPlay} view={view} onToggle={toggle} />
    {model.segments.length
      ? <Track model={model} view={view} sessionId={sessionId} onPlay={playFrom} onScrub={scrubbed} />
      : <p className="flex min-w-0 flex-1 items-center px-3 text-small text-muted-foreground">The string has no rows yet.</p>}
    <div ref={dockRef} className="absolute right-2 bottom-[calc(100%+8px)] z-30" />
  </section>
})
