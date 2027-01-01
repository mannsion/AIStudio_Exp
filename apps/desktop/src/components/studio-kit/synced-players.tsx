import { LoaderCircle, Pause, Play, Repeat, StepBack, StepForward, Volume2, VolumeX } from 'lucide-react'
import {
  type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, memo, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore,
} from 'react'
import { clock } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { PlayerSource, SequencePlayerProps, SyncedPlayersProps } from './types'
import { decodeAudio } from './waveform'

/**
 * Players for several clips. `SyncedPlayers` plays one, two or four videos from one transport (play,
 * frame steps, J/K/L shuttle, scrubbing, mute) and keeps them together; `SequencePlayer` plays a list of cuts as one film, two
 * stacked videos alternating and crossfading, with sound tracks mixed in WebAudio. `useSyncedTransport` and `TransportBar` are
 * the same transport for the compare view's stacked videos. The players keep time outside React: the readouts, the scrub bar and
 * the picture are written to the page as frames pass, and React hears of play, pause, a shuttle speed or a failed clip only.
 * Their chrome is always dark (`dark`), as a viewer is in an editor, whatever the app's theme.
 */

const DEFAULT_FPS = 24
/** A seek lands a quarter frame into the frame it wants (a frame's exact start may still show the one before). */
const INTO = 0.25
/** `onFrame` goes out at most this often while playing (and at once for a seek, a step or a pause). */
const THROTTLE_MS = 80
/** A follower further than this (seconds) from the leader is moved back to it. */
const DRIFT = 0.06
const SPEEDS = [1, 2, 4, 8] as const

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))
/** The frame a time falls in. */
const frameOf = (seconds: number, fps: number) => Math.floor(seconds * fps + 1e-3)

// ---- The transport -------------------------------------------------------------------------------------------------------

/** Where a player is: the time, the frame it is on, the length in frames and in seconds, and its frames a second. Sent for every frame that passes. */
export type Tick = { seconds: number; frame: number; total: number; length: number; fps: number }
/** What React hears of: playing, the shuttle speed (negative runs backwards), looping. */
export type TransportState = { playing: boolean; rate: number; loop: boolean }

/** What the bar and the keys drive; a player implements it. `state` returns the same object until something changes. */
export interface Transport {
  subscribe: (listener: () => void) => () => void
  state: () => TransportState
  onTick: (listener: (tick: Tick) => void) => () => void
  last: () => Tick
  toggle(): void
  pause(): void
  step(frames: number): void
  seekFrame(frame: number): void
  /** A scrub begins (a playing clip waits) or ends (it plays on). */
  scrub(on: boolean): void
  shuttle?(direction: 1 | -1): void
  setLoop?(loop: boolean): void
  /** The sound's level, 0 to 1 (mute is apart from it). */
  getVolume?(): number
  setVolume?(volume: number): void
}

/** The listeners, the state React reads and the tick the page reads, shared by both players. */
abstract class Emitter {
  private readonly listeners = new Set<() => void>()
  private readonly tickers = new Set<(tick: Tick) => void>()
  private current: TransportState = { playing: false, rate: 0, loop: false }
  private latest: Tick = { seconds: 0, frame: 0, total: 0, length: 0, fps: DEFAULT_FPS }
  readonly subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }
  readonly state = () => this.current
  readonly onTick = (listener: (tick: Tick) => void) => {
    this.tickers.add(listener)
    return () => { this.tickers.delete(listener) }
  }
  readonly last = () => this.latest
  protected get rate() { return this.current.rate }
  protected get looping() { return this.current.loop }
  protected change(patch: Partial<TransportState>) {
    const next = { ...this.current, ...patch }
    if (next.playing === this.current.playing && next.rate === this.current.rate && next.loop === this.current.loop) return
    this.current = next
    for (const listener of this.listeners) listener()
  }
  protected publish(tick: Tick) {
    this.latest = tick
    for (const listener of this.tickers) listener(tick)
  }
}

/** Frames go out at most every THROTTLE_MS, the newest last, and at once when asked. */
class FrameReporter {
  private callback: ((frame: number) => void) | undefined
  private frame = 0
  private sent = -1
  private at = 0
  private timer: ReturnType<typeof setTimeout> | null = null
  to(callback: ((frame: number) => void) | undefined) { this.callback = callback }
  report(frame: number, now = false) {
    this.frame = frame
    if (!this.callback) return
    if (now) {
      this.flush()
      return
    }
    if (this.timer) return
    const wait = THROTTLE_MS - (performance.now() - this.at)
    if (wait <= 0) this.flush()
    else this.timer = setTimeout(() => this.flush(), wait)
  }
  flush() {
    if (this.timer) {
      clearTimeout(this.timer)
      this.timer = null
    }
    if (this.frame === this.sent) return
    this.sent = this.frame
    this.at = performance.now()
    this.callback?.(this.frame)
  }
  stop() {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }
}

/** The video-frame callbacks some browsers give a video element (they say which frame was really shown). */
type FrameClock = {
  requestVideoFrameCallback?: (callback: (now: number, metadata: { mediaTime: number }) => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}
const frameClock = (video: HTMLVideoElement) => video as unknown as FrameClock

/**
 * One transport for several videos: the longest leads, the others follow it (and are moved back when they drift), a seek puts
 * them all on the same frame, a clip shorter than the leader stays on its last frame. Backwards play seeks as it goes.
 */
export class SyncedEngine extends Emitter implements Transport {
  private videos: (HTMLVideoElement | null)[] = []
  private fps = DEFAULT_FPS
  private hint: number | null = null
  private time = 0
  private length = 0
  private total = 0
  private muted = false
  private audible = 0
  private level = 1
  private raf = 0
  private stamp = 0
  private corrected = 0
  private resumeAfterScrub = false
  private watching: HTMLVideoElement | null = null
  private watchHandle = 0
  private readonly reporter = new FrameReporter()
  private readonly cleanups = new Map<HTMLVideoElement, () => void>()

  /** The rate and the length the page gives (`PlayerSource.fps`, `frames`) and where frames are reported. */
  configure(options: { fps: number; frames: number | null; onFrame?: (frame: number) => void }) {
    const fps = options.fps > 0 ? options.fps : DEFAULT_FPS
    const changed = fps !== this.fps || options.frames !== this.hint
    this.fps = fps
    this.hint = options.frames
    this.reporter.to(options.onFrame)
    if (changed) this.measure()
  }

  setSound(muted: boolean, audible: number) {
    this.muted = muted
    this.audible = audible
    this.videos.forEach((video, index) => { if (video) video.muted = muted || index !== audible })
  }

  setLoop(loop: boolean) { this.change({ loop }) }

  getVolume() { return this.level }

  setVolume(volume: number) {
    this.level = clamp(volume, 0, 1)
    for (const video of this.videos) if (video) video.volume = this.level
  }

  /** The element for slot `index` (null when it goes). */
  bind(index: number, element: HTMLVideoElement | null) {
    const old = this.videos[index] ?? null
    if (old === element) return
    if (old) {
      this.cleanups.get(old)?.()
      this.cleanups.delete(old)
    }
    this.videos[index] = element
    if (element) {
      const loaded = () => {
        this.measure()
        this.place(element, this.time)
        // a longer clip may have taken the lead
        this.watch()
      }
      const ended = () => { if (this.rate > 0 && element === this.leader()) this.finish() }
      element.addEventListener('loadedmetadata', loaded)
      element.addEventListener('durationchange', loaded)
      element.addEventListener('ended', ended)
      this.cleanups.set(element, () => {
        element.removeEventListener('loadedmetadata', loaded)
        element.removeEventListener('durationchange', loaded)
        element.removeEventListener('ended', ended)
      })
      element.muted = this.muted || index !== this.audible
      element.volume = this.level
      this.place(element, this.time)
      if (this.rate > 0) {
        element.playbackRate = this.rate
        this.launch(element)
      }
    }
    this.measure()
    this.watch()
  }

  dispose() {
    this.halt()
    this.reporter.stop()
    this.change({ playing: false, rate: 0 })
  }

  toggle() {
    if (this.rate !== 0) this.pause()
    else this.start(1)
  }

  pause() {
    if (this.rate === 0) return
    this.halt()
    this.change({ playing: false, rate: 0 })
    this.emitTick()
    this.reporter.report(this.frameNow(), true)
  }

  /** J runs backwards and L forwards; each press in the same direction doubles the speed (1, 2, 4, 8). */
  shuttle(direction: 1 | -1) {
    const speed = this.rate === 0 || Math.sign(this.rate) !== direction ? 1 : SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(Math.abs(this.rate) as (typeof SPEEDS)[number]) + 1)]!
    this.start(direction * speed)
  }

  step(frames: number) {
    this.pause()
    this.seekFrame(this.frameNow() + frames)
  }

  seekFrame(frame: number) {
    this.seekTime((clamp(Math.round(frame), 0, Math.max(0, this.total - 1)) + INTO) / this.fps)
  }

  scrub(on: boolean) {
    if (on) {
      this.resumeAfterScrub = this.rate > 0
      if (this.resumeAfterScrub) this.pause()
    } else if (this.resumeAfterScrub) {
      this.resumeAfterScrub = false
      this.start(1)
    }
  }

  // ---- inside ----

  private leader(): HTMLVideoElement | null {
    let best: HTMLVideoElement | null = null
    let longest = -1
    for (const video of this.videos) {
      if (!video) continue
      const length = Number.isFinite(video.duration) ? video.duration : 0
      if (length > longest) {
        best = video
        longest = length
      }
    }
    return best
  }

  private frameNow() { return clamp(frameOf(this.time, this.fps), 0, Math.max(0, this.total - 1)) }

  private measure() {
    let seconds = 0
    for (const video of this.videos) if (video && Number.isFinite(video.duration)) seconds = Math.max(seconds, video.duration)
    this.length = seconds > 0 ? seconds : this.hint ? this.hint / this.fps : 0
    this.total = seconds > 0 ? Math.max(1, Math.round(seconds * this.fps)) : this.hint ?? 0
    this.emitTick()
  }

  private emitTick() {
    this.publish({ seconds: this.time, frame: this.frameNow(), total: this.total, length: this.length, fps: this.fps })
  }

  /** Puts a video at `seconds` (its last frame when it is shorter). */
  private place(video: HTMLVideoElement, seconds: number) {
    const limit = Number.isFinite(video.duration) && video.duration > 0 ? Math.max(0, video.duration - 0.5 / this.fps) : seconds
    const target = clamp(seconds, 0, limit)
    if (Math.abs(video.currentTime - target) > 1e-3) video.currentTime = target
  }

  private launch(video: HTMLVideoElement) {
    if (video.ended) return
    video.play().catch((error: unknown) => {
      // a browser that holds sound back until a click plays muted
      if (error instanceof DOMException && error.name === 'NotAllowedError' && !video.muted) {
        video.muted = true
        void video.play().catch(() => undefined)
      }
    })
  }

  private seekTime(seconds: number) {
    this.time = clamp(seconds, 0, Math.max(0, this.length))
    for (const video of this.videos) if (video) this.place(video, this.time)
    this.emitTick()
    // a scrub seeks many times a second: the frames go out throttled, the last one always
    this.reporter.report(this.frameNow())
  }

  private start(rate: number) {
    // from the start again once it was played to the end
    if (rate > 0 && this.length > 0 && this.time >= this.length - 0.5 / this.fps) this.time = 0
    this.change({ playing: true, rate })
    for (const video of this.videos) {
      if (!video) continue
      if (rate > 0) {
        this.place(video, this.time)
        video.playbackRate = rate
        this.launch(video)
      } else video.pause()
    }
    this.stamp = performance.now()
    cancelAnimationFrame(this.raf)
    this.raf = requestAnimationFrame(this.pump)
    // frame callbacks end when the direction turns: start them again for the new run
    this.unwatch()
    this.watch()
  }

  private halt() {
    cancelAnimationFrame(this.raf)
    this.raf = 0
    this.unwatch()
    for (const video of this.videos) video?.pause()
  }

  /** The end: it stops on its last frame (or starts over when looping). */
  private finish() {
    if (this.looping && this.rate > 0) {
      this.time = 0
      for (const video of this.videos) {
        if (!video) continue
        this.place(video, 0)
        this.launch(video)
      }
      return
    }
    this.halt()
    this.time = this.length
    this.change({ playing: false, rate: 0 })
    this.emitTick()
    this.reporter.report(this.frameNow(), true)
  }

  /** Reports the frames the leader really shows, where the browser says (else the animation frame loop reports them). */
  private watch() {
    const leader = this.leader()
    if (this.watching && this.watching !== leader) this.unwatch()
    if (!leader || this.rate <= 0 || this.watching === leader) return
    const hooks = frameClock(leader)
    if (typeof hooks.requestVideoFrameCallback !== 'function') return
    this.watching = leader
    const next = (_now: number, metadata: { mediaTime: number }) => {
      if (this.watching !== leader || this.rate <= 0) return
      this.reporter.report(clamp(Math.round(metadata.mediaTime * this.fps), 0, Math.max(0, this.total - 1)))
      this.watchHandle = hooks.requestVideoFrameCallback!(next)
    }
    this.watchHandle = hooks.requestVideoFrameCallback(next)
  }

  private unwatch() {
    const video = this.watching
    this.watching = null
    if (video) frameClock(video).cancelVideoFrameCallback?.(this.watchHandle)
  }

  private pump = () => {
    const now = performance.now()
    if (this.rate > 0) {
      const leader = this.leader()
      if (leader) {
        this.time = leader.currentTime
        if (leader.ended) {
          this.finish()
          // looping starts over and goes on
          if (this.rate > 0) this.raf = requestAnimationFrame(this.pump)
          return
        }
        if (now - this.corrected > 400) {
          this.corrected = now
          for (const video of this.videos) {
            if (!video || video === leader || video.ended || video.seeking || !Number.isFinite(video.duration)) continue
            const want = Math.min(this.time, video.duration)
            if (Math.abs(video.currentTime - want) > DRIFT && want < video.duration - 0.05) video.currentTime = want
          }
        }
      }
      if (!this.watching) this.reporter.report(this.frameNow())
    } else if (this.rate < 0) {
      this.time = Math.max(0, this.time + this.rate * ((now - this.stamp) / 1000))
      this.stamp = now
      for (const video of this.videos) if (video && !video.seeking) this.place(video, this.time)
      if (this.time <= 0) {
        this.pause()
        return
      }
      this.reporter.report(this.frameNow())
    } else return
    this.emitTick()
    this.raf = requestAnimationFrame(this.pump)
  }
}

/**
 * The transport for the videos of one view: the engine, a stable `ref` for each video (`video(index)`), and the sound choice (the
 * `muted` prop until the user presses mute; a new prop value wins again). The frame to seek to (`seek`) is followed when it changes.
 */
export function useSyncedTransport(options: { fps: number; frames: number | null; muted: boolean; audible: number; onFrame?: (frame: number) => void; seek?: number | null }) {
  const { fps, frames, muted: wantsMuted, audible, onFrame, seek } = options
  const [engine] = useState(() => new SyncedEngine())
  const [choice, setChoice] = useState({ prop: wantsMuted, value: wantsMuted })
  // a new `muted` prop replaces the user's choice (adjusted while rendering: no effect, no extra paint)
  if (choice.prop !== wantsMuted) setChoice({ prop: wantsMuted, value: wantsMuted })
  const muted = choice.prop === wantsMuted ? choice.value : wantsMuted
  const setMuted = useCallback((value: boolean) => setChoice((state) => ({ ...state, value })), [])

  useLayoutEffect(() => { engine.configure({ fps, frames, onFrame }) })
  useLayoutEffect(() => { engine.setSound(muted, audible) }, [engine, muted, audible])
  useEffect(() => {
    if (seek !== null && seek !== undefined) engine.seekFrame(seek)
  }, [engine, seek])
  useEffect(() => () => engine.dispose(), [engine])
  const refs = useRef<((element: HTMLVideoElement | null) => void)[]>([])
  const video = useCallback((index: number) => (refs.current[index] ??= (element: HTMLVideoElement | null) => engine.bind(index, element)), [engine])
  return { engine, video, muted, setMuted }
}

/** The keys of a transport; true when the key was one of them. */
export function transportKey(event: ReactKeyboardEvent<HTMLElement>, transport: Transport, toggleMute: () => void): boolean {
  if (event.altKey || event.ctrlKey || event.metaKey) return false
  const target = event.target instanceof Element ? event.target : null
  if (target?.closest('textarea, select, input:not([type="range"]), [contenteditable]')) return false
  // a focused button keeps its Space and Enter; the seek bar keeps the arrows, Home and End (they move it, and it seeks)
  if ((event.key === ' ' || event.key === 'Enter') && target?.closest('button, a')) return false
  if (target?.closest('input[type="range"]') && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return false
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key
  switch (key) {
    case ' ': transport.toggle(); return true
    case 'k': transport.pause(); return true
    case 'l':
      if (transport.shuttle) transport.shuttle(1)
      else if (!transport.state().playing) transport.toggle()
      return true
    case 'j': transport.shuttle?.(-1); return Boolean(transport.shuttle)
    case 'ArrowLeft': case ',': transport.step(event.shiftKey ? -10 : -1); return true
    case 'ArrowRight': case '.': transport.step(event.shiftKey ? 10 : 1); return true
    case 'Home': transport.pause(); transport.seekFrame(0); return true
    case 'End': transport.pause(); transport.seekFrame(Math.max(0, transport.last().total - 1)); return true
    case 'm': toggleMute(); return true
    default: return false
  }
}

const ICON = 'grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 aria-pressed:text-primary disabled:opacity-40'
/**
 * The invisible native slider over a drawn one: it takes the pointer and the keys. Its thumb is 12 px wide, so its values run from 6 px
 * in to 6 px from the end, where the drawn track (`TRACK`, inset as much) begins and ends; the drawn parts are its later siblings,
 * so they can show its focus (`peer-focus-visible`).
 */
const RANGE = 'peer absolute inset-0 z-10 size-full cursor-pointer appearance-none bg-transparent opacity-0 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:appearance-none'
const TRACK = 'pointer-events-none absolute top-1/2 right-1.5 left-1.5 h-[3px] -translate-y-1/2 overflow-hidden rounded-full bg-foreground/15'
/** Where the drawn thumb of a slider sits for a share (0 to 1) of its length. */
const along = (share: number) => `calc(6px + (100% - 12px) * ${clamp(share, 0, 1).toFixed(5)})`

/** A frame as a timecode: minutes, seconds and the frame within the second ("0:04:12"). */
function timecode(frame: number, fps: number): string {
  const rate = Math.max(1, Math.round(fps))
  const whole = Math.max(0, Math.floor(frame))
  return `${clock(Math.floor(whole / rate))}:${String(whole % rate).padStart(2, '0')}`
}

const write = (element: HTMLElement | null, text: string) => { if (element && element.textContent !== text) element.textContent = text }

/** The sound's level as a small slider beside the mute button, written straight to the page as it moves. */
function VolumeSlider({ transport, muted }: { transport: Transport; muted: boolean }) {
  const fill = useRef<HTMLSpanElement>(null)
  const initial = Math.round((transport.getVolume?.() ?? 1) * 100)
  return <div className="group/volume relative hidden h-7 w-16 shrink-0 @sm/transport:block" title="Volume">
    <input type="range" aria-label="Volume" min={0} max={100} step={1} defaultValue={initial}
      onChange={(event) => {
        const value = Number(event.currentTarget.value)
        transport.setVolume?.(value / 100)
        if (fill.current) fill.current.style.width = `${value}%`
      }} className={RANGE} />
    <span aria-hidden className={cn(TRACK, 'group-hover/volume:h-1 peer-focus-visible:ring-2 peer-focus-visible:ring-ring', muted && 'opacity-50')}>
      <span ref={fill} className="absolute inset-y-0 left-0 rounded-full bg-foreground/75" style={{ width: `${initial}%` }} />
    </span>
  </div>
}

/**
 * The transport's bar, slim and always dark: play and pause, frame steps, the scrub bar over the whole length, the timecode and the
 * length (minutes, seconds, frame), the frame number, the shuttle speed while it differs from 1×, loop (when the player loops), sound
 * and its level. The readouts and the bar are written as frames pass; the shorter ones give way first on a narrow player.
 */
export const TransportBar = memo(function TransportBar({ transport, muted, onMuted, className }: {
  transport: Transport
  muted: boolean
  onMuted: (muted: boolean) => void
  className?: string
}) {
  const state = useSyncExternalStore(transport.subscribe, transport.state, transport.state)
  const slider = useRef<HTMLInputElement>(null)
  const played = useRef<HTMLSpanElement>(null)
  const knob = useRef<HTMLSpanElement>(null)
  const timeText = useRef<HTMLSpanElement>(null)
  const lengthText = useRef<HTMLSpanElement>(null)
  const frameText = useRef<HTMLSpanElement>(null)
  const scrubbing = useRef(false)

  useLayoutEffect(() => {
    const show = (tick: Tick) => {
      const last = Math.max(1, tick.total - 1)
      const input = slider.current
      if (input) {
        const max = String(last)
        if (input.max !== max) input.max = max
        if (!scrubbing.current) input.value = String(tick.frame)
      }
      const share = clamp(tick.frame / last, 0, 1)
      if (played.current) played.current.style.width = `${(share * 100).toFixed(3)}%`
      if (knob.current) knob.current.style.left = along(share)
      write(timeText.current, timecode(tick.frame, tick.fps))
      write(lengthText.current, timecode(tick.total, tick.fps))
      write(frameText.current, `f${tick.frame}`)
    }
    show(transport.last())
    return transport.onTick(show)
  }, [transport])

  const release = () => {
    if (!scrubbing.current) return
    scrubbing.current = false
    transport.scrub(false)
  }
  const playing = state.playing
  const Speaker = muted ? VolumeX : Volume2
  return <div className={cn('dark @container/transport flex h-9 shrink-0 items-center gap-0.5 border-t border-white/10 bg-card px-1.5 text-foreground', className)}>
    <button type="button" aria-label={playing ? 'Pause' : 'Play'} title={playing ? 'Pause (Space)' : 'Play (Space)'} onClick={() => transport.toggle()}
      className="grid size-7 shrink-0 place-items-center rounded-md text-foreground outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/60">
      {playing ? <Pause className="size-4 fill-current" /> : <Play className="size-4 translate-x-px fill-current" />}
    </button>
    <button type="button" aria-label="Previous frame" title="Previous frame (←; Shift: ten)" onClick={() => transport.step(-1)} className={ICON}><StepBack className="size-3.5" /></button>
    <button type="button" aria-label="Next frame" title="Next frame (→; Shift: ten)" onClick={() => transport.step(1)} className={ICON}><StepForward className="size-3.5" /></button>
    <div className="group/scrub relative mx-1.5 h-7 min-w-0 flex-1">
      <input ref={slider} type="range" aria-label="Seek" min={0} max={1} step={1} defaultValue={0}
        onPointerDown={() => { scrubbing.current = true; transport.scrub(true) }} onPointerUp={release} onPointerCancel={release} onLostPointerCapture={release} onBlur={release}
        onChange={(event) => transport.seekFrame(Number(event.currentTarget.value))} className={RANGE} />
      <span aria-hidden className={cn(TRACK, 'group-hover/scrub:h-[5px]')}>
        <span ref={played} className="absolute inset-y-0 left-0 w-0 rounded-full bg-primary" />
      </span>
      <span ref={knob} aria-hidden className="pointer-events-none absolute top-1/2 left-1.5 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white opacity-0 shadow-[0_0_0_1px_rgba(0,0,0,0.35),0_1px_3px_rgba(0,0,0,0.45)] transition-opacity group-hover/scrub:opacity-100 peer-focus-visible:opacity-100 peer-focus-visible:ring-2 peer-focus-visible:ring-ring" />
    </div>
    <span className="shrink-0 px-1 font-mono text-[12px] whitespace-nowrap tabular-nums" title="Where the playhead is, and the length (minutes:seconds:frame)">
      <span ref={timeText} className="text-foreground" />
      <span className="hidden text-muted-foreground @md/transport:inline"> / <span ref={lengthText} /></span>
    </span>
    <span ref={frameText} className="hidden w-12 shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums @lg/transport:inline" title="The frame number" />
    {state.rate !== 0 && state.rate !== 1 ? <span className="shrink-0 rounded-full bg-white/10 px-1.5 font-mono text-[10px] leading-4 text-foreground tabular-nums" title="Shuttle speed (J and L)">{state.rate}×</span> : null}
    {transport.setLoop
      ? <button type="button" aria-pressed={state.loop} aria-label="Loop" title="Loop" onClick={() => transport.setLoop?.(!state.loop)} className={ICON}><Repeat className="size-3.5" /></button>
      : null}
    <button type="button" aria-pressed={muted} aria-label={muted ? 'Sound on' : 'Sound off'} title={muted ? 'Sound on (M)' : 'Sound off (M)'} onClick={() => onMuted(!muted)} className={cn(ICON, 'aria-pressed:text-muted-foreground')}>
      <Speaker className="size-3.5" />
    </button>
    {transport.setVolume ? <VolumeSlider transport={transport} muted={muted} /> : null}
  </div>
})

const NO_FAILURES: ReadonlySet<string> = new Set()
const GRID = { one: 'grid-cols-1', two: 'grid-cols-2', four: 'grid-cols-2 grid-rows-2' } as const
const SLOTS = { one: 1, two: 2, four: 4 } as const

/** The fullscreen of whatever was double-clicked. */
const fullscreen = (event: ReactMouseEvent<HTMLElement>) => { void event.currentTarget.requestFullscreen?.().catch(() => undefined) }

/**
 * One, two or four videos from one transport. Click a picture (or press Space or K) to play and pause them all together; they
 * keep to the longest one's time. The first plays its sound (the speaker on each picture picks another). A single player given
 * several clips offers them in a segmented switch above it.
 */
export const SyncedPlayers = memo(function SyncedPlayers({ sources, layout, keys = false, muted = false, onFrame, seek }: SyncedPlayersProps) {
  const slots = SLOTS[layout]
  const [pick, setPick] = useState(0)
  const [sound, setSound] = useState(0)
  const [failed, setFailed] = useState<ReadonlySet<string>>(NO_FAILURES)
  const root = useRef<HTMLDivElement>(null)
  const shown: PlayerSource[] = layout === 'one'
    ? sources.length > 0 ? [sources[Math.min(pick, sources.length - 1)]!] : []
    : sources.slice(0, slots)
  const audible = Math.min(sound, Math.max(0, shown.length - 1))
  const first = shown[0]
  const frames = shown.reduce((most, source) => Math.max(most, source.frames ?? 0), 0)
  const transport = useSyncedTransport({ fps: first?.fps ?? DEFAULT_FPS, frames: frames > 0 ? frames : null, muted, audible, onFrame, seek })
  const { engine, setMuted } = transport

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (transportKey(event, engine, () => setMuted(!transport.muted))) event.preventDefault()
  }
  const toggle = () => {
    root.current?.focus({ preventScroll: true })
    engine.toggle()
  }
  const fail = (source: PlayerSource) => setFailed((set) => new Set(set).add(`${source.id}\u0000${source.url}`))

  if (!shown.length) return <p className="grid h-full min-h-48 w-full place-items-center text-[12px] text-muted-foreground">Nothing to play</p>
  const current = Math.min(pick, sources.length - 1)
  // playing only looks: the players and their transport stay free while Bit locks the view
  return <div ref={root} data-bit-free tabIndex={keys ? 0 : undefined} onKeyDown={keys ? onKeyDown : undefined} role="group" aria-label="Players"
    className="dark flex h-full min-h-0 w-full min-w-0 flex-col bg-black text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:ring-inset">
    {layout === 'one' && sources.length > 1
      ? <div className="flex h-9 shrink-0 items-center border-b border-white/10 bg-card px-1.5">
        <div role="tablist" aria-label="Clip" className="inline-flex max-w-full min-w-0 gap-0.5 overflow-x-auto rounded-md bg-white/5 p-0.5">
          {sources.map((source, index) => <button key={`${index}:${source.id}`} type="button" role="tab" aria-selected={index === current} onClick={() => setPick(index)} title={source.label}
            className={cn('h-6 max-w-40 shrink-0 truncate rounded px-2.5 text-[12px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring/50',
              index === current ? 'bg-white/15 font-medium text-foreground' : 'text-muted-foreground hover:text-foreground')}>{source.label}</button>)}
        </div>
      </div>
      : null}
    <div className={cn('grid min-h-48 flex-1 gap-0.5 bg-black', GRID[layout])}>
      {Array.from({ length: slots }, (_, index) => {
        const source = shown[index]
        if (!source) return <div key={`empty:${index}`} className="grid min-h-0 min-w-0 place-items-center bg-neutral-950 text-[12px] text-white/30">Empty</div>
        const broken = failed.has(`${source.id}\u0000${source.url}`)
        return <div key={`${index}:${source.id}`} onClick={toggle} onDoubleClick={fullscreen} title="Click to play or pause, double-click for full screen"
          className="relative min-h-0 min-w-0 cursor-pointer overflow-hidden bg-black">
          <video ref={transport.video(index)} src={source.url || undefined} poster={source.poster ?? undefined} playsInline preload="auto" aria-label={source.label}
            onError={() => fail(source)} className="absolute inset-0 size-full object-contain" />
          {shown.length > 1 || layout !== 'one'
            ? <span className="pointer-events-none absolute top-2 left-2 max-w-[70%] truncate rounded-full bg-black/60 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">{source.label}</span>
            : null}
          {shown.length > 1
            ? <button type="button" aria-pressed={index === audible} aria-label={`Hear ${source.label}`} title={index === audible ? 'You hear this one' : 'Hear this one'}
              onClick={(event) => { event.stopPropagation(); setSound(index) }} onDoubleClick={(event) => event.stopPropagation()}
              className={cn('absolute top-2 right-2 grid size-7 place-items-center rounded-full bg-black/55 text-white outline-none backdrop-blur-sm transition-colors hover:bg-black/75 focus-visible:ring-2 focus-visible:ring-ring/60', index !== audible && 'text-white/45')}>
              {index === audible && !transport.muted ? <Volume2 className="size-3.5" /> : <VolumeX className="size-3.5" />}
            </button>
            : null}
          {broken ? <p role="status" className="absolute inset-0 grid place-items-center bg-black/80 p-3 text-center text-[12px] text-white/60">This video can't be played</p> : null}
        </div>
      })}
    </div>
    <TransportBar transport={engine} muted={transport.muted} onMuted={setMuted} />
  </div>
})

// ---- The sequence ----------------------------------------------------------------------------------------------------------

/** A segment on the film: where it starts (frames) and how long it runs, with the crossfade into the next one inside its length. */
type Piece = { id: string; url: string; in: number; length: number; fade: number; gain: number; start: number }

/**
 * The segments end to end, each crossfade overlapping the end of one with the start of the next (the film is shorter by the
 * fades, as the media service's `xfade` joins them): a fade never exceeds either clip.
 */
function planPieces(segments: SequencePlayerProps['segments']): { pieces: Piece[]; total: number } {
  const lengths = segments.map((segment) => Math.max(1, Math.round(segment.out) - Math.round(segment.in)))
  const pieces: Piece[] = []
  let at = 0
  segments.forEach((segment, i) => {
    const length = lengths[i]!
    const next = lengths[i + 1]
    const fade = next === undefined ? 0 : clamp(Math.round(segment.fade), 0, Math.min(length, next))
    pieces.push({ id: segment.id, url: segment.url, in: Math.round(segment.in), length, fade, gain: Math.max(0, segment.gain), start: at })
    at += length - fade
  })
  const last = pieces[pieces.length - 1]
  return { pieces, total: last ? last.start + last.length : 0 }
}

/** One of the two videos, and its place in the sound graph once there is one. */
type Slot = {
  element: HTMLVideoElement
  url: string
  /** the piece it shows or waits to show (-1: none) */
  piece: number
  node: GainNode | null
  gain: number
  opacity: number
  /** the stacking order set last (the incoming video over the outgoing one) */
  order: number
  corrected: number
}

/** What the player shows over the picture. */
export type SequenceStatus = { buffering: boolean; failed: boolean }
const IDLE: SequenceStatus = { buffering: false, failed: false }

/**
 * The sequence player's two videos, double-buffered: the piece on screen plays on one while the next waits, paused on its first
 * frame, on the other; through a crossfade both play, the incoming one fading in over the outgoing. The film's clock runs here (it
 * waits while the picture is not ready) and each video is kept on the time the film wants of it. Sound goes through WebAudio, made
 * on the first play (a click): each video and each track has its gain, and a master gain mutes. A piece that continues the one
 * before it in the same file is not cut at all. J and L shuttle: the film runs at 2×, 4× or 8× (the videos at that rate), or
 * backwards (the videos seek as it goes); sound is off while it does.
 */
export class SequenceEngine extends Emitter implements Transport {
  private slots: [Slot, Slot] | null = null
  private unlisten: (() => void) | null = null
  private pieces: Piece[] = []
  private signature = ''
  private fps = DEFAULT_FPS
  private total = 0
  /** the film's time in frames */
  private t = 0
  private playing = false
  private muted = false
  private level = 1
  private raf = 0
  private stamp = 0
  private stalled = false
  private resumeAfterScrub = false
  private context: AudioContext | null = null
  private master: GainNode | null = null
  private audioFailed = false
  private tracks: SequencePlayerProps['tracks'] = []
  private trackSignature = ''
  private buffers: (AudioBuffer | null)[] = []
  private sources: (AudioBufferSourceNode | null)[] = []
  private status = IDLE
  private readonly statusListeners = new Set<() => void>()
  private readonly reporter = new FrameReporter()

  readonly subscribeStatus = (listener: () => void) => {
    this.statusListeners.add(listener)
    return () => { this.statusListeners.delete(listener) }
  }
  readonly getStatus = () => this.status

  /** The two videos (null when they go). */
  attach(first: HTMLVideoElement | null, second: HTMLVideoElement | null) {
    this.unlisten?.()
    this.unlisten = null
    if (!first || !second) {
      this.slots = null
      return
    }
    const make = (element: HTMLVideoElement): Slot => ({ element, url: '', piece: -1, node: null, gain: 1, opacity: -1, order: -1, corrected: 0 })
    this.slots = [make(first), make(second)]
    // a clip that cannot be played is said so, whichever video it is on
    const failed = () => this.setStatus({ failed: true })
    first.addEventListener('error', failed)
    second.addEventListener('error', failed)
    this.unlisten = () => {
      first.removeEventListener('error', failed)
      second.removeEventListener('error', failed)
    }
    this.draw(true)
  }

  /** What to play: the segments, the sound tracks, the film's rate and where frames are reported. */
  load(segments: SequencePlayerProps['segments'], tracks: SequencePlayerProps['tracks'], fps: number, onFrame?: (frame: number) => void) {
    this.reporter.to(onFrame)
    this.fps = fps > 0 ? fps : DEFAULT_FPS
    const signature = `${this.fps}|${segments.map((segment) => `${segment.id}@${segment.url}#${segment.in}-${segment.out}~${segment.fade}*${segment.gain}`).join('|')}`
    if (signature !== this.signature) {
      this.signature = signature
      const plan = planPieces(segments)
      this.pieces = plan.pieces
      this.total = plan.total
      this.t = clamp(this.t, 0, this.total)
      // what each video holds is found again by file and time
      if (this.slots) for (const slot of this.slots) slot.piece = -1
      this.setStatus({ failed: false })
      this.draw(true)
      this.emitTick()
    }
    this.loadTracks(tracks ?? [])
  }

  setMuted(muted: boolean) {
    this.muted = muted
    if (this.master && this.context) this.master.gain.setTargetAtTime(muted ? 0 : this.level, this.context.currentTime, 0.01)
    else if (this.slots) for (const slot of this.slots) slot.element.muted = muted
  }

  getVolume() { return this.level }

  setVolume(volume: number) {
    this.level = clamp(volume, 0, 1)
    if (this.master && this.context) this.master.gain.setTargetAtTime(this.muted ? 0 : this.level, this.context.currentTime, 0.01)
    else if (this.slots) for (const slot of this.slots) slot.element.volume = clamp(slot.gain * this.level, 0, 1)
  }

  dispose() {
    this.halt()
    this.reporter.stop()
    this.change({ playing: false, rate: 0 })
    void this.context?.close().catch(() => undefined)
    this.context = null
    this.master = null
  }

  toggle() {
    if (this.playing) this.pause()
    else this.play()
  }

  play() {
    if (!this.playing) this.start(1)
  }

  /** J runs backwards and L forwards; each press in the same direction doubles the speed (1, 2, 4, 8). */
  shuttle(direction: 1 | -1) {
    const speed = !this.playing || Math.sign(this.rate) !== direction ? 1 : SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(Math.abs(this.rate) as (typeof SPEEDS)[number]) + 1)]!
    this.start(direction * speed)
  }

  private start(rate: number) {
    if (!this.pieces.length) return
    if (rate > 0 && this.t >= this.total - 0.5) this.t = 0
    // backwards from the very start has nowhere to go
    if (rate < 0 && this.t <= 0.5) return
    this.ensureAudio()
    this.playing = true
    this.change({ playing: true, rate })
    this.stamp = performance.now()
    this.stalled = false
    this.draw(true)
    this.startTracks(this.t)
    cancelAnimationFrame(this.raf)
    this.raf = requestAnimationFrame(this.pump)
  }

  pause() {
    if (!this.playing) return
    this.halt()
    this.emitTick()
    this.reporter.report(this.frameNow(), true)
  }

  step(frames: number) {
    this.pause()
    this.seekFrame(this.frameNow() + frames)
  }

  seekFrame(frame: number) {
    this.t = clamp(Math.round(frame), 0, Math.max(0, this.total - 1))
    this.draw(true)
    if (this.playing) this.startTracks(this.t)
    this.emitTick()
    this.reporter.report(this.frameNow(), true)
  }

  scrub(on: boolean) {
    if (on) {
      this.resumeAfterScrub = this.playing
      if (this.resumeAfterScrub) this.pause()
    } else if (this.resumeAfterScrub) {
      this.resumeAfterScrub = false
      this.play()
    }
  }

  // ---- inside ----

  private setStatus(patch: Partial<SequenceStatus>) {
    const next = { ...this.status, ...patch }
    if (next.buffering === this.status.buffering && next.failed === this.status.failed) return
    this.status = next
    for (const listener of this.statusListeners) listener()
  }

  private frameNow() { return clamp(Math.floor(this.t + 1e-3), 0, Math.max(0, this.total - 1)) }

  private emitTick() {
    this.publish({ seconds: this.t / this.fps, frame: this.frameNow(), total: this.total, length: this.total / this.fps, fps: this.fps })
  }

  private halt() {
    cancelAnimationFrame(this.raf)
    this.raf = 0
    this.playing = false
    this.stopTracks()
    if (this.slots) {
      for (const slot of this.slots) slot.element.pause()
    }
    this.setStatus({ buffering: false })
    this.change({ playing: false, rate: 0 })
  }

  /** The end: it stops on its last frame. */
  private finish() {
    this.halt()
    this.t = this.total
    this.draw(false)
    this.emitTick()
    this.reporter.report(this.frameNow(), true)
  }

  private pump = () => {
    const now = performance.now()
    let elapsed = (now - this.stamp) / 1000
    this.stamp = now
    // the clock waits for a picture that is not ready, and the tracks start again from where it picks up
    const waiting = this.pictureWaiting()
    this.setStatus({ buffering: waiting })
    if (waiting) {
      elapsed = 0
      this.stalled = true
    } else if (this.stalled) {
      this.stalled = false
      this.startTracks(this.t)
    }
    this.t = clamp(this.t + elapsed * this.rate * this.fps, 0, this.total)
    if (this.t >= this.total) {
      this.finish()
      return
    }
    if (this.t <= 0) {
      this.pause()
      this.draw(true)
      return
    }
    this.draw(false)
    this.emitTick()
    this.reporter.report(this.frameNow())
    this.raf = requestAnimationFrame(this.pump)
  }

  /** The piece on screen: the last that has begun at film time `frame`. */
  private pieceAt(frame: number): number {
    const { pieces } = this
    let low = 0
    let high = pieces.length - 1
    while (low < high) {
      const middle = (low + high + 1) >> 1
      if (pieces[middle]!.start <= frame) low = middle
      else high = middle - 1
    }
    return low
  }

  /** Where in its file a piece is at film time `frame` (a quarter frame in, so the frame itself shows). */
  private want(piece: Piece, frame: number): number {
    return (piece.in + clamp(frame - piece.start, 0, piece.length) + INTO) / this.fps
  }

  private pictureWaiting(): boolean {
    // backwards, the videos are seeked and not played: there is nothing to wait for
    if (!this.slots || !this.pieces.length || this.rate < 0) return false
    const index = this.pieceAt(Math.min(this.t, this.total - 1e-6))
    const slot = this.slots.find((item) => item.piece === index)
    if (!slot || slot.element.error) return false
    return slot.element.readyState < HTMLMediaElement.HAVE_FUTURE_DATA
  }

  /**
   * The video that shows (or will show, at film frame `at`) piece `index`: the one already holding it, one in the same file at about
   * the right time (a piece that goes on from the one before is not cut), or one made free (not holding a piece in `keep`, which a
   * step ahead still needs). A video taken for the piece is loaded and moved to its place.
   */
  private claim(index: number, taken: readonly Slot[], at: number, keep: readonly number[]): Slot | null {
    const slots = this.slots
    const piece = this.pieces[index]
    if (!slots || !piece) return null
    const free = slots.filter((slot) => !taken.includes(slot))
    const held = free.find((slot) => slot.piece === index)
    if (held) return held
    const wanted = this.want(piece, at)
    const near = free.find((slot) => slot.url === piece.url && slot.element.readyState >= HTMLMediaElement.HAVE_METADATA && Math.abs(slot.element.currentTime - wanted) <= 0.15)
    const slot = near ?? free.find((item) => item.piece < 0 || !keep.includes(item.piece)) ?? free[0]
    if (!slot) return null
    slot.piece = index
    if (!near) {
      if (slot.url !== piece.url) {
        slot.url = piece.url
        // a piece with no file shows nothing (and says so)
        if (piece.url) slot.element.src = piece.url
        else {
          slot.element.removeAttribute('src')
          this.setStatus({ failed: true })
        }
      }
      slot.element.currentTime = wanted
    }
    return slot
  }

  /** Puts the film at `this.t` on the videos: which piece each shows, where in its file, how visible and how loud. */
  private draw(seeking: boolean) {
    const slots = this.slots
    if (!slots) return
    const { pieces } = this
    if (!pieces.length) {
      for (const slot of slots) {
        slot.element.pause()
        this.show(slot, 0, 0)
        this.setGain(slot, 0)
      }
      return
    }
    const frame = Math.min(this.t, this.total - 1e-6)
    const index = this.pieceAt(frame)
    const piece = pieces[index]!
    const before = index > 0 ? pieces[index - 1]! : null
    const into = frame - piece.start
    const fading = before !== null && before.fade > 0 && into < before.fade
    const mix = fading ? clamp(into / before.fade, 0, 1) : 1
    const next = pieces[index + 1]
    const primary = this.claim(index, [], frame, fading ? [index - 1] : [index + 1])
    const secondary = fading && primary ? this.claim(index - 1, [primary], frame, []) : null
    // the next piece waits on the free video, unless this one simply goes on into it
    const continues = next !== undefined && piece.fade === 0 && next.url === piece.url && next.in === piece.in + piece.length
    if (!fading && !continues && next !== undefined && primary) {
      const spare = this.claim(index + 1, [primary], next.start, [])
      // after a seek the waiting video may still sit where an earlier one left it
      if (spare && seeking) {
        const first = this.want(next, next.start)
        if (Math.abs(spare.element.currentTime - first) > 1e-3) spare.element.currentTime = first
      }
    }
    const now = performance.now()
    const forward = this.playing && this.rate > 0
    // shuttling is silent; backwards the film is a row of seeks
    const loud = this.rate === 1 || this.rate === 0 ? 1 : 0
    const active: [Slot | null, Piece | null, number][] = [[primary, piece, mix], [secondary, before, 1 - mix]]
    for (const [slot, which, level] of active) {
      if (!slot || !which) continue
      const target = this.want(which, frame)
      const element = slot.element
      const behind = this.playing && this.rate < 0
      if (seeking || (behind && !element.seeking) || (!element.seeking && now - slot.corrected > 400 && Math.abs(element.currentTime - target) > 0.12 * Math.max(1, Math.abs(this.rate)))) {
        slot.corrected = now
        if (Math.abs(element.currentTime - target) > 1e-3) element.currentTime = target
      }
      if (forward && element.playbackRate !== this.rate) element.playbackRate = this.rate
      if (forward && element.paused && !element.ended) void element.play().catch(() => undefined)
      if (!forward && !element.paused) element.pause()
      // the incoming piece is over the outgoing one, which stays whole behind it
      this.show(slot, which === piece ? level : 1, which === piece ? 2 : 1)
      this.setGain(slot, which.gain * level * loud)
    }
    for (const slot of slots) {
      if (slot === primary || slot === secondary) continue
      if (!slot.element.paused) slot.element.pause()
      this.show(slot, 0, 0)
      this.setGain(slot, 0)
    }
    if (primary?.element.error) this.setStatus({ failed: true })
  }

  private show(slot: Slot, opacity: number, order: number) {
    if (Math.abs(slot.opacity - opacity) >= 0.002) {
      slot.opacity = opacity
      slot.element.style.opacity = String(opacity)
    }
    if (slot.order !== order) {
      slot.order = order
      slot.element.style.zIndex = String(order)
    }
  }

  private setGain(slot: Slot, gain: number) {
    if (Math.abs(slot.gain - gain) < 0.002) return
    slot.gain = gain
    if (slot.node && this.context) slot.node.gain.setTargetAtTime(gain, this.context.currentTime, 0.012)
    else {
      slot.element.volume = clamp(gain * this.level, 0, 1)
      slot.element.muted = this.muted
    }
  }

  // ---- sound ----

  /** The sound graph, made on the first play (it needs a click): each video through a gain, all through the master gain. */
  private ensureAudio() {
    if (!this.context && !this.audioFailed && this.slots) {
      let context: AudioContext | null = null
      try {
        context = new AudioContext()
        const master = context.createGain()
        master.gain.value = this.muted ? 0 : this.level
        master.connect(context.destination)
        for (const slot of this.slots) {
          const node = context.createGain()
          node.gain.value = slot.gain
          context.createMediaElementSource(slot.element).connect(node)
          node.connect(master)
          slot.node = node
          // the gain node mixes from here on: Chrome applies the element's own volume before the graph, so a video the volume
          // fallback left at 0 (a spare before the first play) would play every piece it later holds in silence
          slot.element.muted = false
          slot.element.volume = 1
        }
        this.context = context
        this.master = master
      } catch {
        // the videos play their own sound (volume up to full), the tracks stay silent
        void context?.close().catch(() => undefined)
        this.audioFailed = true
        for (const slot of this.slots) slot.node = null
      }
    }
    void this.context?.resume().catch(() => undefined)
  }

  private loadTracks(tracks: NonNullable<SequencePlayerProps['tracks']>) {
    const signature = tracks.map((track) => `${track.url}@${track.at}#${track.in}-${track.out}*${track.gain}`).join('|')
    if (signature === this.trackSignature) return
    this.trackSignature = signature
    this.tracks = tracks
    this.stopTracks()
    this.buffers = tracks.map(() => null)
    tracks.forEach((track, i) => {
      decodeAudio(track.url).then((buffer) => {
        if (this.trackSignature !== signature) return
        this.buffers[i] = buffer
        if (this.playing) this.startTrack(i, this.t)
      }, () => undefined)
    })
  }

  /** Plays track `i` from film frame `from` (it begins later when it starts after it). */
  private startTrack(i: number, from: number) {
    const context = this.context
    const master = this.master
    const track = this.tracks?.[i]
    const buffer = this.buffers[i]
    if (!context || !master || !track || !buffer || this.rate !== 1) return
    try { this.sources[i]?.stop() } catch { /* already stopped */ }
    this.sources[i] = null
    const length = Math.round(track.out) - Math.round(track.in)
    const played = Math.max(0, from - track.at)
    if (length <= 0 || played >= length) return
    const node = context.createBufferSource()
    node.buffer = buffer
    const gain = context.createGain()
    gain.gain.value = Math.max(0, track.gain)
    node.connect(gain)
    gain.connect(master)
    node.start(context.currentTime + 0.03 + Math.max(0, track.at - from) / this.fps, (Math.round(track.in) + played) / this.fps, (length - played) / this.fps)
    this.sources[i] = node
  }

  private startTracks(from: number) {
    this.stopTracks()
    this.tracks?.forEach((_, i) => this.startTrack(i, from))
  }

  private stopTracks() {
    for (let i = 0; i < this.sources.length; i++) {
      try { this.sources[i]?.stop() } catch { /* already stopped */ }
      this.sources[i] = null
    }
  }
}

/**
 * Segments played as one film: each from its `in` to its `out` frame of its source, crossfaded over `fade` frames into the next,
 * with sound tracks mixed in over it. One scrub bar spans the whole film; the first press of play makes the sound. A close
 * preview, not the render: it follows the render's overlap rule (the film is shorter by its fades).
 */
export const SequencePlayer = memo(function SequencePlayer({ segments, tracks, fps, onFrame, seek }: SequencePlayerProps) {
  const first = useRef<HTMLVideoElement>(null)
  const second = useRef<HTMLVideoElement>(null)
  const root = useRef<HTMLDivElement>(null)
  const [engine] = useState(() => new SequenceEngine())
  const [muted, setMuted] = useState(false)
  const status = useSyncExternalStore(engine.subscribeStatus, engine.getStatus, engine.getStatus)

  useLayoutEffect(() => {
    engine.attach(first.current, second.current)
    return () => engine.attach(null, null)
  }, [engine])
  useLayoutEffect(() => { engine.load(segments, tracks, fps, onFrame) })
  useLayoutEffect(() => { engine.setMuted(muted) }, [engine, muted])
  useEffect(() => {
    if (seek !== null && seek !== undefined) engine.seekFrame(seek)
  }, [engine, seek])
  useEffect(() => () => engine.dispose(), [engine])

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (transportKey(event, engine, () => setMuted((value) => !value))) event.preventDefault()
  }
  const toggle = () => {
    root.current?.focus({ preventScroll: true })
    engine.toggle()
  }
  const empty = segments.length === 0
  return <div ref={root} data-bit-free tabIndex={0} onKeyDown={onKeyDown} role="group" aria-label="Film preview"
    className="dark flex h-full min-h-0 w-full min-w-0 flex-col bg-black text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:ring-inset">
    <div onClick={toggle} onDoubleClick={fullscreen} title="Click to play or pause, double-click for full screen" className="relative min-h-48 flex-1 cursor-pointer overflow-hidden bg-black">
      <video ref={first} playsInline preload="auto" className="absolute inset-0 size-full object-contain" />
      <video ref={second} playsInline preload="auto" className="absolute inset-0 size-full object-contain" />
      {empty ? <p className="absolute inset-0 z-10 grid place-items-center bg-black p-4 text-center text-[12px] text-white/50">Nothing to play yet</p> : null}
      {status.failed && !empty ? <p role="status" className="absolute top-2 left-1/2 z-10 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-center text-[12px] text-white/70 backdrop-blur-sm">A clip can't be played</p> : null}
      {status.buffering && !empty ? <LoaderCircle aria-label="Loading" className="absolute top-1/2 left-1/2 z-10 size-6 -translate-x-1/2 -translate-y-1/2 animate-spin text-white/70" /> : null}
    </div>
    <TransportBar transport={engine} muted={muted} onMuted={setMuted} />
  </div>
})
