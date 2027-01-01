import { Download, Pause, Play } from 'lucide-react'
import { type PointerEvent as ReactPointerEvent, useCallback, useEffect, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { cn } from '~/lib/utils'
import { H3_FPS } from '~/lib/video/h3'
import { scratchTakeSrc } from '~/plugins/video/scratch/client/api'

/** The timeline's filmstrip: this many frames spread evenly along it, drawn small. */
const STRIP_COUNT = 12
/** The jog strip: this many frames each side of the playhead, one cell per frame, wide enough to hit. */
const JOG_SIDE = 20
const PREVIEW = { width: 256, height: 144 }

/** The time that lands on a frame (just past its start, so the browser shows that frame and not the one before). */
const timeOf = (frame: number) => frame / H3_FPS + 0.0005
const frameOf = (time: number) => Math.round(time * H3_FPS)
const seconds = (frame: number) => (frame / H3_FPS).toFixed(2)

/** A hidden copy of the video that draws any frame into a canvas on demand (the filmstrip, the hover preview); seeks queue, the last wins. */
function useFrameSource(src: string) {
  const video = useRef<HTMLVideoElement | null>(null)
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const waiting = useRef<number | null>(null)
  const busy = useRef(false)
  useEffect(() => {
    if (!src) return
    const element = document.createElement('video')
    element.muted = true
    element.preload = 'auto'
    element.src = src
    video.current = element
    canvas.current = Object.assign(document.createElement('canvas'), { width: PREVIEW.width, height: PREVIEW.height })
    return () => { element.removeAttribute('src'); element.load(); video.current = null }
  }, [src])
  /** The frame as a JPEG data URL, once the hidden video has shown it. */
  const draw = useCallback((frame: number): Promise<string> => new Promise((resolve) => {
    const element = video.current
    const target = canvas.current
    if (!element || !target) { resolve(''); return }
    const run = () => {
      busy.current = true
      element.addEventListener('seeked', () => {
        target.getContext('2d')!.drawImage(element, 0, 0, target.width, target.height)
        resolve(target.toDataURL('image/jpeg', 0.75))
        busy.current = false
        if (waiting.current !== null) { const next = waiting.current; waiting.current = null; void draw(next) }
      }, { once: true })
      element.currentTime = timeOf(frame)
    }
    if (element.readyState >= 1) run()
    else element.addEventListener('loadedmetadata', run, { once: true })
  }), [])
  return draw
}

/**
 * A video large, explored frame by frame: drag anywhere on the timeline to scrub (a frame a few pixels wide), hover it for a
 * preview of the frame under the pointer, the wheel steps a frame (Shift: ten), ←/→ a frame, Shift ten, J/L a second, K or Space
 * plays, Home/End the ends, and a frame number typed goes straight there. The timeline shows seconds and a thin filmstrip.
 */
export function FrameViewer({ sessionId, takeId, startAt, open, onOpenChange }: { sessionId: string; takeId: string; startAt?: number; open: boolean; onOpenChange: (open: boolean) => void }) {
  const src = scratchTakeSrc(sessionId, takeId, 'clip')
  const video = useRef<HTMLVideoElement>(null)
  const timeline = useRef<HTMLDivElement>(null)
  const [frames, setFrames] = useState(0)
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [strip, setStrip] = useState<string[]>([])
  const [hover, setHover] = useState<{ frame: number; x: number; url: string } | null>(null)
  const [typed, setTyped] = useState('')
  const draw = useFrameSource(open ? src : '')
  const last = Math.max(0, frames - 1)

  const go = useCallback((to: number) => {
    const element = video.current
    if (!element) return
    const target = Math.max(0, Math.min(last, Math.round(to)))
    element.pause()
    element.currentTime = timeOf(target)
    setFrame(target)
  }, [last])
  const toggle = useCallback(() => { const element = video.current; if (element) { if (element.paused) void element.play(); else element.pause() } }, [])

  // the filmstrip along the timeline, drawn once the length is known
  useEffect(() => {
    if (!frames || !open) return
    let stopped = false
    const wanted = Array.from({ length: STRIP_COUNT }, (_, index) => Math.round(((index + 0.5) / STRIP_COUNT) * last))
    void (async () => {
      const made: string[] = []
      for (const at of wanted) { if (stopped) return; made.push(await draw(at)); setStrip([...made]) }
    })()
    return () => { stopped = true }
  }, [frames, last, open, draw])

  // the frame readout follows playback
  useEffect(() => {
    if (!playing) return
    let handle = 0
    const tick = () => { const element = video.current; if (element) setFrame(Math.min(last, frameOf(element.currentTime))); handle = requestAnimationFrame(tick) }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playing, last])

  useEffect(() => {
    if (!open) return
    const onKey = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement | null)?.tagName === 'INPUT') return
      const step = event.shiftKey ? 10 : 1
      switch (event.key) {
        case 'ArrowLeft': event.preventDefault(); go(frame - step); break
        case 'ArrowRight': event.preventDefault(); go(frame + step); break
        case 'j': case 'J': event.preventDefault(); go(frame - H3_FPS); break
        case 'l': case 'L': event.preventDefault(); go(frame + H3_FPS); break
        case 'Home': event.preventDefault(); go(0); break
        case 'End': event.preventDefault(); go(last); break
        case ' ': case 'k': case 'K': event.preventDefault(); toggle(); break
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, frame, last, go, toggle])

  const frameAt = (clientX: number) => {
    const box = timeline.current?.getBoundingClientRect()
    if (!box || box.width <= 0) return 0
    return Math.max(0, Math.min(last, Math.round(((clientX - box.left) / box.width) * last)))
  }
  const scrubbing = useRef(false)
  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => { scrubbing.current = true; event.currentTarget.setPointerCapture(event.pointerId); go(frameAt(event.clientX)) }
  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => { scrubbing.current = false; event.currentTarget.releasePointerCapture(event.pointerId) }
  const hoverPending = useRef<number | null>(null)
  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const at = frameAt(event.clientX)
    if (scrubbing.current) { go(at); setHover(null); return }
    const box = event.currentTarget.getBoundingClientRect()
    const x = event.clientX - box.left
    setHover((current) => current ? { ...current, frame: at, x } : { frame: at, x, url: '' })
    if (hoverPending.current !== null) cancelAnimationFrame(hoverPending.current)
    hoverPending.current = requestAnimationFrame(() => { void draw(at).then((url) => setHover((current) => current && current.frame === at ? { ...current, url } : current)) })
  }
  const onWheel = (event: React.WheelEvent) => { event.preventDefault(); go(frame + Math.sign(event.deltaY) * (event.shiftKey ? 10 : 1)) }
  const ticks = Array.from({ length: Math.floor(last / H3_FPS) + 1 }, (_, second) => second)
  // the jog strip's window: centred on the frame when a drag starts and held there while it lasts, so the cells never slide under the pointer
  const jog = useRef<HTMLDivElement>(null)
  const jogWindow = useRef<number | null>(null)
  const jogCentre = jogWindow.current ?? frame
  const jogFrames = Array.from({ length: JOG_SIDE * 2 + 1 }, (_, index) => jogCentre - JOG_SIDE + index).filter((at) => at >= 0 && at <= last)
  const jogAt = (clientX: number) => {
    const box = jog.current?.getBoundingClientRect()
    if (!box || box.width <= 0) return frame
    const index = Math.floor(((clientX - box.left) / box.width) * jogFrames.length)
    return jogFrames[Math.max(0, Math.min(jogFrames.length - 1, index))] ?? frame
  }
  const jogDown = (event: ReactPointerEvent<HTMLDivElement>) => { jogWindow.current = frame; event.currentTarget.setPointerCapture(event.pointerId); go(jogAt(event.clientX)) }
  const jogMove = (event: ReactPointerEvent<HTMLDivElement>) => { if (jogWindow.current !== null) go(jogAt(event.clientX)) }
  const jogUp = (event: ReactPointerEvent<HTMLDivElement>) => { jogWindow.current = null; event.currentTarget.releasePointerCapture(event.pointerId); setFrame((current) => current) }
  const commitTyped = () => { const value = Number(typed); if (typed.trim() && Number.isFinite(value)) go(value - 1); setTyped('') }
  const skip = (by: number, label: string, title: string) => <Button variant="outline" size="sm" onClick={() => go(frame + by)} title={title} className="w-14 font-mono">{label}</Button>

  return <Modal open={open} onOpenChange={onOpenChange} width="full" title="Frames" bodyClassName="flex flex-col gap-3 p-4">
    <video ref={video} src={open ? src : undefined} playsInline preload="auto" aria-label="The video"
      onLoadedMetadata={(event) => {
        const element = event.currentTarget
        setFrames(Math.max(1, frameOf(element.duration))); setStrip([])
        // opened from a video playing in the list: it goes on from there, playing
        if (startAt !== undefined) { element.currentTime = startAt; setFrame(frameOf(startAt)); void element.play() } else setFrame(0)
      }}
      onPlay={() => setPlaying(true)} onPause={() => { setPlaying(false); const element = video.current; if (element) setFrame(Math.min(last, frameOf(element.currentTime))) }}
      onEnded={() => setPlaying(false)} onClick={toggle} onWheel={onWheel}
      className="max-h-[calc(100vh-19rem)] w-full cursor-pointer rounded-md bg-black object-contain" />

    <div className="flex flex-wrap items-center gap-2">
      <Button variant="outline" size="icon" aria-label={playing ? 'Pause' : 'Play'} onClick={toggle}>{playing ? <Pause className="size-4" /> : <Play className="size-4 fill-current" />}</Button>
      {skip(-H3_FPS, '−1 s', 'Back a second (J)')}{skip(-10, '−10', 'Back ten frames (Shift+←)')}{skip(-1, '−1', 'Back a frame (←)')}
      <span className="mx-2 text-base font-semibold tabular-nums">frame {frame + 1}<span className="font-normal text-muted-foreground"> / {frames || '—'} · {seconds(frame)} s</span></span>
      {skip(1, '+1', 'Forward a frame (→)')}{skip(10, '+10', 'Forward ten frames (Shift+→)')}{skip(H3_FPS, '+1 s', 'Forward a second (L)')}
      <label className="ml-2 flex items-center gap-1.5 text-sm">Go to
        <input value={typed} onChange={(event) => setTyped(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') commitTyped() }} onBlur={commitTyped} inputMode="numeric" placeholder="frame"
          aria-label="Go to frame" className="h-8 w-20 rounded-md border border-input bg-background px-2 text-sm tabular-nums outline-none focus-visible:ring-2 focus-visible:ring-ring" />
      </label>
      <Button asChild variant="outline" size="sm" className="ml-auto"><a href={scratchTakeSrc(sessionId, takeId, 'clip', { download: true })} download><Download className="size-3.5" />Download</a></Button>
    </div>

    <div ref={timeline} onPointerDown={onPointerDown} onPointerUp={onPointerUp} onPointerCancel={onPointerUp} onPointerMove={onPointerMove} onPointerLeave={() => setHover(null)} onWheel={onWheel}
      className="relative h-16 w-full cursor-crosshair touch-none select-none overflow-visible rounded-md border border-border bg-neutral-900">
      <div className="absolute inset-0 flex overflow-hidden rounded-md opacity-70">{Array.from({ length: STRIP_COUNT }, (_, index) => <div key={index} className="h-full flex-1 bg-cover bg-center" style={strip[index] ? { backgroundImage: `url(${strip[index]})` } : undefined} />)}</div>
      {ticks.map((second) => <div key={second} className="pointer-events-none absolute top-0 bottom-0 border-l border-white/40" style={{ left: `${last ? (second * H3_FPS / last) * 100 : 0}%` }}>
        <span className="absolute top-0.5 left-1 text-[10px] text-white/80">{second}s</span>
      </div>)}
      <div className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-primary shadow-[0_0_0_1px_rgba(0,0,0,.6)]" style={{ left: `calc(${last ? (frame / last) * 100 : 0}% - 1px)` }} />
      {hover && !scrubbing.current
        ? <div className="pointer-events-none absolute bottom-full z-20 mb-2 -translate-x-1/2 rounded-md border border-border bg-popover p-1 shadow-xl" style={{ left: hover.x }}>
          <div className={cn('h-[108px] w-[192px] rounded-sm bg-black bg-cover bg-center')} style={hover.url ? { backgroundImage: `url(${hover.url})` } : undefined} />
          <div className="mt-1 text-center text-xs tabular-nums">frame {hover.frame + 1} · {seconds(hover.frame)} s</div>
        </div>
        : null}
    </div>
    <div ref={jog} onPointerDown={jogDown} onPointerMove={jogMove} onPointerUp={jogUp} onPointerCancel={jogUp} onWheel={onWheel}
      className="flex h-9 w-full cursor-ew-resize touch-none select-none overflow-hidden rounded-md border border-border bg-neutral-900" title="Frame by frame: click or drag a cell">
      {jogFrames.map((at) => <div key={at} className={cn('flex min-w-0 flex-1 items-center justify-center border-r border-white/10 text-[11px] tabular-nums', at === frame ? 'bg-primary font-semibold text-primary-foreground' : at % H3_FPS === 0 ? 'bg-white/10 text-white/90' : 'text-white/60 hover:bg-white/10')}>{at + 1}</div>)}
    </div>
    <p className="text-xs text-muted-foreground">Timeline: drag to scrub, hover to peek · frame strip: click or drag a cell to land on that frame · wheel steps a frame (Shift: ten) · ← → · J / L a second · Space or K plays · type a frame in Go to</p>
  </Modal>
}
