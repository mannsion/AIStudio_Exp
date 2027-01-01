import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { clock } from '~/lib/format'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { cn } from '~/lib/utils'
import type { WaveformProps } from './types'

/**
 * The sound of a file as a picture: a waveform drawn on a canvas from the audio of any audio or video
 * URL, decoded in the browser once per URL (WebAudio; the peaks are computed once and kept), or a ready picture of it. Silences
 * are shaded, a range can be dragged out (the parent hears of it when the drag ends), and a playhead rides over it. Everything
 * that moves while dragging is written to the DOM; React draws the selection again from the props when the drag is over.
 */

// ---- Decoding, shared with the sequence player (synced-players.tsx) ----------------------------------------------------

let decoder: OfflineAudioContext | null = null
/** Decoding needs a context but no sound card, and no click first: an offline one decodes. */
const decodeContext = () => decoder ??= new OfflineAudioContext(1, 1, 48000)

async function fetchAudio(url: string): Promise<AudioBuffer> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`The sound could not be loaded (${response.status}).`)
  return decodeContext().decodeAudioData(await response.arrayBuffer())
}

/** A file with no sound track cannot be decoded; that is "no sound", not a failure. */
const noSound = (error: unknown) => error instanceof DOMException && error.name === 'EncodingError'

/** Decoded sounds kept for the sequence player (they are large: a few at a time, the oldest leave first). */
const BUFFERS_MAX = 6
const buffers = new Map<string, Promise<AudioBuffer | null>>()

/** The decoded audio of a URL (null when the file has no sound), cached per URL. */
export function decodeAudio(url: string): Promise<AudioBuffer | null> {
  const known = buffers.get(url)
  if (known) {
    // most recently used last
    buffers.delete(url)
    buffers.set(url, known)
    return known
  }
  const made = fetchAudio(url).then((buffer): AudioBuffer | null => buffer, (error: unknown) => {
    if (noSound(error)) return null
    buffers.delete(url)
    throw error
  })
  buffers.set(url, made)
  while (buffers.size > BUFFERS_MAX) buffers.delete(buffers.keys().next().value!)
  return made
}

/** A sound's extremes in `buckets` equal parts of its length: `data[2 i]` the lowest sample of part i, `data[2 i + 1]` the highest. */
export type Peaks = { data: Float32Array; buckets: number; seconds: number }
const PEAK_BUCKETS = 4096
const PEAKS_MAX = 40
const peaks = new Map<string, Promise<Peaks | null>>()

function computePeaks(buffer: AudioBuffer): Peaks {
  const length = buffer.length
  const buckets = Math.max(1, Math.min(PEAK_BUCKETS, length))
  const data = new Float32Array(buckets * 2)
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c))
  for (let b = 0; b < buckets; b++) {
    const from = Math.floor((b * length) / buckets)
    const to = Math.max(from + 1, Math.floor(((b + 1) * length) / buckets))
    let low = 0
    let high = 0
    for (const samples of channels) {
      for (let i = from; i < to; i++) {
        const value = samples[i]!
        if (value < low) low = value
        else if (value > high) high = value
      }
    }
    data[b * 2] = low
    data[b * 2 + 1] = high
  }
  return { data, buckets, seconds: buffer.duration }
}

/** The peaks of a URL's sound (null when it has none), computed once per URL; the decoded audio is not kept for them. */
export function peaksOf(url: string): Promise<Peaks | null> {
  const known = peaks.get(url)
  if (known) return known
  const decoded = buffers.get(url)
  const made = (decoded ?? fetchAudio(url).catch((error: unknown) => {
    if (noSound(error)) return null
    throw error
  })).then((buffer) => buffer ? computePeaks(buffer) : null)
  peaks.set(url, made)
  made.catch(() => { peaks.delete(url) })
  while (peaks.size > PEAKS_MAX) peaks.delete(peaks.keys().next().value!)
  return made
}

// ---- The picture --------------------------------------------------------------------------------------------------------

/**
 * The peaks across `width` pixels as one bar per pixel column (the sound's seconds mapped onto `seconds` of the timeline), mirrored
 * about a faint centre line, in the canvas's own colour.
 */
function drawPeaks(canvas: HTMLCanvasElement, width: number, height: number, found: Peaks | null, seconds: number) {
  const ratio = window.devicePixelRatio || 1
  const w = Math.max(0, Math.round(width))
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(w * ratio)
    canvas.height = Math.round(height * ratio)
  }
  const context = canvas.getContext('2d')
  if (!context) return
  context.setTransform(ratio, 0, 0, ratio, 0, 0)
  context.clearRect(0, 0, w, height)
  context.fillStyle = getComputedStyle(canvas).color
  const middle = height / 2
  context.globalAlpha = 0.25
  context.fillRect(0, Math.round(middle), w, 1)
  if (!found) {
    context.globalAlpha = 1
    return
  }
  const { data, buckets } = found
  // the sound may be a little longer or shorter than the span it sits on; the picture follows the span
  const scale = seconds > 0 ? seconds / found.seconds : 1
  // a little room above and below, so the loudest peaks do not touch the edges
  const reach = Math.max(1, middle - 3)
  context.globalAlpha = 0.85
  for (let x = 0; x < w; x++) {
    const from = Math.floor((x / w) * scale * buckets)
    if (from >= buckets) break
    const to = Math.min(buckets, Math.max(from + 1, Math.floor(((x + 1) / w) * scale * buckets)))
    let low = 0
    let high = 0
    for (let b = from; b < to; b++) {
      if (data[b * 2]! < low) low = data[b * 2]!
      if (data[b * 2 + 1]! > high) high = data[b * 2 + 1]!
    }
    const top = middle - high * reach
    const bottom = middle - low * reach
    context.fillRect(x, top, 1, Math.max(1, bottom - top))
  }
  context.globalAlpha = 1
}

/** The shortest range a drag makes, in seconds. */
const MIN_RANGE = 0.04
const round = (seconds: number) => Math.round(seconds * 1000) / 1000
const rangeText = (range: readonly [number, number]) => `${clock(range[0], { tenths: true })}–${clock(range[1], { tenths: true })} · ${(range[1] - range[0]).toFixed(1)} s`

type Drag = { box: DOMRect; anchor: number; range: [number, number] | null }

export const Waveform = memo(function Waveform({ url, picture, seconds, height = 56, selection, onSelect, silences, playhead }: WaveformProps) {
  const box = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const range = useRef<HTMLDivElement>(null)
  const label = useRef<HTMLSpanElement>(null)
  const drag = useRef<Drag | null>(null)
  const [loaded, setLoaded] = useState<{ url: string; peaks: Peaks | null; failed: boolean } | null>(null)
  /** Counts finished drags: the selection's element is made again then, so it shows the props and not the drag's last frame. */
  const [drawn, setDrawn] = useState(0)
  /** A ready picture that did not load (it is not made yet): the sound is decoded and drawn instead. */
  const [missing, setMissing] = useState<string | null>(null)
  const ready = picture && missing !== picture ? picture : null

  useEffect(() => {
    if (ready || !url) return
    let cancelled = false
    peaksOf(url).then(
      (found) => { if (!cancelled) setLoaded({ url, peaks: found, failed: false }) },
      () => { if (!cancelled) setLoaded({ url, peaks: null, failed: true }) },
    )
    return () => { cancelled = true }
  }, [url, ready])
  const current = !ready && url && loaded?.url === url ? loaded : null
  const found = current?.peaks ?? null
  const total = seconds > 0 ? seconds : found?.seconds ?? 0

  // the canvas follows the box's width, the sound and the theme's colour
  useLayoutEffect(() => {
    const element = box.current
    const surface = canvas.current
    if (!element || !surface) return
    const paint = () => drawPeaks(surface, element.clientWidth, height, found, total)
    paint()
    const resize = new ResizeObserver(paint)
    resize.observe(element)
    const theme = new MutationObserver(paint)
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => {
      resize.disconnect()
      theme.disconnect()
    }
  }, [found, total, height, ready])

  const at = (time: number) => total > 0 ? `${Math.min(100, Math.max(0, (time / total) * 100))}%` : '0%'
  const timeAt = (clientX: number, rect: DOMRect) => Math.min(total, Math.max(0, ((clientX - rect.left) / Math.max(1, rect.width)) * total))

  /** The selection's element and label at `shown`, written straight to the page. */
  const place = (shown: readonly [number, number]) => {
    const element = range.current
    if (!element || total <= 0) return
    element.style.display = 'block'
    element.style.left = at(shown[0])
    element.style.width = `${Math.max(0, ((shown[1] - shown[0]) / total) * 100)}%`
    if (label.current) label.current.textContent = rangeText(shown)
  }

  const dragSelect = usePointerDrag({
    threshold: 3,
    onStart: (event) => {
      const rect = box.current?.getBoundingClientRect()
      if (!onSelect || !rect || total <= 0) return false
      event.preventDefault()
      const edge = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-edge]')?.dataset.edge : undefined
      // an edge of the selection resizes it (the other edge stays); a press anywhere else starts a new range
      const start = timeAt(event.clientX, rect)
      drag.current = { box: rect, anchor: edge === 'start' && selection ? selection[1] : edge === 'end' && selection ? selection[0] : start, range: null }
    },
    onMove: ({ x }) => {
      const g = drag.current
      if (!g) return
      const point = timeAt(x, g.box)
      g.range = [round(Math.min(g.anchor, point)), round(Math.max(g.anchor, point))]
      place(g.range)
    },
    onEnd: (_delta, { cancelled }) => {
      const g = drag.current
      drag.current = null
      if (!g) return
      if (!cancelled && g.range && g.range[1] - g.range[0] >= MIN_RANGE) onSelect?.(g.range)
      setDrawn((count) => count + 1)
    },
  })

  const shown = selection && total > 0 ? selection : null
  const note = ready ? null : !url ? 'No sound' : current?.failed ? 'The sound could not be read' : current && !found ? 'No sound' : !current ? 'Reading the sound…' : null
  return <div ref={box} role="img" aria-label="Waveform" onPointerDown={dragSelect.onPointerDown}
    className={cn('relative w-full touch-none overflow-hidden rounded-lg bg-muted/30 ring-1 ring-border/50 ring-inset select-none', onSelect && 'cursor-crosshair')} style={{ height }}>
    {ready
      ? <img src={ready} alt="" draggable={false} decoding="async" onError={() => setMissing(ready)} className="pointer-events-none absolute inset-0 size-full object-fill" />
      : <canvas ref={canvas} aria-hidden className="pointer-events-none absolute inset-0 size-full text-primary" />}
    {note ? <span className="pointer-events-none absolute inset-0 grid place-items-center text-[11px] text-muted-foreground">{note}</span> : null}
    {silences?.map(([from, to], i) => <span key={i} aria-hidden title="Silence"
      className="pointer-events-none absolute inset-y-0 bg-amber-500/15 bg-[repeating-linear-gradient(135deg,transparent_0_4px,rgba(245,158,11,0.18)_4px_6px)]"
      style={{ left: at(from), width: `${Math.max(0, ((to - from) / Math.max(total, 1e-9)) * 100)}%` }} />)}
    <div key={drawn} ref={range} aria-hidden className={cn('absolute inset-y-0 bg-primary/15 shadow-[inset_2px_0_0_var(--primary),inset_-2px_0_0_var(--primary)]', !shown && 'hidden')}
      style={shown ? { left: at(shown[0]), width: `${Math.max(0, ((shown[1] - shown[0]) / total) * 100)}%` } : undefined}>
      <span ref={label} className="pointer-events-none absolute top-1 left-1.5 rounded-full bg-primary px-1.5 font-mono text-[10px] leading-4 whitespace-nowrap text-primary-foreground tabular-nums shadow-sm">
        {shown ? rangeText(shown) : ''}
      </span>
      {onSelect ? <>
        <span data-edge="start" className="group/edge absolute inset-y-0 -left-1.5 w-3 cursor-ew-resize">
          <span aria-hidden className="absolute top-1/2 left-1/2 h-5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary opacity-80 transition-opacity group-hover/edge:opacity-100" />
        </span>
        <span data-edge="end" className="group/edge absolute inset-y-0 -right-1.5 w-3 cursor-ew-resize">
          <span aria-hidden className="absolute top-1/2 left-1/2 h-5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary opacity-80 transition-opacity group-hover/edge:opacity-100" />
        </span>
      </> : null}
    </div>
    {playhead !== null && playhead !== undefined
      ? <span aria-hidden className="pointer-events-none absolute inset-y-0 w-px bg-red-500" style={{ left: at(playhead) }} />
      : null}
  </div>
})
