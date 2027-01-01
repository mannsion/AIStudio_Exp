import { ArrowLeftRight, Columns2, Download, Flame, Pause, Play, Repeat, SquareSplitHorizontal, X, ZoomIn } from 'lucide-react'
import { type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode, type WheelEvent, useCallback, useEffect, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { cn } from '~/lib/utils'
import { SourceBadge } from './theme'

/** One side of a comparison: the picture, its label and, for a source model, its letter (shown as the source's badge). */
export type CompareSide = { src: string; label: string; sourceId?: string | null }
export type CompareMode = 'swipe' | 'side' | 'flicker' | 'diff'
export type CompareDirection = 'left' | 'right' | 'up' | 'down'

const MODES: { value: CompareMode; label: string; key: string; hint: string; icon: ReactNode }[] = [
  { value: 'swipe', label: 'Swipe', key: '1', hint: 'One over the other with a divider you drag', icon: <SquareSplitHorizontal className="size-3.5" /> },
  { value: 'side', label: 'Side by side', key: '2', hint: 'Both pictures next to each other, zoomed together', icon: <Columns2 className="size-3.5" /> },
  { value: 'flicker', label: 'Flicker', key: '3', hint: 'The two pictures alternate in place (Space pauses)', icon: <Repeat className="size-3.5" /> },
  { value: 'diff', label: 'Difference', key: '4', hint: 'Where the pictures differ, as a heat map', icon: <Flame className="size-3.5" /> },
]
const FLICKER_MS = 450
const MAX_ZOOM = 16
/** Pictures larger than this (longest side) are compared at this size: the difference map stays quick. */
const DIFF_EDGE = 3072
/** A pixel counts as changed when any channel moved by more than this (of 255). */
const DIFF_VISIBLE = 12

const clampPan = (value: number, scale: number, size: number) => Math.min(0, Math.max(size * (1 - scale), value))

/**
 * Pan and zoom shared by every stage of the viewer: the transform lives in a ref and is written straight to the DOM of each
 * registered layer, so a wheel turn or a drag touches no React state.
 */
function useSharedZoom() {
  const state = useRef({ scale: 1, x: 0, y: 0 })
  const layers = useRef(new Set<HTMLElement>())
  const readout = useRef<HTMLElement | null>(null)
  const start = useRef({ x: 0, y: 0, width: 1, height: 1 })

  const apply = useCallback(() => {
    const { scale, x, y } = state.current
    for (const layer of layers.current) layer.style.transform = `translate(${x}px, ${y}px) scale(${scale})`
    if (readout.current) readout.current.textContent = `${Math.round(scale * 100)}%`
  }, [])
  const register = useCallback((element: HTMLElement | null) => {
    if (!element) return undefined
    layers.current.add(element)
    apply()
    return () => { layers.current.delete(element) }
  }, [apply])
  const showReadout = useCallback((element: HTMLElement | null) => { readout.current = element; apply() }, [apply])

  /** Zooms by `factor` keeping the point (px, py) of a stage of that size where it is. */
  const zoomAt = useCallback((px: number, py: number, factor: number, width: number, height: number) => {
    const current = state.current
    const scale = Math.min(MAX_ZOOM, Math.max(1, current.scale * factor))
    if (scale === current.scale) return
    const ratio = scale / current.scale
    state.current = scale === 1 ? { scale, x: 0, y: 0 } : { scale, x: clampPan(px - (px - current.x) * ratio, scale, width), y: clampPan(py - (py - current.y) * ratio, scale, height) }
    apply()
  }, [apply])
  const beginPan = useCallback((stage: HTMLElement) => {
    const rect = stage.getBoundingClientRect()
    start.current = { x: state.current.x, y: state.current.y, width: rect.width, height: rect.height }
  }, [])
  const panTo = useCallback((dx: number, dy: number) => {
    const { scale } = state.current
    if (scale <= 1) return
    state.current = { scale, x: clampPan(start.current.x + dx, scale, start.current.width), y: clampPan(start.current.y + dy, scale, start.current.height) }
    apply()
  }, [apply])
  const reset = useCallback(() => { state.current = { scale: 1, x: 0, y: 0 }; apply() }, [apply])
  return { register, showReadout, zoomAt, beginPan, panTo, reset, scale: () => state.current.scale }
}
type Zoom = ReturnType<typeof useSharedZoom>

/** The heat palette of the difference map: black, violet, red, amber, white-yellow. */
const HEAT_STOPS: [number, number, number, number][] = [[0, 0, 0, 0], [0.25, 70, 20, 130], [0.5, 220, 40, 70], [0.78, 250, 180, 30], [1, 255, 252, 210]]
function heatLut(): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 3)
  for (let i = 0; i < 256; i++) {
    const t = i / 255
    let at = 1
    while (at < HEAT_STOPS.length - 1 && t > HEAT_STOPS[at]![0]) at++
    const [t0, r0, g0, b0] = HEAT_STOPS[at - 1]!
    const [t1, r1, g1, b1] = HEAT_STOPS[at]!
    const f = t1 === t0 ? 0 : (t - t0) / (t1 - t0)
    lut[i * 3] = r0 + (r1 - r0) * f
    lut[i * 3 + 1] = g0 + (g1 - g0) * f
    lut[i * 3 + 2] = b0 + (b1 - b0) * f
  }
  return lut
}
const HEAT = heatLut()

type DiffData = { width: number; height: number; magnitude: Uint8ClampedArray; mean: number; changed: number }

const loadImage = (src: string) => new Promise<HTMLImageElement>((resolve, reject) => {
  const image = new Image()
  image.onload = () => resolve(image)
  image.onerror = () => reject(new Error('A picture could not be read.'))
  image.src = src
})

/** The absolute difference of two pictures, the largest channel move per pixel (the second is drawn at the first's size). */
function useDifference(a: string, b: string, enabled: boolean) {
  const [data, setData] = useState<DiffData | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (!enabled) return undefined
    let live = true
    setData(null)
    setError(null)
    void Promise.all([loadImage(a), loadImage(b)]).then(([first, second]) => {
      if (!live) return
      const shrink = Math.min(1, DIFF_EDGE / Math.max(first.naturalWidth, first.naturalHeight))
      const width = Math.max(1, Math.round(first.naturalWidth * shrink))
      const height = Math.max(1, Math.round(first.naturalHeight * shrink))
      const read = (image: HTMLImageElement) => {
        const canvas = document.createElement('canvas')
        canvas.width = width
        canvas.height = height
        const context = canvas.getContext('2d', { willReadFrequently: true })!
        context.drawImage(image, 0, 0, width, height)
        return context.getImageData(0, 0, width, height).data
      }
      const pa = read(first)
      const pb = read(second)
      const magnitude = new Uint8ClampedArray(width * height)
      let sum = 0
      let changed = 0
      for (let i = 0, j = 0; j < magnitude.length; i += 4, j++) {
        const d = Math.max(Math.abs(pa[i]! - pb[i]!), Math.abs(pa[i + 1]! - pb[i + 1]!), Math.abs(pa[i + 2]! - pb[i + 2]!))
        magnitude[j] = d
        sum += d
        if (d > DIFF_VISIBLE) changed++
      }
      setData({ width, height, magnitude, mean: sum / magnitude.length / 255, changed: changed / magnitude.length })
    }).catch((cause: unknown) => { if (live) setError(cause instanceof Error ? cause.message : 'The difference could not be computed.') })
    return () => { live = false }
  }, [a, b, enabled])
  return { data, error }
}

/** The difference map on a canvas: `gain` times the move per pixel, in the heat palette or in grey. */
function DiffCanvas({ data, gain, grey }: { data: DiffData; gain: number; grey: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    element.width = data.width
    element.height = data.height
    const context = element.getContext('2d')!
    const image = context.createImageData(data.width, data.height)
    const out = image.data
    const { magnitude } = data
    for (let j = 0, i = 0; j < magnitude.length; j++, i += 4) {
      const level = Math.min(255, Math.round(magnitude[j]! * gain))
      if (grey) { out[i] = out[i + 1] = out[i + 2] = level } else { out[i] = HEAT[level * 3]!; out[i + 1] = HEAT[level * 3 + 1]!; out[i + 2] = HEAT[level * 3 + 2]! }
      out[i + 3] = 255
    }
    context.putImageData(image, 0, 0)
  }, [data, gain, grey])
  return <canvas ref={canvas} className="size-full object-contain" />
}

/** A layer that takes the shared pan and zoom. */
function Layer({ zoom, children }: { zoom: Zoom; children: ReactNode }) {
  return <div ref={zoom.register} className="absolute inset-0 origin-top-left will-change-transform">{children}</div>
}
const Picture = ({ side }: { side: CompareSide }) => <img src={side.src} alt={side.label} draggable={false} className="size-full object-contain" />

function SideLabel({ side, className }: { side: CompareSide; className?: string }) {
  return <span className={cn('inline-flex max-w-full min-w-0 items-center gap-1.5', className)}>
    {side.sourceId ? <SourceBadge id={side.sourceId} size="xs" /> : null}
    <span className="truncate">{side.label}</span>
  </span>
}
const Tag = ({ side, className }: { side: CompareSide; className?: string }) => <SideLabel side={side} className={cn('pointer-events-none absolute max-w-[45%] rounded bg-black/65 px-1.5 py-0.5 text-[11px] font-medium text-white', className)} />

function save(side: CompareSide) {
  const link = document.createElement('a')
  link.href = side.src
  link.download = `${side.label.replace(/[^\w.-]+/g, '-')}.png`
  document.body.appendChild(link)
  link.click()
  link.remove()
}

/**
 * Two renders, four ways to see what separated them. Swipe: one over the other with a divider you drag. Side by side: both
 * panes zoom and pan together. Flicker: the pictures alternate in place every 450 ms (Space pauses, a click flips when paused).
 * Difference: the absolute difference per pixel as a heat map, with a gain slider. The wheel zooms (every pane the same), a
 * drag pans a zoomed picture, a double click zooms or resets (0).
 * Keys: 1–4 modes, S swaps the sides, Space flicker, + and − zoom, ←/→/↑/↓ move through the caller's neighbours (`onNavigate`:
 * prompts, grid cells), else ←/→ move the swipe divider (always with Shift), Escape closes.
 */
export function CompareViewer({ left, right, onClose, onNavigate, navigateHint, initialMode = 'swipe' }: {
  left: CompareSide
  right: CompareSide
  onClose: () => void
  /** The arrow keys move through what the caller compares (the next prompt, the next cell); without it they move the divider. */
  onNavigate?: (direction: CompareDirection) => void
  /** What the arrows do, shown in the toolbar ("← → previous and next prompt"). */
  navigateHint?: string
  initialMode?: CompareMode
}) {
  const [mode, setMode] = useState<CompareMode>(initialMode)
  const [swapped, setSwapped] = useState(false)
  const [split, setSplit] = useState(50)
  const [flip, setFlip] = useState(false)
  const [playing, setPlaying] = useState(true)
  const [gain, setGain] = useState(8)
  const [grey, setGrey] = useState(false)
  const zoom = useSharedZoom()
  const root = useRef<HTMLDivElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const top = useRef<HTMLDivElement>(null)
  const line = useRef<HTMLDivElement>(null)
  const live = useRef(50)
  const a = swapped ? right : left
  const b = swapped ? left : right
  const difference = useDifference(a.src, b.src, mode === 'diff')

  useEffect(() => { root.current?.focus() }, [])
  useEffect(() => {
    if (mode !== 'flicker' || !playing) return undefined
    const timer = setInterval(() => setFlip((value) => !value), FLICKER_MS)
    return () => clearInterval(timer)
  }, [mode, playing])
  useEffect(() => { live.current = split; show(split) }, [split, mode, swapped])

  function show(percent: number) {
    if (top.current) top.current.style.clipPath = `inset(0 0 0 ${percent}%)`
    if (line.current) line.current.style.left = `${percent}%`
  }
  const at = (clientX: number) => {
    const rect = box.current!.getBoundingClientRect()
    return Math.min(100, Math.max(0, ((clientX - rect.left) / Math.max(1, rect.width)) * 100))
  }
  const divider = usePointerDrag({
    onStart: (event) => { live.current = at(event.clientX); show(live.current) },
    onMove: ({ x }) => { live.current = at(x); show(live.current) },
    onEnd: () => setSplit(live.current),
  })
  const pan = usePointerDrag({
    onStart: (event) => { zoom.beginPan(event.currentTarget) },
    onMove: ({ dx, dy }) => zoom.panTo(dx, dy),
  })
  const grab = (event: PointerEvent<HTMLElement>) => {
    if (mode === 'swipe') {
      const rect = event.currentTarget.getBoundingClientRect()
      const lineX = rect.left + (rect.width * live.current) / 100
      if (zoom.scale() <= 1 || Math.abs(event.clientX - lineX) < 20) { divider.onPointerDown(event); return }
    }
    pan.onPointerDown(event)
  }
  const wheel = (event: WheelEvent<HTMLElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    zoom.zoomAt(event.clientX - rect.left, event.clientY - rect.top, Math.exp(-event.deltaY * 0.0015), rect.width, rect.height)
  }
  const doubleClick = (event: MouseEvent<HTMLElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (zoom.scale() > 1) zoom.reset()
    else zoom.zoomAt(event.clientX - rect.left, event.clientY - rect.top, 3, rect.width, rect.height)
  }
  const zoomCentre = (factor: number) => {
    const rect = (box.current ?? root.current)?.getBoundingClientRect()
    if (rect) zoom.zoomAt(rect.width / 2, rect.height / 2, factor, rect.width, rect.height)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement
    if (target.tagName === 'INPUT' && (target as HTMLInputElement).type !== 'checkbox') { if (event.key === 'Escape') { event.stopPropagation(); onClose() } return }
    const key = event.key.toLowerCase()
    if (event.key === 'Escape') { event.stopPropagation(); onClose(); return }
    const picked = MODES.find((item) => item.key === event.key)
    if (picked) { setMode(picked.value); return }
    if (key === 's') setSwapped((value) => !value)
    else if (key === '0') zoom.reset()
    else if (key === '+' || key === '=') zoomCentre(1.5)
    else if (key === '-') zoomCentre(1 / 1.5)
    else if (event.key === ' ') { event.preventDefault(); if (mode === 'flicker') setPlaying((value) => !value) }
    else if (event.key.startsWith('Arrow')) {
      event.preventDefault()
      const direction = event.key.slice(5).toLowerCase() as CompareDirection
      if (onNavigate && !event.shiftKey) onNavigate(direction)
      else if (direction === 'left') setSplit((value) => Math.max(0, value - (event.shiftKey ? 10 : 2)))
      else if (direction === 'right') setSplit((value) => Math.min(100, value + (event.shiftKey ? 10 : 2)))
    }
  }

  const stage = 'relative min-h-0 flex-1 touch-none overflow-hidden rounded-md bg-muted/50 select-none'
  const zoomProps = { onPointerDown: grab, onWheel: wheel, onDoubleClick: doubleClick }
  const showing = flip ? b : a

  return <div ref={root} tabIndex={-1} onKeyDown={onKeyDown} className="flex h-full min-h-0 flex-col gap-2 outline-none" data-merge="compare">
    <div className="flex flex-wrap items-center gap-2">
      <div role="radiogroup" aria-label="Compare view" className="flex gap-1 rounded-md border border-border bg-muted/40 p-0.5">
        {MODES.map((item) => <button key={item.value} type="button" role="radio" aria-checked={mode === item.value} onClick={() => setMode(item.value)} title={`${item.hint} (${item.key})`}
          className={cn('flex items-center gap-1 rounded px-2 py-1 text-small transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50', mode === item.value ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>
          {item.icon}{item.label}
        </button>)}
      </div>
      <Button type="button" variant="outline" size="xs" onClick={() => setSwapped(!swapped)} title="Swap the sides (S)"><ArrowLeftRight className="size-3" />Swap</Button>
      {mode === 'flicker' ? <Button type="button" variant="outline" size="xs" onClick={() => setPlaying(!playing)} title="Pause or play the flicker (Space)">
        {playing ? <Pause className="size-3" /> : <Play className="size-3" />}{playing ? 'Pause' : 'Play'}
      </Button> : null}
      {mode === 'diff' ? <>
        <label className="flex items-center gap-1.5 text-small text-muted-foreground" title="How much the differences are amplified">Gain
          <input type="range" min={1} max={40} step={1} value={gain} onChange={(event) => setGain(Number(event.target.value))} aria-label="Difference gain" className="h-1 w-28 accent-primary" />
          <span className="w-8 text-foreground tabular-nums">{gain}×</span>
        </label>
        <Button type="button" variant="outline" size="xs" onClick={() => setGrey(!grey)} title="Heat colours or grey">{grey ? 'Grey' : 'Heat'}</Button>
      </> : null}
      <span className="ml-auto flex items-center gap-1.5">
        <span className="flex items-center gap-1 text-small text-muted-foreground tabular-nums" title="Zoom (wheel; 0 resets, + and − step)"><ZoomIn className="size-3" /><span ref={zoom.showReadout}>100%</span></span>
        <Button type="button" variant="ghost" size="xs" onClick={zoom.reset} title="Back to 100% (0)">Reset</Button>
        <Button type="button" variant="ghost" size="xs" onClick={() => { save(left); setTimeout(() => save(right), 250) }} title="Download both pictures"><Download className="size-3" />Both</Button>
        <Button type="button" variant="ghost" size="icon-sm" onClick={onClose} aria-label="Close the comparison" title="Close (Esc)"><X className="size-4" /></Button>
      </span>
    </div>
    <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5 text-small text-muted-foreground">
      <SideLabel side={a} className="font-medium text-foreground" /><span>against</span><SideLabel side={b} className="font-medium text-foreground" />
      <span className="ml-auto truncate text-[11px]">
        {mode === 'swipe' ? 'Drag the divider' : mode === 'flicker' ? 'Click to flip while paused' : mode === 'diff' && difference.data
          ? `Mean difference ${(difference.data.mean * 100).toFixed(2)}% · ${(difference.data.changed * 100).toFixed(1)}% of pixels differ visibly` : null}
        {navigateHint ? ` · ${navigateHint}` : null}
      </span>
    </div>

    {mode === 'side'
      ? <div className="grid min-h-0 flex-1 grid-cols-1 gap-2 sm:grid-cols-2">
        {[a, b].map((side, index) => <figure key={index} className="flex min-h-0 flex-col gap-1">
          <div className={cn(stage, 'cursor-grab')} {...zoomProps}><Layer zoom={zoom}><Picture side={side} /></Layer></div>
          <figcaption className="flex justify-center text-small font-medium"><SideLabel side={side} /></figcaption>
        </figure>)}
      </div>
      : mode === 'swipe'
        ? <div ref={box} className={cn(stage, 'cursor-ew-resize')} {...zoomProps}>
          <Layer zoom={zoom}><Picture side={a} /></Layer>
          <div ref={top} className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${split}%)` }}><Layer zoom={zoom}><Picture side={b} /></Layer></div>
          <div ref={line} className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.5)]" style={{ left: `${split}%` }}>
            <span className="absolute top-1/2 left-1/2 grid size-7 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-white text-black shadow-md"><ArrowLeftRight className="size-3.5" /></span>
          </div>
          <Tag side={a} className="top-2 left-2" /><Tag side={b} className="top-2 right-2" />
        </div>
        : mode === 'flicker'
          ? <div className={cn(stage, 'cursor-grab')} {...zoomProps} onClick={() => { if (!playing) setFlip((value) => !value) }}>
            <Layer zoom={zoom}>
              <div className={cn('absolute inset-0', flip && 'invisible')}><Picture side={a} /></div>
              <div className={cn('absolute inset-0', !flip && 'invisible')}><Picture side={b} /></div>
            </Layer>
            <Tag side={showing} className="top-2 left-1/2 -translate-x-1/2 text-[12px]" />
          </div>
          : <div className={cn(stage, 'cursor-grab')} {...zoomProps}>
            {difference.data ? <Layer zoom={zoom}><DiffCanvas data={difference.data} gain={gain} grey={grey} /></Layer>
              : <p className="absolute inset-0 grid place-items-center text-small text-muted-foreground" role="status">{difference.error ?? 'Reading the pictures…'}</p>}
          </div>}
  </div>
}
