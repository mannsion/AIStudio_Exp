import { memo, type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { useSelectedRow } from '../rows/selection'
import { clockText, segmentAt, type StringModel } from './model'
import { stringPlay } from './play'
import { LANE, SegmentView } from './segment'
import type { TimeView } from './time-view'

/** The track's bands, top to bottom: the playhead's handle, the lane (`LANE`), the ruler, the zoom bar: 71 px under the border. */
export const GUTTER = 6
const RULER = 10
const BAR = 11
/** Segments sit at their place less a whole number of these, so no left grows past what layout holds (1000+ rows zoomed in). */
const CHUNK = 1 << 20
/** The rows drawn move in steps of this many. */
const STEP = 8

type Layout = { pps: number; from: number; to: number; origin: number }
const sameLayout = (a: Layout, b: Layout) => a.pps === b.pps && a.from === b.from && a.to === b.to && a.origin === b.origin

/** The rows drawn: those in the window and half a width either side, in steps, so a scroll draws nothing new most of the time. */
function layoutOf(view: TimeView, model: StringModel): Layout {
  const count = model.segments.length
  const origin = Math.floor(view.scroll / CHUNK) * CHUNK
  if (!count || view.width <= 0) return { pps: view.pps, from: 0, to: 0, origin }
  const pad = view.width / 2
  const from = Math.floor(segmentAt(model, Math.max(0, view.at(-pad))) / STEP) * STEP
  const to = Math.min(count, Math.ceil((segmentAt(model, view.at(view.width + pad)) + 1) / STEP) * STEP)
  return { pps: view.pps, from, to, origin }
}

/** Label steps in seconds (labels at least 44 px apart) and tick steps (at least 6 px apart, each dividing its label step). */
const MAJORS = [1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 18000]
const MINORS = [1 / 24, 0.5, 1, 5, 10, 30, 60, 300, 600, 1800, 3600]

function rulerSteps(pps: number): { major: number; minor: number } {
  const major = MAJORS.find((step) => step * pps >= 44) ?? MAJORS[MAJORS.length - 1]!
  // a tick every second once labels are 5 s apart or more; half seconds and frames only between second labels
  const minor = MINORS.find((step) => step < major && step * pps >= 6 && (step >= 1 || major === 1) && Math.abs(major / step - Math.round(major / step)) < 1e-6) ?? major
  return { major, minor }
}

/** The ruler at the window as it is: labelled ticks the full height with their time to the right, small ticks that keep out of the labels. */
function drawRuler(canvas: HTMLCanvasElement, view: TimeView) {
  const ratio = window.devicePixelRatio || 1
  const width = Math.max(0, Math.round(view.width))
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(RULER * ratio)) {
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(RULER * ratio)
  }
  const context = canvas.getContext('2d')
  if (!context) return
  context.setTransform(ratio, 0, 0, ratio, 0, 0)
  context.clearRect(0, 0, width, RULER)
  if (!width || !view.total) return
  // the theme's colour and face, read off the canvas's own style
  const style = getComputedStyle(canvas)
  context.fillStyle = style.color
  context.font = `500 9px ${style.fontFamily}`
  const { major, minor } = rulerSteps(view.pps)
  const end = Math.min(view.total, view.at(width))
  const labels: [number, number][] = []
  for (let k = Math.floor(view.at(0) / major); k * major <= end + 1e-9; k++) {
    const x = Math.round(view.x(k * major))
    const text = clockText(k * major, { tenths: false, round: true })
    context.globalAlpha = 0.5
    context.fillRect(x, 0, 1, RULER)
    context.globalAlpha = 0.9
    context.fillText(text, x + 3, RULER - 1.5)
    labels.push([x, x + 6 + context.measureText(text).width])
  }
  context.globalAlpha = 0.45
  let label = 0
  for (let k = Math.floor(view.at(0) / minor); k * minor <= end + 1e-9; k++) {
    const seconds = k * minor
    if (Math.abs(seconds / major - Math.round(seconds / major)) < 1e-6) continue
    const x = Math.round(view.x(seconds))
    while (label < labels.length && labels[label]![1] < x) label++
    if (label < labels.length && labels[label]![0] <= x) continue
    context.fillRect(x, 0, 1, 3)
  }
  context.globalAlpha = 1
}

/** The zoom bar's thumb: the window's place and share of the whole string. */
function placeThumb(element: HTMLElement, view: TimeView) {
  if (!view.total || !view.width) {
    element.style.visibility = 'hidden'
    return
  }
  const width = Math.min(view.width, Math.max(16, (view.span / view.total) * view.width))
  const left = Math.min(view.width - width, Math.max(0, (view.start / view.total) * view.width))
  element.style.visibility = 'visible'
  element.style.width = `${width}px`
  element.style.transform = `translate3d(${left}px,0,0)`
}

/** The selected row's outline; a row picked elsewhere (the rows view, Bit) comes into a zoomed window. */
const Selection = memo(function Selection({ model, layout, view }: { model: StringModel; layout: Layout; view: TimeView }) {
  const selected = useSelectedRow()
  const latest = useRef(model)
  latest.current = model
  useEffect(() => {
    const index = selected === null ? undefined : latest.current.index.get(selected)
    const picked = index === undefined ? undefined : latest.current.segments[index]
    if (picked) view.reveal(picked.start, picked.start + picked.length)
  }, [selected, view])
  const index = selected === null ? undefined : model.index.get(selected)
  const segment = index === undefined ? undefined : model.segments[index]
  if (!segment) return null
  const left = Math.round(segment.start * layout.pps) - layout.origin
  const right = Math.round((segment.start + segment.length) * layout.pps) - layout.origin
  return <span aria-hidden className="pointer-events-none absolute inset-y-0 z-10 rounded-[2px] ring-2 ring-primary ring-inset" style={{ left, width: Math.max(2, right - left) }} />
})

/**
 * The string across the timeline: the lane of segments (only the rows near the window are drawn, placed by their start in the
 * string), the ruler under it, the zoom bar, the playhead and one hover tooltip. Scrolling, zooming, the playhead and the
 * tooltip move the page's layers directly (the ruler is a canvas); React draws again only when the zoom changes or the window
 * reaches other rows. Ctrl+wheel (or a pinch) zooms around the pointer, the wheel scrolls a zoomed string, the ruler and the
 * strip above the lane seek (dragging scrubs), a row's segment shows the row, a double-click plays from it.
 */
export const Track = memo(function Track({ model, view, sessionId, onPlay, onScrub }: {
  model: StringModel
  view: TimeView
  sessionId: string
  /** A double-clicked row plays the string from `seconds`. */
  onPlay: (seconds: number) => void
  /** A seek on the ruler begins (the player opens on the frame). */
  onScrub: () => void
}) {
  const root = useRef<HTMLDivElement>(null)
  const content = useRef<HTMLDivElement>(null)
  const ruler = useRef<HTMLCanvasElement>(null)
  const thumb = useRef<HTMLDivElement>(null)
  const head = useRef<HTMLDivElement>(null)
  const tip = useRef<HTMLDivElement>(null)
  const latest = useRef(model)
  latest.current = model
  const scrubbing = useRef(false)
  const hovered = useRef({ index: -1, width: 0 })
  const [layout, setLayout] = useState(() => layoutOf(view, model))
  /** The layout on screen: its origin places the layer of segments. */
  const shown = useRef(layout)

  const painter = useMemo(() => {
    const placeHead = (seconds: number) => {
      const element = head.current
      if (!element) return
      const x = Math.round(view.x(seconds))
      element.style.transform = `translate3d(${x}px,0,0)`
      element.style.visibility = stringPlay.get().mapped && view.total > 0 && x >= -1 && x <= view.width + 1 ? 'visible' : 'hidden'
    }
    /** Everything React does not draw, at the window as it is now. */
    const paint = () => {
      if (ruler.current) drawRuler(ruler.current, view)
      if (content.current) content.current.style.transform = `translate3d(${shown.current.origin - view.scroll}px,0,0)`
      if (thumb.current) placeThumb(thumb.current, view)
      placeHead(stringPlay.time())
    }
    /** The window changed: a new zoom (or a far scroll) waits for React to draw its rows, a scroll moves what is drawn now. */
    const draw = () => {
      const next = layoutOf(view, latest.current)
      const now = shown.current
      if (!sameLayout(next, now)) {
        setLayout(next)
        if (next.pps !== now.pps || next.origin !== now.origin) return
      }
      paint()
    }
    return { placeHead, draw }
  }, [view])

  useLayoutEffect(() => {
    const offView = view.subscribe(painter.draw)
    const offTime = stringPlay.onTime((seconds) => {
      // a playing playhead pages a zoomed window on (never while the ruler is dragged)
      if (stringPlay.get().playing && !scrubbing.current) view.follow(seconds)
      painter.placeHead(seconds)
    })
    const offState = stringPlay.subscribe(() => painter.placeHead(stringPlay.time()))
    return () => {
      offView()
      offTime()
      offState()
    }
  }, [view, painter])

  // what React drew is on screen: the layers follow it, and catch up with the window if it moved since
  useLayoutEffect(() => {
    shown.current = layout
    painter.draw()
  }, [layout, painter])

  // another string: rows added or moved, lengths changed, takes chosen
  useLayoutEffect(() => {
    hovered.current.index = -1
    if (!view.measure(view.width, model.total)) painter.draw()
  }, [model, view, painter])

  useLayoutEffect(() => {
    const element = root.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => { if (entry) view.measure(entry.contentRect.width, latest.current.total) })
    observer.observe(element)
    view.measure(element.getBoundingClientRect().width, latest.current.total)
    return () => observer.disconnect()
  }, [view])

  // the wheel listens natively: zooming must keep the page itself from zooming, and React's wheel listener cannot
  useEffect(() => {
    const element = root.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? view.width : 1
      if (event.ctrlKey || event.metaKey) {
        event.preventDefault()
        view.zoomAt(Math.exp(-(event.deltaY || event.deltaX) * unit * 0.002), event.clientX - element.getBoundingClientRect().left)
        return
      }
      if (view.fit) return
      const delta = (Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY) * unit
      if (!delta) return
      event.preventDefault()
      view.scrollBy(delta)
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [view])

  // the ruler and the strip above the lane seek, and dragging scrubs; the press fixes where the track is
  const trackBox = useRef<DOMRect | null>(null)
  const seekAt = (clientX: number) => {
    const box = trackBox.current
    if (box) stringPlay.seek(Math.min(latest.current.total, Math.max(0, view.at(clientX - box.left))))
  }
  const scrub = usePointerDrag({
    onStart: (event) => {
      const box = root.current?.getBoundingClientRect()
      if (!box || !latest.current.total) return false
      event.preventDefault()
      trackBox.current = box
      onScrub()
      scrubbing.current = true
      seekAt(event.clientX)
    },
    onMove: ({ x }) => seekAt(x),
    onEnd: () => { scrubbing.current = false },
  })

  const pressLane = (event: ReactPointerEvent<HTMLDivElement>) => {
    // a segment is a button of its own: only the lane's empty end seeks
    if (event.target instanceof Element && event.target.closest('[data-segment]')) return
    scrub.onPointerDown(event)
  }

  const unhover = () => {
    hovered.current.index = -1
    if (tip.current) tip.current.style.opacity = '0'
  }
  const hover = (event: ReactPointerEvent<HTMLDivElement>) => {
    const element = tip.current
    const box = root.current?.getBoundingClientRect()
    if (!element || !box || event.pointerType === 'touch' || event.buttons) { unhover(); return }
    const current = latest.current
    const x = event.clientX - box.left
    const seconds = view.at(x)
    const index = seconds >= 0 && seconds < current.total ? segmentAt(current, seconds) : -1
    const segment = index >= 0 ? current.segments[index] : undefined
    if (!segment) { unhover(); return }
    const seen = hovered.current
    if (seen.index !== index) {
      element.textContent = segment.label
      seen.index = index
      seen.width = element.offsetWidth
    }
    element.style.transform = `translate3d(${Math.round(Math.max(0, Math.min(view.width - seen.width, x - seen.width / 2)))}px,0,0)`
    element.style.opacity = '1'
  }

  // the zoom bar: a press on its thumb scrolls, on an end zooms; elsewhere it centres the window there
  const bar = useRef<{ box: DOMRect; part: string; at: number; from: number; to: number } | null>(null)
  const barSeconds = (box: DOMRect, clientX: number) => Math.min(view.total, Math.max(0, ((clientX - box.left) / Math.max(1, box.width)) * view.total))
  const dragBar = usePointerDrag({
    onStart: (event) => {
      if (!view.total) return false
      event.preventDefault()
      const box = event.currentTarget.getBoundingClientRect()
      const part = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-part]')?.dataset.part : undefined
      const at = barSeconds(box, event.clientX)
      if (!part) {
        view.centerOn(at)
        return false
      }
      bar.current = { box, part, at, from: view.start, to: view.start + view.span }
    },
    onMove: ({ x }) => {
      const press = bar.current
      if (!press) return
      const seconds = barSeconds(press.box, x)
      if (press.part === 'start') view.setRange(Math.min(seconds, press.to - view.minSpan), press.to)
      else if (press.part === 'end') view.setRange(press.from, Math.max(seconds, press.from + view.minSpan))
      else view.scrollTo(press.from + seconds - press.at)
    },
    onEnd: () => { bar.current = null },
  })

  const items: ReactNode[] = []
  for (let i = layout.from; i < layout.to && i < model.segments.length; i++) {
    const segment = model.segments[i]!
    const left = Math.round(segment.start * layout.pps) - layout.origin
    const right = Math.round((segment.start + segment.length) * layout.pps) - layout.origin
    items.push(<SegmentView key={segment.rowId} segment={segment} left={left} width={Math.max(1, right - left)} first={i === 0} sessionId={sessionId} onPlay={onPlay} />)
  }

  return <div ref={root} role="group" aria-label="Rows by length" data-bit-free className="relative min-w-0 flex-1 touch-none select-none">
    <div aria-hidden onPointerDown={scrub.onPointerDown} className="absolute inset-x-0 top-0 cursor-pointer" style={{ height: GUTTER }} />
    <div onPointerDown={pressLane} onPointerMove={hover} onPointerLeave={unhover} className="absolute inset-x-0 overflow-hidden bg-muted/40" style={{ top: GUTTER, height: LANE }}>
      <div ref={content} className="absolute inset-y-0 left-0 will-change-transform">
        {items}
        <Selection model={model} layout={layout} view={view} />
      </div>
    </div>
    <canvas ref={ruler} aria-hidden onPointerDown={scrub.onPointerDown} title="Click or drag to move the playhead" className="absolute left-0 w-full cursor-pointer text-muted-foreground" style={{ top: GUTTER + LANE, height: RULER }} />
    <div onPointerDown={dragBar.onPointerDown} onDoubleClick={() => view.fitAll()} title="Drag to scroll, drag an end to zoom, double-click to fit the whole string"
      className="absolute inset-x-0" style={{ top: GUTTER + LANE + RULER, height: BAR }}>
      <span aria-hidden className="pointer-events-none absolute inset-x-0 top-1/2 h-[3px] -translate-y-1/2 rounded-full bg-muted" />
      <div ref={thumb} data-part="thumb" className="group invisible absolute inset-y-0 left-0 cursor-grab active:cursor-grabbing">
        <span aria-hidden className="pointer-events-none absolute inset-x-0 top-1/2 h-[5px] -translate-y-1/2 rounded-full bg-muted-foreground/35 transition-colors group-hover:bg-muted-foreground/60" />
        <span data-part="start" className="absolute inset-y-0 left-0 w-1.5 cursor-ew-resize" />
        <span data-part="end" className="absolute inset-y-0 right-0 w-1.5 cursor-ew-resize" />
      </div>
    </div>
    <div ref={head} aria-hidden className="pointer-events-none invisible absolute top-0 left-0 z-20 w-px bg-red-500" style={{ height: GUTTER + LANE + RULER }}>
      <span className="absolute top-0 left-1/2 h-[7px] w-[9px] -translate-x-1/2 bg-red-500 [clip-path:polygon(0_0,100%_0,100%_55%,50%_100%,0_55%)]" />
    </div>
    <div ref={tip} role="tooltip" className="pointer-events-none absolute bottom-[calc(100%+6px)] left-0 z-40 rounded-md border border-border bg-popover px-2 py-1 text-[11px] whitespace-nowrap text-popover-foreground tabular-nums opacity-0 shadow-md transition-opacity duration-100" />
  </div>
})
