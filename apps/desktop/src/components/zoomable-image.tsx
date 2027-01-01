import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent, type WheelEvent } from 'react'
import { cn } from '~/lib/utils'
import { usePolicies } from '~/lib/policies/context'
import type { AppPolicies } from '~/lib/policies/schema'

/**
 * An image that fits its box (centered, aspect ratio kept, at any box size, at
 * the largest round 10% that fits)
 * and zooms: click zooms to actual size at the point clicked (twice the fit
 * size when that would be smaller) and clicks back to fit, the wheel zooms
 * around the cursor, and a zoomed image drags to pan, clamped so it never
 * leaves gaps it does not have to (smaller than the box, it stays centered). `zoom` is 'fit' or a scale; the parent
 * owns it (to reset on a new image, show a percentage, offer buttons).
 */
export type Zoom = 'fit' | number

/**
 * The next zoom stop from `scale` (+1 in, -1 out), on round percentages: steps of 10% up to 200%,
 * 25% up to 400%, 50% above. 53% steps to 60% or 50%.
 */
export function zoomStop(scale: number, direction: 1 | -1, policy: AppPolicies['ui']['zoom']): number {
  const percent = scale * 100
  const step = (at: number) => policy.stops.find((stop) => stop.below === null || at < stop.below)!.step
  const size = step(percent + direction * 0.01)
  const next = direction > 0 ? (Math.floor(percent / size + 1e-6) + 1) * size : (Math.ceil(percent / size - 1e-6) - 1) * size
  return Math.min(policy.max, Math.max(policy.min, next / 100))
}

type Size = { width: number; height: number }

export function useElementSize<T extends HTMLElement>() {
  const ref = useRef<T | null>(null)
  const [size, setSize] = useState<Size>({ width: 0, height: 0 })
  useLayoutEffect(() => {
    const element = ref.current
    if (!element) return
    const update = () => setSize({ width: element.clientWidth, height: element.clientHeight })
    update()
    const observer = new ResizeObserver(update)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return { ref, size }
}

/** Offset of an image `length` long in a box `space` long: centered when it fits, else clamped so no gap shows. */
const place = (offset: number, length: number, space: number) => length <= space ? (space - length) / 2 : Math.min(0, Math.max(space - length, offset))

export function ZoomableImage({ src, alt, zoom, onZoomChange, onScale, className }: {
  src: string
  alt: string
  zoom: Zoom
  onZoomChange: (zoom: Zoom) => void
  /** The scale shown (fit or zoomed), for a percentage readout. */
  onScale?: (scale: number) => void
  className?: string
}) {
  const policy = usePolicies().ui.zoom
  const { ref: boxRef, size: box } = useElementSize<HTMLDivElement>()
  // The loaded size belongs to one src, so a new image never shows with the old one's size.
  const [loaded, setLoaded] = useState<(Size & { src: string }) | null>(null)
  const natural = loaded?.src === src ? loaded : null
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; start: { x: number; y: number }; moved: boolean } | null>(null)

  useEffect(() => { setOffset({ x: 0, y: 0 }) }, [src])

  // A zoom set from outside (buttons, keys) zooms around the middle of what is shown.
  const fromHere = useRef(false)
  const shown = useRef({ left: 0, top: 0, scale: 1 })
  useEffect(() => {
    if (fromHere.current) { fromHere.current = false; return }
    if (zoom === 'fit' || !natural) return setOffset({ x: 0, y: 0 })
    const { left: oldLeft, top: oldTop, scale: oldScale } = shown.current
    const centerX = (box.width / 2 - oldLeft) / oldScale
    const centerY = (box.height / 2 - oldTop) / oldScale
    setOffset({ x: box.width / 2 - centerX * zoom, y: box.height / 2 - centerY * zoom })
    // only when the zoom changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoom])

  // Fit is the largest round 10% that fits (53% shows at 50%), at least 10%, so + and − step from round numbers.
  const fit = natural && box.width && box.height ? Math.max(policy.min, Math.floor(Math.min(box.width / natural.width, box.height / natural.height) / policy.fitStep + 1e-9) * policy.fitStep) : 1
  const scale = zoom === 'fit' ? fit : zoom
  const width = (natural?.width ?? 0) * scale
  const height = (natural?.height ?? 0) * scale
  const left = place(offset.x, width, box.width)
  const top = place(offset.y, height, box.height)

  useEffect(() => { onScale?.(scale) }, [scale, onScale])
  useEffect(() => { shown.current = { left, top, scale } })

  /** Zoom to `next`, keeping the image point under (px, py) in the box where it is. */
  const zoomAt = useCallback((next: Zoom, px: number, py: number) => {
    if (!natural) return
    const target = next === 'fit' ? fit : Math.min(policy.max, Math.max(policy.min, next))
    fromHere.current = true
    if (next === 'fit') {
      onZoomChange('fit')
      setOffset({ x: 0, y: 0 })
      return
    }
    const imageX = (px - left) / scale
    const imageY = (py - top) / scale
    setOffset({ x: px - imageX * target, y: py - imageY * target })
    onZoomChange(target)
  }, [natural, fit, left, top, scale, onZoomChange, policy])

  const point = (event: { clientX: number; clientY: number }) => {
    const rect = boxRef.current!.getBoundingClientRect()
    return { x: event.clientX - rect.left, y: event.clientY - rect.top }
  }

  function onPointerDown(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !natural) return
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { x: event.clientX, y: event.clientY, start: { x: left, y: top }, moved: false }
  }

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    const current = drag.current
    if (!current) return
    const dx = event.clientX - current.x
    const dy = event.clientY - current.y
    if (!current.moved && Math.hypot(dx, dy) < policy.dragThreshold) return
    current.moved = true
    if (zoom !== 'fit') setOffset({ x: current.start.x + dx, y: current.start.y + dy })
  }

  function onPointerUp(event: PointerEvent<HTMLDivElement>) {
    const current = drag.current
    drag.current = null
    if (!current || current.moved || !natural) return
    // A click: fit → actual size (or twice the fit when actual is smaller) at that point; zoomed → fit.
    const { x, y } = point(event)
    zoomAt(zoom === 'fit' ? (fit < 1 ? 1 : fit * policy.clickScale) : 'fit', x, y)
  }

  function onWheel(event: WheelEvent<HTMLDivElement>) {
    if (!natural) return
    const { x, y } = point(event)
    zoomAt(scale * Math.pow(policy.wheelBase, -event.deltaY), x, y)
  }

  const zoomed = zoom !== 'fit'
  return (
    <div
      ref={boxRef}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={() => { drag.current = null }}
      onWheel={onWheel}
      className={cn('relative size-full touch-none overflow-hidden select-none', zoomed ? 'cursor-grab active:cursor-grabbing' : 'cursor-zoom-in', className)}
    >
      <img
        src={src}
        alt={alt}
        draggable={false}
        onLoad={(event) => setLoaded({ src, width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
        style={natural ? { width, height, transform: `translate(${left}px, ${top}px)` } : { opacity: 0 }}
        className="absolute top-0 left-0 max-w-none origin-top-left"
      />
    </div>
  )
}
