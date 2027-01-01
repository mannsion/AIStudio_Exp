import { type PointerEvent, useEffect, useRef } from 'react'
import { cn } from '~/lib/utils'

const GLIDE_MS = 200

/**
 * A gallery tile's title (app.css `.tile-title`): one line, cut with an ellipsis, that never moves by itself. To read a
 * long one, hold Ctrl (⌘ on a Mac), press on it and drag sideways: moving right brings its end into view and moving left
 * takes it back, counted from wherever the press began. The pointer is held meanwhile, so the drag goes on past the tile's
 * edge. A title that fits never moves; one that was moved glides back to its start when the pointer leaves it.
 */
export function TileTitle({ text, className }: { text: string; className?: string }) {
  const box = useRef<HTMLSpanElement>(null)
  const line = useRef<HTMLSpanElement>(null)
  const offset = useRef(0)
  const drag = useRef<{ pointer: number; x: number; from: number; gain: number; max: number } | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const place = (value: number, glide: boolean) => {
    const element = line.current
    if (!element) return
    offset.current = value
    element.style.transition = glide ? `transform ${GLIDE_MS}ms ease-out` : ''
    element.style.transform = value ? `translateX(${-value}px)` : ''
  }
  /** Back to the start, and cut with an ellipsis again once there. */
  const settle = () => {
    if (drag.current || !box.current?.dataset.scrub) return
    place(0, true)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => { if (!drag.current && box.current) delete box.current.dataset.scrub }, GLIDE_MS)
  }
  // another title starts at its start
  useEffect(() => {
    window.clearTimeout(timer.current)
    drag.current = null
    place(0, false)
    if (box.current) delete box.current.dataset.scrub
  }, [text])
  useEffect(() => () => window.clearTimeout(timer.current), [])

  const onPointerDown = (event: PointerEvent<HTMLSpanElement>) => {
    const element = line.current, outer = box.current
    if (event.button !== 0 || !(event.ctrlKey || event.metaKey) || !element || !outer) return
    // what is cut off: with the ellipsis on, scrollWidth is the whole line; once shown, the line is its own width
    const max = outer.dataset.scrub ? element.offsetWidth - outer.clientWidth : element.scrollWidth - element.clientWidth
    if (max <= 1) return
    event.preventDefault()
    event.stopPropagation()
    event.currentTarget.setPointerCapture(event.pointerId)
    window.clearTimeout(timer.current)
    outer.dataset.scrub = 'drag'
    // a long title moves faster than the pointer: three quarters of the bar's width shows all of it
    drag.current = { pointer: event.pointerId, x: event.clientX, from: offset.current, gain: Math.max(1, max / (outer.clientWidth * 0.75)), max }
  }
  const onPointerMove = (event: PointerEvent<HTMLSpanElement>) => {
    const current = drag.current
    if (!current || event.pointerId !== current.pointer) return
    place(Math.min(current.max, Math.max(0, current.from + (event.clientX - current.x) * current.gain)), false)
  }
  const onPointerEnd = (event: PointerEvent<HTMLSpanElement>) => {
    const current = drag.current, outer = box.current
    if (!current || event.pointerId !== current.pointer || !outer) return
    drag.current = null
    outer.dataset.scrub = 'shown'
    // let go outside the title: back to its start (inside, it stays until the pointer leaves)
    const rect = outer.getBoundingClientRect()
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) settle()
  }

  return <span
    ref={box}
    className={cn('tile-title min-w-0 flex-1', className)}
    onPointerDown={onPointerDown}
    onPointerMove={onPointerMove}
    onPointerUp={onPointerEnd}
    onPointerCancel={onPointerEnd}
    onPointerLeave={settle}
  ><span ref={line} className="tile-title-inner">{text}</span></span>
}
