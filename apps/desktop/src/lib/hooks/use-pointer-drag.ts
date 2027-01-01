import { type PointerEvent, useCallback, useEffect, useRef } from 'react'

/**
 * A drag with the pointer held: a resize handle, a timeline playhead, a splitter, a slider thumb. It captures the pointer on
 * the element pressed (so the drag goes on past its edge and over iframes), reports the distance from where the press began,
 * and ends on release, cancel or lost capture. It keeps no state: `onMove` runs for every pointer move and should write to
 * the DOM or a ref; change React state only in `onStart` and `onEnd`.
 *
 *   const drag = usePointerDrag({
 *     onStart: () => { widthAtStart.current = panel.current!.offsetWidth },
 *     onMove: ({ dx }) => { panel.current!.style.width = `${widthAtStart.current + dx}px` },
 *     onEnd: ({ dx, moved }) => { if (moved) setWidth(widthAtStart.current + dx) },
 *   })
 *   <div onPointerDown={drag.onPointerDown} className="cursor-col-resize touch-none" />
 *
 * Replaces the `onMouseDown` + `window.addEventListener('mousemove' | 'mouseup')` pairs written by hand (resize handles,
 * scrubbers, the Bulk gallery's box selection). `onPointerDown` is stable; the callbacks may change identity freely (the
 * newest are used). Give the element `touch-none` so touch drags are not taken by scrolling.
 */
export type PointerDragDelta = {
  /** Pointer position now, and where the press began (client px). */
  x: number
  y: number
  startX: number
  startY: number
  /** Distance from the start, px. */
  dx: number
  dy: number
  /** The pointer has moved at least `threshold` px from the start (always true once `onMove` has been called). */
  moved: boolean
}

export function usePointerDrag({ onStart, onMove, onEnd, button = 0, threshold = 0 }: {
  /** The press. Return `false` to refuse the drag (a press on a button inside the handle). */
  onStart?(event: PointerEvent<HTMLElement>): boolean | void
  /** Each pointer move once past `threshold` (the first call comes with the move that crossed it). */
  onMove(delta: PointerDragDelta, event: globalThis.PointerEvent): void
  /** Release (`cancelled` false) or cancel / lost capture / unmount (`cancelled` true). Always called once after a started drag. */
  onEnd?(delta: PointerDragDelta, info: { cancelled: boolean }): void
  /** Mouse button that starts it; default the main one. */
  button?: number
  /** Pixels the pointer must travel before it counts as a drag (a click that stays under it never calls `onMove`); default 0. */
  threshold?: number
}) {
  const latest = useRef({ onStart, onMove, onEnd, button, threshold })
  latest.current = { onStart, onMove, onEnd, button, threshold }
  const stop = useRef<((cancelled: boolean) => void) | null>(null)

  const onPointerDown = useCallback((event: PointerEvent<HTMLElement>) => {
    const { onStart: start, button: wanted, threshold: slop } = latest.current
    if (event.button !== wanted || stop.current) return
    if (start?.(event) === false) return
    const element = event.currentTarget
    const pointer = event.pointerId
    const startX = event.clientX, startY = event.clientY
    let last: PointerDragDelta = { x: startX, y: startY, startX, startY, dx: 0, dy: 0, moved: false }
    try { element.setPointerCapture(pointer) } catch { /* a pointer that is already gone */ }
    const delta = (move: globalThis.PointerEvent, moved: boolean): PointerDragDelta => ({
      x: move.clientX, y: move.clientY, startX, startY, dx: move.clientX - startX, dy: move.clientY - startY, moved,
    })
    const move = (event: globalThis.PointerEvent) => {
      if (event.pointerId !== pointer) return
      const moved = last.moved || Math.hypot(event.clientX - startX, event.clientY - startY) >= slop
      last = delta(event, moved)
      if (moved) latest.current.onMove(last, event)
    }
    const up = (event: globalThis.PointerEvent) => {
      if (event.pointerId !== pointer) return
      last = delta(event, last.moved)
      finish(event.type === 'pointercancel')
    }
    const lost = (event: globalThis.PointerEvent) => { if (event.pointerId === pointer) finish(true) }
    const finish = (cancelled: boolean) => {
      element.removeEventListener('pointermove', move)
      element.removeEventListener('pointerup', up)
      element.removeEventListener('pointercancel', up)
      element.removeEventListener('lostpointercapture', lost)
      try { if (element.hasPointerCapture(pointer)) element.releasePointerCapture(pointer) } catch { /* already released */ }
      stop.current = null
      latest.current.onEnd?.(last, { cancelled })
    }
    element.addEventListener('pointermove', move)
    element.addEventListener('pointerup', up)
    element.addEventListener('pointercancel', up)
    element.addEventListener('lostpointercapture', lost)
    stop.current = finish
  }, [])

  // a drag still going when the component goes ends as cancelled
  useEffect(() => () => stop.current?.(true), [])
  return { onPointerDown }
}
