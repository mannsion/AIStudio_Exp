import { useEffect, type RefObject } from 'react'

/** How close to a scrolling area's top or bottom edge (px) a drag starts to scroll it, and the most it scrolls per frame. */
const EDGE = 40
const MAX_STEP = 18

/** How far to scroll (negative: up) for a pointer at `pointer` over an area spanning `start` to `end`: nothing in the middle, faster the nearer the edge. Pure. */
export function edgeScrollDelta(pointer: number, start: number, end: number, edge = EDGE, maxStep = MAX_STEP): number {
  const size = Math.min(edge, (end - start) / 2)
  if (size <= 0 || pointer < start || pointer > end) return 0
  if (pointer < start + size) return -Math.max(1, Math.round(maxStep * (start + size - pointer) / size))
  if (pointer > end - size) return Math.max(1, Math.round(maxStep * (pointer - (end - size)) / size))
  return 0
}

/** The nearest ancestor that scrolls vertically, if any. */
function scrollParentOf(element: HTMLElement): HTMLElement | null {
  for (let parent = element.parentElement; parent; parent = parent.parentElement) {
    if (/(auto|scroll|overlay)/.test(getComputedStyle(parent).overflowY)) return parent
  }
  return null
}

/** While `active`, a drag held near the top or bottom edge of the area `target` scrolls in scrolls it. */
export function useDragAutoScroll(target: RefObject<HTMLElement | null>, active: boolean) {
  useEffect(() => {
    const root = target.current
    const scroller = active && root ? scrollParentOf(root) : null
    if (!scroller) return
    let x = -1
    let y = -1
    let frame = 0
    const track = (event: globalThis.DragEvent) => { x = event.clientX; y = event.clientY }
    const tick = () => {
      const box = scroller.getBoundingClientRect()
      if (x >= box.left && x <= box.right) scroller.scrollTop += edgeScrollDelta(y, box.top, box.bottom)
      frame = requestAnimationFrame(tick)
    }
    document.addEventListener('dragover', track, true)
    frame = requestAnimationFrame(tick)
    return () => { document.removeEventListener('dragover', track, true); cancelAnimationFrame(frame) }
  }, [target, active])
}
