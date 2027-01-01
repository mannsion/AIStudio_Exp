import { useLayoutEffect, useRef, useState } from 'react'
import { VisionOverlay } from '~/components/vision'
import type { VisionRecord } from '~/lib/vision/types'

/**
 * Vision's overlay on the picture a zoomable image shows: it follows that `<img>` (fit, zoom and pan move it by its style)
 * and is clipped to the viewer's box, so a zoomed picture never draws over the toolbar. Place it as a sibling of the
 * zoomable image inside the viewer's box. It finds the picture from its own box: a parent's ref is not attached yet when a
 * child's layout effect first runs, so measuring from here works on first open.
 */
export function PictureOverlay({ record, resetKey }: { record: VisionRecord | null | undefined; resetKey?: string }) {
  const own = useRef<HTMLDivElement | null>(null)
  const [rect, setRect] = useState<{ left: number; top: number; width: number; height: number } | null>(null)
  useLayoutEffect(() => {
    const root = own.current?.parentElement
    if (!root) return
    const measure = () => {
      const image = root.querySelector('img')
      if (!image) return setRect(null)
      const outer = root.getBoundingClientRect()
      const box = image.getBoundingClientRect()
      setRect((last) => {
        const next = { left: box.left - outer.left, top: box.top - outer.top, width: box.width, height: box.height }
        return last && last.left === next.left && last.top === next.top && last.width === next.width && last.height === next.height ? last : next
      })
    }
    measure()
    const observer = new MutationObserver(measure)
    observer.observe(root, { attributes: true, attributeFilter: ['style', 'src'], childList: true, subtree: true })
    const resize = new ResizeObserver(measure)
    resize.observe(root)
    return () => { observer.disconnect(); resize.disconnect() }
  }, [resetKey])
  return <div ref={own} className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden>
    {rect?.width && record ? <div className="absolute" style={rect}><VisionOverlay record={record} fit="fill" /></div> : null}
  </div>
}
