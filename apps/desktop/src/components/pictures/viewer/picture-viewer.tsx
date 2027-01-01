import { ChevronLeft, ChevronRight, Expand, Info, Shrink, Trash2, ZoomIn, ZoomOut } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { PictureDragGrip } from '~/components/pictures/drag'
import { Button } from '~/components/ui/button'
import { VisionToggles } from '~/components/vision'
import { type Zoom, ZoomableImage, zoomStop } from '~/components/zoomable-image'
import type { DraggedPicture, PictureMetadata } from '~/lib/pictures/types'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { useRemembered } from '~/store/app-store'
import { typingTarget } from './helpers'
import { PictureDetails } from './metadata-view'
import { PictureOverlay } from './picture-overlay'

/** Stepping through a set of pictures; the parent owns which one shows. A missing step hides its button. */
export type PictureSteps = { previous?(): void; next?(): void; index?: number; total?: number }

/** Children placed over the picture itself: the box follows the `<img>` as it fits, zooms and pans (found from this box, like PictureOverlay). */
function PictureBoxOverlay({ resetKey, children }: { resetKey: string; children: ReactNode }) {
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
      const next = { left: box.left - outer.left, top: box.top - outer.top, width: box.width, height: box.height }
      // state changes only when the box really moved
      setRect((last) => last && last.left === next.left && last.top === next.top && last.width === next.width && last.height === next.height ? last : next)
    }
    measure()
    const observer = new MutationObserver(measure)
    observer.observe(root, { attributes: true, attributeFilter: ['style', 'src'], childList: true, subtree: true })
    const resize = new ResizeObserver(measure)
    resize.observe(root)
    return () => { observer.disconnect(); resize.disconnect() }
  }, [resetKey])
  return <div ref={own} className="pointer-events-none absolute inset-0 overflow-hidden">
    {rect?.width ? <div className="absolute" style={rect}>{children}</div> : null}
  </div>
}

/**
 * The one picture viewer. The picture fits its box and zooms (click, wheel, drag to pan; 0/F fit, 1 actual size, + −
 * zoom); the vision overlay follows it (layers in the toolbar, remembered); ← → step; Del deletes; M shows the picture's
 * details beside it (tabs; its JSON opens from their `{}`). State (zoom) starts again whenever `src` changes, with the keyboard on the viewer. Fill the parent:
 * it is `h-full`, so give it a window or a sized box.
 *
 * `stage` replaces the picture area (the zoomable picture and its overlays) with the caller's own, e.g. Detail's compare; the
 * steps buttons stay. `overlay` is drawn over the picture's own box, following zoom and pan (Model Studio's masks): it is
 * sized to the picture, its coordinates are the picture's, and it takes no pointer events unless its content asks for them.
 * Keep both memoized in the caller when it renders often. `details={false}` leaves the details to the page (its own pane shows
 * them): no (i) button, panel or M key.
 */

export function PictureViewer({ src, metadata, title, subtitle, steps, actions, drag, onDelete, stage, overlay, details = true, className }: {
  src: string
  /** missing while loading: the picture still shows, without overlay or sections */
  metadata: PictureMetadata | null
  title: string
  subtitle?: string
  steps?: PictureSteps
  /** the plugin's own toolbar buttons */
  actions?: ReactNode
  /** pictures the drag grip carries; none (null) hides the grip */
  drag?: DraggedPicture[] | null
  onDelete?(): void
  /** replaces the picture area */
  stage?: ReactNode
  /** drawn over the picture's box, following zoom and pan */
  overlay?: ReactNode
  /** false: the page shows the picture's details itself */
  details?: boolean
  className?: string
}) {
  const policies = usePolicies()
  const [zoom, setZoom] = useState<Zoom>('fit')
  const [scale, setScale] = useState(1)
  const [shown, remember] = useRemembered('pictures.viewer.metadata', '')
  const showMetadata = details && shown === 'on'
  const focusRef = useRef<HTMLDivElement | null>(null)

  // A new picture starts fitted, with the keyboard on the viewer.
  useEffect(() => {
    setZoom('fit')
    focusRef.current?.focus({ preventScroll: true })
  }, [src])

  /** + and − step through round percentages (53% → 60% or 50%). */
  const zoomStep = (direction: 1 | -1) => setZoom(zoomStop(scale, direction, policies.ui.zoom))
  const toggleMetadata = () => remember(showMetadata ? '' : 'on')
  const vision = metadata?.vision

  return <div
    ref={focusRef}
    tabIndex={-1}
    className={cn('flex h-full min-h-0 flex-col outline-none', className)}
    onKeyDown={(event) => {
      if (typingTarget(event.target) || event.ctrlKey || event.metaKey || event.altKey) return
      if (event.key === 'Delete' || event.key === 'Backspace') { if (onDelete) { event.preventDefault(); onDelete() } return }
      const keys: Record<string, () => void> = {
        ArrowLeft: () => steps?.previous?.(), ArrowRight: () => steps?.next?.(),
        '0': () => setZoom('fit'), f: () => setZoom('fit'), '1': () => setZoom(1),
        '+': () => zoomStep(1), '=': () => zoomStep(1), '-': () => zoomStep(-1),
        ...(details ? { m: toggleMetadata } : {}),
      }
      const action = keys[event.key]
      if (action) { event.preventDefault(); action() }
    }}
  >
    <div className="flex min-h-0 flex-1">
      <div className="relative min-h-0 min-w-0 flex-1 bg-black/85">
        {stage ?? <>
          <ZoomableImage src={src} alt={title} zoom={zoom} onZoomChange={setZoom} onScale={setScale} />
          <PictureOverlay record={vision} resetKey={src} />
          {overlay ? <PictureBoxOverlay resetKey={src}>{overlay}</PictureBoxOverlay> : null}
        </>}
        {steps?.previous ? <Button size="icon-sm" variant="secondary" aria-label="Previous picture" title="Previous (←)" onClick={steps.previous} className="absolute top-1/2 left-2 -translate-y-1/2 opacity-70 shadow hover:opacity-100"><ChevronLeft className="size-4" /></Button> : null}
        {steps?.next ? <Button size="icon-sm" variant="secondary" aria-label="Next picture" title="Next (→)" onClick={steps.next} className="absolute top-1/2 right-2 -translate-y-1/2 opacity-70 shadow hover:opacity-100"><ChevronRight className="size-4" /></Button> : null}
      </div>
      {showMetadata ? <aside aria-label="Picture details" className="min-h-0 w-[min(24rem,45%)] shrink-0 border-l border-border">
        <PictureDetails metadata={metadata} />
      </aside> : null}
    </div>
    <div className="@container flex shrink-0 flex-nowrap items-center gap-2 overflow-hidden border-t border-border px-3 py-1.5 text-small">
      {drag?.length ? <PictureDragGrip items={drag} /> : null}
      <span className="min-w-0 flex-1 truncate" title={subtitle ? `${title}\n${subtitle}` : title}>
        {title}{subtitle ? <span className="ml-2 text-[11px] text-muted-foreground">{subtitle}</span> : null}
      </span>
      {steps?.index !== undefined && steps.total ? <span className="shrink-0 font-mono text-[10px] text-muted-foreground">{steps.index + 1}/{steps.total}</span> : null}
      {metadata?.width ? <span className="shrink-0 font-mono text-[10px] text-muted-foreground @max-[44rem]:hidden">{metadata.width}×{metadata.height}</span> : null}
      <Button size="icon-sm" variant="ghost" aria-label="Zoom out" title="Zoom out (−)" onClick={() => zoomStep(-1)}><ZoomOut className="size-3.5" /></Button>
      <span className="w-10 shrink-0 text-center font-mono text-[10px] text-muted-foreground @max-[38rem]:hidden">{Math.round(scale * 100)}%</span>
      <Button size="icon-sm" variant="ghost" aria-label="Zoom in" title="Zoom in (+)" onClick={() => zoomStep(1)}><ZoomIn className="size-3.5" /></Button>
      <Button size="icon-sm" variant={zoom === 'fit' ? 'secondary' : 'ghost'} aria-label="Fit to window" title="Fit (0)" onClick={() => setZoom('fit')}><Shrink className="size-3.5" /></Button>
      <Button size="icon-sm" variant={zoom === 1 ? 'secondary' : 'ghost'} aria-label="Actual size" title="Actual size (1)" onClick={() => setZoom(1)}><Expand className="size-3.5" /></Button>
      {vision?.state === 'ready' ? <VisionToggles /> : null}
      {actions}
      {details ? <Button size="icon-sm" variant={showMetadata ? 'secondary' : 'ghost'} aria-label="Show details" aria-pressed={showMetadata} title="Details (M)" onClick={toggleMetadata}><Info className="size-3.5" /></Button> : null}
      {onDelete ? <Button size="icon-sm" variant="ghost" aria-label="Delete picture" title="Delete (Del)" onClick={onDelete} className="text-muted-foreground hover:bg-destructive/10 hover:text-destructive"><Trash2 className="size-3.5" /></Button> : null}
    </div>
  </div>
}
