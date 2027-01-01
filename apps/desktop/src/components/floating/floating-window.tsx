import { Maximize2, Minimize2, X } from 'lucide-react'
import { useRef, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from 'react'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'
import { usePolicies } from '~/lib/policies/context'
import {
  closeFloatingWindow,
  focusFloatingWindow,
  moveFloatingWindow,
  toggleFloatingMaximized,
  type FloatingGeometry,
  type FloatingWindow,
} from './floating-store'

type Edge = 'n' | 's' | 'e' | 'w' | 'ne' | 'nw' | 'se' | 'sw'

const EDGES: Array<{ edge: Edge; className: string }> = [
  { edge: 'n', className: 'top-0 right-2 left-2 h-1.5 cursor-ns-resize' },
  { edge: 's', className: 'bottom-0 right-2 left-2 h-1.5 cursor-ns-resize' },
  { edge: 'w', className: 'top-2 bottom-2 left-0 w-1.5 cursor-ew-resize' },
  { edge: 'e', className: 'top-2 bottom-2 right-0 w-1.5 cursor-ew-resize' },
  // Corners render after edges so they win the hit test where the strips above overlap.
  { edge: 'nw', className: 'top-0 left-0 size-2.5 cursor-nwse-resize' },
  { edge: 'se', className: 'bottom-0 right-0 size-2.5 cursor-nwse-resize' },
  { edge: 'ne', className: 'top-0 right-0 size-2.5 cursor-nesw-resize' },
  { edge: 'sw', className: 'bottom-0 left-0 size-2.5 cursor-nesw-resize' },
]

function isControl(target: EventTarget | null) {
  return target instanceof Element && Boolean(target.closest('button, input, textarea, select, a'))
}

function resizedGeometry(edge: Edge, origin: FloatingGeometry, dx: number, dy: number): Partial<FloatingGeometry> {
  const next: Partial<FloatingGeometry> = {}
  if (edge.includes('e')) next.width = origin.width + dx
  if (edge.includes('s')) next.height = origin.height + dy
  if (edge.includes('w')) { next.width = origin.width - dx; next.x = origin.x + dx }
  if (edge.includes('n')) { next.height = origin.height - dy; next.y = origin.y + dy }
  return next
}

/** Batches drag/resize pointer moves into one store update per frame, instead of one per pointermove event. */
function usePendingMove(id: string) {
  const policy = usePolicies().ui.floating
  const pending = useRef<Partial<FloatingGeometry> | null>(null)
  const frame = useRef<number | null>(null)
  const flush = () => {
    frame.current = null
    const update = pending.current
    pending.current = null
    if (update) moveFloatingWindow(id, update, policy)
  }
  const schedule = (update: Partial<FloatingGeometry>) => {
    pending.current = { ...pending.current, ...update }
    if (frame.current === null) frame.current = requestAnimationFrame(flush)
  }
  /** Apply what is pending now (the end of a drag must not lose its last move). */
  const commit = () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current)
    flush()
  }
  return { schedule, commit }
}

export function FloatingWindowFrame({ window }: { window: FloatingWindow }) {
  const policy = usePolicies().ui.floating
  const drag = useRef<{ pointerId: number; startX: number; startY: number; originX: number; originY: number } | null>(null)
  const resize = useRef<{ pointerId: number; edge: Edge; startX: number; startY: number; origin: FloatingGeometry } | null>(null)
  const { schedule, commit } = usePendingMove(window.id)
  const reducedMotion = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches

  function endInteraction() {
    commit()
    drag.current = null
    resize.current = null
    document.body.classList.remove('select-none')
  }

  function onHeaderPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !event.isPrimary || window.maximized || isControl(event.target)) return
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, originX: window.x, originY: window.y }
    document.body.classList.add('select-none')
  }

  function onHeaderPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const session = drag.current
    if (!session || session.pointerId !== event.pointerId) return
    schedule({ x: session.originX + (event.clientX - session.startX), y: session.originY + (event.clientY - session.startY) })
  }

  function onHeaderPointerEnd(event: ReactPointerEvent<HTMLDivElement>) {
    if (!drag.current || drag.current.pointerId !== event.pointerId) return
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    endInteraction()
  }

  function onHeaderDoubleClick(event: ReactMouseEvent<HTMLDivElement>) {
    if (isControl(event.target)) return
    toggleFloatingMaximized(window.id)
  }

  function startResize(edge: Edge) {
    return (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 || !event.isPrimary || window.maximized) return
      event.currentTarget.setPointerCapture(event.pointerId)
      resize.current = {
        pointerId: event.pointerId, edge, startX: event.clientX, startY: event.clientY,
        origin: { x: window.x, y: window.y, width: window.width, height: window.height },
      }
      document.body.classList.add('select-none')
    }
  }

  function onResizePointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const session = resize.current
    if (!session || session.pointerId !== event.pointerId) return
    schedule(resizedGeometry(session.edge, session.origin, event.clientX - session.startX, event.clientY - session.startY))
  }

  function onResizePointerEnd(event: ReactPointerEvent<HTMLDivElement>) {
    if (!resize.current || resize.current.pointerId !== event.pointerId) return
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    endInteraction()
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key !== 'Escape') return
    event.stopPropagation()
    closeFloatingWindow(window.id)
  }

  const Icon = window.icon
  const rect = window.maximized
    ? { left: policy.maximizedInset, top: policy.maximizedInset, width: `calc(100vw - ${policy.maximizedInset * 2}px)`, height: `calc(100vh - ${policy.maximizedInset * 2}px)` }
    : { left: window.x, top: window.y, width: window.width, height: window.height }

  return (
    <div
      role="dialog"
      aria-modal="false"
      aria-label={window.title}
      onPointerDown={() => focusFloatingWindow(window.id)}
      onKeyDown={onKeyDown}
      style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height, zIndex: window.z }}
      className={cn(
        'pointer-events-auto absolute flex flex-col overflow-hidden rounded-lg border border-border bg-popover text-popover-foreground shadow-2xl',
        !reducedMotion && 'animate-in fade-in zoom-in-95 duration-150',
      )}
    >
      <div
        onPointerDown={onHeaderPointerDown}
        onPointerMove={onHeaderPointerMove}
        onPointerUp={onHeaderPointerEnd}
        onPointerCancel={onHeaderPointerEnd}
        onDoubleClick={onHeaderDoubleClick}
        style={{ height: policy.headerHeight }}
        className={cn(
          'flex shrink-0 items-center gap-1.5 border-b border-border bg-popover px-2 text-small font-medium',
          !window.maximized && 'touch-none cursor-grab',
        )}
      >
        {Icon ? <Icon className="size-3.5 shrink-0 text-muted-foreground" /> : null}
        <span className="min-w-0 flex-1 truncate">{window.title}</span>
        {window.actions ? <div className="flex shrink-0 items-center gap-0.5">{window.actions}</div> : null}
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={window.maximized ? 'Restore' : 'Maximize'}
          onClick={() => toggleFloatingMaximized(window.id)}
        >
          {window.maximized ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
        </Button>
        <Button variant="ghost" size="icon-sm" aria-label="Close" onClick={() => closeFloatingWindow(window.id)}>
          <X className="size-3.5" />
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-hidden">{window.content}</div>
      {!window.maximized && EDGES.map(({ edge, className }) => (
        <div
          key={edge}
          aria-hidden="true"
          onPointerDown={startResize(edge)}
          onPointerMove={onResizePointerMove}
          onPointerUp={onResizePointerEnd}
          onPointerCancel={onResizePointerEnd}
          className={cn('absolute touch-none', className)}
        />
      ))}
    </div>
  )
}
