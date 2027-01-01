import { type PointerEvent as ReactPointerEvent, useRef } from 'react'
import { cn } from '~/lib/utils'

export type ResizerProps = {
  orientation: 'x' | 'y'
  onDelta: (delta: number) => void
  /** Once a drag ends (release, cancel, lost capture) and after each arrow-key step: save the size here, so `onDelta` only moves the DOM. */
  onEnd?: () => void
  className?: string
}

export function Resizer({ orientation, onDelta, onEnd, className }: ResizerProps) {
  const last = useRef(0)
  const dragging = useRef(false)

  function onPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    last.current = orientation === 'x' ? event.clientX : event.clientY
    dragging.current = true
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  function end() {
    if (!dragging.current) return
    dragging.current = false
    onEnd?.()
  }

  function onPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
    const current = orientation === 'x' ? event.clientX : event.clientY
    onDelta(current - last.current)
    last.current = current
  }

  function onPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    end()
  }

  return (
    <div
      role='separator'
      tabIndex={0}
      aria-label={orientation === 'x' ? 'Resize panel width' : 'Resize panel height'}
      aria-orientation={orientation === 'x' ? 'vertical' : 'horizontal'}
      onKeyDown={(event) => {
        const decrease = orientation === 'x' ? 'ArrowLeft' : 'ArrowUp'
        const increase = orientation === 'x' ? 'ArrowRight' : 'ArrowDown'
        if (event.key !== decrease && event.key !== increase) return
        event.preventDefault()
        onDelta((event.key === increase ? 1 : -1) * (event.shiftKey ? 40 : 10))
        onEnd?.()
      }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={end}
      onLostPointerCapture={end}
      className={cn(
        'z-10 shrink-0 touch-none bg-transparent transition-colors hover:bg-sidebar-ring/40 focus-visible:bg-sidebar-ring/60 focus-visible:outline-none',
        orientation === 'x' ? 'w-1 cursor-col-resize' : 'h-1 cursor-row-resize',
        className,
      )}
    />
  )
}
