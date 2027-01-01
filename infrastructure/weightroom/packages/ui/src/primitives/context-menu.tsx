import { type KeyboardEvent, type MouseEvent, type ReactNode, useRef, useState } from 'react'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from './dropdown-menu.tsx'

/**
 * A right-click menu around anything focusable. `@radix-ui/react-context-menu` is not a dependency,
 * so this opens the DropdownMenu at the pointer (a zero-size trigger placed there). Also opens from
 * the keyboard (Shift+F10, the Context Menu key) at the focused element, and gives focus back to it.
 * The wrapper adds no box (`display: contents`).
 */
export function ContextMenu({ menu, children }: { menu: ReactNode; children: ReactNode }) {
  const [at, setAt] = useState<{ x: number; y: number } | null>(null)
  const returnTo = useRef<HTMLElement | null>(null)

  const openAt = (x: number, y: number) => {
    returnTo.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
    setAt({ x, y })
  }
  const onContextMenu = (event: MouseEvent) => {
    event.preventDefault()
    openAt(event.clientX, event.clientY)
  }
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'ContextMenu' && !(event.key === 'F10' && event.shiftKey)) return
    event.preventDefault()
    const box = (event.target as HTMLElement).getBoundingClientRect()
    openAt(box.left + Math.min(box.width / 2, 32), box.top + Math.min(box.height / 2, 32))
  }

  return (
    <div className="contents" onContextMenu={onContextMenu} onKeyDown={onKeyDown}>
      {children}
      <DropdownMenu open={at !== null} onOpenChange={(open) => !open && setAt(null)}>
        <DropdownMenuTrigger asChild>
          <span aria-hidden className="pointer-events-none fixed size-0" style={{ left: at?.x ?? 0, top: at?.y ?? 0 }} />
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="start"
          sideOffset={0}
          onCloseAutoFocus={(event) => {
            event.preventDefault()
            returnTo.current?.focus()
          }}
        >
          {at && menu}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}
