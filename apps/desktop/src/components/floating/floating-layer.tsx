import { useEffect } from 'react'
import { usePolicies } from '~/lib/policies/context'
import { FloatingWindowFrame } from './floating-window'
import { floatingStore, reclampFloatingWindows, useFloatingWindows } from './floating-store'

/**
 * Mounted once at the app root. A full-viewport layer that is itself non-interactive
 * (`pointer-events-none`) so it never blocks the app underneath; only the windows it renders
 * (each `pointer-events-auto`) can be clicked, dragged, or resized.
 */
export function FloatingLayer() {
  const policy = usePolicies().ui.floating
  const windows = useFloatingWindows((state) => state.windows)

  useEffect(() => {
    const onResize = () => {
      const viewport = { width: globalThis.innerWidth, height: globalThis.innerHeight }
      floatingStore.setState((state) => ({ ...state, windows: reclampFloatingWindows(state.windows, viewport, policy) }))
    }
    globalThis.addEventListener('resize', onResize)
    onResize()
    return () => globalThis.removeEventListener('resize', onResize)
  }, [policy])

  if (windows.length === 0) return null
  const ordered = windows.slice().sort((a, b) => a.z - b.z)

  return (
    <div className="pointer-events-none fixed inset-0 z-40">
      {ordered.map((window) => <FloatingWindowFrame key={window.id} window={window} />)}
    </div>
  )
}
