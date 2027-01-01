import { type ReactNode, useContext, useLayoutEffect, useRef, useState } from 'react'
import { stableContext } from '~/lib/stable-context'

const MonacoAriaContext = stableContext<HTMLElement | null>('monaco-aria', null)

/** Announcements belong to the unlocked UI, rather than Monaco's persistent body container. */
export function MonacoAccessibilityBoundary({ children }: { children: ReactNode }) {
  const anchor = useRef<HTMLDivElement>(null)
  const [container, setContainer] = useState<HTMLDivElement | null>(null)

  useLayoutEffect(() => {
    if (!anchor.current) return
    // Monaco clones construction options recursively. Keep its host outside
    // React's managed nodes, whose enumerable fiber properties are cyclic.
    const host = anchor.current.ownerDocument.createElement('div')
    host.dataset.monacoAnnouncements = ''
    anchor.current.appendChild(host)
    setContainer(host)
    return () => {
      for (const region of host.querySelectorAll('[role="alert"], [aria-live]')) region.textContent = ''
      host.replaceChildren()
      host.remove()
    }
  }, [])

  return <MonacoAriaContext.Provider value={container}>
    <div ref={anchor} />
    {children}
  </MonacoAriaContext.Provider>
}

/** Null until the boundary's DOM exists; editors must wait instead of falling back to document.body. */
export function useMonacoAriaContainer() {
  return useContext(MonacoAriaContext)
}
