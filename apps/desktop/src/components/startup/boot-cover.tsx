import { START_SCREEN } from '~/desktop/start-screen'
import { useContext, useLayoutEffect, useState, useSyncExternalStore, type ReactNode } from 'react'
import { stableContext } from '~/lib/stable-context'

/**
 * The app's one loading screen. The root owns a single opaque cover; nothing else renders a loading
 * screen. While any gate is waiting for its first answer it holds the cover, and content that loads
 * during boot (tabs, the workspace tree, plugin views) extends it, so the cover lifts once, onto a
 * finished app. Its spinner is a single element for the whole boot, so it never remounts.
 *
 * - `gate` holds raise the cover (app-level transitions: startup, storage, setup, opening a workspace).
 * - `content` holds only extend a cover that is already showing; after the app is revealed they do nothing.
 *
 * Holds register and release in layout effects, so a gate handing over to the next one, or to the app,
 * happens within one commit, before the browser paints.
 */
type HoldKind = 'gate' | 'content'

function createBootCover() {
  let holds = 0
  let shown = true // the cover is part of the server-rendered page
  const listeners = new Set<() => void>()
  const notify = () => { for (const listener of listeners) listener() }
  return {
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener) } },
    held: () => holds > 0,
    rendered(visible: boolean) { shown = visible },
    hold(kind: HoldKind): (() => void) | undefined {
      if (kind === 'content' && !shown) return undefined
      holds++
      notify()
      let released = false
      return () => { if (released) return; released = true; holds--; notify() }
    },
  }
}

type BootCoverStore = ReturnType<typeof createBootCover>
const BootCoverContext = stableContext<BootCoverStore | null>('boot-cover', null)

export function BootCover({ children }: { children: ReactNode }) {
  const [cover] = useState(createBootCover)
  const held = useSyncExternalStore(cover.subscribe, cover.held, () => true)
  const [hydrated, setHydrated] = useState(false)
  // Children's layout effects (their holds) run before this one, so the first client frame keeps the cover.
  useLayoutEffect(() => { setHydrated(true) }, [])
  const visible = held || !hydrated
  useLayoutEffect(() => { cover.rendered(visible) }, [cover, visible])
  return <BootCoverContext.Provider value={cover}>{children}{visible ? <CoverScreen /> : null}</BootCoverContext.Provider>
}

/** Hold the cover while `active`. Gates use `gate`; content loading during boot uses `content`. */
export function useBootHold(active: boolean, kind: HoldKind = 'content') {
  const cover = useContext(BootCoverContext)
  useLayoutEffect(() => (active && cover ? cover.hold(kind) : undefined), [active, kind, cover])
}

/** What a gate renders while it waits for its first answer: nothing visible, the cover stays up. */
export function GateHold() {
  useBootHold(true, 'gate')
  return null
}

function CoverScreen() {
  return <div className="fixed inset-0 z-[2147483647]" dangerouslySetInnerHTML={{ __html: START_SCREEN }} />
}
