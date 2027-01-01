import { useCallback, useEffect, useRef } from 'react'
import type { EntityKind, ScriptsItem, ScriptsSession } from '../../contracts/types'
import { useOpenShot, useScripts, useScriptsView, useWorldFocus, type ScriptsViewId } from '../state/hooks'

/**
 * The page follows the agent's `show` tool (agent doc toolsets/video-scripts-core): the tool records an activity whose target is
 * `show:` and a Bit target of the page (`view:shots`, `shot:<id>`, `entity:<id>`, `scene:<id>`, `drawing:<item>`, `take:<item>`,
 * contracts/targets.ts), and once the activity is done the dock moves the page there, but only when the user has not touched the
 * page for a few seconds. Whatever the user is doing is never taken from them.
 */

/** How long the page must have been left alone before the agent's `show` moves it. */
export const IDLE_MS = 8000

/** When the user last pressed a key or the pointer anywhere in the app (the dock watches it while it is open). */
let touched = 0
export const touchedAt = () => touched
export function watchTouches(): () => void {
  const mark = () => { touched = Date.now() }
  const events = ['pointerdown', 'keydown', 'wheel'] as const
  for (const name of events) window.addEventListener(name, mark, { capture: true, passive: true })
  return () => { for (const name of events) window.removeEventListener(name, mark, { capture: true }) }
}

const VIEWS: readonly ScriptsViewId[] = ['script', 'shots', 'world', 'timeline', 'focus']

/** Where a `show` target moves the page. */
export type Move =
  | { to: 'view'; view: ScriptsViewId }
  | { to: 'shot'; shot: string }
  | { to: 'entity'; kind: EntityKind; entity: string }

/** What a `show:<target>` asks for in this session, or null when it names nothing that exists (removed since, or not a target). Pure. */
export function resolveShow(session: ScriptsSession | null, items: readonly ScriptsItem[], targetId: string | null | undefined): Move | null {
  const match = /^show:([a-z]+):(.+)$/.exec(targetId ?? '')
  if (!match || !session) return null
  const [, kind, id] = match
  const entityMove = (entity: string | null): Move | null => {
    const found = session.entities.find((one) => one.id === entity)
    return found ? { to: 'entity', kind: found.kind, entity: found.id } : null
  }
  const shotMove = (shot: string | null): Move | null => session.shots.some((one) => one.id === shot) ? { to: 'shot', shot: shot! } : null
  switch (kind) {
    case 'view': return VIEWS.includes(id as ScriptsViewId) ? { to: 'view', view: id as ScriptsViewId } : null
    case 'scene': return session.scenes.some((one) => one.id === id) ? { to: 'view', view: 'script' } : null
    case 'shot': return shotMove(id!)
    case 'entity': return entityMove(id!)
    case 'drawing': return entityMove(items.find((one) => one.id === id)?.for.entity ?? null)
    case 'take': return shotMove(items.find((one) => one.id === id)?.for.shot ?? null)
    default: return null
  }
}

/** A callback that opens what a `show` target names (true when it moved the page); it keeps its identity, reading the session as it is now. */
export function useFollowShow(): (targetId: string | null | undefined) => boolean {
  const { session, items } = useScripts()
  const [, setView] = useScriptsView()
  const openShot = useOpenShot()
  const [, setWorld] = useWorldFocus()
  const latest = useRef({ session, items, setView, openShot, setWorld })
  useEffect(() => { latest.current = { session, items, setView, openShot, setWorld } })
  return useCallback((targetId) => {
    const { session, items, setView, openShot, setWorld } = latest.current
    const move = resolveShow(session, items, targetId)
    if (!move) return false
    if (move.to === 'view') setView(move.view)
    else if (move.to === 'shot') openShot(move.shot)
    else { setWorld({ kind: move.kind, entity: move.entity }); setView('world') }
    return true
  }, [])
}
