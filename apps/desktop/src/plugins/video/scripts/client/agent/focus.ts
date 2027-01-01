import { useEffect, useRef } from 'react'
import type { AgentFocus } from '~/lib/agents/focus'
import { eventSentence } from '../../domain/state'
import { scriptsTarget } from '../../contracts/targets'
import type { ScriptsSession } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { scriptsCalls } from '../calls'
import { useScripts, useScriptsView, useSelectedShot, useWorldFocus, type ScriptsViewId } from '../state/hooks'

/**
 * What the agent is told about where the user is (the first line of Bit's State): the view in front, what is selected there and one
 * line about it. The dock publishes it a moment after it changes (debounced), and only when it did change.
 */

/** How long the view must hold still before it is published. */
const PUBLISH_MS = 400

/** The one line about a shot: "Shot 3 · June walks to the counter" (its first event, else its name). */
function shotLine(session: ScriptsSession, derived: DerivedShot): string {
  const first = derived.shot.events[0]
  const words = (first ? first.text.trim() || (first.kind === 'action' ? eventSentence(session, first) : '') : '') || derived.shot.name
  return `Shot ${derived.number} · ${words}`.replace(/\s+/g, ' ').trim()
}

/** The focus for a view, selection and World tab; the same inputs always give the same value (no clock in it, so it can be compared). Pure. */
export function focusOf(
  view: ScriptsViewId, session: ScriptsSession | null, derived: ReadonlyMap<string, DerivedShot>,
  shot: string | null, world: { entity: string | null },
): Omit<AgentFocus, 'at'> {
  const entity = view === 'world' ? session?.entities.find((one) => one.id === world.entity) : undefined
  if (entity) return { area: view, selection: [{ kind: 'entity', id: scriptsTarget.entity(entity.id), label: entity.name }], detail: `${entity.kind === 'place' ? 'Place' : entity.kind === 'object' ? 'Object' : entity.kind === 'outfit' ? 'Outfit' : 'Character'} · ${entity.name}` }
  const picked = view !== 'world' && shot && session ? derived.get(shot) : undefined
  if (picked && session) return { area: view, selection: [{ kind: 'shot', id: scriptsTarget.shot(picked.shot.id), label: `shot ${picked.number}` }], detail: shotLine(session, picked) }
  return { area: view, selection: [], detail: '' }
}

/** Publishes the agent's focus while the dock is open (mount it once, inside the provider). */
export function useScriptsFocus(): void {
  const { sessionId, session, derived } = useScripts()
  const [view] = useScriptsView()
  const [shot] = useSelectedShot()
  const [world] = useWorldFocus()
  const sent = useRef('')
  useEffect(() => {
    const focus = focusOf(view, session, derived, shot, world)
    const key = JSON.stringify(focus)
    if (key === sent.current) return
    const timer = setTimeout(() => {
      sent.current = key
      void Promise.resolve(scriptsCalls.setFocus(sessionId, { ...focus, at: Date.now() })).catch(() => {})
    }, PUBLISH_MS)
    return () => clearTimeout(timer)
  }, [sessionId, view, session, derived, shot, world])
}
