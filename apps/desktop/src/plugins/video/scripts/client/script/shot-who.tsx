/*
 * The "who is where" line of a shot block: one short phrase for each character present at the start of the shot, such as
 * "June · booth by the window · sitting · both hands on the white coffee mug · grey uniform".
 */
import { memo, useMemo } from 'react'
import type { EntityState, HandState, ScriptsSession } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { nameOf } from '../../domain/state'
import { useScripts } from '../state/hooks'

const FREE: HandState = { action: 'free', target: null }
const HAND_VERB: Record<HandState['action'], string> = { free: '', holding: 'holding', touching: 'touching', resting: 'resting on' }

/** What the hands do: "both hands holding the cup", "left hand holding the cup", or nothing when both are free. */
function handsOf(session: ScriptsSession, state: EntityState): string {
  const left = state.hands?.left ?? FREE
  const right = state.hands?.right ?? FREE
  const say = (hand: HandState) => `${HAND_VERB[hand.action]} ${hand.target ? nameOf(session, hand.target).toLowerCase() : 'something'}`
  const same = left.action !== 'free' && left.action === right.action && left.target === right.target
  if (same) return `both hands ${say(left)}`
  return [left.action !== 'free' ? `left hand ${say(left)}` : '', right.action !== 'free' ? `right hand ${say(right)}` : ''].filter(Boolean).join(', ')
}

function phrase(session: ScriptsSession, state: EntityState): string {
  // someone heard but not seen: only where the voice comes from
  if (state.offscreen) return [nameOf(session, state.entity), 'off screen, heard only', state.where?.zone ? `from ${nameOf(session, state.where.zone).toLowerCase()}` : ''].filter(Boolean).join(' · ')
  const where = state.where?.on ? `on ${nameOf(session, state.where.on).toLowerCase()}` : state.where?.zone ? nameOf(session, state.where.zone).toLowerCase() : ''
  const wearing = (state.wearing ?? []).map((id) => nameOf(session, id).toLowerCase()).join(', ')
  return [nameOf(session, state.entity), where, state.posture, handsOf(session, state), wearing].filter(Boolean).join(' · ')
}

export const ShotWho = memo(function ShotWho({ derived }: { derived: DerivedShot }) {
  const { session } = useScripts()
  const lines = useMemo(() => {
    if (!session) return []
    return Object.values(derived.states.start)
      .filter((state) => state.present && session.entities.find((entity) => entity.id === state.entity)?.kind === 'character')
      .map((state) => ({ id: state.entity, text: phrase(session, state) }))
  }, [session, derived.states.start])
  if (lines.length === 0) return null
  return (
    <div className="space-y-0.5 border-l-2 border-border/70 pl-2 text-small text-muted-foreground" aria-label="Who is where at the start">
      {lines.map((line) => <p key={line.id}>{line.text}</p>)}
    </div>
  )
})
