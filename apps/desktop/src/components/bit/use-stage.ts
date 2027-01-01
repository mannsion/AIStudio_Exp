import { useEffect, useRef, useState } from 'react'
import { usePolicies } from '~/lib/policies/context'
import type { BitAdapter } from './adapter'
import { prefersReducedMotion } from './motion'
import { type Beat, sameStaged, Stage } from './stage'

/** The user's own edit just went to a view's state (a click on a fader, a drag onto the rack): it shows at once. */
let lastUserEdit = 0
const USER_WINDOW_MS = 1500
/** The agent's changes still arriving a moment after its turn ended are Bit's too. */
const GRACE_MS = 2000

/** Marks the user's own edit (call it as the edit goes out): the change it brings shows at once, never staged for Bit. */
export function markUserEdit() { lastUserEdit = Date.now() }

/**
 * A view's state as the view shows it: a staged copy of `live` (stage.ts), kept per `key` (the subject: a session).
 * While the agent's turn runs (and shortly after), a change the agent made becomes beats that Bit performs, each part of it
 * appearing as Bit performs it, within the `bit` policy's lag and queue bounds; the user's own edits (`markUserEdit`), the first
 * load and a switched-off avatar (or reduced motion) show every change at once. `live` is compared field by field, so build it
 * from values the queries keep (the same arrays) and it may be a fresh object on every render.
 */
export function useStage<S extends object, B extends Beat<S>>(adapter: Pick<BitAdapter<S, B>, 'diff'>, key: string, live: S | null, options: { agentRunning: boolean; animate: boolean }): { stage: Stage<S, B> | null; shown: S | null } {
  const policy = usePolicies().bit
  const settings = useRef(policy)
  settings.current = policy
  const holder = useRef<{ key: string; stage: Stage<S, B> } | null>(null)
  const ran = useRef(0)
  const [, tick] = useState(0)

  // when the agent last worked (Infinity while it does)
  if (options.agentRunning) ran.current = Infinity
  else if (ran.current === Infinity) ran.current = Date.now()

  if (live && (!holder.current || holder.current.key !== key)) {
    // a change shows within three holds of being made
    holder.current = { key, stage: new Stage(live, adapter.diff, () => ({ maxLagMs: settings.current.holdMs * 3, queueMax: settings.current.queueMax })) }
  }
  const stage = holder.current && live ? holder.current.stage : null
  if (stage && live && !sameStaged(stage.target, live)) {
    const agent = options.animate && !prefersReducedMotion() && Date.now() < ran.current + GRACE_MS && Date.now() - lastUserEdit > USER_WINDOW_MS
    stage.update(live, agent ? 'agent' : 'user')
  }
  // the avatar went off (or motion is reduced) with beats pending: everything shows now
  const animating = options.animate && !prefersReducedMotion()
  if (stage && !animating && stage.pending.length) stage.flush()

  useEffect(() => {
    if (!stage) return
    let timer: ReturnType<typeof setTimeout> | undefined
    // a beat nobody performed in time commits itself
    const arm = () => {
      clearTimeout(timer)
      const next = stage.nextDeadline()
      if (next === null) return
      timer = setTimeout(() => { stage.expire(); arm() }, Math.max(20, next - Date.now()))
    }
    const offs = [stage.on('beats', arm), stage.on('shown', () => { arm(); tick((n) => n + 1) }), stage.on('flush', () => { arm(); tick((n) => n + 1) })]
    arm()
    return () => { clearTimeout(timer); for (const off of offs) off() }
  }, [stage])

  return { stage, shown: stage?.shown ?? null }
}
