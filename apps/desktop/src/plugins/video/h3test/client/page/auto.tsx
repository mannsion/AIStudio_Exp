import { Repeat } from 'lucide-react'
import { memo, useEffect, useRef } from 'react'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import type { H3RecipeId } from '~/plugins/video/scratch/contracts/types'
import { recipeOf } from '~/plugins/video/scratch/domain/recipes'

/**
 * Auto: the switch beside Render. The run itself is the server's (server/h3run.ts, domain/h3run.ts): saved beside the session,
 * moved on by renders and Bit's turns ending, carried on after a restart, one video at a time and always from the top. The page only
 * switches it and shows where it stands: on (pulsing), paused (the reason, once, as an error), finished.
 */
export const AutoToggle = memo(function AutoToggle({ recipe }: { recipe: H3RecipeId }) {
  const { sessionId, setError, notify } = useScratchActions()
  const on = useScratchSelect((data) => Boolean(data.run?.on))
  const paused = useScratchSelect((data) => data.run && !data.run.on ? data.run.error : null)
  const finished = useScratchSelect((data) => data.run?.finishedAt ?? null)
  const meta = recipeOf(recipe)

  // a pause or the end of the run is said once, when it happens
  const said = useRef({ paused, finished })
  useEffect(() => {
    if (paused && paused !== said.current.paused) setError(paused)
    if (finished && finished !== said.current.finished) notify('Auto finished the run')
    said.current = { paused, finished }
  }, [paused, finished, setError, notify])

  const toggle = () => { void scratchCalls.setAuto(sessionId, !on, recipe).catch((error) => setError(errorMessage(error))) }
  return <button type="button" data-bit-free aria-pressed={on} onClick={toggle}
    title={on
      ? `Auto is on: one video at a time, from the top — Bit writes it, it renders, the next one is cut from it. Click to stop (what renders finishes).`
      : paused ? `Auto paused: ${paused}. Click to carry on with ${meta.label}.`
      : `Auto: Bit writes each prompt, it renders with ${meta.label}, and the next video is cut from that render — one at a time, from the top, until the run is done or you switch it off`}
    className={cn('relative inline-flex h-8 shrink-0 items-center gap-1 border-border px-3 text-sm font-semibold', on ? 'bg-primary text-primary-foreground' : 'hover:bg-accent hover:text-foreground')}>
    <Repeat className={cn('size-3.5', on && 'animate-pulse')} />Auto
    {paused ? <span className="absolute top-1 right-1 size-1.5 rounded-full bg-amber-500" /> : null}
  </button>
})
