import { ChevronLeft, ChevronRight, Clapperboard, RotateCw } from 'lucide-react'
import { useMemo } from 'react'
import { Button } from '~/components/ui/button'
import { InlineName } from '~/components/ui/inline-name'
import { shotStatus } from '../../domain/derive'
import { StatusPill } from '../kit/status'
import { useDerived, useOpenShot, useRunning, useScripts } from '../state/hooks'

/** The one primary button: Make the take when the shot has none, Rerun when it has one. Off, with the first problem as its tooltip, until the shot is ready. */
export function RerunButton({ shotId, label }: { shotId: string; label?: string }) {
  const { index, actions } = useScripts()
  const derived = useDerived(shotId)
  if (!derived) return null
  const hasTake = (index.takesByShot.get(shotId)?.length ?? 0) > 0
  const problem = derived.problems.find((one) => one.level === 'error')
  const reason = derived.ready ? undefined : problem ? `${problem.message} ${problem.fix}` : 'The shot is not ready yet.'
  const Icon = hasTake ? RotateCw : Clapperboard
  return <span title={reason} className="inline-flex">
    <Button size="sm" disabled={!derived.ready} onClick={() => void actions.rerun(shotId)}>
      <Icon className="size-3.5" />{hasTake ? label ?? 'Rerun' : 'Make the take'}
    </Button>
  </span>
}

/** scene › shot, the shot's name, the neighbours, its status and the button that makes the next take. */
export function FocusHeader({ shotId }: { shotId: string }) {
  const { session, items, actions } = useScripts()
  const derived = useDerived(shotId)
  const open = useOpenShot()
  const running = useRunning()

  // Every shot in story order, to step to the one before and the one after.
  const order = useMemo(() => (session ? session.scenes.flatMap((scene) => session.shots.filter((shot) => shot.scene === scene.id).map((shot) => shot.id)) : []), [session])
  if (!session || !derived) return null
  const at = order.indexOf(shotId)
  const previous = at > 0 ? order[at - 1] : null
  const next = at >= 0 && at < order.length - 1 ? order[at + 1] : null
  const status = shotStatus(derived, items, running)

  return <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-border/60 px-3 py-2">
    <div className="flex min-w-0 items-center gap-1">
      <Button variant="ghost" size="icon-sm" aria-label="Previous shot" disabled={!previous} onClick={() => previous && open(previous)}><ChevronLeft className="size-3.5" /></Button>
      <Button variant="ghost" size="icon-sm" aria-label="Next shot" disabled={!next} onClick={() => next && open(next)}><ChevronRight className="size-3.5" /></Button>
    </div>
    <div className="flex min-w-0 flex-1 items-center gap-1.5 text-ui">
      <span className="shrink-0 text-muted-foreground" title={derived.scene.title}>Scene {derived.sceneNumber}</span>
      <span className="text-muted-foreground" aria-hidden>›</span>
      <span className="shrink-0 text-muted-foreground">Shot {derived.number}</span>
      <InlineName value={derived.shot.name ?? ''} ariaLabel="Shot name" allowEmpty placeholder="Name this shot" className="min-w-0 font-medium"
        onRename={(name) => actions.change({ type: 'shot.update', id: shotId, patch: { name } })} />
    </div>
    <StatusPill status={status} />
    <RerunButton shotId={shotId} />
  </header>
}
