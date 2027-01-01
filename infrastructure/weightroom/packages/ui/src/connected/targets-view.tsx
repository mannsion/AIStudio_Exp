import { usePersistentScroll, usePersistentState } from '../lib/persistent-state.ts'
import { useTargetPlan, useTargets } from '../../../react/mod.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { TargetPlanChecklist } from '../components/target-plan-checklist.tsx'

export type TargetsViewProps = {
  /** lets a host (e.g. `ModelManager`) jump to Browse pre-filtered for a missing role */
  onFindForRole?: (targetId: string, role: string) => void
  className?: string
}

/** What a host's registered consumers (ComfyUI workflows, Strata) need, and what's installed for each; the chosen target and scroll are remembered. */
export function TargetsView({ onFindForRole, className }: TargetsViewProps) {
  const targets = useTargets()
  const [selected, setSelected] = usePersistentState<string | undefined>('targets.selected', undefined)
  const activeId = selected ?? targets.data?.[0]?.id
  const plan = useTargetPlan(activeId)
  const scrollRef = usePersistentScroll('targets', { ready: plan.isSuccess, scope: activeId ?? '' })

  if (targets.isPending) return <Spinner className={className} />
  if (targets.isError) return <ErrorState message={targets.error.message} onRetry={() => targets.refetch()} className={className} />

  return (
    <div ref={scrollRef} className={cn('flex gap-4', className)}>
      <ul className="flex w-48 shrink-0 flex-col gap-1">
        {(targets.data ?? []).map((target) => (
          <li key={target.id}>
            <button
              type="button"
              onClick={() => setSelected(target.id)}
              className={cn(
                'flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-ui',
                target.id === activeId ? 'bg-accent text-accent-foreground' : 'hover:bg-accent/50',
              )}
            >
              {target.label}
              <Badge variant="outline">{target.view}</Badge>
            </button>
          </li>
        ))}
      </ul>
      <div className="flex-1">
        {plan.isPending && <Spinner />}
        {plan.isError && <ErrorState message={plan.error.message} onRetry={() => plan.refetch()} />}
        {plan.data && (
          <TargetPlanChecklist
            plan={plan.data}
            targetLabel={(targets.data ?? []).find((t) => t.id === activeId)?.label}
            onFindForRole={onFindForRole && activeId ? (role) => onFindForRole(activeId, role) : undefined}
          />
        )}
      </div>
    </div>
  )
}
