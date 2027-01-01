import { Check, Circle } from 'lucide-react'
import type { TargetPlan } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'

export type TargetPlanChecklistProps = {
  plan: TargetPlan
  targetLabel?: string
  onFindForRole?: (role: string) => void
  className?: string
}

export function TargetPlanChecklist({ plan, targetLabel, onFindForRole, className }: TargetPlanChecklistProps) {
  return (
    <div className={cn('flex flex-col gap-2', className)}>
      <div className="flex items-center justify-between">
        <h3 className="text-ui font-medium">{targetLabel ?? plan.target}</h3>
        <Badge variant={plan.ready ? 'muted' : 'outline'}>{plan.ready ? 'Ready' : 'Incomplete'}</Badge>
      </div>
      <ul className="flex flex-col gap-1.5">
        {plan.roles.map((role) => {
          const installed = role.installed.length > 0
          return (
            <li key={role.role} className="flex flex-col gap-1 rounded-md border border-border p-2">
              <div className="flex items-center gap-2">
                {installed ? <Check className="size-4 shrink-0 text-primary" /> : <Circle className="size-4 shrink-0 text-muted-foreground" />}
                <span className="text-ui capitalize">{role.role}</span>
                {!role.required && <Badge variant="outline">optional</Badge>}
                {!installed && onFindForRole && (
                  <Button variant="outline" size="xs" className="ml-auto" onClick={() => onFindForRole(role.role)}>Find</Button>
                )}
              </div>
              {installed && (
                <div className="flex flex-wrap gap-1 pl-6">
                  {role.installed.map((item) => <Badge key={item.id} variant="secondary">{item.name}</Badge>)}
                </div>
              )}
              {role.note && <p className="pl-6 text-small text-muted-foreground">{role.note}</p>}
            </li>
          )
        })}
      </ul>
    </div>
  )
}
