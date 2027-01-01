import { Check, CircleSlash, TriangleAlert } from 'lucide-react'
import type { Fit } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

const LEVEL = {
  native: { label: 'Works', icon: Check, className: 'text-primary' },
  compatible: { label: 'Works with …', icon: TriangleAlert, className: 'text-muted-foreground' },
  incompatible: { label: 'No', icon: CircleSlash, className: 'text-destructive' },
} as const

export type TargetFitProps = { fit: Fit; targetLabel?: string; className?: string }

/** `fit.reason` always shows (tooltip); `compatible`/`incompatible` are the cases worth a second look. */
export function TargetFit({ fit, targetLabel, className }: TargetFitProps) {
  const spec = LEVEL[fit.level]
  const Icon = spec.icon
  return (
    <SimpleTooltip label={fit.reason}>
      <span className={cn('inline-flex items-center gap-1.5 text-ui', spec.className, className)}>
        <Icon className="size-3.5 shrink-0" />
        <span>{targetLabel ?? fit.target}</span>
        {fit.level !== 'native' && <span className="text-muted-foreground">— {spec.label}</span>}
      </span>
    </SimpleTooltip>
  )
}

export { TargetFit as FitBadge }
