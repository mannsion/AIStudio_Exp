import type { Kind } from '../../../core/src/types.ts'
import { Badge } from '../primitives/badge.tsx'
import { cn } from '../lib/utils.ts'

function defaultLabel(kind: Kind): string {
  return kind.replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase())
}

export type KindBadgeProps = {
  kind: Kind
  /** from `Taxonomy.kinds` (host-provided); falls back to a formatted `kind` id */
  label?: string
  className?: string
}

/** A kind never gets its own color — there are too few of them for color to carry meaning; the label does the work. */
export function KindBadge({ kind, label, className }: KindBadgeProps) {
  return (
    <Badge variant="outline" className={cn('font-normal', className)}>
      {label ?? defaultLabel(kind)}
    </Badge>
  )
}
