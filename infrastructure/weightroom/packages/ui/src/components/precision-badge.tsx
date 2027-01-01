import { Badge } from '../primitives/badge.tsx'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

export type PrecisionBadgeProps = {
  /** the summarized label, e.g. `'fp16'`, `'fp8-e4m3fn'`, `'gguf:Q4_K_M'`, `'nf4'` */
  precision: string | null
  mixed?: boolean
  scaled?: boolean
  className?: string
}

export function PrecisionBadge({ precision, mixed, scaled, className }: PrecisionBadgeProps) {
  if (!precision) return null
  const notes = [mixed && 'mixed dtypes', scaled && 'per-tensor fp8 scales'].filter(Boolean) as string[]
  return (
    <SimpleTooltip label={notes.length ? notes.join(', ') : undefined}>
      <Badge variant="muted" className={className}>
        {precision}
      </Badge>
    </SimpleTooltip>
  )
}
