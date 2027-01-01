import { swatchStyle } from '../lib/hash.ts'
import { Badge } from '../primitives/badge.tsx'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

export type FamilyLineageEntry = { id: string; label: string }

export type FamilyBadgeProps = {
  family: string
  label?: string
  /** ancestors root-first, e.g. `[{id:'sdxl',label:'SDXL'}, {id:'illustrious',label:'Illustrious XL'}]`; the host walks `Family.parent` to build this */
  lineage?: FamilyLineageEntry[]
  className?: string
}

/**
 * Color comes from a hash of the family id, not a lookup table of family names — new
 * families in `core`'s data tables get a (stable, distinct) color with no code change.
 */
export function FamilyBadge({ family, label, lineage, className }: FamilyBadgeProps) {
  const style = swatchStyle(family)
  const badge = (
    <Badge
      variant="outline"
      className={className}
      style={{ background: style.background, color: style.color, borderColor: style.borderColor }}
    >
      {label ?? family}
    </Badge>
  )
  if (!lineage || lineage.length === 0) return badge
  return <SimpleTooltip label={lineage.map((entry) => entry.label).join(' › ')}>{badge}</SimpleTooltip>
}
