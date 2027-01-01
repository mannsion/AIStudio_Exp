import type { SourceId } from '../../../core/src/types.ts'
import { Badge } from '../primitives/badge.tsx'

const LABELS: Record<SourceId, string> = { civitai: 'Civitai', hf: 'Hugging Face', modelscope: 'ModelScope' }

export function SourceBadge({ source, className }: { source: SourceId; className?: string }) {
  return (
    <Badge variant="muted" className={className}>
      {LABELS[source]}
    </Badge>
  )
}
