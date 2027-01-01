import { Check, X } from 'lucide-react'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { SimpleTooltip } from '../primitives/tooltip.tsx'

export type KeyStatusProps = {
  keys: { hf: boolean; civitai: boolean; modelscope?: boolean }
  className?: string
}

/** Presence only — the server never returns a key's value, and this never asks for one. */
export function KeyStatus({ keys, className }: KeyStatusProps) {
  const entries: readonly { id: 'hf' | 'civitai' | 'modelscope'; label: string; present: boolean }[] = [
    { id: 'hf', label: 'Hugging Face', present: keys.hf },
    { id: 'civitai', label: 'Civitai', present: keys.civitai },
    ...(keys.modelscope !== undefined ? [{ id: 'modelscope' as const, label: 'ModelScope', present: keys.modelscope }] : []),
  ]
  return (
    <div className={cn('flex items-center gap-1.5', className)}>
      {entries.map(({ id, label, present }) => (
        <SimpleTooltip key={id} label={`${label} API key ${present ? 'configured' : 'not configured'}`}>
          <Badge variant={present ? 'muted' : 'outline'} className="gap-1">
            {present ? <Check className="size-3" /> : <X className="size-3" />}
            {label}
          </Badge>
        </SimpleTooltip>
      ))}
    </div>
  )
}
