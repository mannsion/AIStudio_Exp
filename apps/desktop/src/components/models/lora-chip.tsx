import { X } from 'lucide-react'
import { memo } from 'react'
import { NumberBox } from '~/components/ui/number-input'
import { cn } from '~/lib/utils'

/**
 * One LoRA, shown one way. It replaces the chip in Model Studio's explore mode, the rack's and the scratchpad tool views'
 * LoRA text, and the per-entry row pieces of `LoraTreeEditor` and `LoraStackEditor` (name + strength + remove).
 *
 * Swap in: `<LoraChip name={lora.name} strength={lora.strength} onStrength={(value) => set(index, value)} onRemove={() => remove(index)} />`.
 * Leave `onStrength` out to show the strength as text; leave `onRemove` out for no remove button. The chip shows the short
 * name (the last path part, without the extension); the full name is the tooltip unless `title` says otherwise.
 * `dot` (a CSS color) draws a small color dot before the name. `LoraStrengthInput` is the number box alone (-2 to 2, steps of 0.05; `min`/`max` change the range) for rows that lay the name out themselves.
 * Keep `onStrength` and `onRemove` stable (memoize them) so a row does not render again for nothing.
 */
export const LORA_STRENGTH = { min: -2, max: 2, step: 0.05 } as const

/** The name a LoRA goes by on screen: the file name without folders or extension. */
export const loraShortName = (name: string) => (name.split(/[\\/]/).pop() ?? name).replace(/\.(safetensors|ckpt|pt|pth|bin)$/i, '')

export const LoraStrengthInput = memo(function LoraStrengthInput({ value, onChange, name, disabled, className, min = LORA_STRENGTH.min, max = LORA_STRENGTH.max }: {
  value: number
  onChange: (value: number) => void
  /** The LoRA's name, for the accessible label. */
  name: string
  disabled?: boolean
  className?: string
  min?: number
  max?: number
}) {
  return <NumberBox ariaLabel={`${loraShortName(name)} strength`} value={value} min={min} max={max} step={LORA_STRENGTH.step} snap={LORA_STRENGTH.step}
    disabled={disabled} className={cn('h-6 w-14 px-1 text-small', className)} onCommit={onChange} />
})

export const LoraChip = memo(function LoraChip({ name, strength, onStrength, onRemove, title, muted = false, dot }: {
  name: string
  strength?: number
  onStrength?: (value: number) => void
  onRemove?: () => void
  title?: string
  /** Dimmed: a LoRA that is not installed or not in use. */
  muted?: boolean
  /** A CSS color for a small dot before the name. */
  dot?: string
}) {
  const short = loraShortName(name)
  return <span className={cn('flex min-w-0 max-w-full items-center gap-1 rounded border border-border px-1.5 text-small', muted && 'opacity-60')} title={title ?? name}>
    {dot ? <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ backgroundColor: dot }} /> : null}
    <span className="min-w-0 max-w-40 truncate">{short}</span>
    {strength === undefined ? null : onStrength
      ? <LoraStrengthInput value={strength} onChange={onStrength} name={name} />
      : <span className="shrink-0 tabular-nums text-muted-foreground">{strength}</span>}
    {onRemove ? <button type="button" aria-label={`Remove ${short}`} onClick={onRemove} className="grid size-4 shrink-0 place-items-center rounded hover:bg-accent"><X className="size-3" /></button> : null}
  </span>
})
