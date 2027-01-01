import type { ReactNode } from 'react'
import { FormField } from '~/components/forms/field'
import { Segmented } from '~/components/ui/segmented'
import type { ImagePreset } from '~/lib/engines'
import { presetClipSkip } from '~/lib/image-inference/config'

/**
 * Clip skip of one engine choice (engines that take one): the preset's, or how many of the text encoder's last layers to skip.
 * `preset` is the one the model's family selects, so "Preset" names its count.
 */
export function ClipSkipField({ value, preset, mark, onChange }: { value: number | null; preset: ImagePreset | null; mark?: ReactNode; onChange: (skip: number | null) => void }) {
  const skip = preset ? presetClipSkip(preset) : null
  return <FormField size="sm" label="Clip skip" mark={mark}>
    <Segmented label="Clip skip" value={value === null ? 'preset' : String(value)}
      onChange={(next) => onChange(next === 'preset' ? null : Number(next))}
      options={[{ value: 'preset', label: `Preset${skip ? ` (${skip})` : ''}` }, ...['1', '2', '3', '4'].map((count) => ({ value: count, label: count }))]} />
    <p className="text-small text-muted-foreground">How many of the text encoder's last layers to skip: 2 suits anime families (Illustrious, NoobAI, Pony), 1 plain SDXL. The agent can still set it for one image when you ask.</p>
  </FormField>
}
