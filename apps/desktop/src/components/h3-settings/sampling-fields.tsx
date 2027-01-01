import { useId } from 'react'
import { FormField } from '~/components/forms/field'
import { SamplerSelect } from '~/components/image-inference/sampler-select'
import { NumberBox } from '~/components/ui/number-input'

/** The audio shift a video shift set first starts with: H3's in every shipped mode that names one. */
const AUDIO_SHIFT = 3

export type H3SamplingValue = { sampler: string | null; scheduler: string | null; shift: { video: number; audio: number } | null }

/**
 * H3's sampler, scheduler and flow shifts (video and audio) over what runs otherwise (`source`: "mode's", "preset's"); empty keeps
 * that. A video shift set first starts the audio shift at 3; emptying either goes back to the source's for both. What is set here
 * is the user's: the speed rules (src/lib/video/h3-sampling.ts) leave it as it is.
 */
export function H3SamplingFields({ value, source, onChange }: { value: H3SamplingValue; source: string; onChange: (change: Partial<H3SamplingValue>) => void }) {
  const uid = useId()
  const placeholder = `${source.charAt(0).toUpperCase()}${source.slice(1)}`
  return <div className="grid gap-4 sm:grid-cols-4">
    <FormField size="sm" label="Sampler" htmlFor={`${uid}-sampler`} hint={`Empty: the ${source}.`}>
      <SamplerSelect id={`${uid}-sampler`} kind="sampler" empty={`The ${source}`} className="w-full" value={value.sampler} onChange={(sampler) => onChange({ sampler })} />
    </FormField>
    <FormField size="sm" label="Scheduler" htmlFor={`${uid}-scheduler`} hint={`Empty: the ${source}.`}>
      <SamplerSelect id={`${uid}-scheduler`} kind="scheduler" empty={`The ${source}`} className="w-full" value={value.scheduler} onChange={(scheduler) => onChange({ scheduler })} />
    </FormField>
    <FormField size="sm" label="Video shift" hint={`Empty: the ${source}.`}>
      <NumberBox ariaLabel="Video shift" allowEmpty className="h-8 w-24" placeholder={placeholder} value={value.shift?.video ?? null} min={0} max={20} step={0.1}
        onCommit={(next) => onChange({ shift: next === null ? null : { video: next, audio: value.shift?.audio ?? AUDIO_SHIFT } })} />
    </FormField>
    <FormField size="sm" label="Audio shift" hint={value.shift ? `Empty: the ${source} for both.` : 'Set with the video shift.'}>
      <NumberBox ariaLabel="Audio shift" allowEmpty disabled={!value.shift} className="h-8 w-24" placeholder={placeholder} value={value.shift?.audio ?? null} min={0} max={20} step={0.1}
        onCommit={(next) => { if (value.shift) onChange({ shift: next === null ? null : { ...value.shift, audio: next } }) }} />
    </FormField>
  </div>
}
