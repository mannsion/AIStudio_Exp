import type { ReactNode } from 'react'
import { FormField } from '~/components/forms/field'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { FACE_SIZE_STEP, faceChoiceOf, type FaceChoice, type FaceSettings, resolveFace } from '~/lib/image-inference/face'
import { usePolicies } from '~/lib/policies/context'

const same = (a: FaceSettings, b: FaceSettings) => a.strength === b.strength && a.size === b.size && a.padding === b.padding && a.threshold === b.threshold && a.feather === b.feather && (a.steps ?? null) === (b.steps ?? null)

/**
 * The Face pass row of an engine that has one (`engine.face`, which is `declared`): Off, or On with its Strength, Redraw size,
 * Padding, Detection threshold, Feather and optional Steps. A detector finds every face in the finished picture and each is
 * redrawn at the size the model draws well, with the same prompt, LoRAs and seed. On with the engine's own default is stored as
 * none (it keeps following the default); Off is stored as off. The shared /config dialog and the video looks use it.
 */
export function FacePassField({ id, declared, value, mark, onChange }: {
  id: string; declared: FaceSettings; value: FaceChoice | null | undefined; mark?: ReactNode; onChange: (next: FaceChoice | null) => void
}) {
  const policies = usePolicies()
  const bounds = policies.images.face
  const active = resolveFace(declared, value)
  const choose = (next: FaceSettings | null) => onChange(next === null ? { mode: 'off' } : same(next, declared) ? null : faceChoiceOf(next))
  const set = (patch: Partial<FaceSettings>) => { if (active) choose({ ...active, ...patch }) }
  const round = (number: number) => Math.round(number * 100) / 100
  return <FormField size="sm" label="Face pass" mark={mark}>
    <Segmented label="Face pass" value={active ? 'on' : 'off'} onChange={(next) => choose(next === 'on' ? declared : null)} options={[{ value: 'off', label: 'Off' }, { value: 'on', label: 'On' }]} />
    {active
      ? <div className="flex flex-wrap items-end gap-4">
          <FormField size="sm" label="Strength" htmlFor={`${id}-face-strength`}>
            <NumberBox id={`${id}-face-strength`} ariaLabel="Face pass strength" value={active.strength} min={bounds.strength.min} max={bounds.strength.max} step={0.01} className="h-7 w-20"
              onCommit={(strength) => set({ strength: round(strength) })} />
          </FormField>
          <FormField size="sm" label="Redraw size" htmlFor={`${id}-face-size`}>
            <NumberBox id={`${id}-face-size`} ariaLabel="Face pass redraw size" integer value={active.size} min={bounds.size.min} max={bounds.size.max} snap={FACE_SIZE_STEP} unit="px" className="h-7 w-24"
              onCommit={(size) => set({ size })} />
          </FormField>
          <FormField size="sm" label="Padding" htmlFor={`${id}-face-padding`}>
            <NumberBox id={`${id}-face-padding`} ariaLabel="Face pass padding" value={active.padding} min={bounds.padding.min} max={bounds.padding.max} step={0.1} unit="×" className="h-7 w-20"
              onCommit={(padding) => set({ padding: round(padding) })} />
          </FormField>
          <FormField size="sm" label="Detection" htmlFor={`${id}-face-threshold`}>
            <NumberBox id={`${id}-face-threshold`} ariaLabel="Face pass detection threshold" value={active.threshold} min={bounds.threshold.min} max={bounds.threshold.max} step={0.05} className="h-7 w-20"
              onCommit={(threshold) => set({ threshold: round(threshold) })} />
          </FormField>
          <FormField size="sm" label="Feather" htmlFor={`${id}-face-feather`}>
            <NumberBox id={`${id}-face-feather`} ariaLabel="Face pass feather" integer value={active.feather} min={bounds.feather.min} max={bounds.feather.max} unit="px" className="h-7 w-20"
              onCommit={(feather) => set({ feather })} />
          </FormField>
          <FormField size="sm" label="Steps" htmlFor={`${id}-face-steps`}>
            <NumberBox id={`${id}-face-steps`} ariaLabel="Face pass steps" allowEmpty integer value={active.steps} min={policies.images.steps.min} max={policies.images.steps.max} placeholder="Same" className="h-7 w-20"
              onCommit={(steps) => set({ steps })} />
          </FormField>
        </div>
      : <p className="text-small text-muted-foreground">Faces stay as the model drew them.</p>}
    <p className="text-small text-muted-foreground">
      A detector finds every face in the finished picture and each one is cropped with some of its surroundings, redrawn at the size above and blended back, with the same prompt, LoRAs and seed, so a small face in a full-body or wide picture gets the resolution the model could not give it (it runs after the second pass). Strength is how much the redraw changes (0.3–0.5 keeps the face); padding is how many face widths the redraw sees (3 suits SDXL); Detection is the detector's least confidence; faces already larger than the redraw size are left alone. Steps empty: the first pass's. The detector (Bingsu's ADetailer face model) is fetched on first use.
    </p>
  </FormField>
}
