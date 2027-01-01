import { Select } from '~/components/ui/select'
import { COMFY_SAMPLERS, COMFY_SCHEDULERS } from '~/lib/picture-setup/fields'

/**
 * A ComfyUI sampler or scheduler picker (KSampler's `sampler_name` and `scheduler`): `empty` names what an unset one runs (the
 * recipe's, the mode's), then the listed names, and a stored name the list lacks. Every /config that sets sampling uses it.
 */
export function SamplerSelect({ id, kind, value, empty, className, onChange }: {
  id?: string; kind: 'sampler' | 'scheduler'; value: string | null | undefined; empty: string; className?: string; onChange: (value: string | null) => void
}) {
  const list = kind === 'sampler' ? COMFY_SAMPLERS : COMFY_SCHEDULERS
  const current = value ?? ''
  return <Select id={id} aria-label={kind === 'sampler' ? 'Sampler' : 'Scheduler'} className={className} value={current} onChange={(event) => onChange(event.target.value || null)}>
    <option value="">{empty}</option>
    {current && !list.includes(current) ? <option value={current}>{current}</option> : null}
    {list.map((item) => <option key={item} value={item}>{item}</option>)}
  </Select>
}
