import { useId } from 'react'
import type { SetupService } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { ErrorLine } from '~/components/ui/alert'

/** Availability and labels come from the service catalog; native radios retain keyboard semantics. */
export function ComputeBackendPicker({ service, value, onChange, disabled = false }: {
  service: SetupService
  value: string | null
  onChange(value: string): void
  disabled?: boolean
}) {
  const name = useId()
  if (!service.hardware) return null
  const selected = service.hardware.computeBackends.find((backend) => backend.id === value)
  return <fieldset className="space-y-2" aria-label={`${service.label} compute backend`}>
    <legend className="mb-2 text-base font-medium">Compute backend</legend>
    <div className="grid grid-cols-3 gap-2 rounded-xl border border-border bg-muted/20 p-1.5">
      {service.hardware.computeBackends.map((backend) => <label key={backend.id} className={`relative flex min-h-16 flex-col justify-center gap-1 rounded-lg border px-2 py-3 text-center focus-within:ring-2 focus-within:ring-ring ${value === backend.id ? 'border-primary bg-primary/10 text-foreground' : 'border-transparent'} ${disabled || !backend.available ? 'cursor-not-allowed text-muted-foreground' : 'cursor-pointer hover:bg-muted/50'}`}>
        <input className="sr-only" type="radio" name={name} value={backend.id} checked={value === backend.id} disabled={disabled || !backend.available} onChange={() => { if (backend.available) onChange(backend.id) }} />
        <span className="text-base font-medium leading-snug">{backend.label}</span>
        {!backend.available ? <span className="text-sm leading-snug">Not available yet</span> : null}
      </label>)}
    </div>
    <ErrorLine variant="inline" message={value && !selected?.available ? 'The saved compute backend is unavailable. Choose an available backend before saving.' : null} />
  </fieldset>
}
