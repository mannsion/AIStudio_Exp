import type { GpuInventory } from '../../../../../infrastructure/conductor/contracts/gpu'
import type { ServiceConnection } from '../../../../../infrastructure/conductor/contracts/setup'
import type { CpuInventory, SetupService } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { CredentialInput, type CredentialInputProps } from '~/components/credentials/credential-input'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Button } from '~/components/ui/button'
import { ComputeDevicePicker } from './compute-device-picker'
import { ComputeBackendPicker } from './compute-backend-picker'
import { ServiceOptionFields } from './service-option-fields'
import { localComputeBackend } from '~/lib/services/compute'
import { cpuProblem } from '~/lib/setup/cpu'
import { ErrorLine } from '~/components/ui/alert'

const modeLabels = { local: 'Local Docker service', remote: 'Remote API', disabled: 'Disabled' }

/** Connection/device form shared by the runtime wizard and the saved service editor. */
export function ServiceConnectionFields({ service, services, inventory, cpu = null, value, onChange, credential, disabled = false }: {
  service: SetupService
  services: readonly SetupService[]
  inventory: GpuInventory | null
  /** This computer's CPU (Conductor's device discovery), for services that can run on it. */
  cpu?: CpuInventory | null
  value: ServiceConnection
  onChange: (value: ServiceConnection) => void
  credential: Omit<CredentialInputProps, 'id' | 'label'>
  disabled?: boolean
}) {
  const cpuNote = service.hardware?.allowed.includes('cpu') ? cpuProblem(cpu) : null
  return <div className="space-y-5">
    {cpuNote ? <ErrorLine variant="inline" message={`This computer's CPU cannot run ${service.label}: ${cpuNote}${service.allowedModes.includes('disabled') ? ' It stays off.' : ''}`} /> : null}
    <FormField label="Connection mode" htmlFor={`${service.id}-mode`}>
      {service.allowedModes.length > 1 ? <Select id={`${service.id}-mode`} className="h-11 text-base disabled:opacity-100" aria-label={`${service.label} connection mode`} value={value.mode} disabled={disabled} onChange={(event) => {
        const mode = event.target.value as ServiceConnection['mode']
        onChange({ ...value, mode, url: mode === 'remote' ? value.url : '', device: mode === 'local' ? value.device : null, computeBackend: mode === 'local' ? localComputeBackend(service.hardware, value.computeBackend) : null })
        if (mode !== 'remote') credential.onChange('')
      }}>{service.allowedModes.map((mode) => <option key={mode} value={mode}>{modeLabels[mode]}</option>)}</Select> : <p className="flex min-h-11 items-center rounded-md border border-border bg-muted/50 px-3 py-2 text-base">{modeLabels[value.mode]}</p>}
    </FormField>
    {value.mode === 'remote' ? <>
      <FormField label="API base URL" htmlFor={`${service.id}-url`}><Input id={`${service.id}-url`} className="h-11 text-base" type="url" aria-label={`${service.label} remote API URL`} placeholder="https://model-server.example/v1" value={value.url} disabled={disabled} onChange={(event) => onChange({ ...value, url: event.target.value })} /></FormField>
      <FormField label="API key · optional" htmlFor={`${service.id}-credential`} hint="Uses the remote API without reserving a local GPU."><CredentialInput {...credential} id={`${service.id}-credential`} label={`${service.label} remote API key`} disabled={disabled || credential.disabled} /></FormField>
    </> : null}
    {value.mode === 'local' ? <>
      <ComputeBackendPicker service={service} value={value.computeBackend} onChange={(computeBackend) => {
        let device = value.device
        if (computeBackend === 'cpu' && device?.kind === 'nvidia' && service.hardware?.allowed.includes('cpu')) device = { kind: 'cpu' }
        else if (computeBackend === 'cuda' && device?.kind === 'cpu' && service.hardware?.allowed.includes('nvidia')) {
          const first = (inventory?.devices ?? []).find((candidate) => !services.some((other) => other.id !== service.id && other.connection.mode === 'local' && other.connection.device?.kind === 'nvidia' && other.connection.device.id.toLowerCase() === candidate.id.toLowerCase() && other.hardware?.exclusive && service.hardware?.exclusive))
          device = first ? { kind: 'nvidia', id: first.id } : null
        }
        onChange({ ...value, computeBackend, device })
      }} disabled={disabled} />
      <ComputeDevicePicker service={service} services={services} inventory={inventory} cpu={cpu} value={value.device} onChange={(device) => {
        let computeBackend = value.computeBackend
        if (device?.kind === 'nvidia' && service.hardware?.computeBackends.some((backend) => backend.id === 'cuda' && backend.available)) computeBackend = 'cuda'
        else if (device?.kind === 'cpu' && service.hardware?.computeBackends.some((backend) => backend.id === 'cpu' && backend.available)) computeBackend = 'cpu'
        onChange({ ...value, device, computeBackend })
      }} disabled={disabled || Boolean(service.hardware && !service.hardware.computeBackends.some((backend) => backend.id === value.computeBackend && backend.available))} />
      <ServiceOptionFields serviceId={service.id} configuration={value.configuration} onChange={(configuration) => onChange({ ...value, configuration })} disabled={disabled} />
    </> : null}
    {value.mode !== 'remote' && credential.stored ? <div className="space-y-2"><Button className="h-11 text-base" variant="outline" disabled={disabled} onClick={() => credential.onClearedChange(!credential.cleared)}>{credential.cleared ? 'Keep saved remote API key' : 'Remove saved remote API key'}</Button>{credential.cleared ? <p className="text-sm text-muted-foreground">Removed when you save.</p> : null}</div> : null}
  </div>
}
