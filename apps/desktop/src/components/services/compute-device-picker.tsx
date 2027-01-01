import type { GpuInventory } from '../../../../../infrastructure/conductor/contracts/gpu'
import type { ComputeDevice } from '../../../../../infrastructure/conductor/contracts/setup'
import type { CpuInventory, SetupService } from '../../../../../infrastructure/conductor/contracts/setup-status'
import { FormField } from '~/components/forms/field'
import { Select } from '~/components/ui/select'
import { cpuProblem } from '~/lib/setup/cpu'

/** A device kind runs only when the service's backend for it is available (CUDA for NVIDIA, CPU for the CPU) when the service declares that backend at all. */
const backendAvailable = (hardware: NonNullable<SetupService['hardware']>, backend: 'cuda' | 'cpu') => hardware.computeBackends.find((entry) => entry.id === backend)?.available !== false

export function ComputeDevicePicker({ service, services, inventory, cpu = null, value, onChange, disabled = false }: {
  service: SetupService
  services: readonly SetupService[]
  inventory: GpuInventory | null
  cpu?: CpuInventory | null
  value: ComputeDevice | null
  onChange: (device: ComputeDevice | null) => void
  disabled?: boolean
}) {
  if (!service.hardware) return null
  const devices = inventory?.devices ?? []
  const cudaReady = backendAvailable(service.hardware, 'cuda')
  const cpuBlocked = !backendAvailable(service.hardware, 'cpu') || cpuProblem(cpu) !== null
  const gpuId = value?.kind === 'nvidia' ? value.id : null
  const selected = gpuId ? devices.find((device) => device.id.toLowerCase() === gpuId.toLowerCase())?.id ?? gpuId : value?.kind === 'cpu' ? 'cpu' : ''
  return <FormField label="Compute device" htmlFor={`${service.id}-device`} hint={service.hardware.exclusive ? 'Any assigned GPU is exclusive to this service.' : 'Can share a GPU with compatible services.'}>
    <Select id={`${service.id}-device`} className="h-11 text-base disabled:bg-muted disabled:opacity-100" aria-label={`${service.label} compute device`} value={selected} disabled={disabled} onChange={(event) => onChange(event.target.value === 'cpu' ? { kind: 'cpu' } : event.target.value ? { kind: 'nvidia', id: event.target.value } : null)}>
      <option value="">Choose a device…</option>
      {service.hardware.allowed.includes('cpu') ? <option value="cpu" disabled={cpuBlocked}>{cpu ? `CPU · ${cpu.model}` : 'CPU'}{cpuProblem(cpu) ? ' · cannot run this service' : cpu ? ' · capable' : ''}</option> : null}
      {service.hardware.allowed.includes('nvidia') ? devices.map((device) => {
        const owner = services.find((other) => other.id !== service.id && other.connection.mode === 'local' && other.connection.device?.kind === 'nvidia' && other.connection.device.id.toLowerCase() === device.id.toLowerCase() && (other.hardware?.exclusive && service.hardware?.exclusive))
        return <option key={device.id} value={device.id} disabled={Boolean(owner) || !cudaReady}>{device.name} · {Math.round(device.memoryMiB / 1024)} GB · {device.pciBus}{!cudaReady ? ' · CUDA backend not available yet' : owner ? ` · assigned to ${owner.label}` : ''}</option>
      }) : null}
      {gpuId && !devices.some((device) => device.id.toLowerCase() === gpuId.toLowerCase()) ? <option value={gpuId}>Saved GPU · refresh discovery to verify</option> : null}
    </Select>
  </FormField>
}
