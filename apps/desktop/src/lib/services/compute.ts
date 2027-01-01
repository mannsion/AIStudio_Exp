import type { SetupService } from '../../../../../infrastructure/conductor/contracts/setup-status'

/** Local-mode initialization follows the declared service backend, never the host CPU architecture. */
export function localComputeBackend(hardware: SetupService['hardware'], current: string | null): string | null {
  if (!hardware) return null
  if (current !== null) return current
  const enabled = hardware.computeBackends.filter((backend) => backend.available)
  return enabled.find((backend) => backend.id === hardware.defaultBackend)?.id ?? (enabled.length === 1 ? enabled[0].id : null)
}
