export type ComputeBackendDefinition = { id: string; label: string; available: boolean }
export type ComputeHardware = {
  allowed: readonly ('nvidia' | 'cpu')[]
  exclusive: boolean
  environment: string
  backendEnvironment: string
  defaultBackend: string
  computeBackends: readonly ComputeBackendDefinition[]
}
type Definition = { id: string; label: string; hardware?: ComputeHardware | null }
type Selection = { mode: 'local' | 'remote' | 'disabled'; computeBackend: string | null; device: { kind: 'nvidia'; id: string } | { kind: 'cpu' } | null }

/** Shared public capability validation; executable availability is additionally checked by Conductor. */
export function validateComputeSelection(service: Definition, connection: Selection, requireSelection = false): string | null {
  if (connection.mode !== 'local' || !service.hardware) {
    if (connection.computeBackend !== null) throw new Error(`${service.label} does not use a local compute backend in this connection mode.`)
    if (connection.device && (connection.mode !== 'local' || !service.hardware)) throw new Error(`${service.label} cannot reserve a local compute device in this connection mode.`)
    return null
  }
  if (connection.computeBackend === null) {
    if (requireSelection) throw new Error(`Choose a compute backend for ${service.label}.`)
    return null
  }
  const backend = service.hardware.computeBackends.find((backend) => backend.id === connection.computeBackend)
  if (!backend || !backend.available) throw new Error(`${service.label} does not support the selected compute backend yet.`)
  if (connection.device && !service.hardware.allowed.includes(connection.device.kind)) throw new Error(`${service.label} does not support the selected compute device.`)
  return backend.id
}
