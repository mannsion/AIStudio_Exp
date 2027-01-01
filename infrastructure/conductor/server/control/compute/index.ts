import type Docker from 'dockerode'
import type { ComputeHardware } from '../../../contracts/compute.ts'
import { validateComputeSelection } from '../../../contracts/compute.ts'
import type { GpuSelection, GpuProbeSettings } from '../../../contracts/gpu.ts'
import { GpuConfigurationError } from '../../../contracts/gpu.ts'
import { applyCudaAllocation, cudaProbeCommand, cudaProbeRequest, requireCudaRuntime, cudaDeviceIntent, verifyCudaContainer } from './cuda.ts'

/** Executable adapters are code; labels, defaults and advertised availability are catalog data. */
export type ComputeIntent = { runtime: string | undefined; deviceRequests: readonly unknown[] | null | undefined; devices?: readonly { PathOnHost: string }[]; environment(name: string): string | undefined }
const cudaImplementation = { apply: applyCudaAllocation, probeCommand: cudaProbeCommand, probeRequest: cudaProbeRequest, requireRuntime: requireCudaRuntime, readIntent: (intent: ComputeIntent) => cudaDeviceIntent(intent.deviceRequests, intent.runtime, intent.environment('NVIDIA_VISIBLE_DEVICES'), intent.devices), verify: (container: Docker.Container, selection: GpuSelection, policy: GpuProbeSettings) => selection.kind === 'cpu' ? Promise.resolve(true) : verifyCudaContainer(container, selection.id, policy) }
/** CPU-only backend (ONNX Runtime): the CUDA launch rewrite already handles a CPU selection; it only relabels the backend. */
const cpuImplementation = {
  apply: (service: Record<string, unknown>, definition: Parameters<typeof applyCudaAllocation>[1], allocation: GpuSelection) => {
    if (allocation.kind !== 'cpu') throw new GpuConfigurationError('The CPU compute backend cannot use an NVIDIA GPU.')
    const next = applyCudaAllocation(service, definition, allocation)
    next.labels = { ...(next.labels as Record<string, string>), 'io.aistudio.compute.backend': 'cpu' }
    return next
  },
  readIntent: (intent: ComputeIntent): GpuSelection | null => cudaDeviceIntent(intent.deviceRequests, intent.runtime, intent.environment('NVIDIA_VISIBLE_DEVICES'), intent.devices)?.kind === 'cpu' ? { kind: 'cpu' } : null,
  verify: (_container: Docker.Container, _selection: GpuSelection, _policy: GpuProbeSettings) => Promise.resolve(true),
}
const implementations = { cuda: cudaImplementation, cpu: cpuImplementation }
type CommonAdapter = Pick<typeof cudaImplementation, 'apply' | 'readIntent' | 'verify'>
export function computeAdapter(id: 'cuda'): typeof cudaImplementation
export function computeAdapter(id: string): CommonAdapter
export function computeAdapter(id: string): CommonAdapter {
  if (!Object.hasOwn(implementations, id)) throw new GpuConfigurationError('The selected compute backend has no installed launch adapter.')
  return implementations[id as keyof typeof implementations]
}
export const hasComputeAdapter = (id: string) => Object.hasOwn(implementations, id)

/** Resolve every selector before Compose loads a backend-specific file; selected settings override machine defaults. */
export function computeBackendEnvironment(services: readonly { id: string; label: string; hardware: ComputeHardware | null }[], selected: Readonly<Record<string, string>>, machine: Readonly<Record<string, string | undefined>>): Record<string, string> {
  for (const id of Object.keys(selected)) if (!services.some((service) => service.id === id && service.hardware)) throw new GpuConfigurationError('A compute backend names an unmanaged or non-compute service.')
  // Services can share one backend variable (both ComfyUI containers come from one Compose file and one override): a
  // captured choice of any of them sets it, and two different captured choices for the same variable are refused.
  const chosen = new Map<string, { backend: string; by: string }>()
  for (const service of services) {
    const backend = service.hardware ? selected[service.id] : undefined
    if (!service.hardware || !backend) continue
    const previous = chosen.get(service.hardware.backendEnvironment)
    if (previous && previous.backend !== backend) throw new GpuConfigurationError(`${previous.by} and ${service.label} share a compute backend; choose the same one for both.`)
    chosen.set(service.hardware.backendEnvironment, { backend, by: service.label })
  }
  return Object.fromEntries(services.flatMap((service) => {
    if (!service.hardware) return []
    const backend = chosen.get(service.hardware.backendEnvironment)?.backend ?? machine[service.hardware.backendEnvironment] ?? service.hardware.defaultBackend
    validateComputeSelection(service, { mode: 'local', computeBackend: backend, device: null }, true)
    computeAdapter(backend)
    return [[service.hardware.backendEnvironment, backend]]
  }))
}
