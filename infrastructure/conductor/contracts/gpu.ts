export type GpuDevice = { id: string; name: string; memoryMiB: number; pciBus: string }
export type GpuSelection = import('./setup.ts').ComputeDevice
export type GpuAllocations = Record<string, GpuSelection>
export type GpuInventory = {
  state: 'ready' | 'image-required' | 'unavailable'
  vendor: 'nvidia'
  devices: GpuDevice[]
  message: string | null
  probeImage: string | null
}
export type GpuProbeProgress = { phase: 'checking' | 'pulling' | 'probing'; message: string }
export type GpuProbeSettings = {
  images: Record<string, string>
  timeoutMs: number
  pullTimeoutMs: number
  maxOutputBytes: number
  cacheMs: number
}

export function parseGpuProbeSettings(value: unknown): GpuProbeSettings {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('GPU discovery policy must be an object.')
  const input = value as Record<string, unknown>
  if (input.version !== 1 || Object.keys(input).sort().join() !== 'cacheMs,images,maxOutputBytes,pullTimeoutMs,timeoutMs,version') throw new Error('Unsupported GPU discovery policy.')
  if (!input.images || typeof input.images !== 'object' || Array.isArray(input.images)) throw new Error('GPU discovery requires platform images.')
  for (const [platform, image] of Object.entries(input.images)) {
    if (!/^[a-z0-9_-]+$/.test(platform) || typeof image !== 'string' || !image.trim() || /\s/.test(image)) throw new Error('Invalid GPU discovery image.')
  }
  for (const key of ['timeoutMs', 'pullTimeoutMs', 'maxOutputBytes', 'cacheMs']) if (!Number.isSafeInteger(input[key]) || (input[key] as number) <= 0) throw new Error('GPU discovery limits must be positive integers.')
  return { images: { ...(input.images as Record<string, string>) }, timeoutMs: input.timeoutMs as number, pullTimeoutMs: input.pullTimeoutMs as number, maxOutputBytes: input.maxOutputBytes as number, cacheMs: input.cacheMs as number }
}
export type GpuServiceDefinition = {
  id: string
  label: string
  hardware?: { allowed: readonly ('nvidia' | 'cpu')[]; exclusive: boolean; environment: string; cpuArguments?: readonly string[] } | null
}

export class GpuConfigurationError extends Error {
  constructor(message: string, readonly diagnostic: { code: 'missing-device'; serviceId: string } | null = null) { super(message); this.name = 'GpuConfigurationError' }
}

export const isGpuUuid = (value: unknown): value is string => typeof value === 'string' && /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(value)

/** Validate desired allocations as a complete set, so two individually valid changes cannot claim one GPU. */
export function validateAllocation(
  catalog: { services: readonly GpuServiceDefinition[] },
  connections: Readonly<Record<string, { mode: 'local' | 'remote' | 'disabled'; device?: GpuSelection | null }>>,
  value: unknown = Object.fromEntries(Object.entries(connections).filter(([, connection]) => connection.device != null).map(([id, connection]) => [id, connection.device])),
  devices?: readonly GpuDevice[],
  requiredServices: readonly string[] = [],
  cpu?: { capable: boolean; reason: string | null } | null,
): GpuAllocations {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new GpuConfigurationError('GPU allocations must be an object.')
  const definitions = new Map(catalog.services.map((service) => [service.id, service]))
  const result: GpuAllocations = Object.create(null)
  const claims = new Map<string, GpuServiceDefinition>()
  for (const [id, selection] of Object.entries(value)) {
    const service = definitions.get(id)
    if (!service?.hardware) throw new GpuConfigurationError('A GPU allocation names a service without GPU configuration.')
    if (connections[id]?.mode === 'remote' || connections[id]?.mode === 'disabled') throw new GpuConfigurationError(`${service.label} is ${connections[id].mode} and cannot reserve a local GPU.`)
    if (!selection || typeof selection !== 'object' || Array.isArray(selection)) throw new GpuConfigurationError(`Choose a supported device for ${service.label}.`)
    const input = selection as Record<string, unknown>
    if (input.kind === 'cpu') {
      if (Object.keys(input).length !== 1 || !service.hardware.allowed.includes('cpu')) throw new GpuConfigurationError(`${service.label} does not support CPU execution.`)
      if (cpu && !cpu.capable) throw new GpuConfigurationError(`${service.label} cannot run on this CPU: ${cpu.reason ?? 'it lacks the required instructions.'}`)
      result[id] = { kind: 'cpu' }
      continue
    }
    if (input.kind !== 'nvidia' || Object.keys(input).sort().join() !== 'id,kind' || !isGpuUuid(input.id) || !service.hardware.allowed.includes('nvidia')) throw new GpuConfigurationError(`Choose an available NVIDIA GPU for ${service.label}.`)
    const device = devices?.find((item) => item.id.toLowerCase() === (input.id as string).toLowerCase())
    if (devices && !device) throw new GpuConfigurationError(`The GPU selected for ${service.label} is no longer available. Refresh devices and choose again.`)
    const uuid = device?.id ?? input.id
    const previous = claims.get(uuid.toLowerCase())
    if (previous && service.hardware.exclusive) throw new GpuConfigurationError(`${previous.label} and ${service.label} must use different GPUs.`)
    if (service.hardware.exclusive) claims.set(uuid.toLowerCase(), service)
    result[id] = { kind: 'nvidia', id: uuid }
  }
  for (const id of requiredServices) {
    const service = definitions.get(id)
    if (connections[id]?.mode === 'disabled') throw new GpuConfigurationError(`${service?.label ?? id} is disabled. Enable it before starting.`)
    if (service?.hardware && connections[id]?.mode !== 'remote' && !result[id]) throw new GpuConfigurationError(`Choose a device for ${service.label} before starting it.`, { code: 'missing-device', serviceId: id })
  }
  return result
}
