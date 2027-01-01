import type Docker from 'dockerode'
import type { GpuDevice, GpuProbeSettings } from '../../../contracts/gpu.ts'
import { decodeDockerOutput } from '../output.ts'
import { boundProbe } from '../probes.ts'
import { GpuConfigurationError, isGpuUuid, type GpuSelection, type GpuServiceDefinition } from '../../../contracts/gpu.ts'

export function requireCudaRuntime(info: { Runtimes?: Record<string, unknown> }) {
  if (!info.Runtimes || !Object.hasOwn(info.Runtimes, 'nvidia')) throw new GpuConfigurationError('The NVIDIA Docker runtime is not registered. Configure NVIDIA Container Toolkit for Docker and restart Docker, leaving its default runtime unchanged.')
}

export const cudaProbeCommand = ['nvidia-smi', '--query-gpu=uuid,name,memory.total,pci.bus_id', '--format=csv,noheader,nounits']

/** Explicit NVIDIA runtime uses its current NVML/JIT mapping, without Docker's cached CDI GPU driver. */
export function cudaProbeRequest(selection: string = 'all') {
  if (selection !== 'all' && !isGpuUuid(selection)) throw new GpuConfigurationError('Choose a valid NVIDIA GPU UUID.')
  return { Env: [`NVIDIA_VISIBLE_DEVICES=${selection}`, 'NVIDIA_DRIVER_CAPABILITIES=utility'], HostConfig: { Runtime: 'nvidia' } }
}

export function applyCudaAllocation(service: Record<string, unknown>, definition: GpuServiceDefinition, allocation: GpuSelection): Record<string, unknown> {
  if (!definition.hardware || !definition.hardware.allowed.includes(allocation.kind)) throw new GpuConfigurationError('The service does not support that execution device.')
  const next = structuredClone(service)
  const environment = Array.isArray(next.environment)
    ? Object.fromEntries(next.environment.map(String).map((entry) => { const index = entry.indexOf('='); return index < 0 ? [entry, ''] : [entry.slice(0, index), entry.slice(index + 1)] }))
    : { ...((next.environment ?? {}) as Record<string, unknown>) }
  const labels: Record<string, string> = { ...((next.labels ?? {}) as Record<string, string>), 'io.aistudio.compute.backend': 'cuda', 'io.aistudio.gpu.kind': allocation.kind }
  delete next.gpus
  delete labels['io.aistudio.gpu.uuid']
  const reservations = (next.deploy as { resources?: { reservations?: { devices?: { driver?: string; capabilities?: unknown[] }[] } } } | undefined)?.resources?.reservations
  if (reservations?.devices) {
    reservations.devices = reservations.devices.filter((device) => device.driver !== 'nvidia' && !device.capabilities?.flat().includes('gpu'))
    if (!reservations.devices.length) delete reservations.devices
  }
  if (Array.isArray(next.devices)) {
    const devices = next.devices.filter((device) => {
      const value = typeof device === 'string' ? device : typeof device === 'object' && device ? String(device.source ?? '') : ''
      return !value.startsWith('nvidia.com/gpu=') && !value.startsWith('/dev/nvidia')
    })
    if (devices.length) next.devices = devices
    else delete next.devices
  }
  if (allocation.kind === 'nvidia') {
    if (!isGpuUuid(allocation.id)) throw new GpuConfigurationError('Choose a valid NVIDIA GPU UUID.')
    next.runtime = 'nvidia'
    environment[definition.hardware.environment] = allocation.id
    environment.CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    environment.CUDA_VISIBLE_DEVICES = allocation.id
    environment.NVIDIA_VISIBLE_DEVICES = allocation.id
    environment.NVIDIA_DRIVER_CAPABILITIES ??= 'compute,utility'
    labels['io.aistudio.gpu.uuid'] = allocation.id
  } else {
    next.runtime = 'runc'
    environment[definition.hardware.environment] = ''
    environment.CUDA_VISIBLE_DEVICES = ''
    environment.NVIDIA_VISIBLE_DEVICES = 'void'
    const extra = definition.hardware.cpuArguments ?? []
    if (extra.length) {
      if (!Array.isArray(next.command)) throw new GpuConfigurationError('CPU-capable services must declare an argument array.')
      next.command = [...next.command, ...extra]
    }
  }
  next.environment = environment
  next.labels = labels
  return next
}

export function parseNvidiaInventory(output: string): GpuDevice[] {
  const devices: GpuDevice[] = []
  for (const line of output.split(/\r?\n/).filter((line) => line.trim())) {
    const [uuid, name, memory, pciBus, ...extra] = line.split(',').map((value) => value.trim())
    const memoryMiB = Number(memory)
    if (extra.length || !isGpuUuid(uuid) || !name || !Number.isFinite(memoryMiB) || memoryMiB <= 0 || !/^[0-9a-f]+:[0-9a-f]+:[0-9a-f]+\.[0-9a-f]+$/i.test(pciBus ?? '')) throw new Error('NVIDIA returned an unsupported device inventory.')
    if (devices.some((device) => device.id.toLowerCase() === uuid.toLowerCase())) throw new Error('NVIDIA returned duplicate GPU identities.')
    devices.push({ id: uuid, name, memoryMiB, pciBus })
  }
  return devices.sort((a, b) => a.pciBus.localeCompare(b.pciBus))
}

/** Verify an existing running worker, not just the intent saved in its Docker configuration. */
export async function verifyCudaContainer(container: Docker.Container, uuid: string, policy: GpuProbeSettings): Promise<boolean> {
  type ProbeStream = AsyncIterable<Uint8Array> & { destroy(error?: Error): void }
  let stream: ProbeStream | null = null
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const execution = await boundProbe(container.exec({ Cmd: cudaProbeCommand, AttachStdout: true, AttachStderr: true }), policy.timeoutMs, 'GPU identity query timed out.')
    stream = await boundProbe(execution.start({ hijack: true, stdin: false }), policy.timeoutMs, 'GPU identity query timed out.') as ProbeStream
    timer = setTimeout(() => stream?.destroy(new Error('GPU identity query timed out.')), policy.timeoutMs)
    const chunks: Uint8Array[] = []; let size = 0
    for await (const chunk of stream!) { size += chunk.length; if (size > policy.maxOutputBytes) throw new Error('GPU identity response exceeds its configured bound.'); chunks.push(chunk) }
    if ((await boundProbe(execution.inspect(), policy.timeoutMs, 'GPU identity query timed out.')).ExitCode !== 0) return false
    const devices = parseNvidiaInventory(decodeDockerOutput(Buffer.concat(chunks)))
    return devices.length === 1 && devices[0].id.toLowerCase() === uuid.toLowerCase()
  } catch { return false }
  finally { clearTimeout(timer); stream?.destroy() }
}

/** Legacy Docker GPU/CDI requests are intentionally not valid CUDA JIT intent. */
export function cudaDeviceIntent(requests: readonly unknown[] | null | undefined, runtime?: string, visible?: string, devices?: readonly { PathOnHost: string }[]): GpuSelection | null {
  if (requests?.length || devices?.some((device) => device.PathOnHost.startsWith('/dev/nvidia') || device.PathOnHost.startsWith('nvidia.com/gpu='))) return null
  if (runtime === 'nvidia') return isGpuUuid(visible) ? { kind: 'nvidia', id: visible } : null
  return visible && !['void', 'none'].includes(visible) ? null : { kind: 'cpu' }
}
