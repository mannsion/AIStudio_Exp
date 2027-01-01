import { boundProbe } from './probes.ts'
import { parseNvidiaInventory } from './compute/cuda.ts'
export { parseNvidiaInventory, verifyCudaContainer as verifyContainerGpu } from './compute/cuda.ts'
import { computeAdapter } from './compute/index.ts'
import { decodeDockerOutput } from './output.ts'
import type Docker from 'dockerode'
import { GpuConfigurationError, isGpuUuid, type GpuDevice, type GpuInventory, type GpuProbeProgress, type GpuProbeSettings, type GpuSelection, type GpuServiceDefinition } from '../../contracts/gpu.ts'
export { validateAllocation } from '../../contracts/gpu.ts'


/** Only the Docker Engine sees hardware. No host binary, GPU ordinal or platform-specific host path is assumed. */
export function createGpuInventory(docker: Docker, policy: GpuProbeSettings) {
  let cached: { at: number; result: GpuInventory } | null = null
  let running: Promise<GpuInventory> | null = null
  async function inspectDevices(image: string, selected?: string, signal?: AbortSignal): Promise<GpuDevice[]> {
    signal?.throwIfAborted()
    let container: Docker.Container | null = null
    let finished = false
    const deadline = new AbortController()
    const timer = setTimeout(() => deadline.abort(new Error('GPU verification timed out.')), policy.timeoutMs)
    const cancelled = signal ? AbortSignal.any([signal, deadline.signal]) : deadline.signal
    try {
      const creating = docker.createContainer({
        Image: image, Cmd: computeAdapter('cuda').probeCommand,
        AttachStdout: true, AttachStderr: true, Env: computeAdapter('cuda').probeRequest(selected).Env,
        Labels: { 'io.aistudio.utility': selected ? 'gpu-verification' : 'gpu-discovery' },
        HostConfig: { NetworkMode: 'none', ReadonlyRootfs: true, CapDrop: ['ALL'], SecurityOpt: ['no-new-privileges'], ...computeAdapter('cuda').probeRequest(selected).HostConfig },
      }).then((created) => {
        if (finished) void created.remove({ force: true }).catch(() => {})
        return created
      })
      container = await boundProbe(creating, policy.timeoutMs, 'GPU utility creation timed out.', cancelled)
      cancelled.throwIfAborted()
      await boundProbe(container.start(), policy.timeoutMs, 'GPU utility startup timed out.', cancelled)
      const ended = await boundProbe(container.wait(), policy.timeoutMs, 'GPU verification timed out.', cancelled)
      if (ended.StatusCode !== 0) throw new Error('NVIDIA discovery could not access the Docker GPU runtime.')
      const output = await boundProbe(container.logs({ stdout: true, stderr: true }), policy.timeoutMs, 'GPU utility output timed out.', cancelled)
      const bytes = new Uint8Array(output as Uint8Array)
      if (bytes.byteLength > policy.maxOutputBytes) throw new Error('GPU discovery output exceeds its configured limit.')
      return parseNvidiaInventory(decodeDockerOutput(bytes))
    } finally {
      finished = true
      clearTimeout(timer)
      if (container) await boundProbe(container.remove({ force: true }), policy.timeoutMs, 'GPU utility cleanup timed out.').catch(() => {})
    }
  }
  async function probe(prepare: boolean, progress: (value: GpuProbeProgress) => void): Promise<GpuInventory> {
    let image: string | null = null
    try {
      progress({ phase: 'checking', message: 'Checking Docker GPU support.' })
      const info = await docker.info()
      computeAdapter('cuda').requireRuntime(info)
      const arch = ({ x86_64: 'amd64', aarch64: 'arm64' } as Record<string, string>)[info.Architecture] ?? info.Architecture
      image = policy.images[arch] ?? null
      if (info.OSType !== 'linux' || !image) return { state: 'unavailable', vendor: 'nvidia', devices: [], probeImage: image, message: 'GPU discovery requires a supported Linux Docker Engine and NVIDIA Container Toolkit.' }
      let installed = true
      try { await docker.getImage(image).inspect() } catch (error) { if ((error as { statusCode?: number }).statusCode === 404) installed = false; else throw error }
      if (!installed && !prepare) return { state: 'image-required', vendor: 'nvidia', devices: [], probeImage: image, message: 'Install the NVIDIA discovery image to detect available GPUs.' }
      if (!installed) {
        progress({ phase: 'pulling', message: 'Preparing the NVIDIA discovery image. Completed layers are reused on retry.' })
        const stream = await docker.pull(image)
        try { await boundProbe(new Promise<void>((resolve, reject) => docker.modem.followProgress(stream, (error: Error | null) => error ? reject(error) : resolve())), policy.pullTimeoutMs, 'GPU discovery image preparation timed out.') }
        finally { (stream as typeof stream & { destroy?: () => void }).destroy?.() }
      }
      progress({ phase: 'probing', message: 'Detecting NVIDIA GPUs.' })
      const devices = await inspectDevices(image)
      return { state: 'ready', vendor: 'nvidia', devices, probeImage: image, message: devices.length ? null : 'Docker reported no NVIDIA GPUs.' }
    } catch (error) {
      return { state: 'unavailable', vendor: 'nvidia', devices: [], probeImage: image, message: error instanceof GpuConfigurationError ? error.message : 'NVIDIA GPU discovery failed. Check the Docker NVIDIA runtime, then retry; CPU is available only for services that support it.' }
    }
  }
  return {
    async verify(uuid: string, signal: AbortSignal): Promise<void> {
      if (!isGpuUuid(uuid)) throw new GpuConfigurationError('Choose a valid NVIDIA GPU identity before starting the service.')
      signal.throwIfAborted()
      try {
        const info = await boundProbe(docker.info(), policy.timeoutMs, 'Docker GPU verification timed out.', signal)
        computeAdapter('cuda').requireRuntime(info)
        const arch = ({ x86_64: 'amd64', aarch64: 'arm64' } as Record<string, string>)[info.Architecture] ?? info.Architecture
        const image = policy.images[arch]
        if (info.OSType !== 'linux' || !image) throw new GpuConfigurationError('GPU verification requires a supported Linux Docker Engine and NVIDIA Container Toolkit.')
        await boundProbe(docker.getImage(image).inspect(), policy.timeoutMs, 'GPU verification image inspection timed out.', signal)
        const devices = await inspectDevices(image, uuid, signal)
        signal.throwIfAborted()
        if (devices.length !== 1 || devices[0].id.toLowerCase() !== uuid.toLowerCase()) throw new GpuConfigurationError('The NVIDIA runtime exposed a different GPU than the selected UUID. Check the host runtime and GPU availability, then recreate affected containers.')
      } catch (error) {
        signal.throwIfAborted()
        if (error instanceof GpuConfigurationError) throw error
        throw new GpuConfigurationError('The selected GPU could not be verified. Refresh GPU discovery, check the host NVIDIA Container Toolkit runtime configuration, and retry setup.')
      }
    },
    inventory(options: { prepare?: boolean; refresh?: boolean; onProgress?: (value: GpuProbeProgress) => void } = {}): Promise<GpuInventory> {
      if (!options.refresh && !options.prepare && cached && Date.now() - cached.at < policy.cacheMs) return Promise.resolve(structuredClone(cached.result))
      if (running) return running.then((value) => structuredClone(value))
      running = probe(Boolean(options.prepare), options.onProgress ?? (() => {})).then((result) => {
        cached = { at: Date.now(), result }
        return structuredClone(result)
      }).finally(() => { running = null })
      return running
    },
  }
}

/** Dispatch only through an explicitly selected installed compute implementation. */
export function applyGpuAllocation(service: Record<string, unknown>, definition: GpuServiceDefinition, allocation: GpuSelection, backend: string): Record<string, unknown> {
  return computeAdapter(backend).apply(service, definition, allocation)
}

