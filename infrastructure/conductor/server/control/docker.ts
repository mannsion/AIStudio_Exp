import { createProbeLimiter } from './probes.ts'
import DockerImplementation from 'dockerode'
import type Docker from 'dockerode'
import { execFile } from 'node:child_process'
import { join } from 'node:path'
import type { ComputeDevice } from '../../contracts/setup.ts'
import type { StartupBootstrap } from './configuration.ts'
import { applyGpuAllocation } from './gpu.ts'
import type { GpuProbeSettings } from '../../contracts/gpu.ts'
import { reachesContainer } from '../../contracts/configuration.ts'
import { computeAdapter, computeBackendEnvironment, hasComputeAdapter } from './compute/index.ts'

/** `configuration`: the values its declared fields that reach the container verbatim were started with. `imageCurrent`: the container runs the image its tag names now (false after a rebuild until it is recreated; absent: unknown). */
export type ContainerState = { id: string; service: string; state: string; health: string | null; model: string | null; configuration: Record<string, string>; imageCurrent?: boolean; device?: ComputeDevice | null; computeBackend?: string | null; deviceVerified?: boolean; mounts?: StackMount[]; restartCount?: number; exitCode?: number; startFailed?: boolean }
export type DockerState = { available: boolean; containers: ContainerState[] }
export type ComposeStart = { services: string[]; configuration?: Record<string, Record<string, string>>; restart?: string[]; devices?: Record<string, ComputeDevice>; backends?: Record<string, string>; modelHome?: string }
export type StackMount = { source: string; destination: string }

/** Bind sources belong to the Docker daemon host; build contexts stay in Conductor for upload. */
export function translateComposeBinds(value: unknown, mounts: readonly StackMount[]): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid resolved Compose configuration.')
  const result = structuredClone(value) as Record<string, unknown>
  if (!result.services || typeof result.services !== 'object' || Array.isArray(result.services)) throw new Error('Resolved Compose configuration has no services.')
  const ordered = [...mounts].sort((a, b) => b.destination.length - a.destination.length)
  for (const service of Object.values(result.services)) {
    if (!service || typeof service !== 'object' || Array.isArray(service)) throw new Error('Invalid resolved service.')
    const volumes = (service as Record<string, unknown>).volumes
    if (!Array.isArray(volumes)) continue
    for (const volume of volumes) {
      if (!volume || typeof volume !== 'object' || volume.type !== 'bind' || typeof volume.source !== 'string') continue
      const mount = ordered.find((mount) => volume.source === mount.destination || volume.source.startsWith(`${mount.destination}/`))
      if (mount) {
        const suffix = volume.source.slice(mount.destination.length)
        // Mounts.Source is an opaque daemon path (including drive prefixes or UNC roots).
        // Only append the container-relative suffix; path normalization would reinterpret it.
        volume.source = suffix ? `${mount.source.replace(/\/$/, '')}${suffix}` : mount.source
      }
    }
  }
  return result
}

/**
 * The label filter for the containers Compose itself created for the project's services (optionally one service). Compose's
 * build also writes the project and service labels onto the image, so any container started by hand from a service's image
 * (`docker run aistudio-anatomy:local …`, a test, a debugging shell) inherits them; only a container Compose created as a service
 * carries `com.docker.compose.oneoff=False`. Without it such a container was taken for the service's own: its status read
 * "different compute allocation" while it ran, and a stop of the service stopped it too.
 */
export function managedLabels(project: string, service?: string): string[] {
  return [`com.docker.compose.project=${project}`, 'com.docker.compose.oneoff=False', ...service ? [`com.docker.compose.service=${service}`] : []]
}

/** The Linux container uses the internal Docker socket on every supported host platform. */
export function createDockerControl(root: string, config: StartupBootstrap, network: { appPort: number; gatewayPort: number }, gpuPolicy: GpuProbeSettings) {
  const docker: Docker = new DockerImplementation({ socketPath: config.docker.socket, timeout: config.timings.dockerTimeoutMs })
  // an engine job's own calls wait as long as they take: a streamed log and a create on a busy daemon must not be cut off by the time limit of quick calls
  const engineClient: Docker = new DockerImplementation({ socketPath: config.docker.socket })
  const probe = createProbeLimiter(config.limits.probeParallelism)
  async function deployment() {
    const candidates = await docker.listContainers({ filters: { label: managedLabels(config.docker.project, config.docker.controllerService) } })
    const own = candidates.find((container) => process.env.HOSTNAME && container.Id.startsWith(process.env.HOSTNAME)) ?? (candidates.length === 1 ? candidates[0] : null)
    if (!own) throw new Error('Conductor cannot identify its deployment mount.')
    const inspection = await docker.getContainer(own.Id).inspect()
    const mounts = inspection.Mounts.filter((mount) => mount.Type === 'bind').map((mount) => ({ source: mount.Source, destination: mount.Destination }))
    if (!mounts.some((mount) => mount.destination === root) || !mounts.some((mount) => mount.destination === '/model-store')) throw new Error('Conductor requires its configured stack and model library mounts.')
    // The image reference it was started from: with Docker's containerd image store the container's image ID can be an
    // index digest that cannot start a new container, while the reference always resolves to a runnable image.
    return { mounts, image: inspection.Config.Image || inspection.Image }
  }
  return {
    client: docker,
    engineClient,
    deployment,
    async resolved(request: ComposeStart, signal?: AbortSignal) { return (await compose(request, signal)).model.services as Record<string, Record<string, unknown>> },
    async stop(services: string[]): Promise<void> {
      const containers = await docker.listContainers({ filters: { label: managedLabels(config.docker.project) } })
      for (const container of containers) if (services.includes(container.Labels['com.docker.compose.service'])) await docker.getContainer(container.Id).stop()
    },
    /**
     * Calls `onEvent` for every lifecycle event of the project's containers (create, start, stop, die, health
     * status, …) until `signal` aborts. Docker pushes these, so nothing polls container state; a dropped stream
     * reconnects after `reconnectMs` and reports one event so observers re-read what they missed.
     */
    async watch(onEvent: () => void, signal: AbortSignal, reconnectMs = config.timings.pollMs) {
      while (!signal.aborted) {
        try {
          const stream = await docker.getEvents({ filters: { type: ['container'], label: managedLabels(config.docker.project) } }) as unknown as NodeJS.ReadableStream & { destroy(): void }
          onEvent()
          await new Promise<void>((settle) => {
            const stop = () => { stream.destroy(); settle() }
            signal.addEventListener('abort', stop, { once: true })
            stream.on('data', () => onEvent())
            stream.on('end', () => { signal.removeEventListener('abort', stop); settle() })
            stream.on('error', () => { signal.removeEventListener('abort', stop); settle() })
          })
        } catch { /* Docker unavailable: retry below */ }
        if (!signal.aborted) await new Promise((resolve) => setTimeout(resolve, reconnectMs))
      }
    },
    async inspect(): Promise<DockerState> {
      try {
        await docker.ping()
        const listed = await docker.listContainers({ all: true, filters: { label: managedLabels(config.docker.project) } })
        const containers = await Promise.all(listed.map((container: { Id: string; Labels: Record<string, string> }) => probe(async () => {
          const service = container.Labels['com.docker.compose.service']
          if (!config.services.some((definition) => definition.id === service)) return null
          const data = await docker.getContainer(container.Id).inspect()
          const tagged = await docker.getImage(data.Config.Image).inspect().catch(() => null)
          const imageCurrent = !tagged || tagged.Id === data.Image
          // Deliberately extract declared configuration values, never return inspect/environment objects.
          const fields = config.services.find((definition) => definition.id === service)?.configuration.filter(reachesContainer) ?? []
          const configuration = Object.fromEntries(fields.map((field) => [field.id, data.Config.Env?.find((entry: string) => entry.startsWith(`${field.environment}=`))?.slice(field.environment.length + 1) || '']))
          const model = fields.find((field) => field.kind === 'model-file' && (field.library?.role ?? 'model') === 'model')?.id
          const modelValue = model ? configuration[model] || null : null
          const declaredBackend = data.Config.Labels?.['io.aistudio.compute.backend']
          const computeBackend = declaredBackend && hasComputeAdapter(declaredBackend) ? declaredBackend : null
          const adapter = computeBackend ? computeAdapter(computeBackend) : null
          const device = adapter?.readIntent({ runtime: data.HostConfig.Runtime, deviceRequests: data.HostConfig.DeviceRequests, devices: data.HostConfig.Devices, environment: (name) => data.Config.Env?.find((entry) => entry.startsWith(`${name}=`))?.slice(name.length + 1) }) ?? null
          const deviceVerified = Boolean(adapter && device && data.State.Status === 'running' && await adapter.verify(docker.getContainer(container.Id), device, gpuPolicy))
          return { id: container.Id, service, state: data.State.Status, health: data.State.Health?.Status ?? null, restartCount: data.RestartCount, exitCode: data.State.ExitCode, startFailed: Boolean(data.State.Error), model: modelValue, configuration, imageCurrent, device, computeBackend, deviceVerified, mounts: data.Mounts.filter((mount) => mount.Type === 'bind').map((mount) => ({ source: mount.Source, destination: mount.Destination })) }
        })))
        return { available: true, containers: containers.filter((container) => container !== null) }
      } catch {
        return { available: false, containers: [] }
      }
    },
    async start(request: ComposeStart, signal?: AbortSignal, progress?: (phase: 'preparing' | 'starting') => void): Promise<void> {
      progress?.('preparing')
      const { model, execute } = await compose(request, signal)
      const base = ['compose', '--project-name', config.docker.project, '--project-directory', root, '--file', '-']
      // Compose's normal reconciliation recreates a container whose resolved definition changed; unchanged ones are kept.
      const run = (services: string[], restart = false) => execute([...base, 'up', '--detach', '--no-deps', ...(restart ? ['--force-recreate'] : []), ...services], JSON.stringify(model))
      progress?.('starting')
      const restarting = request.services.filter((id) => request.restart?.includes(id))
      const starting = request.services.filter((id) => !restarting.includes(id))
      if (starting.length) await run(starting)
      if (restarting.length) await run(restarting, true)
    },
  }

  async function compose(request: ComposeStart, signal?: AbortSignal) {
      signal?.throwIfAborted()
      const env: NodeJS.ProcessEnv = {
        ...process.env,
        AISTUDIO_APP_PORT: String(network.appPort),
        AISTUDIO_PORT: String(network.gatewayPort),
      }
      Object.assign(env, computeBackendEnvironment(config.services, request.backends ?? {}, env))
      for (const [id, values] of Object.entries(request.configuration ?? {})) {
        const service = config.services.find((service) => service.id === id)!
        for (const [name, value] of Object.entries(values)) env[service.configuration.find((field) => field.id === name)!.environment] = value
      }
      for (const [id, device] of Object.entries(request.devices ?? {})) {
        const hardware = config.services.find((service) => service.id === id)?.hardware
        if (hardware) env[hardware.environment] = device.kind === 'nvidia' ? device.id : 'cpu'
      }
      const { mounts } = await deployment()
      env.WEIGHTROOM_HOME = request.modelHome ?? '/model-store'
      // Only these mounts are namespaces used while rendering Compose sources. Runtime mounts
      // such as /data and /config must not rewrite an already-host-absolute bind source.
      const sourceRoots = [root, '/model-store']
      const sourceMounts = mounts.filter((mount) => sourceRoots.some((base) => mount.destination === base || mount.destination.startsWith(`${base}/`)))
      const execute = (args: string[], input?: string) => new Promise<string>((resolve, reject) => {
        const child = execFile('docker', args, {
          cwd: root, env, signal, windowsHide: true, timeout: config.timings.commandTimeoutMs, maxBuffer: config.limits.composeOutputBytes,
        }, (error, stdout) => {
          if (!error) return resolve(stdout)
          reject(new Error(error.code === 'ENOENT' ? 'Docker with Compose is not installed.' : error.killed ? 'The stack operation exceeded its startup time limit. Retry after checking Docker.' : 'Docker could not start the selected services. Check their configuration and retry.'))
        })
        if (input !== undefined) child.stdin?.end(input)
      })
      const rendered = await execute(['compose', '--profile', '*', '--project-directory', root, '--file', join(root, 'compose.yaml'), 'config', '--format', 'json'])
      let model: Record<string, unknown>
      try { model = translateComposeBinds(JSON.parse(rendered), sourceMounts) } catch { throw new Error('The resolved Compose configuration is invalid.') }
      const services = model.services as Record<string, Record<string, unknown>>
      for (const [id, device] of Object.entries(request.devices ?? {})) if (request.services.includes(id)) services[id] = applyGpuAllocation(services[id], config.services.find((service) => service.id === id)!, device, request.backends?.[id] ?? '')
      return { model, execute }
  }
}
