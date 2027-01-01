import { readStartupBootstrap, readStartupNetwork } from './configuration.ts'
import { createDockerControl, managedLabels } from './docker.ts'
import { createControlPlane } from './service.ts'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createGpuInventory } from './gpu.ts'
import { parseGpuProbeSettings } from '../../contracts/gpu.ts'
import { ConfigurationUnavailableError, createAppSetupRepository } from '../setup/repository.ts'
import { createWeightroomRuntime } from '../weightroom/runtime.ts'
import { parseWeightroomPolicy } from '../../contracts/weightroom.ts'
import type { SetupWorkflow } from '../../contracts/setup-status.ts'
import { createSetupWorkflow } from '../setup/workflow.ts'
import { createRuntimeChanges } from './changes.ts'
import { createDiskControl } from './disk.ts'

export async function createRuntimeControl(root: string, token: string, onLocked?: () => void) {
  const config = await readStartupBootstrap(root)
  const network = await readStartupNetwork(root, config)
  const gpuPolicy = parseGpuProbeSettings(JSON.parse(await readFile(join(root, 'infrastructure', 'configuration', 'services', 'conductor', 'gpu.json'), 'utf8')))
  const docker = createDockerControl(root, config, network, gpuPolicy)
  const gpus = createGpuInventory(docker.client, gpuPolicy)
  const repository = createAppSetupRepository({ url: `${network.gateway}/api/internal/setup`, token, timeoutMs: config.timings.requestTimeoutMs })
  const libraryPolicy = parseWeightroomPolicy(JSON.parse(await readFile(join(root, 'infrastructure', 'configuration', 'services', 'weightroom', 'policy.json'), 'utf8')))
  // What can change the runtime: Docker's container events, setup and library progress, the app's events (attached
  // by server/events/mod.ts). Only starting or loading services are probed (changes.ts).
  const changes = createRuntimeChanges(config.timings.pollMs)
  const watching = new AbortController()
  void docker.watch(changes.notify, watching.signal)
  const library = createWeightroomRuntime({ docker, config, policy: libraryPolicy, gateway: network.gateway, root, onProgress: changes.notify })
  let setup: SetupWorkflow | undefined
  const control = createControlPlane({ config, network, inspect: docker.inspect, start: async (request, signal, snapshot) => {
    if (!snapshot) throw new ConfigurationUnavailableError(423, 'AIStudio has not sent its runtime configuration yet. Retry once it has started.')
    await library.start(request, signal ?? new AbortController().signal, snapshot)
  }, invalidateSensitive: () => { library.invalidate(); setup?.invalidate() }, clearSensitive: library.lock, matchesConfiguration: library.matches, stop: docker.stop, inventory: () => gpus.inventory(), verifyGpu: gpus.verify, configuration: repository.snapshot, onLocked, fetch })
  setup = createSetupWorkflow({ catalog: config, repository, control, weightroom: library, inventory: gpus.inventory, changes })
  // A completed setup comes back up by itself after Conductor (or the machine) restarts: the first time the app's
  // settings are readable (tried now and on every runtime change, e.g. the app publishing its settings), a
  // configured runtime that is not running is prepared again without anyone pressing a button.
  let resumed = false
  let resuming = false
  async function resume() {
    if (resumed || resuming) return
    resuming = true
    try {
      const current = await setup!.status()
      resumed = true
      stopResuming()
      if (current.complete && !current.ready) await setup!.install()
    } catch { /* settings not readable yet: the next change tries again */ } finally { resuming = false }
  }
  const stopResuming = changes.onChange(() => void resume())
  void resume()
  /** Shutdown: stop every container of the AIStudio project, Conductor itself last. Workspaces are sealed by the app first. */
  async function shutdown() {
    const containers = await docker.client.listContainers({ filters: { label: managedLabels(config.docker.project) } })
    const self = containers.filter((container) => process.env.HOSTNAME && container.Id.startsWith(process.env.HOSTNAME))
    for (const container of containers.filter((container) => !self.includes(container))) await docker.client.getContainer(container.Id).stop().catch(() => {})
    for (const container of self) await docker.client.getContainer(container.Id).stop().catch(() => {})
  }
  const paths = async () => {
    const { mounts } = await docker.deployment()
    const source = (destination: string) => mounts.find((mount) => mount.destination === destination)?.source.replace(/\/$/, '')
    return { jobs: `${source(root)}/infrastructure/engines/data/jobs`, models: `${source('/model-store')}/views/comfyui` }
  }
  const disk = createDiskControl({ socket: config.docker.socket, project: config.docker.project, busy: () => control.busy() })
  return { control, disk, setup, changes, shutdown, connections: () => repository.snapshot().then((snapshot) => snapshot.connections).catch(() => null), gpus: () => gpus.inventory(), engines: {
    docker: docker.engineClient, paths, jobsRoot: join(root, 'infrastructure', 'engines', 'data', 'jobs'), network: `${config.docker.project}_default`,
    user: `${process.env.AISTUDIO_UID ?? '1000'}:${process.env.AISTUDIO_GID ?? '1000'}`,
  }, authorize: async (requiresSetup: boolean) => {
    try {
      // setup.access() caches a ready decision across requests and only hits the repository itself when
      // not cached, so a model request stops re-fetching the setup snapshot once it is already ready.
      // A read-only request has nothing to cache: it still probes the repository directly, both to detect
      // a lock quickly and because no readiness decision is needed for it.
      if (requiresSetup) {
        if (!(await setup!.access()).ready) throw new ConfigurationUnavailableError(428, 'Complete AIStudio setup before running models or agents.')
      } else {
        await repository.snapshot()
      }
    } catch (error) {
      if (error instanceof ConfigurationUnavailableError && error.status === 423) { await control.invalidate(); onLocked?.() }
      throw error
    }
  } }
}
