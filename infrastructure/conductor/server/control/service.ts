import { validateComputeSelection } from '../../contracts/compute.ts'
import { hasComputeAdapter } from './compute/index.ts'
import { cpuInventoryNow, readCpuInventory } from './compute/cpu.ts'
import { probeHttpReadiness, type ReadinessResult } from '../../contracts/readiness.ts'
import { createProbeLimiter } from './probes.ts'
import * as v from 'valibot'
import type { ServiceDefinition, StartupBootstrap } from './configuration.ts'
import type { ComposeStart, ContainerState, DockerState } from './docker.ts'
import type { ControlOperation, ControlPlane, ControlService, ControlStatus, ControlTransition, StartServicesRequest } from './types.ts'
import type { ServiceConnection, SetupRepositorySnapshot } from '../../contracts/setup.ts'
import { validateAllocation, type GpuInventory } from '../../contracts/gpu.ts'
import { configurationProblem, reachesContainer } from '../../contracts/configuration.ts'

const requestSchema = v.strictObject({
  expected: v.optional(v.strictObject({ revision: v.string(), fingerprint: v.pipe(v.string(), v.regex(/^[a-f0-9]{64}$/)) })),
  services: v.pipe(v.array(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/))), v.minLength(1)),
  // Service ids stay lowercase-with-dashes; configuration field ids (the second key) may be camelCase, matching the catalog's field id pattern.
  configuration: v.optional(v.record(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/)), v.record(v.pipe(v.string(), v.regex(/^[a-z][a-zA-Z0-9]*$/)), v.string()))),
  restart: v.optional(v.array(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/)))),
})

export class ControlRequestError extends Error {
  constructor(message: string, readonly status = 400) { super(message); this.name = 'ControlRequestError' }
}

type Dependencies = {
  config: StartupBootstrap
  network: ControlStatus['network']
  inspect: () => Promise<DockerState>
  start: (request: ComposeStart, signal?: AbortSignal, configuration?: SetupRepositorySnapshot) => Promise<void>
  stop?: (services: string[]) => Promise<void>
  fetch: typeof fetch
  inventory?: () => Promise<GpuInventory>
  verifyGpu?: (uuid: string, signal: AbortSignal) => Promise<void>
  configuration?: () => Promise<SetupRepositorySnapshot>
  onLocked?: () => void
  invalidateSensitive?: () => void
  clearSensitive?: () => Promise<void>
  matchesConfiguration?: (snapshot: SetupRepositorySnapshot, service: string, container: ContainerState) => Promise<boolean>
  now?: () => number
}

export function createControlPlane(deps: Dependencies): ControlPlane {
  const now = deps.now ?? Date.now
  const probe = createProbeLimiter(deps.config.limits.probeParallelism)
  const definitions = new Map(deps.config.services.map((service) => [service.id, service]))
  let operation: ControlOperation | null = null
  type Lease = { epoch: number; abort: AbortController; kind: 'start' | 'transition' | 'stop'; deployed?: boolean; requestKey?: string; admission?: Promise<ControlStatus>; done: Promise<void>; resolve(): void }
  let lease: Lease | null = null
  let generation = 0
  let lockEpoch = 0
  let probeAbort = new AbortController()
  let cache: { at: number; settled: boolean; value: Promise<ControlStatus> } | null = null
  let connections: Record<string, ServiceConnection> = Object.fromEntries(deps.config.services.map((service) => [service.id, { mode: 'local', computeBackend: null, url: '', device: null, configuration: {} }]))
  let repositorySnapshot: SetupRepositorySnapshot | null = null
  let cleanup: Promise<void> | null = null
  let credentials: Record<string, string | null> = {}
  let configured = !deps.configuration
  let setupComplete = !deps.configuration
  const bootstrapServices = new Set([...deps.config.groups.bootstrap, ...deps.config.groups.unlock])

  function reserve(kind: Lease['kind'], services: string[], requestKey?: string): Lease {
    if (cleanup) throw new ControlRequestError('The previous runtime is still stopping. Retry after cleanup completes.', 409)
    if (lease) throw new ControlRequestError('Another stack operation is still running.', 409)
    let resolve!: () => void
    const current: Lease = { epoch: lockEpoch, abort: new AbortController(), kind, requestKey, done: new Promise<void>((done) => { resolve = done }), resolve: () => resolve() }
    lease = current
    generation++
    operation = { state: 'running', services: [...services], error: null }
    cache = null
    return current
  }

  function requireCurrent(current: Lease) {
    if (current.epoch !== lockEpoch || current.abort.signal.aborted) throw new ControlRequestError('AIStudio cleared its runtime configuration. Retry the operation.', 423)
    if (lease !== current) throw new ControlRequestError('The configuration transition has ended.', 409)
  }

  function invalidate(): Promise<void> {
    if (cleanup) return cleanup
    const pending = lease?.done
    deps.invalidateSensitive?.()
    lockEpoch++
    generation++
    probeAbort.abort()
    probeAbort = new AbortController()
    lease?.abort.abort()
    configured = false
    setupComplete = false
    credentials = {}
    repositorySnapshot = null
    connections = Object.fromEntries(deps.config.services.map((service) => [service.id, { mode: 'local', computeBackend: null, url: '', device: null, configuration: {} }]))
    operation = null
    cache = null
    if (!deps.clearSensitive) return Promise.resolve()
    const clearing = Promise.resolve(pending).then(() => deps.clearSensitive!()).finally(() => { if (cleanup === clearing) cleanup = null })
    cleanup = clearing
    return clearing
  }

  function release(current: Lease, failure: string | null = null) {
    if (lease !== current) return
    lease = null
    generation++
    operation = failure && current.epoch === lockEpoch ? { state: 'failed', services: operation?.services ?? [], error: failure } : null
    cache = null
    current.resolve()
  }

  function install(snapshot: SetupRepositorySnapshot) {
    const priorRepository = JSON.stringify(repositorySnapshot)
    repositorySnapshot = structuredClone(snapshot)
    const previous = JSON.stringify({ connections, credentials, configured, setupComplete })
    configure(snapshot.connections, snapshot.credentials)
    configured = true
    setupComplete = snapshot.evidence.complete
    if (priorRepository !== JSON.stringify(repositorySnapshot) || previous !== JSON.stringify({ connections, credentials, configured, setupComplete })) { generation++; cache = null }
  }

  async function synchronizeConfiguration(owner?: Lease) {
    if (!deps.configuration || (lease && lease !== owner)) return
    const expected = generation
    try {
      const snapshot = await deps.configuration()
      if (generation !== expected || (owner ? lease !== owner : lease !== null)) return
      install(snapshot)
    } catch (error) {
      if (generation !== expected || (owner ? lease !== owner : lease !== null)) return
      // Only a lock (423) clears configuration; a failed request leaves the verified configuration in place.
      if ((error as { status?: unknown })?.status !== 423) return
      void invalidate().catch(() => {})
      deps.onLocked?.()
    }
  }

  function snapshot() { return { connections: structuredClone(connections), credentials: { ...credentials }, configured, setupComplete, repository: repositorySnapshot ? structuredClone(repositorySnapshot) : null, epoch: lockEpoch, signal: probeAbort.signal } }
  type Configuration = ReturnType<typeof snapshot>

  function configure(next: Record<string, ServiceConnection>, keys: Record<string, string | null>) {
    for (const [id, connection] of Object.entries(next)) {
      const definition = definitions.get(id)
      if (definition) validateComputeSelection(definition, connection)
      if (!definition || !definition.allowedModes.includes(connection.mode)) throw new ControlRequestError('The service does not support that connection mode.')
      if (connection.mode === 'remote') {
        let url: URL
        try { url = new URL(connection.url) } catch { throw new ControlRequestError('A remote service needs a valid HTTP(S) URL.') }
        if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash || connection.device) throw new ControlRequestError('Remote service URLs must not contain credentials or reserve local hardware.')
      } else if (connection.url) throw new ControlRequestError('A local service cannot use a remote URL.')
    }
    if (JSON.stringify(connections) !== JSON.stringify(next) || JSON.stringify(credentials) !== JSON.stringify(keys)) cache = null
    connections = structuredClone(next)
    credentials = { ...keys }
  }

  async function nativeHealth(service: ServiceDefinition, state: Configuration, container?: ContainerState): Promise<ReadinessResult> {
    if (state.epoch !== lockEpoch || state.signal.aborted) return { state: 'unavailable', detail: 'Unlock and verify service configuration first.' }
    const connection = state.connections[service.id]
    const remote = connection?.mode === 'remote'
    const strategy = remote ? service.remoteHealth! : service.health
    if (strategy.kind === 'docker') {
      if (!container || container.state !== 'running') return { state: 'unavailable', detail: 'Waiting for the managed container.' }
      if (container.health === 'healthy') return { state: 'ready', detail: 'The container health check passed.' }
      if (container.health === 'starting') return { state: 'unavailable', detail: 'Waiting for the container health check.' }
      return { state: 'unhealthy', detail: container.health === 'unhealthy' ? 'The container health check is failing.' : 'The service declares Docker readiness but its container has no HEALTHCHECK result.' }
    }
    return probe(async () => {
      const base = remote ? connection.url.replace(/\/+$/, '') : `${deps.network.gateway}${service.route.path}`
      return probeHttpReadiness({ url: `${base}${strategy.path}`, strategy, timeoutMs: deps.config.timings.healthTimeoutMs, maxBytes: deps.config.limits.healthResponseBytes,
        signal: state.signal, fetch: deps.fetch, headers: remote && state.credentials[service.id] ? { authorization: `Bearer ${state.credentials[service.id]}` } : undefined })
    })
  }

  function active(container: ContainerState) { return ['running', 'restarting', 'paused'].includes(container.state) }
  function matchesDevice(definition: ServiceDefinition, connection: ServiceConnection | undefined, container: ContainerState): boolean {
    if (!definition.hardware) return true
    if (connection?.computeBackend !== container.computeBackend) return false
    if (active(container) && container.deviceVerified !== true) return false
    const wanted = connection?.device
    const actual = container.device
    return Boolean(wanted && actual && wanted.kind === actual.kind && (wanted.kind === 'cpu' || (actual.kind === 'nvidia' && wanted.id.toLowerCase() === actual.id.toLowerCase())))
  }

  /** Whether the container was started with the saved values of the fields `which` picks (of those that reach it). */
  function matchesFields(definition: ServiceDefinition, connection: ServiceConnection | undefined, container: ContainerState, which: (field: ServiceDefinition['configuration'][number]) => boolean): boolean {
    return definition.configuration.filter((field) => reachesContainer(field) && which(field)).every((field) => (connection?.configuration[field.id] ?? '') === (container.configuration?.[field.id] ?? ''))
  }
  const matchesModel = (definition: ServiceDefinition, connection: ServiceConnection | undefined, container: ContainerState) => matchesFields(definition, connection, container, (field) => field.kind === 'model-file')
  const matchesSettings = (definition: ServiceDefinition, connection: ServiceConnection | undefined, container: ContainerState) => matchesFields(definition, connection, container, () => true)

  function conflictingOwner(definition: ServiceDefinition, connection: ServiceConnection, containers: ContainerState[]): boolean {
    const selected = connection.device
    if (selected?.kind !== 'nvidia' || !definition.hardware) return false
    return containers.some((container) => {
      const other = definitions.get(container.service)
      if (container.service === definition.id || !active(container) || !other?.hardware || (!definition.hardware!.exclusive || !other.hardware.exclusive)) return false
      return !container.device || (container.device.kind === 'nvidia' && container.device.id.toLowerCase() === selected.id.toLowerCase())
    })
  }

  function staleContainers(state: Configuration, containers: ContainerState[]) {
    return containers.filter((container) => {
      const definition = definitions.get(container.service)
      if (!definition || bootstrapServices.has(container.service)) return false
      const connection = state.connections[container.service]
      return connection?.mode !== 'local' || !matchesDevice(definition, connection, container) || !matchesSettings(definition, connection, container)
    })
  }

  async function assertConfiguration(current: Lease, state: Configuration) {
    requireCurrent(current)
    if (deps.configuration && state.repository) {
      const latest = await deps.configuration()
      requireCurrent(current)
      if (latest.revision !== state.repository.revision || latest.evidence.fingerprint !== state.repository.evidence.fingerprint) throw new ControlRequestError('Runtime settings changed. Review the current selection before starting its services.', 409)
    }
  }

  async function reconcile(current: Lease, state = snapshot(), actual?: DockerState) {
    requireCurrent(current)
    const inspected = actual ?? await deps.inspect()
    requireCurrent(current)
    if (!inspected.available) throw new ControlRequestError('Docker is unavailable. Start Docker before applying service configuration.', 503)
    const stale = staleContainers(state, inspected.containers)
    const stopping = [...new Set(stale.filter(active).map((container) => container.service))]
    if (stopping.length) await stopWithin(current, stopping, true)
    return stale
  }

  function requiredConfiguration(definition: ServiceDefinition, values: Record<string, string> | undefined): string | null {
    const field = definition.configuration.find((field) => field.required && !values?.[field.id]?.trim())
    return field ? `Configure ${field.label} before starting ${definition.label}.` : null
  }

  function localConfigurationProblem(definition: ServiceDefinition, connection: ServiceConnection, state: Configuration): string | null {
    try {
      const backend = validateComputeSelection(definition, connection, true)
      if (backend && !hasComputeAdapter(backend)) return 'The selected compute backend is not implemented.'
    } catch (error) { return error instanceof Error ? error.message : 'Choose an available compute backend.' }
    const required = requiredConfiguration(definition, connection.configuration)
    if (required) return required
    if (definition.hardware) {
      try { validateAllocation({ services: [definition] }, { [definition.id]: connection }, undefined, undefined, [definition.id], cpuInventoryNow()) }
      catch (error) { return error instanceof Error ? error.message : 'Choose a supported compute device.' }
    }
    if (definition.libraryMounts.length && state.repository) {
      const libraryId = state.repository.runtime.libraryService
      const library = definitions.get(libraryId)
      if (!library || requiredConfiguration(library, state.connections[libraryId]?.configuration)) return 'Configure the model library location before starting its consumers.'
    }
    return null
  }

  async function serviceState(definition: ServiceDefinition, containers: ContainerState[], available: boolean, state: Configuration): Promise<ControlService> {
    const connection = state.connections[definition.id] ?? { mode: 'local' as const, computeBackend: null, url: '', device: null, configuration: {} }
    const base = { id: definition.id, label: definition.label, model: null, modelService: definition.loadsModel, mode: connection.mode, allowedModes: [...definition.allowedModes], current: false, imageCurrent: true }
    if (!state.configured && !bootstrapServices.has(definition.id)) return { ...base, state: 'needs-configuration', detail: 'Unlock and verify service configuration first.' }
    const candidates = containers.filter((container) => container.service === definition.id)
    if (connection.mode !== 'local' && candidates.some(active)) return { ...base, state: 'needs-configuration', detail: 'A previous local container is still active. Apply the selected connection to stop it.' }
    if (connection.mode === 'disabled') return { ...base, state: 'disabled', detail: 'This optional service is disabled.' }
    if (connection.mode === 'local' && !bootstrapServices.has(definition.id)) {
      const problem = localConfigurationProblem(definition, connection, state)
      if (problem) return { ...base, state: 'needs-configuration', detail: problem }
    }
    if (connection.mode === 'remote' || !definition.containerRequired) {
      const health = await nativeHealth(definition, state)
      return { ...base, state: health.state === 'ready' ? 'healthy' : health.state === 'loading' ? 'model-loading' : health.state, detail: health.detail }
    }
    if (!available) return { ...base, state: 'unavailable', detail: 'Waiting for Docker.' }
    const container = candidates.find((container) => container.state === 'running') ?? candidates[0]
    if (!container) return { ...base, state: 'missing', detail: 'Not installed or started yet.' }
    // current: a running container whose device and every configuration value it receives match the saved desired configuration.
    const current = container.state === 'running' && matchesDevice(definition, connection, container) && matchesSettings(definition, connection, container)
    const selected = { ...base, model: container.model, current, imageCurrent: container.imageCurrent ?? true }
    // a stopped container is only a leftover: the next start recreates it with the saved model, device and settings, so
    // differences from them are not a setup problem until it runs (Docker's own start failures still read unhealthy)
    if (container.state === 'exited' || container.state === 'dead') {
      if (container.startFailed) return { ...selected, state: 'unhealthy', detail: 'Docker could not start the container. Check its configuration and retry.' }
      return { ...selected, state: 'stopped', detail: 'Container is stopped.' }
    }
    if (state.repository && deps.matchesConfiguration && !(await deps.matchesConfiguration(state.repository, definition.id, container))) return { ...selected, state: 'needs-configuration', detail: 'The container uses a different model library. Apply the saved runtime configuration.' }
    if (conflictingOwner(definition, connection, containers)) return { ...selected, state: 'needs-configuration', detail: 'Another managed container still holds this exclusive GPU. Apply service configuration before continuing.' }
    if (!matchesModel(definition, connection, container)) return { ...selected, state: 'needs-configuration', detail: 'The container runs a different selected model. Apply the saved model configuration.' }
    if (!matchesDevice(definition, connection, container)) return { ...selected, state: 'needs-configuration', detail: 'The container uses a different compute allocation. Apply the selected device before continuing.' }
    if (!matchesSettings(definition, connection, container)) return { ...selected, state: 'needs-configuration', detail: 'The container runs with different saved settings. Restart it to apply them.' }
    if (container.state === 'restarting' && (container.restartCount ?? 0) > 0 && (container.exitCode ?? 0) !== 0) return { ...selected, state: 'unhealthy', detail: `The container exited with code ${container.exitCode} and is restarting. Check its configuration and retry.` }
    // Docker records why a container could not be started (for example an invalid mount); it will not start by itself.
    if (container.startFailed && container.state !== 'running') return { ...selected, state: 'unhealthy', detail: 'Docker could not start the container. Check its configuration and retry.' }
    if (container.state === 'restarting' || container.state === 'created') return { ...selected, state: 'starting', detail: 'Container is starting.' }
    if (container.state !== 'running') return { ...selected, state: 'stopped', detail: 'Container is stopped.' }
    if (container.health === 'starting') return { ...selected, state: 'starting', detail: 'Waiting for the container health check before its route becomes available.' }
    if (operation?.state === 'running' && operation.services.includes(definition.id)) return { ...selected, state: 'starting', detail: 'Applying the service configuration.' }
    const health = await nativeHealth(definition, state, container)
    if (health.state === 'ready') return { ...selected, state: 'healthy', detail: health.detail }
    if (health.state === 'loading') return { ...selected, state: 'model-loading', detail: health.detail }
    if (health.state === 'unhealthy' || container.health === 'unhealthy') return { ...selected, state: 'unhealthy', detail: health.state === 'unhealthy' ? health.detail : 'The container health check is failing.' }
    return { ...selected, state: 'starting', detail: health.detail }
  }

  async function readStatus(): Promise<ControlStatus> {
    const expected = generation
    const docker = await deps.inspect().catch(() => ({ available: false, containers: [] }))
    const unlockServices = deps.config.groups.unlock.map((id) => definitions.get(id)!)
    const storageRunning = unlockServices.every((service) => docker.containers.some((container) => container.service === service.id && container.state === 'running'))
    const initial = snapshot()
    if (!lease && expected === generation) {
      const storage = storageRunning ? await Promise.all(unlockServices.map((service) => nativeHealth(service, initial, docker.containers.find((container) => container.service === service.id && container.state === 'running')))) : []
      if (storageRunning && storage.every((health) => health.state === 'ready')) await synchronizeConfiguration()
      // Only a definite answer invalidates: storage stopped (with Docker answering) or reporting unhealthy. An
      // unreachable or slow probe (gateway restart, busy app) proves nothing; keep the current configuration.
      else if (deps.configuration && !lease && expected === generation && ((docker.available && !storageRunning) || storage.some((health) => health.state === 'unhealthy'))) void invalidate().catch(() => {})
    }
    const state = snapshot()
    let services = await Promise.all(deps.config.services.map((definition) => serviceState(definition, docker.containers, docker.available, state)))
    if (state.epoch !== lockEpoch) services = services.map((service) => bootstrapServices.has(service.id) ? service : { ...service, state: 'needs-configuration', mode: 'local', model: null, detail: 'Unlock and verify service configuration first.' })
    return {
      docker: { state: docker.available ? 'available' : 'unavailable', message: docker.available ? null : 'Start Docker Desktop or Docker Engine, then retry.' },
      services, operation: operation ? { ...operation, services: [...operation.services] } : null,
      bootstrapServices: [...deps.config.groups.foundation], pollMs: deps.config.timings.pollMs, network: { ...deps.network },
    }
  }

  function status(): Promise<ControlStatus> {
    if (!cache || (cache.settled && now() - cache.at >= deps.config.timings.cacheMs)) {
      const current = { at: now(), settled: false, value: Promise.resolve(null as unknown as ControlStatus) }
      current.value = readStatus().finally(() => { current.settled = true; current.at = now() })
      cache = current
    }
    return cache.value
  }

  function start(input: StartServicesRequest): Promise<ControlStatus> {
    const parsed = v.safeParse(requestSchema, input)
    if (!parsed.success) throw new ControlRequestError('The service startup request is invalid.')
    const request = parsed.output
    if (new Set(request.services).size !== request.services.length) throw new ControlRequestError('Select each service only once.')
    for (const id of request.services) {
      if (!definitions.has(id)) throw new ControlRequestError('The requested service is not managed by Conductor.')
      if (bootstrapServices.has(id)) throw new ControlRequestError('Docker Compose owns foundation and app deployment. Run docker compose up for the foundation.')
    }
    const requestKey = JSON.stringify({ expected: request.expected, services: [...request.services].sort(), restart: [...request.restart ?? []].sort(), configuration: Object.fromEntries(Object.entries(request.configuration ?? {}).sort().map(([id, fields]) => [id, Object.fromEntries(Object.entries(fields).sort())])) })
    if (lease) {
      if (lease.kind === 'start' && lease.requestKey === requestKey) return lease.admission ?? status()
      throw new ControlRequestError('Another stack operation is still running.', 409)
    }
    const current = reserve('start', request.services, requestKey)
    current.admission = beginStart(request, current).then((status) => {
      if (current.epoch !== lockEpoch) throw new ControlRequestError('AIStudio cleared its runtime configuration. Retry the operation.', 423)
      return status
    }).catch((error) => { if (!current.deployed) release(current); throw error })
    return current.admission
  }

  async function beginStart(request: StartServicesRequest, current: Lease): Promise<ControlStatus> {
    const applicationRequest = request.services.some((id) => !bootstrapServices.has(id))
    if (applicationRequest) await synchronizeConfiguration(current)
    requireCurrent(current)
    const state = snapshot()
    if (request.expected && (state.repository?.revision !== request.expected.revision || state.repository?.evidence.fingerprint !== request.expected.fingerprint)) throw new ControlRequestError('Runtime settings changed. Review the current selection before starting its services.', 409)
    const provisioning = request.services.every((id) => deps.config.groups.provisioning?.includes(id))
    if (applicationRequest && (!state.configured || (!state.setupComplete && !provisioning && state.repository?.evidence.issues.length !== 0))) throw new ControlRequestError('Complete the required runtime configuration before starting application services.', 409)
    request = { ...request, configuration: Object.fromEntries(request.services.filter((id) => state.connections[id]?.mode === 'local').map((id) => [id, { ...state.connections[id]?.configuration, ...request.configuration?.[id] }])) }
    for (const [id, values] of Object.entries(request.configuration ?? {})) for (const [key, value] of Object.entries(values)) if (state.repository && value !== state.connections[id]?.configuration[key]) throw new ControlRequestError('Save the desired service configuration before starting it.', 409)
    for (const id of request.restart ?? []) if (!request.services.includes(id) || state.connections[id]?.mode !== 'local') throw new ControlRequestError('Only selected local services can be restarted.')
    for (const [id, values] of Object.entries(request.configuration ?? {})) {
      const definition = definitions.get(id)
      if (!definition || !request.services.includes(id) || state.connections[id]?.mode !== 'local') throw new ControlRequestError('Configuration must name a selected local service.')
      for (const [key, value] of Object.entries(values)) {
        const field = definition.configuration.find((field) => field.id === key)
        if (!field) throw new ControlRequestError('Unknown or invalid service configuration.')
        const problem = configurationProblem(field, value, deps.config.limits.configurationChars)
        if (problem) throw new ControlRequestError(problem)
      }
    }
    for (const id of request.services) if (state.connections[id]?.mode === 'local') { const problem = requiredConfiguration(definitions.get(id)!, request.configuration?.[id]); if (problem) throw new ControlRequestError(problem) }
    const actual = await deps.inspect()
    requireCurrent(current)
    if (!actual.available) throw new ControlRequestError('Docker is unavailable. Start Docker before installing services.', 503)
    const selected = new Set<string>()
    function add(id: string) {
      if (bootstrapServices.has(id)) return
      if (state.connections[id]?.mode === 'remote') return
      if (state.connections[id]?.mode === 'disabled') throw new ControlRequestError('A required service is disabled.')
      for (const dependency of definitions.get(id)!.dependencies) if (!selected.has(dependency)) add(dependency)
      selected.add(id)
    }
    for (const id of request.services) add(id)
    for (const id of selected) { const problem = requiredConfiguration(definitions.get(id)!, { ...state.connections[id]?.configuration, ...request.configuration?.[id] }); if (problem) throw new ControlRequestError(problem) }
    const backends: Record<string, string> = {}
    for (const id of selected) {
      const backend = validateComputeSelection(definitions.get(id)!, state.connections[id], true)
      if (backend) { if (!hasComputeAdapter(backend)) throw new ControlRequestError('The selected compute backend is not implemented.'); backends[id] = backend }
    }
    const gpuRequired = [...selected].filter((id) => definitions.get(id)!.hardware)
    let devices: ReturnType<typeof validateAllocation> = {}
    if (gpuRequired.length) {
      const needsNvidia = gpuRequired.some((id) => state.connections[id]?.device?.kind === 'nvidia')
      if (needsNvidia && !deps.inventory) throw new ControlRequestError('Discover and configure the required compute devices first.')
      const inventory = needsNvidia ? await deps.inventory!() : null
      requireCurrent(current)
      if (inventory && inventory.state !== 'ready') throw new ControlRequestError(inventory.message ?? 'Compute devices are unavailable.')
      devices = validateAllocation(deps.config, state.connections, undefined, inventory?.devices, [...selected], await readCpuInventory())
      const selectedUuids = new Set(gpuRequired.flatMap((id) => devices[id]?.kind === 'nvidia' ? [devices[id].id] : []))
      if (selectedUuids.size && !deps.verifyGpu) throw new ControlRequestError('Physical GPU verification is unavailable. Restart Conductor before starting GPU services.', 503)
      for (const uuid of selectedUuids) {
        requireCurrent(current)
        await deps.verifyGpu!(uuid, current.abort.signal)
        requireCurrent(current)
      }
    }
    // Desired settings may also change through source edits, restore or startup upgrades.
    // Reconcile actual project-owned grants before any new assignment can start.
    await assertConfiguration(current, state)
    const stale = await reconcile(current, state, actual)
    if (!selected.size) { release(current); return status() }
    const restart = [...new Set([...(request.restart ?? []), ...stale.filter((container) => selected.has(container.service)).map((container) => container.service)])]
    operation = { state: 'running', services: [...selected], error: null }
    cache = null
    current.deployed = true
    void Promise.resolve().then(async () => { await assertConfiguration(current, state); return deps.start({ services: [...selected], configuration: Object.fromEntries([...selected].map((id) => [id, { ...state.connections[id]?.configuration, ...request.configuration?.[id] }])), restart, devices, backends }, current.abort.signal, state.repository ?? undefined) }).then(() => { release(current) }, (error) => {
      const message = error instanceof ControlRequestError ? error.message : error instanceof Error && ['Docker with Compose is not installed.', 'The stack operation exceeded its startup time limit. Retry after checking Docker.', 'Docker could not start the selected services. Check their configuration and retry.'].includes(error.message) ? error.message : 'The selected services could not be started. Check Docker and retry.'
      release(current, message)
    })
    return status()
  }

  async function stopWithin(current: Lease, services: string[], reconcile = false) {
    requireCurrent(current)
    const protectedServices = [...deps.config.groups.bootstrap, ...deps.config.groups.unlock]
    if (services.some((id) => !definitions.has(id) || protectedServices.includes(id) || (!reconcile && connections[id]?.mode !== 'local'))) throw new ControlRequestError('This service cannot be stopped by setup.')
    if (!deps.stop) throw new ControlRequestError('Service stopping is unavailable.')
    operation = { state: 'running', services: [...services], error: null }
    cache = null
    try { await deps.stop(services) } catch { throw new ControlRequestError('The service could not be stopped. Its existing hardware allocation remains reserved.', 503) }
    finally { cache = null }
    requireCurrent(current)
  }

  async function stop(services: string[]) {
    const current = reserve('stop', services)
    try { await stopWithin(current, services) } finally { release(current) }
  }

  async function transition<T>(action: (access: ControlTransition) => Promise<T>): Promise<T> {
    const current = reserve('transition', [])
    try {
      const result = await action({ signal: current.abort.signal, reconcile: async () => { await reconcile(current) }, stop: (services) => stopWithin(current, services), install: (snapshot) => {
        requireCurrent(current)
        install(snapshot)
      } })
      requireCurrent(current)
      return result
    } finally { release(current) }
  }

  return { invalidate, status, start, stop, transition, cancelStart: async () => { const current = lease; if (current?.kind === 'start') { current.abort.abort(); await current.done } }, idle: async () => { while (lease) await lease.done }, busy: () => lease !== null || cleanup !== null }
}
