import type { ConfigureServiceRequest, ServiceConnection, SetupConfigurationRepository, SetupRepositorySnapshot } from '../../contracts/setup.ts'
import { validateComputeSelection } from '../../contracts/compute.ts'
import type { CpuInventory, SetupGpuStatus, SetupStatus, SetupWorkflow, SetupInstallOperation } from '../../contracts/setup-status.ts'
import { GpuConfigurationError, validateAllocation, type GpuInventory, type GpuProbeProgress } from '../../contracts/gpu.ts'
import type { StartupBootstrap } from '../control/configuration.ts'
import type { ControlPlane } from '../control/types.ts'
import { ControlRequestError } from '../control/service.ts'
import { readCpuInventory } from '../control/compute/cpu.ts'
import type { WeightroomRuntime } from '../weightroom/runtime.ts'
import type { RuntimeChanges } from '../control/changes.ts'
import * as v from 'valibot'

const configureSchema = v.strictObject({
  service: v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/)), revision: v.string(),
  connection: v.strictObject({ computeBackend: v.nullable(v.string()), configuration: v.record(v.string(), v.string()), mode: v.picklist(['local', 'remote', 'disabled']), url: v.string(), device: v.nullable(v.variant('kind', [v.strictObject({ kind: v.literal('cpu') }), v.strictObject({ kind: v.literal('nvidia'), id: v.string() })])) }),
  credential: v.optional(v.nullable(v.string())),
})

type Dependencies = {
  now?: () => number
  catalog: StartupBootstrap
  repository: SetupConfigurationRepository
  control: ControlPlane
  weightroom: Pick<WeightroomRuntime, 'status' | 'validate' | 'access' | 'invalidate' | 'progress'>
  /** Runtime changes: install waits follow them, and progress is reported through them. */
  changes: RuntimeChanges
  inventory: (options?: { prepare?: boolean; refresh?: boolean; onProgress?: (progress: GpuProbeProgress) => void }) => Promise<GpuInventory>
}

/** Conductor validates and coordinates setup; the repository alone stores versioned settings and secrets. */
export function createSetupWorkflow(deps: Dependencies): SetupWorkflow {
  const now = deps.now ?? Date.now
  let inventory: GpuInventory | null = null
  let progress: GpuProbeProgress | null = null
  let discovery: Promise<void> | null = null
  // The host CPU is read once; discovered() is synchronous, so it reports null only until that first read lands.
  let cpu: CpuInventory | null = null
  const cpuRead = readCpuInventory().then((value) => { cpu = value }, () => {})
  // A ready decision stays valid for the current configuration until invalidate() (lock/global invalidation)
  // fires or a write below persists a new revision; it is never re-derived per model request.
  let cachedAccess: { complete: boolean; ready: boolean } | null = null
  type InstallJob = { abort: AbortController; at: number; operation: Omit<SetupInstallOperation, 'elapsedMs'>; admission: Promise<SetupStatus>; done: Promise<void>; revision: string | null; fingerprint: string | null }
  let installation: InstallJob | null = null
  /** GPU discovery as it stands, without starting one. */
  const discovered = (): SetupGpuStatus => ({ inventory: inventory ? structuredClone(inventory) : null, progress: progress ? { ...progress } : null, cpu: cpu ? structuredClone(cpu) : null })

  function connection(id: string, next: ServiceConnection) {
    const definition = deps.catalog.services.find((service) => service.id === id)
    if (definition) validateComputeSelection(definition, next)
    if (!definition || !definition.allowedModes.includes(next.mode)) throw new ControlRequestError('That service does not support the requested connection mode.')
    if (next.mode === 'remote') {
      let url: URL
      try { url = new URL(next.url) } catch { throw new ControlRequestError('Enter a valid remote API base URL.') }
      if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash || next.device) throw new ControlRequestError('Remote connections cannot contain inline credentials or reserve a local GPU.')
    } else if (next.url) throw new ControlRequestError('Only remote services use a custom API URL.')
    if (next.mode === 'disabled' && next.device) throw new ControlRequestError('Disabled services cannot reserve hardware.')
  }

  async function publicStatus(snapshot: SetupRepositorySnapshot): Promise<SetupStatus> {
    const control = await deps.control.status()
    const issues = [...snapshot.evidence.issues]
    await cpuRead
    try { validateAllocation(deps.catalog, snapshot.connections, undefined, undefined, snapshot.evidence.requiredServices, cpu) }
    catch (error) {
      const diagnostic = error instanceof GpuConfigurationError ? error.diagnostic : null
      const duplicate = diagnostic?.code === 'missing-device' && issues.some((issue) => issue.id === `device:${diagnostic.serviceId}`)
      if (!duplicate) issues.push({ id: 'hardware', label: 'Compute devices', message: error instanceof Error ? error.message : 'Choose valid compute devices.', href: '/' })
    }
    const required = control.services.filter((service) => snapshot.evidence.requiredServices.includes(service.id))
    const library = await deps.weightroom.status(snapshot)
    const verified = await deps.repository.snapshot()
    const coherent = verified.revision === snapshot.revision && verified.evidence.fingerprint === snapshot.evidence.fingerprint
    const ready = coherent && library.ready && snapshot.evidence.complete && !issues.length && required.length === snapshot.evidence.requiredServices.length && required.every((service) => service.state === 'healthy')
    return {
      ...snapshot.evidence, libraryServiceId: snapshot.runtime.libraryService, weightroom: library,
      // services: a required service or its compute choice is missing; verify: configured, not yet started and verified
      stage: !library.ready ? 'weightroom' : issues.some((issue) => issue.id === 'hardware' || /^(service|backend|device):/.test(issue.id)) ? 'services' : ready ? 'ready' : 'verify', issues, complete: snapshot.evidence.complete && !issues.length, revision: snapshot.revision, ready, installOperation: installation && (installation.revision === null || (installation.revision === snapshot.revision && installation.fingerprint === snapshot.evidence.fingerprint)) ? { ...installation.operation, elapsedMs: Math.max(0, now() - installation.at) } : null,
      services: deps.catalog.services.map((definition) => ({
        id: definition.id, label: definition.label, allowedModes: [...definition.allowedModes],
        connection: snapshot.connections[definition.id] ?? { mode: 'local', computeBackend: null, url: '', device: null, configuration: {} },
        hasCredential: Boolean(snapshot.credentials[definition.id]),
        hardware: definition.hardware ? { allowed: [...definition.hardware.allowed], exclusive: definition.hardware.exclusive, defaultBackend: definition.hardware.defaultBackend, computeBackends: definition.hardware.computeBackends.map((backend) => ({ ...backend })) } : null,
        readiness: control.services.find((service) => service.id === definition.id) ?? null,
      })),
    }
  }

  async function validateDevices(connections: Record<string, ServiceConnection>, required: string[] = []) {
    await cpuRead
    const usesGpu = Object.values(connections).some((connection) => connection.mode === 'local' && connection.device?.kind === 'nvidia')
    if (usesGpu) {
      const current = await deps.inventory()
      inventory = current
      if (current.state !== 'ready') throw new ControlRequestError(current.message ?? 'Discover the available GPUs first.')
      validateAllocation(deps.catalog, connections, undefined, current.devices, required, cpu)
    } else validateAllocation(deps.catalog, connections, undefined, undefined, required, cpu)
  }

  async function currentInstallation(job: InstallJob) {
    if (installation !== job) throw new Error('Runtime preparation was superseded.')
    job.abort.signal.throwIfAborted()
    const current = await deps.repository.snapshot()
    if (installation !== job) throw new Error('Runtime preparation was superseded.')
    job.abort.signal.throwIfAborted()
    if (current.revision !== job.revision || current.evidence.fingerprint !== job.fingerprint) {
      await deps.control.cancelStart()
      throw new Error('Runtime settings changed. Review the current configuration and restart preparation.')
    }
    return current
  }
  /** Waits for the next runtime change; the services it waits on may be starting or loading, so they are probed meanwhile. */
  async function waitForInstallation(job: InstallJob) {
    const release = deps.changes.probe()
    try { await deps.changes.next(job.abort.signal) } finally { release() }
  }
  function report(job: InstallJob, operation: InstallJob['operation']) { job.operation = operation; deps.changes.notify() }
  function installPhase(job: InstallJob, phase: SetupInstallOperation['phase'], message: string) { report(job, { state: 'running', phase, message, error: null }) }
  function serviceFailure(status: Awaited<ReturnType<ControlPlane['status']>>, ids: string[]) {
    if (status.docker.state !== 'available') throw new Error('Docker became unavailable. Restore it and retry preparation.')
    if (status.operation?.state === 'failed' && status.operation.services.some((id) => ids.includes(id))) throw new Error(status.operation.error || 'A required service could not start. Retry preparation.')
    for (const id of ids) {
      const service = status.services.find((entry) => entry.id === id)
      const applying = status.operation?.state === 'running' && status.operation.services.includes(id)
      if (!applying && service && ['unhealthy', 'unavailable', 'disabled', 'needs-configuration', 'stopped', 'missing'].includes(service.state)) throw new Error(`${service.label}: ${service.detail}`)
    }
  }
  function readinessDeadline(clock: { since: number | null }, status: Awaited<ReturnType<ControlPlane['status']>>, ids: string[]) {
    // Compose commands have their own deadline; downloads have no service-start deadline.
    if (status.operation?.state === 'running' && status.operation.services.some((id) => ids.includes(id))) { clock.since = null; return }
    clock.since ??= now()
    if (now() - clock.since >= deps.catalog.timings.readinessTimeoutMs) {
      const waiting = status.services.filter((service) => ids.includes(service.id) && service.state !== 'healthy').map((service) => service.label)
      throw new Error(`${waiting.join(', ') || 'Required services'} did not become ready within the configured startup time limit. Check their status and retry preparation.`)
    }
  }
  async function runInstallation(job: InstallJob, captured: SetupRepositorySnapshot) {
    try {
      const external = new Set(deps.catalog.groups.bootstrap)
      const libraryId = captured.runtime.libraryService
      if (!(await deps.weightroom.status(await currentInstallation(job))).ready) {
        installPhase(job, 'services', 'Starting the configured model library.')
        await currentInstallation(job)
        await deps.control.start({ services: [libraryId], expected: { revision: job.revision!, fingerprint: job.fingerprint! } })
        const waiting = { since: null as number | null }
        for (;;) {
          const current = await currentInstallation(job)
          const library = await deps.weightroom.status(current)
          if (library.ready) break
          const status = await deps.control.status()
          const applying = status.operation?.state === 'running' && status.operation.services.includes(libraryId)
          if (library.error && !library.operation && !applying) throw new Error(library.error)
          serviceFailure(status, [libraryId])
          readinessDeadline(waiting, status, [libraryId])
          await waitForInstallation(job)
        }
      }
      const infrastructure = captured.evidence.requiredServices.filter((id) => id !== libraryId && !external.has(id) && captured.connections[id]?.mode === 'local')
      // every service set to local comes up with the runtime, optional ones too (the video engine, media, Blender): nothing that is
      // turned on stays offline after `docker compose up`. Setup is complete once the required ones are healthy.
      const enabled = deps.catalog.services.map((service) => service.id).filter((id) => id !== libraryId && !external.has(id) && captured.connections[id]?.mode === 'local')
      installPhase(job, 'services', 'Starting runtime services.')
      const before = await deps.control.status()
      await currentInstallation(job)
      // a service a running start is deploying (a GPU swap's restart) is on its way: starting it again would be refused
      const applying = (id: string) => before.operation?.state === 'running' && before.operation.services.includes(id)
      const missing = [...new Set([...infrastructure, ...enabled])].filter((id) => !applying(id) && !['healthy', 'starting', 'model-loading'].includes(before.services.find((service) => service.id === id)?.state ?? 'missing'))
      if (missing.length) { await currentInstallation(job); await deps.control.start({ services: missing, expected: { revision: job.revision!, fingerprint: job.fingerprint! } }) }
      const servicesWait = { since: null as number | null }
      for (;;) {
        const current = await currentInstallation(job)
        const status = await deps.control.status()
        if (current.evidence.requiredServices.every((id) => status.services.find((service) => service.id === id)?.state === 'healthy')) {
          await complete(job.fingerprint!)
          job.abort.signal.throwIfAborted()
          report(job, { state: 'complete', phase: 'services', message: 'Runtime setup is verified and ready.', error: null }); return
        }
        serviceFailure(status, infrastructure)
        readinessDeadline(servicesWait, status, infrastructure)
        await waitForInstallation(job)
      }
    } catch (error) {
      if (installation === job && !job.abort.signal.aborted) report(job, { state: 'failed', phase: job.operation.phase, message: 'Runtime preparation stopped.', error: error instanceof Error ? error.message : 'Runtime preparation failed. Retry preparation.' })
    }
  }
  function install(): Promise<SetupStatus> {
    if (installation?.operation.state === 'running') return installation.admission.catch(() => undefined).then(() => status())
    const job: InstallJob = { abort: new AbortController(), at: now(), operation: { state: 'running', phase: 'checking', message: 'Checking runtime configuration.', error: null }, admission: null!, done: Promise.resolve(), revision: null, fingerprint: null }
    installation = job
    job.admission = (async () => {
      let current: SetupRepositorySnapshot
      try {
        current = await deps.repository.snapshot()
        job.abort.signal.throwIfAborted()
        if (current.evidence.issues.length) throw new ControlRequestError('Save the required runtime configuration before installing services.', 409)
        const before = await deps.control.status()
        job.abort.signal.throwIfAborted()
        // Conductor itself (the unlock group) is running this check: its own Docker health check passing later proves nothing more
        if (deps.catalog.groups.foundation.filter((id) => !deps.catalog.groups.unlock.includes(id)).some((id) => before.services.find((service) => service.id === id)?.state !== 'healthy')) throw new ControlRequestError('The Docker Compose foundation is not ready. Run docker compose up and wait for its health checks.', 503)
        job.revision = current.revision; job.fingerprint = current.evidence.fingerprint
        job.done = runInstallation(job, current)
      } catch (error) {
        if (installation === job && !job.abort.signal.aborted) report(job, { state: 'failed', phase: 'checking', message: 'Runtime preparation could not start.', error: error instanceof Error ? error.message : 'Check configuration and retry.' })
        throw error
      }
      // Once accepted, a failed response observation must not terminate or duplicate the background job.
      return publicStatus(current)
    })()
    return job.admission
  }

  const complete = (fingerprint: string) => deps.control.transition(async (transition) => {
      if (typeof fingerprint !== 'string' || !/^[0-9a-f]{64}$/.test(fingerprint)) throw new ControlRequestError('The setup confirmation is invalid.')
      const current = await deps.repository.snapshot()
      if (current.evidence.fingerprint !== fingerprint) throw new ControlRequestError('Setup changed. Review the current configuration before continuing.', 409)
      if (current.evidence.issues.length) throw new ControlRequestError('Complete all required configuration before continuing.')
      await validateDevices(current.connections, current.evidence.requiredServices)
      transition.install(current)
      await transition.reconcile()
      const status = await deps.control.status()
      for (const id of current.evidence.requiredServices) if (current.connections[id]?.mode === 'remote' && status.services.find((service) => service.id === id)?.state !== 'healthy') throw new ControlRequestError('A required remote service did not pass its health check.')
      const library = await deps.weightroom.status(current)
      if (!library.ready || current.evidence.requiredServices.some((id) => status.services.find((service) => service.id === id)?.state !== 'healthy')) throw new ControlRequestError('Wait until the model library and all required services are ready before completing setup.', 409)
      const saved = await deps.repository.complete(fingerprint)
      transition.install(saved)
      cachedAccess = null
      return publicStatus(saved)
    })

  let reading: Promise<SetupStatus> | null = null
  const status = () => reading ??= (async () => publicStatus(await deps.repository.snapshot()))().finally(() => { reading = null })
  return {
    invalidate: () => { installation?.abort.abort(); installation = null; reading = null; cachedAccess = null },
    status,
    access: async () => {
      if (cachedAccess) return cachedAccess
      const current = await status()
      const result = { complete: current.complete, ready: current.ready }
      if (result.ready) cachedAccess = result
      return result
    },
    weightroomAccess: async () => deps.weightroom.access(await deps.repository.snapshot()),
    configureWeightroom: (input) => deps.control.transition(async (transition) => {
      const current = await deps.repository.snapshot()
      if (!input || typeof input.home !== 'string' || input.revision !== current.revision) throw new ControlRequestError('Model library settings changed. Review the current configuration and retry.', 409)
      const sources = { ...current.sourceCredentials, ...input.credentials }
      for (const source of current.runtime.requiredCredentials) if (!sources[source]) throw new ControlRequestError(`Save the required ${source === 'hf' ? 'Hugging Face' : 'Civitai'} token first.`)
      transition.install(current)
      await deps.weightroom.validate(current, input.home, transition.signal)
      const libraryId = current.runtime.libraryService
      const changingHome = current.connections[libraryId].configuration.home !== input.home
      const stop = new Set([libraryId])
      if (changingHome) {
        for (const definition of deps.catalog.services) if (definition.configuration.some((field) => field.kind === 'model-file') || definition.dependencies.includes(libraryId)) stop.add(definition.id)
      }
      await transition.stop([...stop].filter((id) => current.connections[id]?.mode === 'local' && !deps.catalog.groups.bootstrap.includes(id)))
      deps.weightroom.invalidate()
      const saved = await deps.repository.configureWeightroom(input)
      transition.install(saved)
      cachedAccess = null
      return publicStatus(saved)
    }),
    startWeightroom: async () => {
      const current = await deps.repository.snapshot()
      if (current.evidence.issues.some((issue) => issue.id.startsWith('library:'))) throw new ControlRequestError('Save the model library location and required source credentials first.')
      await deps.control.start({ services: [current.runtime.libraryService] })
      return publicStatus(await deps.repository.snapshot())
    },
    configureServices: (input) => deps.control.transition(async (transition) => {
      const current = await deps.repository.snapshot()
      if (!input || input.revision !== current.revision) throw new ControlRequestError('Runtime settings changed. Review the current configuration and retry.', 409)
      if (!(await deps.weightroom.status(current)).ready) throw new ControlRequestError('Start and verify the model library first.', 409)
      transition.install(current)
      for (const [id, value] of Object.entries(input.connections ?? {})) connection(id, value)
      const next = { ...current.connections, ...input.connections }
      await validateDevices(next)
      const stop = Object.keys(input.connections).filter((id) => current.connections[id]?.mode === 'local' && JSON.stringify(current.connections[id]) !== JSON.stringify(next[id]))
      if (stop.length) await transition.stop(stop)
      const saved = await deps.repository.configureServices(input)
      transition.install(saved)
      cachedAccess = null
      await transition.reconcile()
      return publicStatus(saved)
    }),
    install,
    configure: (input) => deps.control.transition(async (transition) => {
      const parsed = v.safeParse(configureSchema, input)
      if (!parsed.success) throw new ControlRequestError('The service configuration request is invalid.')
      input = parsed.output
      const current = await deps.repository.snapshot()
      if (input.revision !== current.revision) throw new ControlRequestError('Service settings changed. Review the latest configuration and try again.', 409)
      transition.install(current)
      connection(input.service, input.connection)
      const next = { ...current.connections, [input.service]: input.connection }
      await validateDevices(next)
      const previous = current.connections[input.service]
      const changingHardware = JSON.stringify(previous?.device) !== JSON.stringify(input.connection.device) || previous?.mode !== input.connection.mode
      const stop = new Set<string>()
      if (previous?.mode === 'local' && changingHardware) stop.add(input.service)
      if (input.connection.mode === 'local' && input.connection.device) {
        for (const service of deps.catalog.services) if (service.hardware && current.connections[service.id]?.mode === 'local' && !current.connections[service.id].device) stop.add(service.id)
      }
      if (stop.size) {
        await transition.stop([...stop])
      }
      const saved = await deps.repository.configure(input)
      transition.install(saved)
      cachedAccess = null
      return publicStatus(saved)
    }),
    complete,
    gpus(prepare = false, refresh = false): SetupGpuStatus {
      if (!discovery && (!inventory || prepare || refresh)) {
        progress = { phase: 'checking', message: 'Checking Docker GPU support.' }
        discovery = deps.inventory({ prepare, refresh, onProgress: (value) => { progress = value; deps.changes.notify() } }).then((value) => { inventory = value }, () => { inventory = { state: 'unavailable', vendor: 'nvidia', devices: [], message: 'GPU discovery failed. Check Docker and retry.', probeImage: null } }).finally(() => { discovery = null; progress = null; deps.changes.notify() })
      }
      return discovered()
    },
    discovered,
    progress: () => JSON.stringify({ installation: installation?.operation ?? null, library: deps.weightroom.progress() }),
    idle: async () => { await installation?.done; await deps.control.idle(); if (discovery) await discovery },
  }
}
