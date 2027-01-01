import { createHash } from 'node:crypto'
import { posix } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import type { SetupRepositorySnapshot } from '../../contracts/setup.ts'
import type { WeightroomSetupStatus } from '../../contracts/runtime-setup.ts'
import type { WeightroomRuntimePolicy } from '../../contracts/weightroom.ts'
import { type StartupBootstrap } from '../control/configuration.ts'
import { type ComposeStart, type ContainerState, type createDockerControl, managedLabels } from '../control/docker.ts'
import { readArchivedFile } from './archive.ts'
import { runWeightroomAdapter } from './exec.ts'
import { daemonLibraryPath, sameDaemonPath } from './paths.ts'
import { prepareLibraryViews, verifyLibraryDirectory } from './filesystem.ts'
import { ControlRequestError } from '../control/service.ts'

export type WeightroomAccess = { routePath: string; token: string; home: string; identity: string }
export type WeightroomRuntime = ReturnType<typeof createWeightroomRuntime>
type DockerControl = ReturnType<typeof createDockerControl>
class LibraryHealthError extends Error {
  constructor(message: string, readonly retryable: boolean) { super(message); this.name = 'LibraryHealthError' }
}

/** Library configuration is encrypted; only this adapter handles the vendor's environment-only bootstrap. */
export function createWeightroomRuntime(options: { docker: DockerControl; config: StartupBootstrap; policy: WeightroomRuntimePolicy; gateway: string; root: string; env?: Record<string, string | undefined>; fetch?: typeof fetch; onProgress?: () => void }) {
  const { docker, config, policy } = options
  const env = options.env ?? process.env
  const fetcher = options.fetch ?? fetch
  let proof: { identity: string; fingerprint: string } | null = null
  type Phase = NonNullable<WeightroomSetupStatus['operation']>['phase']
  let operation: { phase: Phase; message: string } | null = null
  let operationStartedAt = 0
  let active: { key: string; promise: Promise<void> } | null = null
  let error: string | null = null
  let epoch = 0
  let abort = new AbortController()
  const defaultHome = env.AISTUDIO_NATIVE_WEIGHTROOM_HOME?.trim()
  const defaultSource = env.AISTUDIO_WEIGHTROOM_HOME_SOURCE === 'cache' ? 'cache' as const : 'configured' as const
  const fingerprint = (snapshot: SetupRepositorySnapshot) => createHash('sha256').update(JSON.stringify({ home: snapshot.connections[snapshot.runtime.libraryService]?.configuration.home, sources: snapshot.sourceCredentials })).digest('hex')

  let deployment: ReturnType<DockerControl['deployment']> | null = null
  async function home(value: string) {
    const { mounts } = await (deployment ??= docker.deployment().catch((error) => { deployment = null; throw error }))
    const model = mounts.find((mount) => mount.destination === '/model-store')!
    const stack = mounts.find((mount) => mount.destination === options.root)!
    if (!defaultHome) throw new Error('The bootstrap must provide the native model-library location. Restart the foundation with its configured home.')
    return daemonLibraryPath(value, [{ native: defaultHome, daemon: model.source }, ...(env.AISTUDIO_NATIVE_STACK_ROOT ? [{ native: env.AISTUDIO_NATIVE_STACK_ROOT, daemon: stack.source }] : [])])
  }
  async function inspect(snapshot: SetupRepositorySnapshot) {
    const id = snapshot.runtime.libraryService
    const listed = await docker.client.listContainers({ filters: { label: managedLabels(config.docker.project, id) } })
    if (listed.length !== 1) throw new Error('Start and verify the configured model library.')
    const container = docker.client.getContainer(listed[0].Id)
    const data = await container.inspect()
    const selected = snapshot.connections[id]?.configuration.home
    if (!selected || data.State.Status !== 'running') throw new Error('Start and verify the configured model library.')
    const source = await home(selected)
    const mount = data.Mounts.find((mount) => mount.Destination === '/weightroom')
    if (!mount || mount.Type !== 'bind' || !mount.RW || !sameDaemonPath(mount.Source, source)) throw new Error('The model library is using a different location. Apply the saved location before continuing.')
    return { container, data, identity: `${data.Id}:${data.State.StartedAt}`, source }
  }
  function required(snapshot: SetupRepositorySnapshot) {
    for (const source of snapshot.runtime.requiredCredentials) if (!snapshot.sourceCredentials[source]) throw new Error(`Save the required ${source === 'hf' ? 'Hugging Face' : 'Civitai'} token before starting the model library.`)
  }
  async function health(snapshot: SetupRepositorySnapshot, signal: AbortSignal, starting = false) {
    const definition = config.services.find((service) => service.id === snapshot.runtime.libraryService)!
    if (definition.health.kind === 'docker') throw new Error('Model library setup requires its declared public health API.')
    let response: Response
    try { response = await fetcher(`${options.gateway}${definition.route.path}${definition.health.path}`, { redirect: 'error', signal: AbortSignal.any([signal, AbortSignal.timeout(config.timings.healthTimeoutMs)]) }) }
    catch { signal.throwIfAborted(); throw new LibraryHealthError('The model library API is starting or temporarily unreachable.', true) }
    const contentType = response.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase()
    if (starting && response.ok && contentType && policy.health.startupRetryContentTypes.includes(contentType)) {
      await response.body?.cancel()
      throw new LibraryHealthError('Waiting for the gateway to expose the model library route.', true)
    }
    const retryable = policy.health.retryStatuses.includes(response.status)
    const reader = response.body?.getReader()
    if (!reader) throw new LibraryHealthError(response.ok ? 'The model library returned an empty health response.' : `The model library health check failed (HTTP ${response.status}). Check its service configuration and retry.`, retryable)
    const chunks: Uint8Array[] = []; let total = 0
    try {
      for (;;) {
        const item = await reader.read(); if (item.done) break
        total += item.value.length
        if (total > config.limits.healthResponseBytes) throw new LibraryHealthError('The model library health response exceeds its configured limit.', false)
        chunks.push(item.value)
      }
    } catch (failure) {
      if (failure instanceof LibraryHealthError) throw failure
      signal.throwIfAborted()
      throw new LibraryHealthError('The model library health response was interrupted. Retry startup.', retryable || response.ok)
    } finally { await reader.cancel().catch(() => {}); reader.releaseLock() }
    let data: { ok?: boolean; keys?: { hf?: boolean; civitai?: boolean }; models?: number; error?: { code?: unknown } } | null = null
    try { data = JSON.parse(Buffer.concat(chunks).toString('utf8')) } catch { /* Never expose an upstream response body. */ }
    if (!response.ok) {
      const configured = typeof data?.error?.code === 'string' && Object.hasOwn(policy.health.errors, data.error.code) ? policy.health.errors[data.error.code] : null
      throw new LibraryHealthError(configured ?? `The model library health check failed (HTTP ${response.status}). Check its service configuration and retry.`, retryable)
    }
    if (data?.ok !== true) throw new LibraryHealthError('The model library returned an invalid readiness response. Check its service configuration and retry.', false)
    if (snapshot.runtime.requiredCredentials.some((source) => data.keys?.[source] !== true)) throw new LibraryHealthError('The model library did not activate its required source credentials. Reapply setup and retry.', false)
    return data
  }
  /**
   * A Weightroom already running with the saved location and its source credentials active (its health reports
   * them) is adopted as verified, so restarting Conductor does not stop or re-verify a library that is up.
   */
  async function adopt(snapshot: SetupRepositorySnapshot) {
    if (proof || operation) return
    const expected = epoch
    try {
      required(snapshot)
      const running = await inspect(snapshot)
      await health(snapshot, abort.signal)
      if (expected === epoch && !proof) proof = { identity: running.identity, fingerprint: fingerprint(snapshot) }
    } catch { /* not running or not healthy: setup starts it */ }
  }

  async function access(snapshot: SetupRepositorySnapshot): Promise<WeightroomAccess> {
    const expected = epoch
    required(snapshot)
    await adopt(snapshot)
    const running = await inspect(snapshot)
    if (!proof || proof.identity !== running.identity || proof.fingerprint !== fingerprint(snapshot)) throw new Error('Resume and verify the model library with its saved configuration.')
    const stream = await running.container.getArchive({ path: policy.token.path })
    const bytes = await readArchivedFile(stream as unknown as AsyncIterable<Uint8Array>, posix.basename(policy.token.path), policy.token.maxBytes, policy.token.archiveBytes)
    try {
      const token = new TextDecoder('utf-8', { fatal: true }).decode(bytes).trim()
      if (!token || /\s/.test(token)) throw new Error('The model library API token is invalid.')
      if (expected !== epoch) throw new Error('AIStudio cleared its runtime configuration. Retry once it is ready.')
      return { token, home: snapshot.connections[snapshot.runtime.libraryService].configuration.home, identity: running.identity, routePath: config.services.find((service) => service.id === snapshot.runtime.libraryService)!.route.path }
    } finally { bytes.fill(0) }
  }
  async function validate(snapshot: SetupRepositorySnapshot, value: string, signal: AbortSignal) {
    const source = await home(value)
    const id = snapshot.runtime.libraryService
    const resolved = await docker.resolved({ services: [id], modelHome: source }, signal)
    const user = String(resolved[id]?.user ?? '')
    if (!/^\d+:\d+$/.test(user)) throw new Error('The model library must declare its numeric service UID and GID before validating storage.')
    const image = policy.filesystem.image.kind === 'image' ? policy.filesystem.image.reference : (await (deployment ??= docker.deployment())).image
    await verifyLibraryDirectory(docker.client, source, user, policy, signal, image)
    return source
  }
  function start(request: ComposeStart, signal: AbortSignal, snapshot: SetupRepositorySnapshot): Promise<void> {
    const key = JSON.stringify({ epoch, services: [...request.services].sort(), restart: [...request.restart ?? []].sort(), configuration: request.configuration, devices: request.devices, fingerprint: fingerprint(snapshot) })
    if (active) {
      if (active.key === key) return active.promise
      return Promise.reject(new Error('Another model library operation is still running. Wait for it to finish.'))
    }
    const promise = startAttempt(request, signal, snapshot).finally(() => { if (active?.promise === promise) active = null })
    active = { key, promise }
    return promise
  }

  async function startAttempt(request: ComposeStart, signal: AbortSignal, snapshot: SetupRepositorySnapshot): Promise<void> {
    const id = snapshot.runtime.libraryService
    // The library is verified on its own first, so a worker that fails to start never invalidates or stops it.
    if (request.services.includes(id) && request.services.length > 1) {
      await startAttempt({ ...request, services: [id], restart: request.restart?.filter((service) => service === id) }, signal, snapshot)
      return startAttempt({ ...request, services: request.services.filter((service) => service !== id), restart: request.restart?.filter((service) => service !== id) }, signal, snapshot)
    }
    const expected = epoch
    const applyLibrary = request.services.includes(id)
    const combined = AbortSignal.any([signal, abort.signal])
    let attemptedLibrary = false
    const phase = (value: Phase, message: string) => { if (applyLibrary) { operation = { phase: value, message }; options.onProgress?.() } }
    if (applyLibrary) { error = null; operationStartedAt = Date.now(); phase('validating', 'Checking the model library location and service permissions.') }
    try {
      combined.throwIfAborted()
      const source = await home(snapshot.connections[id].configuration.home)
      const listed = await docker.inspect()
      const stale = [] as string[]
      for (const service of request.services) {
        const definition = config.services.find((entry) => entry.id === service)!
        const actual = listed.containers.find((entry) => entry.service === service)
        if (actual && definition.libraryMounts.some((expected) => !actual.mounts?.some((mount) => mount.destination === expected.target && sameDaemonPath(mount.source, expected.path ? `${source.replace(/\/$/, '')}/${expected.path}` : source)))) stale.push(service)
      }
      request = { ...request, restart: [...new Set([...(request.restart ?? []), ...stale])] }
      let requiresBootstrap = false
      if (!applyLibrary) await access(snapshot)
      else {
        required(snapshot)
        let current: Awaited<ReturnType<typeof inspect>> | null = null
        await adopt(snapshot)
        try { current = await inspect(snapshot) } catch { /* Missing/mismatched workers require a fresh start. */ }
        requiresBootstrap = !current || !proof || proof.identity !== current.identity || proof.fingerprint !== fingerprint(snapshot) || (request.restart ?? []).includes(id)
        if (!requiresBootstrap) {
          try { await health(snapshot, combined) } catch { requiresBootstrap = true }
        }
        if (!requiresBootstrap && request.services.length === 1) return
        if (requiresBootstrap) {
          proof = null
          await validate(snapshot, snapshot.connections[id].configuration.home, combined)
          combined.throwIfAborted()
          request = { ...request, restart: [...new Set([...(request.restart ?? []), id])] }
        }
      }
      phase('preparing', 'Preparing the model library container.')
      attemptedLibrary = applyLibrary && requiresBootstrap
      await docker.start({ ...request, modelHome: source }, combined, (value) => phase(value, value === 'preparing' ? 'Preparing the model library container.' : 'Starting the model library container.'))
      combined.throwIfAborted()
      if (!requiresBootstrap) return
      const running = await inspect(snapshot)
      const startup = AbortSignal.any([combined, AbortSignal.timeout(policy.handoff.timeoutMs)])
      phase('starting', 'Waiting for the model library process to start.')
      let session: string | null = null
      while (!session) {
        startup.throwIfAborted()
        const current = await running.container.inspect()
        if (`${current.Id}:${current.State.StartedAt}` !== running.identity) throw new Error('The model library restarted during startup. Retry the operation.')
        if (current.State.Status !== 'running') throw new Error('The model library stopped before it could start. Check its container configuration and retry.')
        const response = await runWeightroomAdapter(running.container, 'probe', policy, startup) as { ready?: boolean; session?: string | null }
        if (response.ready && typeof response.session === 'string') session = response.session
        else await delay(policy.handoff.pollMs, undefined, { signal: startup })
      }
      phase('launching', 'Starting the model library with its saved source credentials.')
      const bytes = new TextEncoder().encode(JSON.stringify({ version: 1, session, sources: snapshot.sourceCredentials }))
      try {
        const response = await runWeightroomAdapter(running.container, 'receive', policy, startup, bytes) as { accepted?: boolean }
        if (!response.accepted) throw new Error('The model library did not accept its saved configuration. Retry startup.')
      } finally { bytes.fill(0) }
      phase('checking', 'Waiting for the model library health check.')
      while (true) {
        startup.throwIfAborted()
        const current = await running.container.inspect()
        if (`${current.Id}:${current.State.StartedAt}` !== running.identity) throw new Error('The model library restarted during startup. Retry the operation.')
        if (current.State.Status !== 'running') throw new Error('The model library stopped while loading. Check its container configuration and retry.')
        if (current.State.Health?.Status === 'starting') { await delay(policy.handoff.pollMs, undefined, { signal: startup }); continue }
        if (current.State.Health?.Status === 'unhealthy') throw new Error('The model library failed its container health check. Check its startup configuration and retry.')
        try { await health(snapshot, startup, true); break }
        catch (failure) { startup.throwIfAborted(); if (!(failure instanceof LibraryHealthError) || !failure.retryable) throw failure; await delay(policy.handoff.pollMs, undefined, { signal: startup }) }
      }
      await prepareLibraryViews(running.container, config.services.flatMap((service) => service.libraryMounts.map((mount) => mount.path)).filter(Boolean), policy.filesystem.maxOutputBytes, AbortSignal.any([combined, AbortSignal.timeout(policy.filesystem.timeoutMs)]))
      if (expected !== epoch) throw new Error('AIStudio cleared its runtime configuration. Retry once it is ready.')
      proof = { identity: running.identity, fingerprint: fingerprint(snapshot) }
    } catch (failure) {
      if (!applyLibrary) throw failure
      proof = null
      const timedOut = failure instanceof Error && (failure.name === 'TimeoutError' || failure.name === 'AbortError') && !combined.aborted
      let detail = timedOut ? 'The model library did not finish startup within its configured time limit. Retry startup.' : failure instanceof Error ? failure.message : 'The model library could not start. Retry startup.'
      if (attemptedLibrary) {
        phase('stopping', 'Stopping the incomplete model library startup.')
        try { await docker.stop([id]) } catch { detail = 'The model library failed to start and could not be stopped. Stop its container before retrying.' }
      }
      if (expected === epoch) error = detail
      // plain words of its own: the start that failed passes them on instead of a generic failure
      throw new ControlRequestError(detail, 409)
    } finally { if (applyLibrary) { operation = null; options.onProgress?.() } }
  }

  return {
    home, validate, start, access,
    /** The library's own startup step and last error, for progress revisions. */
    progress: () => ({ operation, error }),
    async matches(snapshot: SetupRepositorySnapshot, id: string, container: ContainerState) {
      const definition = config.services.find((service) => service.id === id)!
      if (!definition.libraryMounts.length) return true
      const selected = snapshot.connections[snapshot.runtime.libraryService]?.configuration.home
      if (!selected) return false
      let source: string
      try { source = await home(selected) } catch { return false }
      return definition.libraryMounts.every((expected) => container.mounts?.some((actual) => actual.destination === expected.target && sameDaemonPath(actual.source, expected.path ? `${source.replace(/\/$/, '')}/${expected.path}` : source)))
    },
    async status(snapshot: SetupRepositorySnapshot): Promise<WeightroomSetupStatus> {
      const expected = epoch
      const base: WeightroomSetupStatus = { home: snapshot.connections[snapshot.runtime.libraryService]?.configuration.home || null, defaultHome: defaultHome ?? '', defaultSource, ready: false, credentials: { hf: Boolean(snapshot.sourceCredentials.hf), civitai: Boolean(snapshot.sourceCredentials.civitai) }, requiredCredentials: [...snapshot.runtime.requiredCredentials], error, operation: operation ? { ...operation, elapsedMs: Math.max(0, Date.now() - operationStartedAt) } : null, models: null }
      if (base.home && !operation) await adopt(snapshot)
      if (!base.home || operation || !proof) return base
      try { await access(snapshot); const result = await health(snapshot, abort.signal); if (expected !== epoch) return base; return { ...base, ready: true, error: null, models: typeof result.models === 'number' ? result.models : null } }
      catch (failure) { return { ...base, error: error ?? (failure instanceof Error ? failure.message : 'The model library is unavailable.') } }
    },
    async lock() {
      epoch++; abort.abort(); abort = new AbortController(); proof = null; operation = null; error = null
      // The configured adapter group is available before the app/vault, including after a Conductor restart.
      await docker.stop(config.groups.provisioning)
    },
    invalidate() { epoch++; abort.abort(); abort = new AbortController(); proof = null; operation = null; error = null },
  }
}
