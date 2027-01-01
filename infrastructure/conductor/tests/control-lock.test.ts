import { test } from 'bun:test'
import { fixtureComputeBackend, fixtureDevice, runtimeSnapshotFields, libraryFixture, fixtureServiceConfiguration } from './test-helpers.ts'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { addModelWorker } from './test-helpers.ts'
const withWorker = () => { const config = parseStartupBootstrap(bootstrap); addModelWorker(config); return config }
import { createControlPlane, ControlRequestError } from '../server/control/service.ts'
import { createSetupWorkflow } from '../server/setup/workflow.ts'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import { createHandler } from '../server/handler.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import type { ContainerState } from '../server/control/docker.ts'
import { assert, assertEquals, deferred } from './test-helpers.ts'
import { createRuntimeChanges } from '../server/control/changes.ts'

const GPU = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
function snapshot(): SetupRepositorySnapshot {
  return { ...runtimeSnapshotFields(), revision: 'fixture', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['conductor', 'browser'] }, credentials: { llm: 'private-fixture-key' }, connections: Object.fromEntries(withWorker().services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service, service.id === 'llm' ? 'remote' : service.id === 'comfyui-video' ? 'disabled' : 'local'), configuration: fixtureServiceConfiguration(service), mode: service.id === 'llm' ? 'remote' : service.id === 'comfyui-video' ? 'disabled' : 'local', url: service.id === 'llm' ? 'https://remote.fixture/v1' : '', device: service.id === 'comfyui' ? { kind: 'nvidia', id: GPU } : service.id === 'llm' || service.id === 'comfyui-video' ? null : fixtureDevice(service, GPU) }])) }
}
const health = () => Response.json({ ok: true, status: 'ok', loaded: true, devices: [{}], data: [{}] })
function containers(): ContainerState[] { return withWorker().services.filter((service) => service.id !== 'llm' && service.id !== 'comfyui-video').map((service) => ({ id: service.id, service: service.id, state: 'running', health: 'healthy', model: null, configuration: {}, device: service.id === 'comfyui' ? { kind: 'nvidia', id: GPU } : fixtureDevice(service, GPU), computeBackend: fixtureComputeBackend(service), deviceVerified: Boolean(service.hardware) })) }
function locked(error: unknown) { assert(error instanceof ControlRequestError && error.status === 423, String(error)) }

test('controller lock aborts a private readiness probe and active deployment while discarding stale ready results', async () => {
  const config = withWorker(), entered = deferred(), releaseProbe = deferred()
  let requests = 0, probeSignal: AbortSignal | null = null, commandSignal: AbortSignal | null = null
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers() }),
    start: async (_request, signal) => { commandSignal = signal!; await new Promise<void>((resolve) => signal!.addEventListener('abort', () => resolve(), { once: true })) },
    fetch: async (url, init) => {
      if (String(url).startsWith('https://remote.fixture')) { requests++; probeSignal = init!.signal!; entered.resolve(); await releaseProbe.promise }
      return health()
    },
  })
  await control.transition(async (transition) => transition.install(snapshot()))
  const pending = control.start({ services: ['browser'] }).then(() => null, (error) => error)
  await entered.promise
  control.invalidate()
  assert((probeSignal as AbortSignal | null)?.aborted && (commandSignal as AbortSignal | null)?.aborted)
  releaseProbe.resolve()
  locked(await pending)
  await control.idle()
  const status = await control.status()
  assertEquals(status.services.find((service) => service.id === 'llm')?.state, 'needs-configuration')
  assertEquals(requests, 1, 'cleared remote credentials are never sent by a later status')
})

test('readiness work queued behind a limiter cannot send captured credentials after lock', async () => {
  const config = withWorker(), entered = deferred()
  config.limits.probeParallelism = 1
  let first = true, authorized = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers() }), start: async () => {},
    fetch: async (_url, init) => {
      if (new Headers(init?.headers).has('authorization')) authorized++
      if (first) { first = false; entered.resolve(); await new Promise((_resolve, reject) => init!.signal!.addEventListener('abort', () => reject(new DOMException('fixture lock', 'AbortError')), { once: true })) }
      return health()
    },
  })
  await control.transition(async (transition) => transition.install(snapshot()))
  const reading = control.status()
  await entered.promise
  control.invalidate()
  const status = await reading
  assertEquals(authorized, 0)
  assertEquals(status.services.find((service) => service.id === 'llm')?.state, 'needs-configuration')
})

test('lock while discovering hardware prevents a late service start', async () => {
  const config = withWorker(), entered = deferred(), release = deferred()
  let starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => { starts++ }, fetch: async () => health(),
    inventory: async () => { entered.resolve(); await release.promise; return { state: 'ready', vendor: 'nvidia', devices: [{ id: GPU, name: 'Fixture', memoryMiB: 100, pciBus: 'fixture' }], message: null, probeImage: 'fixture' } },
  })
  await control.transition(async (transition) => transition.install(snapshot()))
  const pending = control.start({ services: ['comfyui'] }).then(() => null, (error) => error)
  await entered.promise
  control.invalidate()
  release.resolve()
  locked(await pending)
  await control.idle()
  assertEquals(starts, 0)
})

test('lock after accepted stop prevents wizard persistence and stale connection restoration', async () => {
  const config = withWorker(), entered = deferred(), release = deferred()
  let saves = 0
  const current = snapshot()
  current.connections.llm = { computeBackend: 'cuda', configuration: { model: 'qwen/model.gguf' }, mode: 'local', url: '', device: { kind: 'nvidia', id: 'GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb' } }
  const repository = { configureWeightroom: async () => current, configureServices: async () => current, snapshot: async () => current, configure: async () => { saves++; return current }, complete: async () => current, models: async () => ({ ready: true, total: 0, present: 0, problems: [], items: [] }) }
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {}, fetch: async () => health(), stop: async () => { entered.resolve(); await release.promise } })
  const workflow = createSetupWorkflow({ changes: createRuntimeChanges(5), weightroom: libraryFixture(), catalog: config, repository, control, inventory: async () => ({ state: 'ready', vendor: 'nvidia', devices: [{ id: GPU, name: 'Fixture', memoryMiB: 100, pciBus: 'fixture' }], message: null, probeImage: 'fixture' }) })
  const pending = workflow.configure({ service: 'llm', revision: current.revision, connection: { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://new.fixture/v1', device: null } }).then(() => null, (error) => error)
  await entered.promise
  control.invalidate()
  release.resolve()
  locked(await pending)
  assertEquals(saves, 0)
  assertEquals((await control.status()).services.find((service) => service.id === 'llm')?.state, 'needs-configuration')
})

test('the authenticated config lock endpoint invalidates controller secrets as well as model state', async () => {
  const config = withWorker()
  let authorized = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {}, fetch: async (_url, init) => { if (new Headers(init?.headers).has('authorization')) authorized++; return health() } })
  await control.transition(async (transition) => transition.install(snapshot()))
  assertEquals((await control.status()).services.find((service) => service.id === 'llm')?.state, 'healthy')
  const store = createConfigStore(), queue = createQueue({ config: store })
  const handler = createHandler({ token: 'fixture', config: store, queue, control })
  const response = await handler(new Request('http://fixture/config', { method: 'DELETE', headers: { authorization: 'Bearer fixture' } }))
  assertEquals(response.status, 200)
  const before = authorized
  assertEquals((await control.status()).services.find((service) => service.id === 'llm')?.state, 'needs-configuration')
  assertEquals(authorized, before)
})

test('a repository snapshot arriving after lock cannot reinstall private controller configuration', async () => {
  const config = withWorker(), entered = deferred(), release = deferred()
  let authorized = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {}, fetch: async (_url, init) => { if (new Headers(init?.headers).has('authorization')) authorized++; return health() } })
  const pending = control.transition(async (transition) => { entered.resolve(); await release.promise; transition.install(snapshot()) }).then(() => null, (error) => error)
  await entered.promise
  control.invalidate()
  release.resolve()
  locked(await pending)
  assertEquals((await control.status()).services.find((service) => service.id === 'llm')?.state, 'needs-configuration')
  assertEquals(authorized, 0)
})

test('runtime lock clears broker authority synchronously and waits for accepted deployment before stopping inherited keys', async () => {
  const config = withWorker(), entered = deferred(), released = deferred()
  const events: string[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), fetch: async () => health(),
    start: async (_input, signal) => { entered.resolve(); await released.promise; assert(signal!.aborted); events.push('settled') },
    invalidateSensitive: () => { events.push('invalidated') }, clearSensitive: async () => { events.push('stopped') },
  })
  await control.transition(async (transition) => transition.install(snapshot()))
  const start = control.start({ services: ['browser'] }).catch(() => null)
  await entered.promise
  const stopping = control.invalidate()
  assertEquals(events, ['invalidated'])
  released.resolve()
  await stopping; await start
  assertEquals(events, ['invalidated', 'settled', 'stopped'])
})

test('an unreachable or slow storage probe keeps verified configuration; only stopped storage invalidates it', async () => {
  const config = withWorker(), events: string[] = []
  let reachable = true, storageState = 'running', clock = 0
  const tick = () => { clock += config.timings.cacheMs + 1 }
  const control = createControlPlane({ config, network: startupNetwork(config), start: async () => {}, now: () => clock,
    inspect: async () => ({ available: true, containers: [{ id: 'conductor', service: 'conductor', state: storageState, health: storageState === 'running' ? 'healthy' : null, model: null, configuration: {} }] }),
    configuration: async () => snapshot(),
    fetch: async () => { if (!reachable) throw new TypeError('gateway restarting'); return health() },
    clearSensitive: async () => { events.push('stopped') },
  })
  await control.status()
  reachable = false
  tick(); await control.status()
  assertEquals(events, [])
  storageState = 'exited'
  tick(); await control.status()
  await new Promise((resolve) => setTimeout(resolve, 0))
  assertEquals(events, ['stopped'])
})
