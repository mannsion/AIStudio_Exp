import { test } from 'bun:test'
import { fixtureComputeBackend, runtimeSnapshotFields, libraryFixture, fixtureServiceConfiguration, fixtureDevice } from './test-helpers.ts'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { addModelWorker } from './test-helpers.ts'
const withWorker = () => { const config = parseStartupBootstrap(bootstrap); addModelWorker(config); return config }
import { reachesContainer } from '../contracts/configuration.ts'
import { createControlPlane, ControlRequestError } from '../server/control/service.ts'
import { createSetupWorkflow } from '../server/setup/workflow.ts'
import { type ComposeStart, type ContainerState } from '../server/control/docker.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import { assert, assertEquals, deferred, rejects } from './test-helpers.ts'
import { cudaDeviceIntent } from '../server/control/compute/cuda.ts'
import { GpuConfigurationError } from '../contracts/gpu.ts'
import { createRuntimeChanges } from '../server/control/changes.ts'

const A = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
const B = 'GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'
const C = 'GPU-cccccccc-cccc-cccc-cccc-cccccccccccc'
const configuration = () => withWorker()
const inventory = async () => ({ state: 'ready' as const, vendor: 'nvidia' as const, devices: [A, B, C].map((id) => ({ id, name: 'Fixture GPU', memoryMiB: 100, pciBus: id })), message: null, probeImage: 'fixture' })
function saved(): SetupRepositorySnapshot {
  const config = configuration()
  return { ...runtimeSnapshotFields(), revision: 'first', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['conductor', 'browser'] }, credentials: {}, connections: Object.fromEntries(config.services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service, service.id === 'comfyui-video' ? 'disabled' : 'local'), configuration: fixtureServiceConfiguration(service), mode: service.id === 'comfyui-video' ? 'disabled' : 'local', url: '', device: service.id === 'comfyui-video' ? null : fixtureDevice(service, service.id === 'comfyui' ? A : B) }])) }
}
function containers(state = saved()): ContainerState[] {
  return configuration().services.filter((service) => service.id !== 'comfyui-video').map((service) => {
    const values = Object.fromEntries(service.configuration.filter(reachesContainer).map((field) => [field.id, state.connections[service.id].configuration[field.id] ?? '']))
    const model = service.configuration.find((field) => field.kind === 'model-file' && (field.library?.role ?? 'model') === 'model')?.id
    return { id: `fixture-${service.id}`, service: service.id, state: 'running', health: 'healthy', model: model ? values[model] || null : null, configuration: values, device: state.connections[service.id].device, computeBackend: state.connections[service.id].computeBackend, deviceVerified: Boolean(service.hardware) }
  })
}
const health: typeof fetch = (input) => Promise.resolve(new URL(String(input)).pathname === '/ping' ? new Response('OK') : Response.json({ ok: true, status: 'ok', loaded: true, devices: [{}], data: [{}] }))
async function busy(run: () => unknown | Promise<unknown>) {
  try { await run() } catch (error) { assert(error instanceof ControlRequestError && error.status === 409, String(error)); return }
  throw new Error('Expected lifecycle contention to be rejected')
}

test('controller reserves admission before inspection, joins identical starts and rejects changed requests', async () => {
  const config = configuration(), inspection = deferred(), entered = deferred(), deployment = deferred()
  let inspected = 0, starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => { if (++inspected === 1) { entered.resolve(); await inspection.promise }; return { available: true, containers: [] } }, start: async () => { starts++; await deployment.promise }, fetch: health })
  const first = control.start({ services: ['browser'] })
  await entered.promise
  const joined = control.start({ services: ['browser'] })
  await busy(() => control.start({ services: ['weightroom'] }))
  await busy(() => control.start({ services: ['browser'], restart: ['browser'] }))
  inspection.resolve()
  await Promise.all([first, joined])
  assert(starts === 1)
  await busy(() => control.transition(async () => {}))
  deployment.resolve()
  await control.idle()
})

test('standalone stop holds the same reservation while status remains observable', async () => {
  const config = configuration(), finish = deferred(), entered = deferred()
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers() }), start: async () => { throw new Error('must not start') }, stop: async () => { entered.resolve(); await finish.promise }, fetch: health })
  const stopped = control.stop(['browser'])
  await entered.promise
  await busy(() => control.start({ services: ['browser'] }))
  const status = await control.status()
  assert(status.operation?.state === 'running' && status.operation.services.includes('browser'))
  finish.resolve()
  await stopped
  await control.idle()
})

test('wizard configure reserves snapshot, GPU discovery, stop and repository commit as one transition', async () => {
  const config = configuration(), snapshotHold = deferred(), snapshotEntered = deferred(), gpuHold = deferred(), gpuEntered = deferred(), stopHold = deferred(), stopEntered = deferred(), saveHold = deferred(), saveEntered = deferred()
  let current = saved()
  const running = containers(current)
  const repository = {
    snapshot: async () => { snapshotEntered.resolve(); await snapshotHold.promise; return structuredClone(current) },
    configure: async (input: { service: string; connection: SetupRepositorySnapshot['connections'][string] }) => { saveEntered.resolve(); await saveHold.promise; current.connections[input.service] = input.connection; current.revision = 'second'; return structuredClone(current) },
    configureWeightroom: async () => structuredClone(current), configureServices: async () => structuredClone(current),
    complete: async () => structuredClone(current), models: async () => ({ ready: true, total: 0, present: 0, problems: [], items: [] }),
  }
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), start: async () => {}, stop: async (ids) => { stopEntered.resolve(); await stopHold.promise; for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, configuration: repository.snapshot, inventory, verifyGpu: async () => {}, fetch: health })
  const workflow = createSetupWorkflow({ changes: createRuntimeChanges(5), weightroom: libraryFixture(), catalog: config, repository, control, inventory: async () => { gpuEntered.resolve(); await gpuHold.promise; return inventory() } })
  const pending = workflow.configure({ service: 'comfyui', revision: current.revision, connection: { computeBackend: 'cuda', configuration: {}, mode: 'local', url: '', device: { kind: 'nvidia', id: C } } })
  await snapshotEntered.promise
  await busy(() => control.start({ services: ['browser'] }))
  snapshotHold.resolve()
  await gpuEntered.promise
  await busy(() => control.start({ services: ['browser'] }))
  gpuHold.resolve()
  await stopEntered.promise
  await busy(() => control.start({ services: ['comfyui'] }))
  stopHold.resolve()
  await saveEntered.promise
  await busy(() => control.start({ services: ['browser'] }))
  saveHold.resolve()
  const result = await pending
  assert(result.revision === 'second' && result.services.find((service) => service.id === 'comfyui')?.connection.device?.kind === 'nvidia')
  await control.idle()
})

test('an older status repository response cannot replace the configuration installed by a transition', async () => {
  const config = configuration(), entered = deferred(), release = deferred()
  const before = saved(), after = saved()
  after.revision = 'new'
  after.connections.llm = { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://new.fixture/v1', device: null }
  let reads = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers().filter((item) => item.service !== 'llm') }), start: async () => {}, configuration: async () => { if (++reads === 1) { entered.resolve(); await release.promise; return before }; return after }, fetch: health })
  const oldStatus = control.status()
  await entered.promise
  await control.transition(async (access) => access.install(after))
  release.resolve()
  assert((await oldStatus).services.find((service) => service.id === 'llm')?.mode === 'remote')
  assert((await control.status()).services.find((service) => service.id === 'llm')?.mode === 'remote')
})

test('desired GPU source changes stop stale managed owners before recreating selected allocations', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  current.connections.comfyui.device = { kind: 'nvidia', id: C }
  running.find((item) => item.service === 'llm')!.device = { kind: 'nvidia', id: C }
  running.push({ id: 'unrelated', service: 'not-managed', state: 'running', health: null, model: null, configuration: {}, device: { kind: 'nvidia', id: C } })
  const events: unknown[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async (ids) => { events.push({ stop: ids }); for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async (request) => { events.push({ start: request }) },
  })
  assert((await control.status()).services.find((service) => service.id === 'comfyui')?.state === 'needs-configuration')
  await control.start({ services: ['comfyui'] })
  await control.idle()
  assertEquals(events[0], { stop: ['comfyui', 'llm'] })
  const request = (events[1] as { start: ComposeStart }).start
  assert(request.restart?.includes('comfyui') && request.devices?.comfyui.kind === 'nvidia' && request.devices.comfyui.id === C)
  assert(running.find((item) => item.service === 'not-managed')?.state === 'running')
})

test('desired remote mode stops a leftover local container without starting a remote replacement', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  current.connections.llm = { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://remote.fixture/v1', device: null }
  const stopped: string[] = []
  let starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, fetch: health,
    stop: async (ids) => { stopped.push(...ids); for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async () => { starts++ },
  })
  assert((await control.status()).services.find((service) => service.id === 'llm')?.state === 'needs-configuration')
  await control.start({ services: ['llm'] })
  assertEquals(stopped, ['llm'])
  assert(starts === 0 && (await control.status()).services.find((service) => service.id === 'llm')?.state === 'healthy')
})

test('CPU-capable selections do not require NVIDIA discovery', async () => {
  const config = configuration(), current = saved()
  config.services.find((service) => service.id === 'comfyui')!.hardware!.allowed = ['cpu']
  current.connections.comfyui.device = { kind: 'cpu' }
  let started: ComposeStart | null = null
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), configuration: async () => current, fetch: health,
    start: async (request) => { started = request }, inventory: async () => { throw new Error('CPU must not discover NVIDIA hardware') },
  })
  await control.start({ services: ['comfyui'] })
  await control.idle()
  assert((started as ComposeStart | null)?.devices?.comfyui.kind === 'cpu')
})

test('CUDA intent requires explicit NVIDIA runtime UUID injection and never trusts legacy requests or ordinal access', () => {
  assertEquals(cudaDeviceIntent([], 'nvidia', A), { kind: 'nvidia', id: A })
  assert(cudaDeviceIntent([{ Driver: 'nvidia', DeviceIDs: [A], Capabilities: [['gpu']] }], 'nvidia', A) === null)
  assert(cudaDeviceIntent([], 'nvidia', '0') === null)
  assert(cudaDeviceIntent([], 'nvidia') === null)
  assert(cudaDeviceIntent([], 'nvidia', A, [{ PathOnHost: '/dev/nvidia0' }]) === null)
  assertEquals(cudaDeviceIntent([], 'runc', 'void'), { kind: 'cpu' })
  assertEquals(cudaDeviceIntent([], 'runc'), { kind: 'cpu' })
})

test('status coalesces unfinished polls and bounds native health concurrency from bootstrap policy', async () => {
  const config = configuration()
  config.limits.probeParallelism = 2
  const entered = deferred(), release = deferred()
  let active = 0, maximum = 0, checks = 0, inspected = 0, now = 0, requests = 0
  const control = createControlPlane({ config, network: startupNetwork(config), now: () => now,
    inspect: async () => { inspected++; return { available: true, containers: containers() } }, start: async () => {},
    fetch: async (input) => { if (++requests === 1) return health(input); active++; maximum = Math.max(maximum, active); checks++; if (active === 2) entered.resolve(); try { await release.promise; return await health(input) } finally { active-- } },
  })
  const first = control.status()
  await entered.promise
  now += config.timings.cacheMs + 1
  const second = control.status()
  assert(first === second && inspected === 1, 'an unfinished status keeps a single shared probe set')
  release.resolve()
  await Promise.all([first, second])
  assert(maximum === 2 && checks > maximum)
})

test('oversized remote health responses are cancelled and cannot report readiness', async () => {
  const config = configuration(), current = saved()
  config.limits.healthResponseBytes = 32
  current.connections.llm = { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://remote.fixture/v1', device: null }
  let cancelled = false
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {},
    fetch: async () => new Response(new ReadableStream({ start(controller) { controller.enqueue(new Uint8Array(33)) }, cancel() { cancelled = true } })),
  })
  await control.transition(async (access) => access.install(current))
  const status = await control.status()
  assert(cancelled && status.services.find((service) => service.id === 'llm')?.state === 'unhealthy')
})

test('a required matching GPU stays gated while an optional stale owner still holds its exclusive device', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  running.find((item) => item.service === 'llm')!.device = { kind: 'nvidia', id: A }
  current.connections.llm = { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://remote.fixture/v1', device: null }
  const stopped: string[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async (ids) => { stopped.push(...ids); for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async () => {},
  })
  assert((await control.status()).services.find((service) => service.id === 'comfyui')?.state === 'needs-configuration')
  await control.start({ services: ['comfyui'] })
  await control.idle()
  assertEquals(stopped, ['llm'])
  assert((await control.status()).services.find((service) => service.id === 'comfyui')?.state === 'healthy')
})

test('changing the declared model makes a healthy old container unready and recreates it with the captured selected model', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  current.connections.llm.configuration.model = 'qwen/new-choice.gguf'
  const stopped: string[] = [], started: ComposeStart[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async (ids) => { stopped.push(...ids); for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async (request) => { started.push(request) },
  })
  const before = (await control.status()).services.find((service) => service.id === 'llm')!
  assert(before.state === 'needs-configuration' && before.detail.includes('selected model'))
  await control.start({ services: ['llm'], expected: { revision: current.revision, fingerprint: current.evidence.fingerprint } }); await control.idle()
  assertEquals(stopped, ['llm'])
  assert(started[0].restart?.includes('llm') && started[0].configuration?.llm.model === 'qwen/new-choice.gguf')
})

test('changing the optional vision projector marks a running container stale, and current is true only once it matches', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  const modelContainer = running.find((container) => container.service === 'llm')!
  assertEquals(modelContainer.configuration.visionProjector, '')
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async () => {}, start: async () => {},
  })
  const before = (await control.status()).services.find((service) => service.id === 'llm')!
  assertEquals(before.state, 'healthy')
  assertEquals(before.current, true)
  current.connections.llm.configuration.visionProjector = 'qwen/vision-projector.gguf'
  const after = (await control.status()).services.find((service) => service.id === 'llm')!
  assert(after.state === 'needs-configuration' && after.detail.includes('selected model'))
  assertEquals(after.current, false)
  modelContainer.configuration.visionProjector = 'qwen/vision-projector.gguf'
  const matching = (await control.status()).services.find((service) => service.id === 'llm')!
  assertEquals(matching.state, 'healthy')
  assertEquals(matching.current, true)
})

test('changing ComfyUI\'s optimizations marks it stale; starting recreates it with them, and an unknown option is refused', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  const comfy = running.find((container) => container.service === 'comfyui')!
  const stopped: string[] = [], started: ComposeStart[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async (ids) => { stopped.push(...ids); for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async (request) => { started.push(request) },
  })
  assertEquals((await control.status()).services.find((service) => service.id === 'comfyui')!.current, true)
  current.connections.comfyui.configuration.performance = 'fp8_matrix_mult autotune'
  const changed = (await control.status()).services.find((service) => service.id === 'comfyui')!
  assert(changed.state === 'needs-configuration' && changed.detail.includes('different saved settings') && !changed.current, changed.detail)
  // stopped, the same leftover is only stopped: the next start recreates it with the saved settings
  comfy.state = 'exited'
  const parked = (await control.status()).services.find((service) => service.id === 'comfyui')!
  assert(parked.state === 'stopped' && !parked.current, parked.detail)
  comfy.state = 'running'
  await control.start({ services: ['comfyui'] }); await control.idle()
  assertEquals(stopped, ['comfyui'])
  assert(started[0].restart?.includes('comfyui') && started[0].configuration?.comfyui.performance === 'fp8_matrix_mult autotune')
  comfy.state = 'running'
  comfy.configuration.performance = 'fp8_matrix_mult autotune'
  assertEquals((await control.status()).services.find((service) => service.id === 'comfyui')!.current, true)
  current.connections.comfyui.configuration.performance = 'turbo'
  await rejects(() => control.start({ services: ['comfyui'] }), 'unknown or repeated option')
})

test('a container started from an older image reports imageCurrent false until it is recreated', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  const weightroom = running.find((container) => container.service === 'weightroom')!
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, inventory, verifyGpu: async () => {}, fetch: health,
    stop: async () => {}, start: async () => {},
  })
  const fresh = (await control.status()).services.find((service) => service.id === 'weightroom')!
  assertEquals(fresh.imageCurrent, true)
  weightroom.imageCurrent = false
  const rebuilt = (await control.status()).services.find((service) => service.id === 'weightroom')!
  assertEquals(rebuilt.state, 'healthy')
  assertEquals(rebuilt.imageCurrent, false)
})

test('current is false for a remote service even when otherwise healthy', async () => {
  const config = configuration(), current = saved(), running = containers(current)
  current.connections.llm = { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://remote.fixture/v1', device: null }
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: running }), configuration: async () => current, fetch: health,
    stop: async (ids) => { for (const item of running) if (ids.includes(item.service)) item.state = 'exited' }, start: async () => {},
  })
  await control.start({ services: ['llm'] })
  const worker = (await control.status()).services.find((service) => service.id === 'llm')!
  assertEquals(worker.state, 'healthy')
  assertEquals(worker.current, false)
})

test('a changed expected configuration during GPU discovery cannot deploy a different unverified model or device', async () => {
  const config = configuration(), current = saved(), entered = deferred(), release = deferred()
  let starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), configuration: async () => structuredClone(current), fetch: health, start: async () => { starts++ },
    inventory: async () => { entered.resolve(); await release.promise; return inventory() }, verifyGpu: async () => {},
  })
  const pending = control.start({ services: ['llm'], expected: { revision: current.revision, fingerprint: current.evidence.fingerprint } }).catch((error) => error)
  await entered.promise
  current.revision = 'changed'; current.evidence.fingerprint = 'b'.repeat(64); current.connections.llm.configuration.model = 'qwen/unverified.gguf'
  release.resolve()
  const error = await pending
  assert(error instanceof ControlRequestError && error.status === 409 && starts === 0)
})

test('controller verifies selected physical GPU identity before stopping or starting any worker', async () => {
  const config = configuration(), current = saved()
  const verified: string[] = [], starts: ComposeStart[] = [], stopped: string[][] = []
  let mismatch = true
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers(current) }), configuration: async () => current, inventory, fetch: health,
    verifyGpu: async (id, signal) => { signal.throwIfAborted(); verified.push(id); if (mismatch) throw new GpuConfigurationError('Refresh the host NVIDIA CDI configuration.') },
    start: async (request) => { starts.push(request) }, stop: async (ids) => { stopped.push(ids) },
  })
  let rejected = false
  try { await control.start({ services: ['comfyui'] }) } catch (error) { rejected = error instanceof GpuConfigurationError && error.message.includes('NVIDIA CDI') }
  assert(rejected && !starts.length && !stopped.length)
  assertEquals(verified, [A], 'An unrelated configured GPU is not part of this worker allocation')
  mismatch = false
  await control.start({ services: ['comfyui'] }); await control.idle()
  assert(starts.length === 1 && verified.length === 2)
})

test('locking while physical GPU verification waits cancels admission without starting the worker', async () => {
  const config = configuration(), current = saved(), entered = deferred(), release = deferred()
  let starts = 0, verificationSignal: AbortSignal | null = null
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: containers(current) }), configuration: async () => current, inventory, fetch: health,
    verifyGpu: async (_id, signal) => { verificationSignal = signal; entered.resolve(); await release.promise; signal.throwIfAborted() },
    start: async () => { starts++ },
  })
  const pending = control.start({ services: ['comfyui'] }).catch(() => null)
  await entered.promise
  await control.invalidate()
  assert((verificationSignal as AbortSignal | null)?.aborted)
  release.resolve()
  await pending; await control.idle()
  assert(starts === 0)
})
