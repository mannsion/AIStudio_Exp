import { test } from 'bun:test'
import { addModelWorker, fixtureComputeBackend, runtimeSnapshotFields, libraryFixture } from './test-helpers.ts'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { createSetupWorkflow } from '../server/setup/workflow.ts'
import { createHandler } from '../server/handler.ts'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import type { ControlPlane, ControlStatus } from '../server/control/types.ts'
import { assert, assertEquals, rejects, waitFor } from './test-helpers.ts'
import { createRuntimeChanges } from '../server/control/changes.ts'
import { parseNvidiaInventory } from '../server/control/gpu.ts'
import type { GpuDevice } from '../contracts/gpu.ts'

function fixture(options: { devices?: GpuDevice[] } = {}) {
  const catalog = parseStartupBootstrap(bootstrap)
  addModelWorker(catalog)
  catalog.timings.pollMs = 1
  const saved: SetupRepositorySnapshot = {
    ...runtimeSnapshotFields(), revision: 'fixture-revision', evidence: { required: true, complete: false, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['weightroom', 'llm'] },
    connections: Object.fromEntries(catalog.services.map((service) => [service.id, service.id === 'llm' ? { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://remote.fixture/v1', device: null } : { computeBackend: fixtureComputeBackend(service), configuration: {}, mode: 'local', url: '', device: null }])), credentials: { llm: 'private-fixture-key' },
  }
  const status: ControlStatus = {
    docker: { state: 'available', message: null }, operation: null, bootstrapServices: ['traefik', 'conductor'], pollMs: catalog.timings.pollMs, network: startupNetwork(catalog),
    services: catalog.services.map((service) => ({ id: service.id, label: service.label, state: 'healthy', detail: 'Ready.', model: null, modelService: service.loadsModel, mode: saved.connections[service.id].mode, allowedModes: service.allowedModes, current: false, imageCurrent: true })),
  }
  const stops: string[][] = []
  const calls = { snapshots: 0, status: 0, started: [] as string[][], configure: 0, complete: 0, inventory: 0, reconciled: 0, services: [] as Record<string, unknown>[] }
  const control: ControlPlane = {
    invalidate: async () => {}, cancelStart: async () => {},
    status: () => { calls.status++; return Promise.resolve(structuredClone(status)) },
    start: (request) => { calls.started.push(request.services); return Promise.resolve(structuredClone(status)) },
    stop: async () => {}, idle: async () => {},
    transition: (action) => action({ signal: new AbortController().signal, stop: async (ids) => { stops.push([...ids]) }, install: () => {}, reconcile: async () => { calls.reconciled++ } }),
  }
  const workflow = createSetupWorkflow({ changes: createRuntimeChanges(5), weightroom: libraryFixture(() => status.services.find((service) => service.id === 'weightroom')?.state === 'healthy'), catalog, control, repository: {
    snapshot: async () => { calls.snapshots++; return structuredClone(saved) },
    configure: async (input) => { calls.configure++; saved.connections[input.service] = input.connection; saved.revision = 'updated'; return structuredClone(saved) },
    configureWeightroom: async () => structuredClone(saved), configureServices: async (input) => { calls.services.push(structuredClone(input.connections)); Object.assign(saved.connections, input.connections); saved.revision = 'services'; return structuredClone(saved) },
    complete: async () => { calls.complete++; saved.evidence.complete = true; return structuredClone(saved) },
  }, inventory: async () => { calls.inventory++; return { state: 'ready', vendor: 'nvidia', devices: options.devices ?? [], message: null, probeImage: null } } })
  return { workflow, saved, status, calls, stops }
}

test('setup access requires live readiness without starting containers, downloads or device discovery', async () => {
  const { workflow, saved, status, calls } = fixture()
  assertEquals(await workflow.access(), { complete: false, ready: false })
  saved.evidence.complete = true
  // complete evidence is not enough: a required service that is not healthy keeps access closed
  status.services.find((service) => service.id === 'weightroom')!.state = 'starting'
  assertEquals(await workflow.access(), { complete: true, ready: false })
  assertEquals(calls, { snapshots: 4, status: 2, started: [], configure: 0, complete: 0, inventory: 0, reconciled: 0, services: [] })
})

test('setup status keeps credentials private and cannot report ready before setup completes', async () => {
  const { workflow, saved, calls } = fixture()
  const pending = await workflow.status()
  assert(!pending.ready && pending.stage === 'verify', 'configured but not yet verified')
  assert(!JSON.stringify(pending).includes('private-fixture-key'))
  assert(pending.services.find((service) => service.id === 'llm')?.hasCredential)
  saved.evidence.complete = true
  const incomplete = await workflow.status()
  assert(incomplete.complete && incomplete.ready && incomplete.stage === 'ready')
  assertEquals(calls.started, [], 'Reading status must not start containers or downloads.')
})

test('a ready setup access decision is cached until invalidated or the saved revision changes', async () => {
  const { workflow, saved, calls } = fixture()
  saved.evidence.complete = true
  assertEquals(await workflow.access(), { complete: true, ready: true })
  const snapshotsAfterFirstReady = calls.snapshots
  for (let repeat = 0; repeat < 5; repeat++) assertEquals(await workflow.access(), { complete: true, ready: true })
  assertEquals(calls.snapshots, snapshotsAfterFirstReady, 'a cached ready decision must not re-fetch the repository snapshot')

  // invalidate() (the global lock/invalidation path) must drop the cache and force a fresh read.
  workflow.invalidate()
  assertEquals(await workflow.access(), { complete: true, ready: true })
  assert(calls.snapshots > snapshotsAfterFirstReady, 'invalidate() must force the next access() to re-fetch')
  const snapshotsAfterInvalidate = calls.snapshots
  for (let repeat = 0; repeat < 5; repeat++) assertEquals(await workflow.access(), { complete: true, ready: true })
  assertEquals(calls.snapshots, snapshotsAfterInvalidate, 'the re-cached decision must again stay flat across repeats')

  // A write that persists a new revision (configure()) must also drop the cache, independent of invalidate().
  await workflow.configure({ service: 'media', revision: saved.revision, connection: saved.connections.media })
  const snapshotsAfterConfigure = calls.snapshots
  assertEquals(await workflow.access(), { complete: true, ready: true })
  assert(calls.snapshots > snapshotsAfterConfigure, 'a saved configuration change must force the next access() to re-fetch')
})

test('setup install waits for native infrastructure health, then verifies and completes', async () => {
  const { workflow, saved, status, calls } = fixture()
  saved.evidence.issues = [{ id: 'service:llm', label: 'Model worker', message: 'Configure the service.', href: '/' }]
  await rejects(() => workflow.install(), 'required runtime configuration')
  saved.evidence.issues = []
  status.services.find((service) => service.id === 'weightroom')!.state = 'starting'
  await workflow.install()
  await waitFor(() => calls.started.length === 1)
  assertEquals(calls.started, [['weightroom']])
  status.services.find((service) => service.id === 'weightroom')!.state = 'healthy'
  await workflow.idle()
  assert(calls.complete === 1 && (await workflow.status()).installOperation?.state === 'complete')
  assert(calls.started.flat().every((id) => id !== 'llm'), 'Remote services never start a local replacement.')
})

test('setup rejects unsupported remote modes, stale revisions and unhealthy required remote APIs', async () => {
  const { workflow, saved, status, calls } = fixture()
  await rejects(() => workflow.configure({ service: 'media', revision: saved.revision, connection: { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://media.fixture', device: null } }), 'does not support')
  await rejects(() => workflow.configure({ service: 'llm', revision: 'stale', connection: saved.connections.llm }), 'changed')
  await rejects(() => workflow.configure({ service: 'llm', revision: saved.revision, connection: { computeBackend: null, configuration: {}, mode: 'remote', url: 'https://user:password@remote.fixture', device: null } }), 'credentials')
  status.services.find((service) => service.id === 'llm')!.state = 'unavailable'
  await rejects(() => workflow.complete(saved.evidence.fingerprint), 'health check')
  assert(calls.configure === 0 && calls.complete === 0 && calls.inventory === 0)
  status.services.find((service) => service.id === 'llm')!.state = 'healthy'
  assert((await workflow.complete(saved.evidence.fingerprint)).complete)
})

test('authenticated setup access and install routes dispatch to Conductor workflow', async () => {
  const { workflow, saved, calls } = fixture()
  saved.evidence.complete = true
  const config = createConfigStore()
  const handler = createHandler({ token: 'fixture-service-token', config, queue: createQueue({ config }), setup: workflow })
  for (const [path, method] of [['access', 'GET'], ['install', 'POST']]) {
    const denied = await handler(new Request(`http://fixture/setup/${path}`, { method }))
    assert(denied.status === 401)
    const allowed = await handler(new Request(`http://fixture/setup/${path}`, { method, headers: { authorization: 'Bearer fixture-service-token' } }))
    assert(allowed.status === 200)
    assert(!JSON.stringify(await allowed.json()).includes('private-fixture-key'))
  }
  await workflow.idle()
  assert(calls.complete === 1)
})

test('setup cannot start or repair a missing Compose foundation as a worker', async () => {
  const { workflow, saved, status, calls } = fixture()
  saved.evidence.complete = true
  // the gateway, not Conductor: Conductor is the one running this check, so its own Docker health check proves nothing more
  status.services.find((service) => service.id === 'traefik')!.state = 'starting'
  await rejects(() => workflow.install(), 'Docker Compose foundation is not ready')
  assertEquals(calls.started, [])
})

test('setup removes only the exact duplicated missing-device diagnostic', async () => {
  const { workflow, saved } = fixture()
  saved.evidence.requiredServices.push('comfyui')
  const issue = { id: 'device:comfyui', label: 'Image engine', message: 'Choose its compute device in setup.', href: '/' }
  saved.evidence.issues = [issue]
  const status = await workflow.status()
  assertEquals(status.issues, [issue])
  assert(!status.complete && !status.ready, 'deduplication cannot relax the configuration gate')
  await rejects(() => workflow.complete(saved.evidence.fingerprint), 'Complete all required')

  saved.evidence.issues = [{ ...issue, id: 'device:another-service' }]
  assert((await workflow.status()).issues.some((issue) => issue.id === 'hardware'), 'an unrelated device warning cannot hide this missing device')
  saved.evidence.issues = []
  assert((await workflow.status()).issues.some((issue) => issue.id === 'hardware' && issue.message.includes('Choose a device')), 'Conductor retains its independent missing-device validation')
})

test('setup preserves conflicting and invalid allocation diagnostics alongside device warnings', async () => {
  const { workflow, saved } = fixture()
  const id = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
  saved.evidence.requiredServices.push('comfyui')
  saved.evidence.issues = [{ id: 'device:comfyui', label: 'Image engine', message: 'Choose its compute device in setup.', href: '/' }]
  saved.connections.comfyui.device = { kind: 'nvidia', id }
  saved.connections.llm = { computeBackend: 'cuda', configuration: {}, mode: 'local', url: '', device: { kind: 'nvidia', id } }
  const conflict = await workflow.status()
  assert(conflict.issues.some((issue) => issue.id === 'hardware' && issue.message.includes('different GPUs')))
  saved.connections.comfyui.device = { kind: 'nvidia', id: 'invalid-device' }
  const invalid = await workflow.status()
  assert(invalid.issues.some((issue) => issue.id === 'hardware' && issue.message.includes('available NVIDIA GPU')))
})

const GPU_A = 'GPU-11111111-1111-1111-1111-111111111111'
const GPU_B = 'GPU-22222222-2222-2222-2222-222222222222'

function swapFixture() {
  const devices = parseNvidiaInventory(`${GPU_A}, First GPU, 16384, 00000000:01:00.0\n${GPU_B}, Second GPU, 24576, 00000000:02:00.0\n`)
  const context = fixture({ devices })
  const nvidia = (id: string) => ({ kind: 'nvidia' as const, id })
  const catalog = parseStartupBootstrap(bootstrap)
  for (const [service, gpu] of [['comfyui', GPU_A], ['comfyui-video', GPU_B]]) {
    context.saved.connections[service] = { computeBackend: fixtureComputeBackend(catalog.services.find((item) => item.id === service)!), configuration: {}, mode: 'local', url: '', device: nvidia(gpu) }
  }
  const connection = (service: string, gpu: string) => ({ ...context.saved.connections[service], device: nvidia(gpu) })
  return { ...context, connection }
}

test('swapping the GPUs of two exclusive local services in one request validates the combined allocation, stops both and reconciles', async () => {
  const { workflow, saved, calls, stops, connection } = swapFixture()
  await workflow.configureServices({ revision: saved.revision, connections: { comfyui: connection('comfyui', GPU_B), 'comfyui-video': connection('comfyui-video', GPU_A) } })
  assertEquals(stops, [['comfyui', 'comfyui-video']], 'both changed services stop before the new assignment is saved')
  assertEquals(calls.services.length, 1)
  assertEquals(calls.reconciled, 1)
  assertEquals([saved.connections.comfyui.device, saved.connections['comfyui-video'].device], [{ kind: 'nvidia', id: GPU_B }, { kind: 'nvidia', id: GPU_A }])
})

test('a half swap that leaves both exclusive services on one GPU is rejected before anything stops or saves', async () => {
  const { workflow, saved, calls, stops, connection } = swapFixture()
  await rejects(() => workflow.configureServices({ revision: saved.revision, connections: { comfyui: connection('comfyui', GPU_B) } }), 'must use different GPUs')
  assertEquals(stops, [])
  assertEquals(calls.services, [])
  assertEquals(calls.reconciled, 0)
  assertEquals(saved.connections.comfyui.device, { kind: 'nvidia', id: GPU_A })
})
