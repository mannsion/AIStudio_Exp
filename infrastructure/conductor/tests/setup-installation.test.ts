import { test } from 'bun:test'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { createSetupWorkflow } from '../server/setup/workflow.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import type { ControlPlane, ControlStatus, StartServicesRequest } from '../server/control/types.ts'
import { fixtureComputeBackend, assert, assertEquals, deferred, fixtureServiceConfiguration, libraryFixture, runtimeSnapshotFields, waitFor, fixtureDevice } from './test-helpers.ts'
import { createRuntimeChanges } from '../server/control/changes.ts'

function fixture() {
  const catalog = parseStartupBootstrap(bootstrap); catalog.timings.pollMs = 1
  const gpuA = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', gpuB = 'GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'
  const snapshot: SetupRepositorySnapshot = { ...runtimeSnapshotFields(), revision: 'fixture-1', evidence: { required: true, complete: false, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['weightroom', 'comfyui', 'browser'] }, credentials: {}, connections: Object.fromEntries(catalog.services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service), mode: 'local', url: '', device: fixtureDevice(service, service.id === 'comfyui' ? gpuA : gpuB), configuration: fixtureServiceConfiguration(service) }])) }
  const status: ControlStatus = { docker: { state: 'available', message: null }, services: catalog.services.map((service) => ({ id: service.id, label: service.label, state: ['comfyui', 'browser'].includes(service.id) ? 'stopped' : 'healthy', detail: 'Fixture service status.', model: service.loadsModel ? 'qwen/model.gguf' : null, modelService: service.loadsModel, mode: 'local', allowedModes: service.allowedModes, current: false, imageCurrent: true })), operation: null, bootstrapServices: catalog.groups.foundation, pollMs: 1, network: startupNetwork(catalog) }
  const calls = { starts: [] as StartServicesRequest[], complete: 0, cancel: 0 }
  let time = 0
  let controlRead: (() => Promise<void>) | null = null
  let libraryRead: (() => Promise<void>) | null = null
  let snapshotRead: (() => Promise<void>) | null = null
  const control: ControlPlane = {
    invalidate: async () => {}, cancelStart: async () => { calls.cancel++; status.operation = null }, idle: async () => {}, stop: async () => {},
    status: async () => { await controlRead?.(); return structuredClone(status) },
    start: async (request) => { calls.starts.push(structuredClone(request)); status.operation = { state: 'running', services: request.services, error: null }; for (const id of request.services) status.services.find((service) => service.id === id)!.state = 'starting'; return structuredClone(status) },
    transition: (action) => action({ signal: new AbortController().signal, stop: async () => {}, reconcile: async () => {}, install: () => {} }),
  }
  const library = libraryFixture(() => status.services.find((service) => service.id === 'weightroom')?.state === 'healthy')
  const workflow = createSetupWorkflow({ changes: createRuntimeChanges(5), catalog, now: () => time, control, weightroom: { ...library, status: async (value) => { await libraryRead?.(); return library.status(value) } }, inventory: async () => ({ state: 'ready', vendor: 'nvidia', devices: [gpuA, gpuB].map((id) => ({ id, name: id, memoryMiB: 100, pciBus: 'fixture' })), message: null, probeImage: null }), repository: {
    snapshot: async () => { await snapshotRead?.(); return structuredClone(snapshot) }, configure: async () => snapshot, configureServices: async () => snapshot, configureWeightroom: async () => snapshot,
    complete: async () => { calls.complete++; snapshot.evidence.complete = true; return structuredClone(snapshot) },
  } })
  const healthy = (ids: string[]) => { for (const id of ids) status.services.find((service) => service.id === id)!.state = 'healthy'; if (status.operation?.services.every((id) => status.services.find((service) => service.id === id)?.state === 'healthy')) status.operation = null }
  return { catalog, snapshot, status, calls, workflow, healthy, setTime: (value: number) => { time = value }, libraryRead: (value: typeof libraryRead) => { libraryRead = value }, controlRead: (value: typeof controlRead) => { controlRead = value }, snapshotRead: (value: typeof snapshotRead) => { snapshotRead = value } }
}
async function isolated(run: (value: ReturnType<typeof fixture>) => Promise<void>) {
  const value = fixture()
  try { await run(value) } finally { value.workflow.invalidate(); await value.workflow.idle() }
}

test('one install admission advances delayed services and the verified receipt without another client action', () => isolated(async (f) => {
  await Promise.all([f.workflow.install(), f.workflow.install(), f.workflow.install()])
  await waitFor(() => f.calls.starts.length === 1)
  assertEquals(f.calls.starts[0].services, ['comfyui', 'browser'])
  assertEquals(f.calls.complete, 0)
  f.healthy(['comfyui', 'browser'])
  await f.workflow.idle()
  const status = await f.workflow.status()
  assert(status.ready && status.installOperation?.state === 'complete' && f.calls.complete === 1)
  const starts = f.calls.starts.length
  await f.workflow.status(); await f.workflow.status()
  assert(f.calls.starts.length === starts, 'Reload/status observations perform no additional startup actions.')
}))

test('configuration changes cancel accepted startup and cannot advance or retain an old completion state', () => isolated(async (f) => {
  await f.workflow.install(); await waitFor(() => f.calls.starts.length > 0)
  f.snapshot.revision = 'fixture-2'; f.snapshot.evidence.fingerprint = 'b'.repeat(64)
  f.healthy(['comfyui', 'browser'])
  await f.workflow.idle()
  assert(f.calls.cancel === 1 && f.calls.complete === 0)
  assert((await f.workflow.status()).installOperation === null)
}))

test('lock during a delayed library observation cannot admit a late library start', () => isolated(async (f) => {
  const entered = deferred(), release = deferred()
  f.status.services.find((service) => service.id === 'weightroom')!.state = 'stopped'
  f.libraryRead(async () => { entered.resolve(); await release.promise })
  const admission = f.workflow.install().catch(() => null)
  await entered.promise
  f.workflow.invalidate(); release.resolve()
  await admission
  await new Promise((resolve) => setTimeout(resolve, 5))
  assert(!f.calls.starts.length && f.calls.complete === 0)
}))

test('a failed admission response observation cannot mark an accepted coordinator failed or create duplicate work', () => isolated(async (f) => {
  let observations = 0
  f.controlRead(async () => { if (++observations === 2) throw new Error('Fixture observation failure') })
  await f.workflow.install().catch(() => null)
  f.controlRead(null)
  await waitFor(() => f.calls.starts.length === 1)
  await f.workflow.install()
  assert(f.calls.starts.length === 1)
  f.healthy(['comfyui', 'browser']); await f.workflow.idle()
  assert(f.calls.complete === 1 && (await f.workflow.status()).installOperation?.state === 'complete')
}))

test('non-listening services have a configured readiness deadline ', () => isolated(async (f) => {
  f.catalog.timings.readinessTimeoutMs = 10
  await f.workflow.install(); await waitFor(() => f.calls.starts.length === 1)
  f.status.operation = null
  await new Promise((resolve) => setTimeout(resolve, 5))
  f.setTime(11)
  await f.workflow.idle()
  const status = await f.workflow.status()
  assert(status.installOperation?.state === 'failed' && status.installOperation.error?.includes('time limit'))
  assert(f.calls.complete === 0)
}))

test('install leaves a service a running start is already deploying to that start (a GPU swap restart)', () => isolated(async (f) => {
  // the swap's restart holds the reservation while Compose recreates both engines; the image engine still reads stopped
  f.status.services.find((service) => service.id === 'browser')!.state = 'healthy'
  f.status.operation = { state: 'running', services: ['comfyui', 'comfyui-video'], error: null }
  await f.workflow.install()
  await new Promise((resolve) => setTimeout(resolve, 5))
  assertEquals(f.calls.starts.length, 0)
  // the swap's Compose run ends and the engine comes up
  f.status.operation = null
  f.healthy(['comfyui'])
  await f.workflow.idle()
  assert(f.calls.starts.length === 0 && f.calls.complete === 1 && (await f.workflow.status()).installOperation?.state === 'complete')
}))
