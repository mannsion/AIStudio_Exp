import { test } from 'bun:test'
import { addModelWorker, MODEL_WORKER, fixtureComputeBackend, runtimeSnapshotFields, libraryFixture, fixtureServiceConfiguration } from './test-helpers.ts'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork, type ServiceDefinition } from '../server/control/configuration.ts'
import { createControlPlane } from '../server/control/service.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import { assert, assertEquals } from './test-helpers.ts'

const GPU = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
const LOADING = { error: { code: 503, message: 'Loading model', type: 'unavailable_error' } }
async function probe(reply: () => Response | Promise<Response>, options: { remote?: boolean; configure?: (service: ServiceDefinition) => void } = {}) {
  const config = parseStartupBootstrap(bootstrap)
  addModelWorker(config)
  const service = config.services.find((service) => service.id === MODEL_WORKER)!
  options.configure?.(service)
  const current: SetupRepositorySnapshot = {
    ...runtimeSnapshotFields(), revision: 'fixture', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: [service.id] }, credentials: {},
    connections: Object.fromEntries(config.services.map((item) => [item.id, { computeBackend: fixtureComputeBackend(item, options.remote && item.id === service.id ? 'remote' : 'local'), configuration: fixtureServiceConfiguration(item), mode: options.remote && item.id === service.id ? 'remote' : 'local', url: options.remote && item.id === service.id ? 'https://remote.fixture/v1' : '', device: item.id === service.id && !options.remote ? { kind: 'nvidia', id: GPU } : null }])),
  }
  const control = createControlPlane({ config, network: startupNetwork(config), start: async () => {}, fetch: () => Promise.resolve().then(reply),
    inspect: async () => ({ available: true, containers: options.remote ? [] : [{ id: 'fixture', service: service.id, state: 'running', health: null, model: current.connections[service.id].configuration.model ?? null, configuration: { model: current.connections[service.id].configuration.model ?? '' }, device: { kind: 'nvidia', id: GPU }, computeBackend: 'cuda', deviceVerified: true }] }),
  })
  await control.transition(async (transition) => transition.install(current))
  return (await control.status()).services.find((item) => item.id === service.id)!
}

test('only declared loading payloads report model-loading; authentication and model failures are unhealthy', async () => {
  assertEquals((await probe(() => Response.json(LOADING, { status: 503 }))).state, 'model-loading')
  assertEquals((await probe(() => Response.json(LOADING, { status: 503 }), { remote: true })).state, 'model-loading')
  for (const status of [401, 403, 500, 503]) {
    const result = await probe(() => Response.json({ error: { code: status, type: 'failure', message: 'private upstream diagnostic' } }, { status }))
    assertEquals(result.state, 'unhealthy')
    assert(!result.detail.includes('private upstream diagnostic'))
  }
  assertEquals((await probe(() => Response.json(LOADING, { status: 401 }))).state, 'unhealthy', 'the body alone cannot override an authentication failure')
})

test('connection failures and gateway unavailability do not pretend that a model is loading', async () => {
  assertEquals((await probe(() => { throw new TypeError('connection refused') })).state, 'starting')
  assertEquals((await probe(() => { throw new TypeError('connection refused') }, { remote: true })).state, 'unavailable')
  for (const status of [502, 504]) assertEquals((await probe(() => new Response('gateway unavailable', { status }))).state, 'starting')
  assertEquals((await probe(() => new Response(new ReadableStream({ start(controller) { controller.error(new DOMException('fixture timeout', 'TimeoutError')) } })))).state, 'starting')
})

test('loading and error matches are service metadata and support another service identity and payload', async () => {
  const configure = (service: ServiceDefinition) => {
    service.id = 'future-engine'
    assert(service.health.kind !== 'docker')
    service.health.loading = [{ statuses: [200], conditions: [{ path: ['progress', 'phase'], equals: 'loading' }] }]
    service.health.errors = [{ statuses: [200], conditions: [{ path: ['progress', 'phase'], equals: 'failed' }] }]
  }
  assertEquals((await probe(() => Response.json({ progress: { phase: 'loading' } }), { configure })).state, 'model-loading')
  assertEquals((await probe(() => Response.json({ progress: { phase: 'failed' } }), { configure })).state, 'unhealthy')
})

test('HTTP-ready local services can use a development backend without weakening container workers', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const app = config.services.find((service) => service.id === 'app')!
  assert(app.containerRequired === false)
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {}, fetch: async () => Response.json({ ok: true }) })
  const status = await control.status()
  assertEquals(status.services.find((service) => service.id === 'app')?.state, 'healthy')
  assertEquals(status.services.find((service) => service.id === 'conductor')?.state, 'missing')
  for (const id of ['weightroom', 'comfyui']) assertEquals(status.services.find((service) => service.id === id)?.state, 'needs-configuration')

  // The capability belongs to the declaration, rather than a special app identifier.
  app.id = 'dev-dashboard'
  config.groups.bootstrap = config.groups.bootstrap.map((id) => id === 'app' ? app.id : id)
  const renamed = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: false, containers: [] }), start: async () => {}, fetch: async () => Response.json({ ok: true }) })
  assertEquals((await renamed.status()).services.find((service) => service.id === app.id)?.state, 'healthy')
})

test('HTTP-only readiness reports unreachable backends and cannot bypass hardware ownership checks', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => {}, fetch: async () => { throw new TypeError('fixture unavailable') } })
  assertEquals((await control.status()).services.find((service) => service.id === 'app')?.state, 'unavailable')
  config.services.find((service) => service.id === 'comfyui')!.containerRequired = false
  let refused = false
  try { parseStartupBootstrap(config) } catch { refused = true }
  assert(refused, 'GPU allocation cannot be declared container-independent')
})

test('a declared Docker HEALTHCHECK drives readiness without an HTTP endpoint', async () => {
  const config = parseStartupBootstrap(bootstrap)
  config.services.find((service) => service.id === 'app')!.containerRequired = true
  const service = config.services.find((service) => service.id === 'browser')!
  service.health = { kind: 'docker' }
  let current: string | null = 'healthy'
  let now = 0
  let requests = 0
  const control = createControlPlane({ config, network: startupNetwork(config), now: () => now, start: async () => {}, fetch: async () => { requests++; throw new Error('HTTP must not run') },
    inspect: async () => ({ available: true, containers: [{ id: 'fixture', service: service.id, state: 'running', health: current, model: null, configuration: {} }] }),
  })
  for (const [health, expected] of [['healthy', 'healthy'], ['starting', 'starting'], ['unhealthy', 'unhealthy'], [null, 'unhealthy']] as const) {
    current = health
    now += config.timings.cacheMs + 1
    assertEquals((await control.status()).services.find((entry) => entry.id === service.id)?.state, expected)
  }
  assertEquals(requests, 0)
  const invalid = structuredClone(config)
  invalid.services.find((entry) => entry.id === service.id)!.containerRequired = false
  let refused = false
  try { parseStartupBootstrap(invalid) } catch { refused = true }
  assert(refused, 'Docker health requires a container')
})

test('generic HTTP readiness predicates support unrelated services and nested primitive fields', async () => {
  const configure = (service: ServiceDefinition) => {
    service.id = 'future-worker'
    assert(service.health.kind !== 'docker')
    service.health.kind = 'conditions'
    service.health.field = null
    service.health.readyConditions = [{ path: ['runtime', 'ready'], equals: true }, { path: ['runtime', 'workers'], equals: 3 }]
    service.health.unavailable = []
  }
  assertEquals((await probe(() => Response.json({ runtime: { ready: true, workers: 3 } }), { configure })).state, 'healthy')
  assertEquals((await probe(() => Response.json({ runtime: { ready: true, workers: 0 } }), { configure })).state, 'starting')
  assertEquals((await probe(() => Response.json({ runtime: { ready: 'true', workers: 3 } }), { configure })).state, 'starting')
})

test('Docker health starting stays in startup while the gateway has not exposed the service route', async () => {
  const config = parseStartupBootstrap(bootstrap)
  config.services.find((service) => service.id === 'app')!.containerRequired = true
  let health: string | null = 'starting'
  let requests = 0, now = 0
  const control = createControlPlane({ config, network: startupNetwork(config), now: () => now, start: async () => {},
    inspect: async () => ({ available: true, containers: [{ id: 'fixture', service: 'browser', state: 'running', health, model: null, configuration: {} }] }),
    fetch: async () => { requests++; return new Response('gateway fallback', { status: 404 }) },
  })
  assertEquals((await control.status()).services.find((service) => service.id === 'browser')?.state, 'starting')
  assertEquals(requests, 0, 'a route filtered by Docker health must not be probed prematurely')
  health = 'unhealthy'
  now += config.timings.cacheMs + 1
  assertEquals((await control.status()).services.find((service) => service.id === 'browser')?.state, 'unhealthy')
  health = null
  now += config.timings.cacheMs + 1
  assertEquals((await control.status()).services.find((service) => service.id === 'browser')?.state, 'unhealthy')
  assertEquals(requests, 2, 'unhealthy and no-health containers retain native readiness checks')
})

test('future local workers distinguish missing configuration from a missing container using catalog capabilities', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const template = structuredClone(config.services.find((service) => service.id === 'browser')!)
  const worker = { ...template, id: 'future-worker', label: 'Future worker', dependencies: [], allowedModes: ['local', 'remote', 'disabled'] as const, remoteHealth: template.health as Exclude<typeof template.health, { kind: 'docker' }>,
    configuration: [{ id: 'profile', label: 'Worker profile', environment: 'FUTURE_PROFILE', required: true, kind: 'text' as const, extensions: [] }], hardware: { allowed: ['nvidia', 'cpu'] as ('nvidia' | 'cpu')[], exclusive: true, environment: 'FUTURE_GPU', backendEnvironment: 'FUTURE_BACKEND', defaultBackend: 'cuda', computeBackends: [{ id: 'cuda', label: 'CUDA', available: true }] }, libraryMounts: [],
  }
  config.services.push({ ...worker, allowedModes: [...worker.allowedModes] })
  const current: SetupRepositorySnapshot = { ...runtimeSnapshotFields(), revision: 'future', evidence: { required: true, complete: true, issues: [], fingerprint: 'f'.repeat(64), requiredServices: ['future-worker'] }, credentials: {}, connections: Object.fromEntries(config.services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service), mode: 'local', url: '', device: null, configuration: fixtureServiceConfiguration(service) }])) }
  let probes = 0, starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => { starts++ }, fetch: async () => { probes++; return Response.json({ ok: true }) } })
  const state = async () => { await control.transition(async (transition) => transition.install(current)); return (await control.status()).services.find((service) => service.id === worker.id)! }
  assert((await state()).state === 'needs-configuration', 'A missing GPU selection is configuration work, not installation.')
  current.connections[worker.id].device = { kind: 'cpu' }
  current.connections[worker.id].configuration.profile = '   '
  assert((await state()).detail.includes('Worker profile'))
  let denied = false
  try { await control.start({ services: [worker.id] }) } catch { denied = true }
  assert(denied && starts === 0, 'Whitespace cannot satisfy a required launch field.')
  current.connections[worker.id].configuration.profile = 'accepted-profile'
  assertEquals((await state()).state, 'missing', 'A configured CPU worker does not need an NVIDIA selection or a container yet.')
  current.connections[worker.id].computeBackend = null; current.connections[worker.id].mode = 'remote'; current.connections[worker.id].url = 'https://remote.fixture'; current.connections[worker.id].device = null; current.connections[worker.id].configuration.profile = ''
  assertEquals((await state()).state, 'healthy', 'Remote capability bypasses local launch fields and local hardware requirements.')
  current.connections[worker.id].mode = 'disabled'; current.connections[worker.id].url = ''
  assertEquals((await state()).state, 'disabled')
  assert(probes > 0 && starts === 0)
})

test('declared library consumers require a chosen mount source before installation and dependencies cannot omit required fields', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const worker = config.services.find((service) => service.id === 'comfyui')!
  worker.hardware!.allowed = ['cpu']
  const current: SetupRepositorySnapshot = { ...runtimeSnapshotFields(), revision: 'mount', evidence: { required: true, complete: true, issues: [], fingerprint: 'f'.repeat(64), requiredServices: [worker.id] }, credentials: {}, connections: Object.fromEntries(config.services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service), mode: 'local', url: '', device: service.id === worker.id ? { kind: 'cpu' } : null, configuration: fixtureServiceConfiguration(service) }])) }
  current.connections.weightroom.configuration.home = ''
  let started = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => { started++ }, fetch: async () => Response.json({ ok: true }) })
  await control.transition(async (transition) => transition.install(current))
  const status = (await control.status()).services.find((service) => service.id === worker.id)!
  assert(status.state === 'needs-configuration' && status.detail.includes('model library'))
  let denied = false
  try { await control.start({ services: [worker.id] }) } catch { denied = true }
  assert(denied && started === 0, 'Expanded dependencies must pass the same required configuration checks as explicitly selected workers.')
  current.connections.weightroom.configuration.home = '/fixture/library'
  await control.transition(async (transition) => transition.install(current))
  assertEquals((await control.status()).services.find((service) => service.id === worker.id)?.state, 'missing')
})

test('a failed container restart loop is unhealthy while a first container startup remains pending', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const service = config.services.find((service) => service.id === 'browser')!
  const container = { id: 'fixture', service: service.id, state: 'created', health: null, model: null, configuration: {}, restartCount: 0, exitCode: 0 }
  let now = 0
  const control = createControlPlane({ config, network: startupNetwork(config), now: () => now, inspect: async () => ({ available: true, containers: [container] }), start: async () => {}, fetch: async () => Response.json({ ok: true }) })
  assertEquals((await control.status()).services.find((item) => item.id === service.id)?.state, 'starting')
  Object.assign(container, { state: 'restarting', restartCount: 2, exitCode: 1 }); now += config.timings.cacheMs + 1
  const failed = (await control.status()).services.find((item) => item.id === service.id)!
  assert(failed.state === 'unhealthy' && failed.detail.includes('exited with code 1'))
})
