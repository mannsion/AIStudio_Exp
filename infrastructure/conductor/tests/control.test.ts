import { test } from 'bun:test'
import { addModelWorker, fixtureComputeBackend, runtimeSnapshotFields, libraryFixture, fixtureServiceConfiguration, fixtureDevice } from './test-helpers.ts'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { createControlPlane } from '../server/control/service.ts'
import { translateComposeBinds, type ComposeStart, type ContainerState } from '../server/control/docker.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import { createHandler } from '../server/handler.ts'
import { createConfigStore } from '../server/config.ts'
import { createQueue } from '../server/queue.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejects(operation: () => unknown | Promise<unknown>, text: string) {
  try { await operation() } catch (error) { assert(String(error).includes(text), String(error)); return }
  throw new Error('Expected rejection')
}

const configuration = () => { const config = parseStartupBootstrap(bootstrap); addModelWorker(config); return config }
const devices = ['GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', 'GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb']
const saved = (): SetupRepositorySnapshot => ({
  ...runtimeSnapshotFields(), revision: 'fixture', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['conductor'] }, credentials: {},
  connections: Object.fromEntries(configuration().services.map((service) => [service.id, { computeBackend: fixtureComputeBackend(service, service.id === 'comfyui-video' ? 'disabled' : 'local'), configuration: fixtureServiceConfiguration(service), mode: service.id === 'comfyui-video' ? 'disabled' : 'local', url: '', device: service.id === 'comfyui-video' ? null : fixtureDevice(service, devices[service.id === 'comfyui' ? 0 : 1]) }])),
})

test('Conductor control uses native service health to distinguish running from model-ready', async () => {
  const config = configuration()
  const current = saved()
  const containers: ContainerState[] = config.services.filter((service) => service.id !== 'comfyui-video').map((service) => ({ id: `private-${service.id}`, service: service.id, state: 'running', health: 'healthy', model: service.loadsModel ? 'qwen/model.gguf' : null, configuration: (service.loadsModel ? { model: 'qwen/model.gguf' } : {}) as Record<string, string>, device: current.connections[service.id].device, computeBackend: current.connections[service.id].computeBackend, deviceVerified: Boolean(service.hardware) }))
  const control = createControlPlane({
    config, network: startupNetwork(config), inspect: async () => ({ available: true, containers }), start: async () => {}, configuration: async () => current,
    fetch: (input) => Promise.resolve(new URL(String(input)).pathname === '/llm/health' ? Response.json({ error: { code: 503, message: 'Loading model', type: 'unavailable_error' } }, { status: 503 }) : new URL(String(input)).pathname === '/ping' ? new Response('OK') : Response.json({ ok: true, devices: [{}] })),
  })
  const status = await control.status()
  assert(status.services.find((service) => service.id === 'llm')?.state === 'model-loading')
  assert(status.services.find((service) => service.id === 'comfyui')?.state === 'healthy')
  assert(status.services.find((service) => service.id === 'llm')?.model === 'qwen/model.gguf')
  assert(!JSON.stringify(status).includes('private-'), 'container identity and inspect data never leave the service')
})

test('Conductor control allows only configured services and rejects command or model path injection', async () => {
  const config = configuration()
  const calls: ComposeStart[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async (request) => { calls.push(request) }, fetch: async () => new Response('', { status: 503 }) })
  await rejects(() => control.start({ services: ['--privileged'] }), 'invalid')
  await rejects(() => control.start({ services: ['unmanaged'] }), 'not managed')
  await rejects(() => control.start({ services: ['llm'] }), 'Selected model')
  await rejects(() => control.start({ services: ['llm'], configuration: { llm: { model: '../../secret.gguf' } } }), 'relative model view path')
  await rejects(() => control.start({ services: ['llm'], configuration: { llm: { model: 'qwen/a\nsecret.gguf' } } }), 'invalid')
  assert(calls.length === 0)
  await control.start({ services: ['browser'] })
  await control.idle()
  assert(JSON.stringify(calls[0]?.services) === '["browser"]', 'dependencies are selected from trusted service definitions')
})

test('Conductor control deduplicates concurrent start requests and sanitizes failures', async () => {
  const config = configuration()
  const finish = Promise.withResolvers<void>()
  let starts = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [] }), start: async () => { starts++; await finish.promise }, fetch: async () => new Response('', { status: 503 }) })
  await Promise.all([control.start({ services: ['browser'] }), control.start({ services: ['browser'] })])
  assert(starts === 1)
  finish.reject(new Error('private token or Docker diagnostic output'))
  await control.idle()
  const status = await control.status()
  assert(status.operation?.state === 'failed' && !JSON.stringify(status).includes('private token'))
})

test('Conductor control endpoints require the existing service token before status or Docker operations', async () => {
  const config = createConfigStore()
  const queue = createQueue({ config })
  let calls = 0
  const control = createControlPlane({ config: configuration(), network: startupNetwork(configuration()), inspect: async () => { calls++; return { available: false, containers: [] } }, start: async () => {}, fetch: async () => new Response('', { status: 503 }) })
  const handler = createHandler({ token: 'fixture-only-conductor-token', config, queue, control })
  const denied = await handler(new Request('http://localhost/control/status'))
  assert(denied.status === 401 && calls === 0)
  const allowed = await handler(new Request('http://localhost/control/status', { headers: { authorization: 'Bearer fixture-only-conductor-token' } }))
  assert(allowed.status === 200 && Number(calls) === 1)
  const status = await allowed.json()
  assert(status.docker.state === 'unavailable')
})

test('Conductor control preserves the one published gateway while app ports remain private', () => {
  const config = configuration()
  const fresh = startupNetwork(config)
  assert(fresh.appPort === 3100 && fresh.gatewayPort === 3000)
  const existing = startupNetwork(config, 'AISTUDIO_PORT=4300\n')
  assert(existing.appPort === 3100 && existing.gatewayPort === 4300)
  assert(existing.app === 'http://127.0.0.1:4300' && existing.gateway === 'http://traefik:3000')
})

test('Compose bind translation uses daemon mount sources without rewriting build contexts or named volumes', () => {
  const source = { services: { app: { build: { context: '/stack' }, volumes: [{ type: 'bind', source: '/stack/apps/desktop', target: '/app' }, { type: 'bind', source: '/model-store/views', target: '/models' }, { type: 'bind', source: '/stack-other/data', target: '/other' }, { type: 'volume', source: 'private-data', target: '/data' }] } } }
  const value = translateComposeBinds(source, [{ source: '/host_mnt/c/AIStudio', destination: '/stack' }, { source: '/host_mnt/d/Models', destination: '/model-store' }]) as typeof source
  assert(value.services.app.build.context === '/stack')
  assert(value.services.app.volumes[0].source === '/host_mnt/c/AIStudio/apps/desktop')
  assert(value.services.app.volumes[1].source === '/host_mnt/d/Models/views')
  assert(value.services.app.volumes[2].source === '/stack-other/data')
  assert(value.services.app.volumes[3].source === 'private-data')
  assert(source.services.app.volumes[0].source === '/stack/apps/desktop', 'rendered source is not mutated')
})

test('Compose owns foundation and app lifecycle while worker dependencies remain observational', async () => {
  const config = configuration()
  config.services.find((service) => service.id === 'browser')!.dependencies = [...config.groups.bootstrap]
  const calls: ComposeStart[] = []
  let inspected = 0
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => { inspected++; return { available: true, containers: [] } }, start: async (request) => { calls.push(request) }, fetch: async () => new Response('', { status: 503 }) })
  for (const id of config.groups.bootstrap) {
    await rejects(() => control.start({ services: [id] }), 'Docker Compose owns')
    await rejects(() => control.start({ services: [id], restart: [id] }), 'Docker Compose owns')
    await rejects(() => control.stop([id]), 'cannot be stopped')
  }
  assert(inspected === 0 && calls.length === 0, 'foundation requests never reach Docker')
  await control.start({ services: ['browser'], restart: ['browser'] })
  await control.idle()
  assert(JSON.stringify(calls[0].services) === '["browser"]')
  assert(JSON.stringify(calls[0].restart) === '["browser"]')
  assert(JSON.stringify((await control.status()).bootstrapServices) === JSON.stringify(config.groups.foundation))
})
