import { test } from 'bun:test'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap, startupNetwork } from '../server/control/configuration.ts'
import { createControlPlane } from '../server/control/service.ts'
import type { SetupRepositorySnapshot } from '../contracts/setup.ts'
import type { ComposeStart, ContainerState } from '../server/control/docker.ts'
import { assert, assertEquals, fixtureServiceConfiguration, runtimeSnapshotFields, fixtureDevice } from './test-helpers.ts'

const A = 'GPU-11111111-1111-1111-1111-111111111111', B = 'GPU-22222222-2222-2222-2222-222222222222'
test('a legacy compute instance is unready and recreated with the selected backend and its canonical selector', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const current: SetupRepositorySnapshot = { ...runtimeSnapshotFields(), revision: 'fixture', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: ['comfyui'] }, credentials: {}, connections: Object.fromEntries(config.services.map((service) => [service.id, { mode: 'local', url: '', computeBackend: service.hardware?.defaultBackend ?? null, device: fixtureDevice(service, service.id === 'comfyui' ? A : B), configuration: fixtureServiceConfiguration(service) }])) }
  const containers: ContainerState[] = config.services.map((service) => ({ id: service.id, service: service.id, state: 'running', health: 'healthy', model: service.loadsModel ? 'qwen/model.gguf' : null, configuration: (service.loadsModel ? { model: 'qwen/model.gguf' } : {}) as Record<string, string>, device: current.connections[service.id].device, computeBackend: service.id === 'comfyui' ? null : current.connections[service.id].computeBackend, deviceVerified: true }))
  const started: ComposeStart[] = [], stopped: string[] = []
  const control = createControlPlane({ config, network: startupNetwork(config), configuration: async () => current, inspect: async () => ({ available: true, containers }), fetch: async (url) => new URL(String(url)).pathname === '/ping' ? new Response('OK') : Response.json({ ok: true, status: 'ok', loaded: true, devices: [{}] }),
    inventory: async () => ({ state: 'ready', vendor: 'nvidia', devices: [A, B].map((id) => ({ id, name: id, memoryMiB: 100, pciBus: 'fixture' })), message: null, probeImage: null }), verifyGpu: async () => {},
    stop: async (ids) => { stopped.push(...ids); for (const id of ids) containers.find((container) => container.service === id)!.state = 'exited' }, start: async (request) => { started.push(request) },
  })
  assert((await control.status()).services.find((service) => service.id === 'comfyui')?.state === 'needs-configuration')
  await control.start({ services: ['comfyui'] }); await control.idle()
  assertEquals(stopped, ['comfyui'])
  assert(started[0].restart?.includes('comfyui') && started[0].backends?.comfyui === 'cuda')
  assert(started[0].devices?.comfyui.kind === 'nvidia' && started[0].devices.comfyui.id === A)
})

test('a matching launch intent without a current inside-container proof cannot report healthy', async () => {
  const config = parseStartupBootstrap(bootstrap)
  const definition = config.services.find((service) => service.id === 'comfyui')!
  const snapshot: SetupRepositorySnapshot = { ...runtimeSnapshotFields(), revision: 'fixture', evidence: { required: true, complete: true, issues: [], fingerprint: 'a'.repeat(64), requiredServices: [definition.id] }, credentials: {}, connections: Object.fromEntries(config.services.map((service) => [service.id, { mode: 'local', url: '', computeBackend: service.hardware?.defaultBackend ?? null, device: service.id === definition.id ? { kind: 'nvidia', id: A } : null, configuration: fixtureServiceConfiguration(service) }])) }
  const container: ContainerState = { id: 'fixture', service: definition.id, state: 'running', health: 'healthy', model: null, configuration: {}, computeBackend: 'cuda', device: { kind: 'nvidia', id: A }, deviceVerified: false }
  const control = createControlPlane({ config, network: startupNetwork(config), inspect: async () => ({ available: true, containers: [container] }), start: async () => {}, fetch: async () => Response.json({ devices: [{}] }) })
  await control.transition(async (transition) => transition.install(snapshot))
  assert((await control.status()).services.find((service) => service.id === definition.id)?.state === 'needs-configuration')
})
