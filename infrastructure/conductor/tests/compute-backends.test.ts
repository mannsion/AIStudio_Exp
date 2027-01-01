import { test } from 'bun:test'
import { Readable } from 'node:stream'
import bootstrap from '../../configuration/bootstrap/startup.json' with { type: 'json' }
import { parseStartupBootstrap } from '../server/control/configuration.ts'
import { validateComputeSelection } from '../contracts/compute.ts'
import { computeAdapter, computeBackendEnvironment } from '../server/control/compute/index.ts'
import { cudaDeviceIntent } from '../server/control/compute/cuda.ts'
import { createGpuInventory } from '../server/control/gpu.ts'
import { parseGpuProbeSettings } from '../contracts/gpu.ts'
import { addModelWorker, assert, assertEquals, rejects } from './test-helpers.ts'

const UUID = 'GPU-11111111-1111-1111-1111-111111111111'
const OTHER = 'GPU-22222222-2222-2222-2222-222222222222'
const config = () => parseStartupBootstrap(bootstrap)
const policy = () => parseGpuProbeSettings({ version: 1, images: { amd64: 'fixture:tag' }, timeoutMs: 50, pullTimeoutMs: 50, maxOutputBytes: 4096, cacheMs: 1000 })

test('compute selectors are catalog-driven, captured settings override machine defaults, and unavailable variants fail before render', async () => {
  const catalog = config(), service = catalog.services.find((service) => service.id === 'comfyui')!
  assertEquals(computeBackendEnvironment(catalog.services, { comfyui: 'cuda' }, { AISTUDIO_COMFYUI_BACKEND: 'rocm' }).AISTUDIO_COMFYUI_BACKEND, 'cuda')
  for (const backend of ['rocm', 'xpu', 'invented']) {
    await rejects(() => computeBackendEnvironment(catalog.services, { comfyui: backend }, {}))
    await rejects(() => validateComputeSelection(service, { mode: 'local', computeBackend: backend, device: null }))
  }
  assert(validateComputeSelection(service, { mode: 'local', computeBackend: null, device: null }) === null)
  await rejects(() => validateComputeSelection(service, { mode: 'local', computeBackend: null, device: null }, true))
  await rejects(() => validateComputeSelection(service, { mode: 'remote', computeBackend: 'cuda', device: null }))
  const broken = structuredClone(bootstrap)
  broken.services.find((service) => service.id === 'comfyui')!.hardware!.computeBackends.find((backend) => backend.id === 'rocm')!.available = true
  await rejects(() => parseStartupBootstrap(broken), 'no installed launch adapter')
})

test('a model-file field\'s library role defaults to model, requires a search when it is the model role, and only one model-role field is allowed per service', async () => {
  const raw = structuredClone(bootstrap) as { services: any[] }
  addModelWorker(raw)
  const catalog = parseStartupBootstrap(raw), worker = catalog.services.find((service) => service.id === 'llm')!
  const model = worker.configuration.find((field) => field.id === 'model')!
  const projector = worker.configuration.find((field) => field.id === 'visionProjector')!
  assertEquals(model.library?.role, 'model')
  assert(Boolean(model.library?.search))
  assertEquals(projector.library?.role, 'projector')
  assertEquals(projector.library?.search, undefined)

  const twoModels = (() => { const value = structuredClone(bootstrap) as { services: any[] }; addModelWorker(value); return value })() as { services: { id: string; configuration: { id: string; library?: { role?: string; search?: unknown } }[] }[] }
  const twoWorker = twoModels.services.find((service) => service.id === 'llm')!
  twoWorker.configuration.find((field) => field.id === 'visionProjector')!.library!.role = 'model'
  await rejects(() => parseStartupBootstrap(twoModels), 'at most one model-role')

  const noSearch = (() => { const value = structuredClone(bootstrap) as { services: any[] }; addModelWorker(value); return value })() as { services: { id: string; configuration: { id: string; library?: { search?: unknown } }[] }[] }
  const noSearchWorker = noSearch.services.find((service) => service.id === 'llm')!
  delete noSearchWorker.configuration.find((field) => field.id === 'model')!.library!.search
  await rejects(() => parseStartupBootstrap(noSearch), 'requires a Hugging Face search')
})

test('CUDA launch and discovery share explicit NVIDIA runtime intent without GPU/CDI requests or ordinals', async () => {
  const definition = config().services.find((service) => service.id === 'comfyui')!
  const adapter = computeAdapter('cuda')
  const launched = adapter.apply({ image: 'fixture', runtime: 'runc', gpus: 'all', devices: [`nvidia.com/gpu=${OTHER}`, '/dev/nvidia1:/dev/nvidia1', '/dev/video0:/dev/video0'], deploy: { resources: { reservations: { devices: [{ driver: 'nvidia', count: -1, capabilities: ['gpu'] }] } } }, environment: { SAFE_VALUE: 'retained' } }, definition, { kind: 'nvidia', id: UUID })
  assert(launched.runtime === 'nvidia' && !launched.gpus)
  assertEquals(launched.devices, ['/dev/video0:/dev/video0'])
  const environment = launched.environment as Record<string, string>
  assert(environment.NVIDIA_VISIBLE_DEVICES === UUID && environment.CUDA_VISIBLE_DEVICES === UUID && environment.SAFE_VALUE === 'retained')
  assertEquals(adapter.probeRequest(UUID).HostConfig, { Runtime: 'nvidia' })
  assert(adapter.probeRequest(UUID).Env.includes(`NVIDIA_VISIBLE_DEVICES=${UUID}`))
  await rejects(() => adapter.probeRequest('0'), 'UUID')
  assert(cudaDeviceIntent([{ Driver: 'nvidia', DeviceIDs: [UUID] }], 'nvidia', UUID) === null, 'Old GPU requests cannot masquerade as a current physical proof.')
  assertEquals(cudaDeviceIntent([], 'nvidia', UUID), { kind: 'nvidia', id: UUID })
  assert(cudaDeviceIntent([], 'runc', UUID) === null)
})

test('inside-container UUID verification rejects mismatched and broad grants instead of trusting launch metadata', async () => {
  let output = `${UUID}, Selected GPU, 24576, 00000000:03:00.0\n`
  const commands: unknown[] = []
  const container = { exec: async (input: unknown) => { commands.push(input); return { start: async () => Readable.from([Buffer.from(output)]), inspect: async () => ({ ExitCode: 0 }) } } } as unknown as Parameters<ReturnType<typeof computeAdapter>['verify']>[0]
  const adapter = computeAdapter('cuda')
  assert(await adapter.verify(container, { kind: 'nvidia', id: UUID }, policy()))
  output = `${OTHER}, Wrong GPU, 24576, 00000000:01:00.0\n`
  assert(!await adapter.verify(container, { kind: 'nvidia', id: UUID }, policy()))
  output += `${UUID}, Selected GPU, 24576, 00000000:03:00.0\n`
  assert(!await adapter.verify(container, { kind: 'nvidia', id: UUID }, policy()))
  assert(commands.every((input) => JSON.stringify(input).includes('nvidia-smi')))
  assert(!JSON.stringify(commands).includes('NVIDIA_VISIBLE_DEVICES'), 'The inside query observes the worker as-is without masking a wrong injected device.')
})

test('missing NVIDIA runtime is diagnosed before launching a discovery utility', async () => {
  let launches = 0
  const inventory = createGpuInventory({ info: async () => ({ OSType: 'linux', Architecture: 'x86_64', Runtimes: { runc: {} } }), createContainer: async () => { launches++; throw new Error('Unexpected utility launch') } } as unknown as Parameters<typeof createGpuInventory>[0], policy())
  const result = await inventory.inventory()
  assert(result.state === 'unavailable' && result.message?.includes('runtime is not registered') && launches === 0)
  await rejects(() => inventory.verify(UUID, new AbortController().signal), 'runtime is not registered')
})
