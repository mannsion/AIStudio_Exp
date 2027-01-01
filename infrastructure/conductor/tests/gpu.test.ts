import { test } from 'bun:test'
import { GpuConfigurationError, parseGpuProbeSettings, validateAllocation, type GpuServiceDefinition } from '../contracts/gpu.ts'
import { applyGpuAllocation, createGpuInventory, parseNvidiaInventory, verifyContainerGpu } from '../server/control/gpu.ts'

const FIRST = 'GPU-11111111-1111-1111-1111-111111111111'
const SECOND = 'GPU-22222222-2222-2222-2222-222222222222'
const catalog = { services: [
  { id: 'comfyui', label: 'ComfyUI', hardware: { allowed: ['nvidia', 'cpu'], exclusive: true, environment: 'COMFY_GPU', cpuArguments: ['--cpu'] } },
  { id: 'llm', label: 'Model worker', hardware: { allowed: ['nvidia'], exclusive: true, environment: 'LLM_GPU' } },
  { id: 'future-renderer', label: 'Future renderer', hardware: { allowed: ['nvidia'], exclusive: true, environment: 'RENDER_GPU' } },
  { id: 'media', label: 'Media', hardware: null },
] satisfies GpuServiceDefinition[] }
const devices = parseNvidiaInventory(`${SECOND}, Second GPU, 24576, 00000000:02:00.0\n${FIRST}, First GPU, 16384, 00000000:01:00.0\n`)

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejects(run: () => unknown) {
  let rejected = false
  try { run() } catch (error) { rejected = error instanceof GpuConfigurationError }
  assert(rejected, 'Expected a GPU configuration rejection')
}

test('GPU allocation uses discovered UUIDs, excludes remote services and rejects duplicate exclusive claims', () => {
  assert(devices[0].id === FIRST && devices[1].id === SECOND)
  const valid = validateAllocation(catalog, {
    comfyui: { mode: 'local', device: { kind: 'nvidia', id: FIRST } },
    llm: { mode: 'local', device: { kind: 'nvidia', id: SECOND } },
  }, undefined, devices, ['comfyui', 'llm'])
  assert(valid.comfyui.kind === 'nvidia' && valid.comfyui.id === FIRST)
  rejects(() => validateAllocation(catalog, { comfyui: { mode: 'local' }, llm: { mode: 'local' } }, { comfyui: { kind: 'nvidia', id: FIRST }, llm: { kind: 'nvidia', id: FIRST } }, devices))
  rejects(() => validateAllocation(catalog, { llm: { mode: 'remote' } }, { llm: { kind: 'nvidia', id: SECOND } }, devices))
  rejects(() => validateAllocation(catalog, {}, { media: { kind: 'nvidia', id: FIRST } }, devices))
  rejects(() => validateAllocation(catalog, {}, { llm: { kind: 'cpu' } }, devices))
  rejects(() => validateAllocation(catalog, {}, { comfyui: { kind: 'nvidia', id: '0' } }, devices))
  rejects(() => validateAllocation(catalog, {}, {}, devices, ['comfyui']))
  const remote = validateAllocation(catalog, { llm: { mode: 'remote', device: null }, comfyui: { mode: 'local', device: { kind: 'cpu' } } }, undefined, devices, ['llm', 'comfyui'])
  assert(remote.comfyui.kind === 'cpu' && !remote.llm)
  assert(validateAllocation(catalog, {}, { 'future-renderer': { kind: 'nvidia', id: SECOND } }, devices)['future-renderer'].kind === 'nvidia')
})

test('GPU Compose application selects a stable UUID and clears GPU requests for declared CPU execution', () => {
  const original = { image: 'fixture', command: ['python', 'main.py'], environment: { MODEL: 'kept' }, gpus: 'all', deploy: { resources: { reservations: { devices: [{ driver: 'nvidia', count: -1, capabilities: ['gpu'] }], memory: '1G' } } } }
  const gpu = applyGpuAllocation(original, catalog.services[0], { kind: 'nvidia', id: FIRST }, 'cuda')
  assert(gpu.runtime === 'nvidia' && !gpu.gpus && !(gpu.deploy as { resources: { reservations: { devices?: unknown } } }).resources.reservations.devices)
  assert((gpu.environment as Record<string, string>).COMFY_GPU === FIRST)
  assert((gpu.environment as Record<string, string>).CUDA_VISIBLE_DEVICES === FIRST)
  assert((gpu.environment as Record<string, string>).MODEL === 'kept')
  const cpu = applyGpuAllocation(original, catalog.services[0], { kind: 'cpu' }, 'cuda')
  assert(!cpu.gpus && (cpu.command as string[]).at(-1) === '--cpu')
  assert((cpu.environment as Record<string, string>).NVIDIA_VISIBLE_DEVICES === 'void')
  assert(original.gpus === 'all' && original.command.length === 2, 'Source Compose configuration stays unchanged')
})

test('GPU discovery policy and inventory reject malformed data rather than inventing devices', () => {
  let failed = false
  try { parseNvidiaInventory('0, invented, 1, no-bus') } catch { failed = true }
  assert(failed)
  const policy = parseGpuProbeSettings({ version: 1, images: { amd64: 'fixture:tag' }, timeoutMs: 100, pullTimeoutMs: 100, maxOutputBytes: 1024, cacheMs: 100 })
  assert(policy.images.amd64 === 'fixture:tag')
})

test('GPU discovery runs only an isolated utility container and always removes it', async () => {
  let options: Record<string, unknown> | null = null
  let removed = 0
  const removedCount = () => removed
  let imageMissing = false
  let failed = false
  const docker = {
    info: async () => ({ Architecture: 'x86_64', OSType: 'linux', Runtimes: { nvidia: {} } }),
    getImage: () => ({ inspect: async () => { if (imageMissing) throw { statusCode: 404 }; return {} } }),
    createContainer: async (value: Record<string, unknown>) => {
      options = value
      return {
        start: async () => {}, wait: async () => ({ StatusCode: failed ? 1 : 0 }),
        logs: async () => new TextEncoder().encode(`${FIRST}, First GPU, 16384, 00000000:01:00.0\n`),
        remove: async () => { removed++ },
      }
    },
  } as unknown as Parameters<typeof createGpuInventory>[0]
  const policy = parseGpuProbeSettings({ version: 1, images: { amd64: 'fixture:tag' }, timeoutMs: 100, pullTimeoutMs: 100, maxOutputBytes: 1024, cacheMs: 100 })
  const inventory = createGpuInventory(docker, policy)
  const result = await inventory.inventory()
  assert(result.state === 'ready' && result.devices[0].id === FIRST && removedCount() === 1)
  assert((options!.HostConfig as { NetworkMode: string }).NetworkMode === 'none')
  assert((options!.Cmd as string[])[0] === 'nvidia-smi')
  failed = true
  assert((await inventory.inventory({ refresh: true })).state === 'unavailable' && removedCount() === 2)
  imageMissing = true
  assert((await inventory.inventory({ refresh: true })).state === 'image-required' && removedCount() === 2)
})

async function rejectVerification(operation: () => Promise<unknown>, text: string) {
  try { await operation() } catch (error) { assert(error instanceof GpuConfigurationError && error.message.includes(text), String(error)); return }
  throw new Error('Expected physical GPU verification to fail')
}

function verificationFixture() {
  const policy = parseGpuProbeSettings({ version: 1, images: { amd64: 'fixture@sha256:pinned' }, timeoutMs: 100, pullTimeoutMs: 100, maxOutputBytes: 1024, cacheMs: 10000 })
  const options: Record<string, unknown>[] = []
  let output = `${FIRST}, First GPU, 16384, 00000000:01:00.0\n`
  let wait: () => Promise<{ StatusCode: number }> = async () => ({ StatusCode: 0 })
  let removed = 0
  const docker = {
    info: async () => ({ Architecture: 'x86_64', OSType: 'linux', Runtimes: { nvidia: {} } }),
    getImage: () => ({ inspect: async () => ({}) }),
    createContainer: async (value: Record<string, unknown>) => {
      options.push(value)
      return { start: async () => {}, wait: () => wait(), logs: async () => new TextEncoder().encode(output), remove: async () => { removed++ } }
    },
  } as unknown as Parameters<typeof createGpuInventory>[0]
  return { verifier: createGpuInventory(docker, policy), policy, options, removed: () => removed, output: (value: string) => { output = value }, wait: (value: typeof wait) => { wait = value } }
}

test('physical verification requests only the selected UUID and checks a fresh isolated mapping before each allocation', async () => {
  const fixture = verificationFixture()
  await fixture.verifier.verify(FIRST, new AbortController().signal)
  await fixture.verifier.verify(FIRST, new AbortController().signal)
  assert(fixture.removed() === 2 && fixture.options.length === 2, 'An inventory cache cannot substitute for a fresh physical allocation check')
  const host = fixture.options[0].HostConfig as { NetworkMode: string; ReadonlyRootfs: boolean; Runtime: string; DeviceRequests?: unknown; PortBindings?: unknown; Mounts?: unknown }
  assert(host.NetworkMode === 'none' && host.ReadonlyRootfs && !host.PortBindings && !host.Mounts)
  assert(host.Runtime === 'nvidia' && !host.DeviceRequests)
  assert((fixture.options[0].Env as string[]).includes(`NVIDIA_VISIBLE_DEVICES=${FIRST}`))
  assert(!(fixture.options[0].Env as string[]).some((value) => value.includes('nvidia.com/gpu=')))
  assert(fixture.options[0].Image === 'fixture@sha256:pinned')
})

test('stale CDI mappings and broader-than-requested GPU grants fail closed and clean up the utility', async () => {
  const fixture = verificationFixture()
  fixture.output(`${SECOND}, Wrong GPU, 24576, 00000000:02:00.0\n`)
  await rejectVerification(() => fixture.verifier.verify(FIRST, new AbortController().signal), 'different GPU')
  fixture.output(`${FIRST}, First GPU, 16384, 00000000:01:00.0\n${SECOND}, Wrong GPU, 24576, 00000000:02:00.0\n`)
  await rejectVerification(() => fixture.verifier.verify(FIRST, new AbortController().signal), 'different GPU')
  assert(fixture.removed() === 2)
})

test('physical GPU verification is bounded and cancellation removes its utility before returning', async () => {
  const fixture = verificationFixture()
  fixture.policy.timeoutMs = 5
  fixture.wait(() => new Promise(() => {}))
  await rejectVerification(() => fixture.verifier.verify(FIRST, new AbortController().signal), 'could not be verified')
  assert(fixture.removed() === 1)
  fixture.policy.timeoutMs = 100
  const abort = new AbortController()
  fixture.wait(async () => { abort.abort(new Error('Fixture lock')); return { StatusCode: 0 } })
  let cancelled = false
  try { await fixture.verifier.verify(FIRST, abort.signal) } catch (error) { cancelled = error instanceof Error && error.message === 'Fixture lock' }
  assert(cancelled && fixture.removed() === 2)
})
