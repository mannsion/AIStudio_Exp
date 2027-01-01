import { readFileSync } from 'node:fs'
import { parseConductorPolicy } from '../contracts/policy.ts'

/** Small local assert helpers, same shape as the other services' tests: no external assert libs. */

export function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

export function assertEquals(actual: unknown, expected: unknown, message?: string) {
  const a = JSON.stringify(actual)
  const e = JSON.stringify(expected)
  assert(a === e, message ?? `expected ${e}, got ${a}`)
}

export async function rejects(operation: () => unknown | Promise<unknown>, match?: string | number) {
  try {
    await operation()
  } catch (error) {
    if (typeof match === 'string') assert(error instanceof Error && error.message.includes(match), String(error))
    if (typeof match === 'number') assert((error as { status?: number }).status === match, `expected status ${match}, got ${String(error)}`)
    return error
  }
  throw new Error('Expected operation to reject')
}

/** Waits until `check` returns true, polling every few ms. Fails the test after `timeoutMs`. */
export async function waitFor(check: () => boolean | Promise<boolean>, timeoutMs = 2000): Promise<void> {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (await check()) return
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
  throw new Error('waitFor timed out')
}

export function deferred<T = void>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** Starts any Bun request handler on a real 127.0.0.1 port (fake upstreams and the proxy itself). */
export function serve(handler: (request: Request, server?: any) => Response | Promise<Response> | undefined, websocket?: Bun.WebSocketHandler<any>) {
  const server = websocket
    ? Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: handler, websocket })
    : Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: handler as (request: Request) => Response | Promise<Response> })
  return { url: `http://127.0.0.1:${server.port}`, close: () => server.stop(true) }
}

/** Actual exported app default policy, copied per test to keep overrides isolated. */
export function runtimeConfig() {
  const document = JSON.parse(readFileSync(new URL('../../../apps/desktop/defaultSettings/app/conductor.json', import.meta.url), 'utf8'))
  const policy = parseConductorPolicy(document.value)
  return { policy, toolsets: { browser: { tools: Object.fromEntries(Object.keys(policy.browserTools.descriptions).map((id) => [id, true])) } } }
}

export function runtimeSnapshotFields(): Pick<import('../contracts/setup.ts').SetupRepositorySnapshot, 'runtime' | 'sourceCredentials'> {
  return { runtime: { libraryService: 'weightroom', requiredCredentials: ['hf', 'civitai'] }, sourceCredentials: { hf: 'fixture-hf', civitai: 'fixture-civitai' } }
}
export function libraryFixture(isReady: () => boolean = () => true) {
  return { invalidate: () => {}, progress: () => ({ operation: null, error: null }), validate: async () => '/fixture/models', access: async () => ({ routePath: '/weightroom', token: 'fixture-token', home: '/fixture/models', identity: 'fixture-library' }), status: async (snapshot: import('../contracts/setup.ts').SetupRepositorySnapshot): Promise<import('../contracts/runtime-setup.ts').WeightroomSetupStatus> => ({ home: '/fixture/models', defaultHome: '/fixture/models', defaultSource: 'configured', ready: isReady(), credentials: { hf: true, civitai: true }, requiredCredentials: snapshot.runtime.requiredCredentials, error: null, operation: null, models: 0 }) }
}

/** Model-file fields optional in the catalog default to '' (unset); pass `models` to set specific field ids (e.g. a vision projector) instead. */
export function fixtureServiceConfiguration(service: { configuration: readonly { id: string; kind: string; required: boolean }[] }, models: Record<string, string> = {}): Record<string, string> {
  return Object.fromEntries(service.configuration.map((field) => [field.id, field.id in models ? models[field.id] : field.kind === 'directory' ? '/fixture/models' : field.kind === 'model-file' ? (field.required ? 'qwen/model.gguf' : '') : field.kind === 'options' ? '' : 'fixture']))
}

export function fixtureComputeBackend(service: { hardware?: { defaultBackend: string } | null }, mode: 'local' | 'remote' | 'disabled' = 'local'): string | null {
  return mode === 'local' && service.hardware ? service.hardware.defaultBackend : null
}

/** A fixture device for a hardware service: the CPU for a service whose default backend is the CPU (vision), else the GPU given. */
export function fixtureDevice(service: { hardware?: { defaultBackend: string } | null }, gpu: string): { kind: 'nvidia'; id: string } | { kind: 'cpu' } | null {
  if (!service.hardware) return null
  return service.hardware.defaultBackend === 'cpu' ? { kind: 'cpu' } : { kind: 'nvidia', id: gpu }
}

/**
 * Adds a synthetic remote-capable model worker (`llm`) to a parsed catalog: local/remote/disabled modes, an exclusive NVIDIA
 * GPU, a model and an optional projector `model-file` field, a loading-aware health and an array `remoteHealth`. The shipped
 * catalog has no such service, so tests of the generic remote and model-file behaviour use this one.
 */
export const MODEL_WORKER = 'llm'
export function addModelWorker(config: { services: any[] }) {
  const template = structuredClone(config.services.find((service) => service.id === 'comfyui')!)
  const loading = [{ statuses: [503], conditions: [{ path: ['error', 'code'], equals: 503 }, { path: ['error', 'message'], equals: 'Loading model' }, { path: ['error', 'type'], equals: 'unavailable_error' }] }]
  const worker = {
    ...template, id: MODEL_WORKER, label: 'Synthetic model worker', dependencies: ['traefik', 'weightroom'], route: { path: '/llm', apiBasePath: '/v1', ui: false }, allowedModes: ['local', 'remote', 'disabled'],
    health: { path: '/health', kind: 'status', field: 'status', readyConditions: [{ path: ['loaded'], equals: true }], loading, unavailable: [{ statuses: [502, 504], conditions: [] }, { statuses: [200], conditions: [{ path: ['status'], equals: 'ok' }, { path: ['loaded'], equals: false }] }], errors: [{ statuses: [401, 403, 500, 503], conditions: [] }] },
    remoteHealth: { path: '/models', kind: 'array', field: 'data', readyConditions: [], loading, unavailable: [{ statuses: [502, 504], conditions: [] }], errors: [{ statuses: [401, 403, 500, 503], conditions: [] }] },
    loadsModel: true, containerRequired: true,
    configuration: [
      { id: 'model', label: 'Selected model', environment: 'AISTUDIO_LLM_MODEL', required: true, kind: 'model-file', extensions: ['.gguf'], library: { target: 'llm/model', role: 'model', search: { query: 'Model', library: 'gguf' } } },
      { id: 'visionProjector', label: 'Vision projector', environment: 'AISTUDIO_LLM_VISION', required: false, kind: 'model-file', extensions: ['.gguf'], library: { target: 'llm/model', role: 'projector' } },
    ],
    hardware: { allowed: ['nvidia'], exclusive: true, environment: 'LLM_GPU', defaultBackend: 'cuda', backendEnvironment: 'AISTUDIO_LLM_BACKEND', computeBackends: [{ id: 'cuda', label: 'CUDA (NVIDIA)', available: true }, { id: 'rocm', label: 'ROCm (AMD)', available: false }] },
    libraryMounts: [{ target: '/models', path: 'views/llm' }],
  }
  config.services.push(worker)
  return worker
}
