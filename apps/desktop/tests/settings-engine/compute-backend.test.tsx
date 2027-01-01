import { test } from 'bun:test'
import { act } from 'react'
import { withDom } from '../support/dom.ts'
import { ServiceConnectionFields } from '../../src/components/services/service-connection-fields.tsx'
import { localComputeBackend } from '../../src/lib/services/compute.ts'
import { runtimeConnections, mergeRuntimeConnectionDraft, reconcileRuntimeDraft } from '../../src/lib/setup/runtime-draft.ts'
import { parseServiceSettings } from '../../src/lib/services/config.ts'
import { configureServicesSchema, parseRuntimeRequest } from '../../src/lib/setup/runtime-validation.ts'
import shippedServices from '../../defaultSettings/app/services.json' with { type: 'json' }
import type { SetupService, SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const hardware: NonNullable<SetupService['hardware']> = { allowed: ['nvidia'], exclusive: true, defaultBackend: 'cuda', computeBackends: [{ id: 'cuda', label: 'CUDA (NVIDIA)', available: true }, { id: 'rocm', label: 'ROCm (AMD)', available: false }, { id: 'xpu', label: 'XPU (Intel)', available: false }] }
const service = (): SetupService => ({ id: 'backend', label: 'Compute service', allowedModes: ['local', 'remote', 'disabled'], connection: { mode: 'local', url: '', device: null, computeBackend: 'cuda', configuration: {} }, hardware, hasCredential: false, readiness: null })

test('compute backend selector renders catalog availability, preserves poll identity and hides local controls for remote mode', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  let value = service().connection
  let writes = 0
  const render = () => act(async () => { root.render(<ServiceConnectionFields service={service()} services={[service()]} inventory={null} value={value} onChange={(next) => { writes++; value = next }} credential={{ value: '', stored: false, cleared: false, onChange() {}, onClearedChange() {} }} />) })
  const radio = (id: string) => document.querySelector<HTMLInputElement>(`input[type="radio"][value="${id}"]`)!
  try {
    await render()
    const cuda = radio('cuda')
    assert(cuda.checked && !cuda.disabled && radio('rocm').disabled && radio('xpu').disabled)
    assert(document.body.textContent?.includes('CUDA (NVIDIA)') && document.body.textContent?.includes('ROCm (AMD)') && document.body.textContent?.includes('XPU (Intel)'))
    assert(document.body.textContent?.match(/Not available yet/g)?.length === 2)
    await act(async () => { radio('rocm').click(); radio('xpu').click() })
    assert(writes === 0 && value.computeBackend === 'cuda', 'Unavailable radios cannot change the serialized backend')
    await render(); await render()
    assert(radio('cuda') === cuda && writes === 0, 'Status polls preserve the native selection element and never emit a settings write')
    value = { ...value, computeBackend: null }
    await render()
    await act(async () => { radio('cuda').click() })
    assert(writes === 1 && value.computeBackend === 'cuda', 'Available selection writes its declared backend id')
    const mode = document.getElementById('backend-mode') as HTMLSelectElement
    await act(async () => { mode.value = 'remote'; mode.dispatchEvent(new document.defaultView!.Event('change', { bubbles: true })) })
    assert(value.mode === 'remote' && value.computeBackend === null && value.device === null, 'Remote serialization cannot keep local compute claims')
    await render()
    assert(!document.querySelector('input[type="radio"]') && !document.getElementById('backend-device') && document.getElementById('backend-url'), 'A remote service shows connection fields without local backend/device controls')
    await act(async () => { mode.value = 'local'; mode.dispatchEvent(new document.defaultView!.Event('change', { bubbles: true })) })
    assert(value.mode === 'local' && value.computeBackend === hardware.defaultBackend, 'Returning to local mode uses the declared service default')
  } finally { await act(async () => { root.unmount() }) }
}))

test('runtime compute backend drafts retain hidden choices and serialize non-local selections explicitly', () => {
  const backend = service()
  backend.connection.device = { kind: 'nvidia', id: 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa' }
  const snapshot: SetupStatus = { required: true, complete: false, fingerprint: 'fixture', revision: 'first', stage: 'services', ready: false, requiredServices: ['backend'], libraryServiceId: 'library', issues: [], installOperation: null, services: [backend], weightroom: { home: '/fixture/models', defaultHome: '/fixture/models', defaultSource: 'cache', ready: true, credentials: { hf: true, civitai: true }, requiredCredentials: ['hf', 'civitai'], error: null, operation: null, models: 1 } }
  let draft = reconcileRuntimeDraft(null, snapshot)
  draft = { ...draft, value: { ...draft.value, connections: { backend: { ...draft.value.connections.backend, mode: 'remote' } } } }
  const remote = runtimeConnections(draft.value, snapshot.services).backend
  assert(remote.computeBackend === null)
  draft.value.connections.backend = mergeRuntimeConnectionDraft(draft.value.connections.backend, { ...remote, url: 'https://remote.fixture/v1' })
  assert(draft.value.connections.backend.computeBackend === 'cuda' && draft.value.connections.backend.device?.kind === 'nvidia', 'Editing a remote URL preserves hidden local draft choices')
  const polled = reconcileRuntimeDraft(draft, structuredClone(snapshot))
  assert(polled === draft, 'Identical polling cannot replace unsaved choices')
  assert(runtimeConnections({ ...draft.value, connections: { backend: { ...draft.value.connections.backend, mode: 'local' } } }, snapshot.services).backend.computeBackend === 'cuda')
  assert(runtimeConnections({ ...draft.value, connections: { backend: { ...draft.value.connections.backend, mode: 'disabled' } } }, snapshot.services).backend.computeBackend === null)
  assert(localComputeBackend({ ...hardware, defaultBackend: 'future', computeBackends: [{ id: 'future', label: 'Declared backend', available: true }, ...hardware.computeBackends] }, null) === 'future', 'Default selection is catalog-driven rather than a CUDA literal')
  assert(localComputeBackend(hardware, 'unavailable-saved') === 'unavailable-saved', 'An unsupported saved choice remains visible for correction instead of silently changing')
})

test('compute backend configuration rejects unavailable or omitted selections at current document and request boundaries', () => {
  const settings = parseServiceSettings(structuredClone(shippedServices.value))
  assert(settings.connections.comfyui.computeBackend === 'cuda')
  const rejected = (action: () => unknown) => { let failed = false; try { action() } catch { failed = true } assert(failed, 'Unsupported compute configuration must be rejected') }
  for (const backend of ['rocm', 'xpu', 'not-installed']) {
    const invalid = structuredClone(settings)
    invalid.connections.comfyui.computeBackend = backend
    rejected(() => parseServiceSettings(invalid))
    rejected(() => parseRuntimeRequest(configureServicesSchema, { revision: 'fixture', connections: { comfyui: invalid.connections.comfyui } }))
  }
  const oldShape = structuredClone(settings)
  Reflect.deleteProperty(oldShape.connections.comfyui, 'computeBackend')
  rejected(() => parseServiceSettings(oldShape))
  const local = { ...settings.connections.comfyui }
  const request = { revision: 'fixture', connections: { comfyui: local } }
  assert(parseRuntimeRequest(configureServicesSchema, request).connections.comfyui.computeBackend === 'cuda')
  rejected(() => parseRuntimeRequest(configureServicesSchema, { ...request, backend: { kind: 'legacy' } }))
  const incomplete = structuredClone(settings)
  incomplete.connections.comfyui.computeBackend = null
  assert(parseServiceSettings(incomplete).connections.comfyui.computeBackend === null, 'An explicitly incomplete selection remains editable; readiness decides whether it can launch')
})
