import { test } from 'bun:test'
import { credentialChange, reconcileRuntimeDraft, runtimeConnections, stepAvailable, missingLibraryCredentials } from '../../src/lib/setup/runtime-draft.ts'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function status(): SetupStatus {
  return { required: true, complete: false, fingerprint: 'fixture', requiredServices: ['library-fixture', 'images-fixture'], revision: 'first', stage: 'services', ready: false,
    libraryServiceId: 'library-fixture',
    weightroom: { home: '/fixture/library', defaultHome: '/fixture/cache', defaultSource: 'cache', ready: true, credentials: { hf: false, civitai: false }, requiredCredentials: ['hf', 'civitai'], error: null, models: 0, operation: null }, issues: [],
    services: ['library-fixture', 'images-fixture'].map((id) => ({ id, label: id, allowedModes: ['local', 'remote', 'disabled'], connection: { mode: 'local', url: '', device: null, computeBackend: null, configuration: {} }, hasCredential: false, hardware: null, readiness: null })),
  }
}

test('runtime setup drafts retain local edits while polls merge unrelated saved configuration', () => {
  const first = status()
  let draft = reconcileRuntimeDraft(null, first)
  draft = { ...draft, value: { ...draft.value, home: '/fixture/chosen', connections: { ...draft.value.connections, 'images-fixture': { ...draft.value.connections['images-fixture'], url: 'https://remote.fixture/v1' } } } }
  assert(reconcileRuntimeDraft(draft, first) === draft, 'identical polls do not reset the form')
  const next = structuredClone(first)
  next.revision = 'second'
  next.services[1].connection.configuration = { precision: 'changed-elsewhere' }
  const merged = reconcileRuntimeDraft(draft, next)
  assert(merged.value.home === '/fixture/chosen')
  assert(merged.value.connections['images-fixture'].url === 'https://remote.fixture/v1')
  assert(merged.value.connections['images-fixture'].configuration.precision === 'changed-elsewhere')
  assert(merged.revision === 'second' && !merged.conflict)
  const conflicting = structuredClone(next)
  conflicting.revision = 'third'
  conflicting.weightroom.home = '/fixture/another-choice'
  const blocked = reconcileRuntimeDraft(merged, conflicting)
  assert(blocked.conflict && blocked.value.home === '/fixture/chosen', 'conflicts preserve the local draft instead of overwriting it')
})

test('runtime service drafts release local compute claims for non-local modes without mutating remembered drafts', () => {
  const original = reconcileRuntimeDraft(null, status()).value
  original.connections['images-fixture'].device = { kind: 'nvidia', id: 'GPU-fixture' }
  original.connections['images-fixture'].computeBackend = 'cuda'
  original.connections['images-fixture'].configuration.precision = 'chosen'
  for (const mode of ['disabled', 'remote'] as const) {
    const connections = runtimeConnections({ ...original, connections: { ...original.connections, 'images-fixture': { ...original.connections['images-fixture'], mode } } }, status().services)
    assert(connections['images-fixture'].computeBackend === null)
    assert(connections['images-fixture'].configuration.precision === 'chosen')
  }
  assert(original.connections['images-fixture'].device?.kind === 'nvidia' && original.connections['images-fixture'].computeBackend === 'cuda')
  assert(!stepAvailable('verify', 'weightroom') && !stepAvailable('verify', 'services') && !stepAvailable('services', 'weightroom'))
  assert(stepAvailable('weightroom', 'services') && stepAvailable('services', 'services') && stepAvailable('verify', 'ready'))
  assert(credentialChange({ value: '', clear: false }) === undefined)
  assert(credentialChange({ value: '', clear: true }) === null)
})

test('model library admission follows required credential policy and accounts for saved, replaced and cleared keys', () => {
  const library = status().weightroom
  assert(missingLibraryCredentials(library, {}).join() === 'hf,civitai')
  library.credentials.hf = true
  assert(missingLibraryCredentials(library, { civitai: { value: 'fixture-token', clear: false } }).length === 0)
  assert(missingLibraryCredentials(library, { hf: { value: '', clear: true }, civitai: { value: 'fixture-token', clear: false } }).join() === 'hf')
  library.requiredCredentials = ['civitai']
  assert(missingLibraryCredentials(library, { civitai: { value: 'fixture-token', clear: false } }).length === 0)
})
