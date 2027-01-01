import { test } from 'bun:test'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import { connectionEvidence, parseServiceSettings } from '../../src/lib/services/config.ts'
import shippedServices from '../../defaultSettings/app/services.json' with { type: 'json' }

/** ComfyUI's optimizations: an options field saved with the service, validated, migrated in, and never setup evidence. */
function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejected(action: () => unknown, match: string) {
  try { action() } catch (error) { assert(String(error).includes(match), String(error)); return }
  throw new Error('Expected rejection')
}

test('app/services 7 adds ComfyUI\'s optimizations, empty, to a saved v6 connection', () => {
  const v6 = { connections: { comfyui: { mode: 'local', url: '', device: { kind: 'nvidia', id: 'GPU-fixture' }, computeBackend: 'cuda', configuration: {} } }, backend: null, modelSources: {} }
  const current = [{ id: 'app/services', version: 6, source: 'a', value: v6 }]
  const incoming = [{ id: 'app/services', version: 7, source: 'b', value: shippedServices.value }]
  const migrated = migrateRuntimeSettings(current as never, incoming as never, current as never).changes.find((change) => change.id === 'app/services')!.value as typeof v6
  assert((migrated.connections.comfyui.configuration as Record<string, string>).performance === '')
  assert(migrated.connections.comfyui.device?.id === 'GPU-fixture', 'the rest of the connection is untouched')
})

test('saved optimizations must be declared options in catalog order', () => {
  const settings = parseServiceSettings(structuredClone(shippedServices.value))
  settings.connections.comfyui.configuration.performance = 'fp8_matrix_mult autotune'
  parseServiceSettings(settings)
  for (const invalid of ['autotune fp8_matrix_mult', 'turbo', 'autotune autotune', 'fp8_matrix_mult; rm -rf /']) {
    settings.connections.comfyui.configuration.performance = invalid
    rejected(() => parseServiceSettings(settings), 'unknown or repeated option')
  }
})

test('changing optimizations never changes setup evidence', () => {
  const connection = parseServiceSettings(structuredClone(shippedServices.value)).connections.comfyui
  const tuned = { ...connection, configuration: { ...connection.configuration, performance: 'fp8_matrix_mult' } }
  assert(JSON.stringify(connectionEvidence('comfyui', connection)) === JSON.stringify(connectionEvidence('comfyui', tuned)))
  assert(JSON.stringify(connectionEvidence('comfyui', { ...connection, device: { kind: 'nvidia', id: 'GPU-other' } })) !== JSON.stringify(connectionEvidence('comfyui', connection)), 'other choices still are')
})
