import { test } from 'bun:test'
import shippedCatalog from '../../defaultSettings/app/catalog.json' with { type: 'json' }
import shippedAppSettings from '../../defaultSettings/app/settings.json' with { type: 'json' }
import { parseCatalog } from '../../src/lib/catalog/schema.ts'
import { createAppSettingsSchema } from '../../src/lib/app-settings.ts'
import * as v from 'valibot'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejects(run: () => unknown): void { let rejected = false; try { run() } catch { rejected = true }; assert(rejected) }

test('the shipped catalog seed declares the ElevenLabs sound provider', () => {
  const catalog = parseCatalog(structuredClone(shippedCatalog.value))
  assert(catalog.soundProviders.length === 1)
  const [elevenlabs] = catalog.soundProviders
  assert(elevenlabs.id === 'elevenlabs' && elevenlabs.secretId === 'sound.elevenlabs.apiKey' && elevenlabs.runtimeApi === 'elevenlabs')
  assert(elevenlabs.fallbackModelIds[0] === 'eleven_v4')
})

test('a sound provider whose secret id does not match sound.<id>.apiKey is rejected', () => {
  const value = structuredClone(shippedCatalog.value) as { soundProviders: { secretId: string }[] }
  value.soundProviders[0].secretId = 'providers.elevenlabs.apiKey'
  rejects(() => parseCatalog(value))
})

test('the shipped sound settings validate and their parallel bound follows the policy', () => {
  const schema = createAppSettingsSchema(TEST_CATALOG, TEST_POLICIES)
  assert(v.safeParse(schema, structuredClone(shippedAppSettings.value)).success)
  const tooMany = structuredClone(shippedAppSettings.value) as { sound: { elevenlabs: { maxParallel: number } } }
  tooMany.sound.elevenlabs.maxParallel = TEST_POLICIES.validation.providerParallel.max + 1
  assert(!v.safeParse(schema, tooMany).success)
})

test('app settings without a sound section still parse', () => {
  const schema = createAppSettingsSchema(TEST_CATALOG, TEST_POLICIES)
  const value = structuredClone(shippedAppSettings.value) as { sound?: unknown }
  delete value.sound
  assert(v.safeParse(schema, value).success)
})
