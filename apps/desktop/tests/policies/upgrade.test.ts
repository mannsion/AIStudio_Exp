import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { decodeSettingsDocument, encodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { migrateRuntimeSettings } from '../../src/server/settings-engine/migrations.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { parsePolicies } from '../../src/lib/policies/schema.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('a v5 policies document upgrades to v6 with imageTokens and imageUpload added, keeping the user\'s edits', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-policies-upgrade-'))
  const shipped = await readDefaultSettings(defaultSettingsDirectory())
  const legacy = { ...shipped }
  const policies = decodeSettingsDocument('app/policies.json', shipped['app/policies.json'])
  assert(policies.version >= 6, 'the shipped policies carry the bumped version')
  const oldValue = structuredClone(policies.value) as { agents: Record<string, unknown>; history: { messages: number } }
  delete oldValue.agents.imageTokens
  delete oldValue.agents.imageUpload
  legacy['app/policies.json'] = encodeSettingsDocument({ ...policies, version: 5, value: oldValue })
  let source = legacy, validate = false
  const engine = createSettingsEngine({
    global: async () => createDiskFileStore(root), workspace: () => null, defaults: async () => source, migrateGlobal: migrateRuntimeSettings,
    validate: (document, documents) => { if (validate) validateSetting(document, documents) }, validateSet: (documents) => { if (validate) validateSettingsSet(documents) },
  })
  try {
    await engine.initialize()
    await engine.update('global', 'app/policies', (current) => { const next = structuredClone(current) as typeof oldValue; next.history.messages = 321; return next })
    source = shipped; validate = true
    await engine.synchronizeGlobal()
    const migrated = (await engine.list('global')).find((document) => document.id === 'app/policies')!
    const value = migrated.value as { agents: { imageTokens: number; imageUpload: { maxEdge: number; maxBytes: number } }; history: { messages: number } }
    const shipping = policies.value as typeof value
    assert(value.agents.imageTokens === shipping.agents.imageTokens)
    assert(value.agents.imageUpload.maxEdge === 2048 && value.agents.imageUpload.maxBytes === 20000000)
    assert(value.history.messages === 321, 'the user\'s own edit survives')
    assert(!(migrated as { conflicts?: unknown[] }).conflicts?.length, 'no conflicts')
    parsePolicies(value)
    await engine.synchronizeGlobal()
    assert((await engine.list('global')).find((document) => document.id === 'app/policies')!.source === migrated.source, 'the upgrade is idempotent')
  } finally { await rm(root, { recursive: true, force: true }) }
})
