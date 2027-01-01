import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { unzipSync, zipSync } from 'fflate'
import { canonicalSettingsJson, decodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import type { SettingsValue } from '../../src/lib/settings-engine/types.ts'
import { createSecretStore } from '../../src/lib/secrets-store.ts'
import { createGlobalStateStore } from '../../src/server/global-store/state.ts'
import { readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { createDiskFileStore, type FileStore } from '../../src/server/storage/file-store.ts'

const DEFAULTS = fileURLToPath(new URL('../../defaultSettings/', import.meta.url))
const encoder = new TextEncoder()
const decoder = new TextDecoder()
const record = (value: SettingsValue) => value as Record<string, unknown>

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function equal(actual: unknown, expected: unknown, message = 'Values differ') {
  assert(canonicalSettingsJson(actual) === canonicalSettingsJson(expected), message)
}

async function fixture(run: (context: {
  directory: string
  global: FileStore
  workspace: FileStore
  engine: ReturnType<typeof createSettingsEngine>
  freshEngine(): ReturnType<typeof createSettingsEngine>
}) => Promise<void>) {
  const directory = await mkdtemp(join(tmpdir(), 'aistudio-disk-settings-'))
  const global = createDiskFileStore(join(directory, 'global'))
  const workspace = createDiskFileStore(join(directory, 'workspace'))
  const freshEngine = () => createSettingsEngine({
    global: async () => global,
    workspace: () => workspace,
    defaults: () => readDefaultSettings(DEFAULTS),
    validate: validateSetting,
    validateSet: validateSettingsSet,
  })
  try { await run({ directory, global, workspace, engine: freshEngine(), freshEngine }) }
  finally { await rm(directory, { recursive: true, force: true }) }
}

test('disk settings integration seeds all real defaults once and reopens the same global documents', () => fixture(async ({ global, engine, freshEngine }) => {
  const defaults = await readDefaultSettings(DEFAULTS)
  assert(Object.keys(defaults).length > 10, 'Use the actual complete desktop default tree')
  await Promise.all([engine.initialize(), engine.initialize()])
  const stored = await global.list('settings')
  equal(stored.map((file) => file.path).sort(), Object.keys(defaults).map((path) => `settings/${path}`).sort())
  equal(await engine.export('global'), defaults, 'Every real default must be exported in the original format')
  const reopened = freshEngine()
  await reopened.initialize()
  equal(await reopened.export('global'), defaults, 'A second engine must not reseed existing documents')
}))

test('disk settings integration exports only settings and keeps credentials and state through a restore', () => fixture(async ({ global, workspace, engine }) => {
  const settingsMarker = 'fixture-settings-private-7b63e508'
  const credentialMarker = 'fixture-credential-private-9a167d02'
  const stateMarker = 'fixture-state-private-16fa3ac8'
  const assetMarker = 'fixture-workspace-asset-742dfc31'
  await engine.update('global', 'agents/session', (value) => `${value}\n${settingsMarker}\n`)
  const secrets = createSecretStore(() => global)
  await secrets.update((current) => ({ ...current, secrets: { ...current.secrets, 'providers.openai.apiKey': credentialMarker } }))
  const state = createGlobalStateStore(() => global)
  await state.write('ui/remembered', { 'images.filter': stateMarker })
  await workspace.write('assets/private.txt', encoder.encode(assetMarker), 'text/plain', 1024)
  await engine.update('workspace', 'workspace/settings', (value) => ({ ...record(value), nsfw: true }))

  for (const scope of ['global', 'workspace'] as const) {
    const exported = await engine.export(scope)
    const extracted = unzipSync(zipSync(Object.fromEntries(Object.entries(exported).map(([path, source]) => [path, encoder.encode(source)]))))
    equal(Object.keys(extracted).sort(), Object.keys(await readDefaultSettings(DEFAULTS)).sort())
    const content = Object.values(extracted).map((bytes) => decoder.decode(bytes)).join('\n')
    assert(content.includes(settingsMarker))
    assert(!content.includes(credentialMarker) && !content.includes(stateMarker) && !content.includes(assetMarker))
    assert(!Object.keys(extracted).some((path) => /^(private|state|assets|settings-meta)\//.test(path)))
    const exportedDocuments = Object.entries(extracted).map(([path, bytes]) => decodeSettingsDocument(path, decoder.decode(bytes)))
    for (const document of exportedDocuments) validateSetting(document, exportedDocuments)
  }
  await engine.restore('global')
  assert((await secrets.read()).secrets['providers.openai.apiKey'] === credentialMarker, 'Restoring defaults must preserve credentials')
  equal(await state.read('ui/remembered', {}), { 'images.filter': stateMarker }, 'Restoring defaults must preserve global runtime state')
}))
