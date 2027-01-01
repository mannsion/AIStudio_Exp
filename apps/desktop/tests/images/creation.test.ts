import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { QWEN_ENGINE } from '../support/agent-docs.ts'
import { join } from 'node:path'
import { parseCreationSettings } from '../../src/lib/workspace-settings/creation.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createDiskFileStore, createFiles } from '../../src/server/storage/file-store.ts'
import { SCRATCH_IMAGES } from '../../src/plugins/image-edit/make/contracts/storage.ts'
import { withSettingsFixture, TEST_CREATION_SETTINGS as DEFAULT_CREATION_SETTINGS, TEST_WORKSPACE_CONFIGURATION, TEST_CATALOG, TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { createWorkspaceConfigurationReader } from '../../src/server/policies/configuration.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('image session creation uses effective defaults while existing sessions retain their settings', async () => {
  await withSettingsFixture(async ({ engine, workspace }) => {
    const store = createImageSessionStore(workspace, () => {}, createWorkspaceConfigurationReader(engine))
    const original = await store.create({ name: 'Original', engine: QWEN_ENGINE })
    await engine.update('global', 'workspace/creation', (value) => {
      const defaults = parseCreationSettings(value, TEST_CATALOG, TEST_POLICIES)
      defaults.imageSession.settings = { steps: 12, seed: 99 }
      return defaults
    })
    const inherited = await store.create({ name: 'Inherited', engine: QWEN_ENGINE })
    assert(inherited.settings.steps === 12 && inherited.settings.seed === 99)
    // a session has no size of its own: it follows its model's size (Weightroom) unless /config overrides it
    assert(!('width' in inherited.settings) && !('height' in inherited.settings) && inherited.config?.size === undefined && inherited.overrides === undefined)
    await engine.update('workspace', 'workspace/creation', (value) => {
      const defaults = parseCreationSettings(value, TEST_CATALOG, TEST_POLICIES)
      defaults.imageSession.settings.steps = 7
      return defaults
    })
    assert((await store.create({ name: 'Override', engine: QWEN_ENGINE })).settings.steps === 7)
    await engine.reset('workspace', 'workspace/creation')
    assert((await store.create({ name: 'Reset', engine: QWEN_ENGINE })).settings.steps === 12)
    assert(JSON.stringify(await store.get(original.id)) === JSON.stringify(original), 'resetting a settings document leaves existing session data intact')
    const explicit = await store.create({ name: 'Explicit', settings: { steps: 8, seed: null }, engine: QWEN_ENGINE })
    assert(explicit.settings.steps === 8)
  })
})

test('image session creation keeps its captured workspace across asynchronous default loading', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-image-creation-'))
  try {
    const first = createDiskFileStore(join(root, 'first'))
    const second = createDiskFileStore(join(root, 'second'))
    let active = first
    const gate = Promise.withResolvers<typeof TEST_WORKSPACE_CONFIGURATION>()
    const store = createImageSessionStore(() => active, () => {}, () => gate.promise)
    const creating = store.create({ name: 'Captured session', engine: QWEN_ENGINE })
    active = second
    gate.resolve(structuredClone(TEST_WORKSPACE_CONFIGURATION))
    const created = await creating
    assert((await createImageSessionStore(first, () => {}, testWorkspaceConfiguration).get(created.id))?.name === 'Captured session')
    assert((await createImageSessionStore(second, () => {}, testWorkspaceConfiguration).list()).length === 0, 'both the session and its index stay in the original workspace')
    const files = await first.list(`scratch/images/${created.id}`)
    assert(files.some((file) => file.path.endsWith('/session.json')) && files.some((file) => file.path.endsWith('/index.json')))
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('a session saved with its size in overrides reads it as its own config size, leaving overrides without it', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-image-size-migration-'))
  try {
    const files = createDiskFileStore(join(root, 'store'))
    const store = createImageSessionStore(files, () => {}, testWorkspaceConfiguration)
    const session = await store.create({ name: 'Sized before scopes', engine: QWEN_ENGINE })
    // an old document: its size sat in overrides, and it had no config of its own
    const path = `${SCRATCH_IMAGES}/${session.id}/session.json`
    const document = await createFiles(files).readJson(path, 1_000_000) as Record<string, unknown>
    document.overrides = { size: { width: 832, height: 1216 } }
    delete document.config
    await createFiles(files).writeJson(path, document, 1_000_000)
    const migrated = (await store.get(session.id))!
    assert(JSON.stringify(migrated.config?.size) === JSON.stringify({ width: 832, height: 1216 }), `the size moved into config: ${JSON.stringify(migrated.config)}`)
    assert(migrated.overrides === undefined || !('size' in migrated.overrides), 'overrides no longer hold a size')
    assert(JSON.stringify(migrated.config) === JSON.stringify({ size: { width: 832, height: 1216 } }), 'nothing else moved')
  } finally { await rm(root, { recursive: true, force: true }) }
})
