import { test } from 'bun:test'
import { imagePromptingQuery } from '../../src/lib/agent-docs/api.ts'
import { imageInferenceQuery } from '../../src/lib/image-inference/api.ts'
import type { WorkspaceSettings } from '../../src/lib/workspace.ts'
import { createImageInferenceStore } from '../../src/server/image-inference/config-store.ts'
import { withSettingsFixture } from '../support/settings.ts'

const FIRST = 'f4c7959e-fb12-4f38-88c6-ae14a7612178'
const SECOND = '9187d943-905d-4967-ac8b-f4b2c9c94f78'
const PROFILE = 'image-scratchpad'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(run: () => Promise<unknown>, message: string) {
  try { await run() } catch (error) {
    assert(error instanceof Error && error.message.includes(message))
    return
  }
  throw new Error('Expected stale workspace configuration to be rejected')
}

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => { resolve = done })
  return { promise, resolve }
}

test('image configuration guards stale workspace IDs before reading or changing settings', () => withSettingsFixture(async ({ engine }) => {
  let identity: { storeId: string } | null = { storeId: FIRST }
  const store = createImageInferenceStore(engine, () => identity)
  const baseline = await store.get(PROFILE, FIRST)
  identity = { storeId: SECOND }
  await rejects(() => store.get(PROFILE, FIRST), 'workspace changed')
  await rejects(() => store.set(PROFILE, { ...baseline, model: 'must-not-save.safetensors' }, { storeId: FIRST, baseline }), 'workspace changed')
  assert((await store.get(PROFILE, SECOND)).model === baseline.model)
  identity = null
  await rejects(() => store.get(PROFILE, SECOND), 'workspace changed')
}))

test('image configuration rejects a pending read after the workspace closes or reopens with the same ID', () => withSettingsFixture(async ({ engine }) => {
  let identity: { storeId: string } | null = { storeId: FIRST }
  const entered = deferred()
  const release = deferred()
  const store = createImageInferenceStore({
    update: engine.update,
    snapshot: async (...args) => {
      const document = await engine.snapshot(...args)
      entered.resolve()
      await release.promise
      return document
    },
  }, () => identity)
  const pending = store.get(PROFILE, FIRST)
  await entered.promise
  identity = { storeId: FIRST }
  release.resolve()
  await rejects(() => pending, 'workspace changed')
}))

test('image configuration checks the captured baseline inside the atomic settings update', () => withSettingsFixture(async ({ engine }) => {
  const identity = { storeId: FIRST }
  const store = createImageInferenceStore(engine, () => identity)
  const baseline = await store.get(PROFILE, FIRST)
  await engine.update('workspace', 'workspace/settings', (value) => {
    const settings = value as WorkspaceSettings
    return { ...settings, agents: { ...settings.agents, [PROFILE]: { imageInference: { ...baseline, model: 'concurrent.safetensors' } } } }
  })
  await rejects(() => store.set(PROFILE, { ...baseline, model: 'stale.safetensors' }, { storeId: FIRST, baseline }), 'changed after this dialog opened')
  const latest = await store.get(PROFILE, FIRST)
  assert(latest.model === 'concurrent.safetensors')
  await store.set(PROFILE, { ...latest, model: 'current.safetensors' }, { storeId: FIRST, baseline: latest })
  assert((await store.get(PROFILE, FIRST)).model === 'current.safetensors')
}))

test('image configuration aborts queued mutations when their captured workspace changes', () => withSettingsFixture(async ({ engine }) => {
  let identity: { storeId: string } | null = { storeId: FIRST }
  const entered = deferred()
  const release = deferred()
  const store = createImageInferenceStore({
    snapshot: engine.snapshot,
    update: async (...args) => {
      entered.resolve()
      await release.promise
      return engine.update(...args)
    },
  }, () => identity)
  const baseline = await store.get(PROFILE, FIRST)
  const pending = store.set(PROFILE, { ...baseline, model: 'queued.safetensors' }, { storeId: FIRST, baseline })
  await entered.promise
  identity = { storeId: SECOND }
  release.resolve()
  await rejects(() => pending, 'workspace changed')
  assert((await store.get(PROFILE, SECOND)).model === baseline.model)
}))

test('image configuration and prompting query caches are separated by workspace', () => {
  assert(JSON.stringify(imageInferenceQuery(PROFILE, FIRST).queryKey) !== JSON.stringify(imageInferenceQuery(PROFILE, SECOND).queryKey))
  assert(JSON.stringify(imagePromptingQuery(FIRST).queryKey) !== JSON.stringify(imagePromptingQuery(SECOND).queryKey))
  assert(!imageInferenceQuery(PROFILE).enabled && !imagePromptingQuery().enabled)
})
