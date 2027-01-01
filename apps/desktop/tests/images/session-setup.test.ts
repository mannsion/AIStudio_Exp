import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { engineInference, sessionInference, sessionSize } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import { createScratchJobs, type ScratchJobDeps } from '../../src/plugins/image-edit/make/server/session-jobs.ts'
import { startFakeConductor } from '../support/fake-conductor.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'

/**
 * A session's image setup on the server (session-setup.ts): an empty model is the engine's default (else its first installed
 * one), no installed model on an engine that needs one is refused, its size is the one its scopes give, the same session
 * resolves on another engine, and a run the setup refuses is never recorded. (No workspace is open here, so the
 * workspace's picture levels are empty.)
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match?: string) {
  try { await operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

async function tempDir(run: (root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-session-setup-test-'))
  try { await run(root) } finally { await rm(root, { recursive: true, force: true }) }
}

const option = (name: string, family: string, lineage: string[]): ImageModelOption =>
  ({ id: `rec-${name}`, name, title: name.split('/').pop()!, family, familyLabel: family, lineage, triggerWords: [], nsfw: false })

function catalogOf(engine: string, models: ImageModelOption[], defaultModel: string | null): ImageModelCatalog {
  return { engine, models, loras: [], vaes: [], standardVae: null, defaultModel, standardModel: null, error: null, blocked: [] }
}

const NOVA = option('sdxl/nova.safetensors', 'illustrious', ['illustrious', 'sdxl'])
const PONY = option('sdxl/pony.safetensors', 'pony', ['pony', 'sdxl'])
const QWEN = option('qwen/qwen-image.safetensors', 'qwen-image', ['qwen-image'])

/** The setup dependencies of a session test: the catalogs of the engines given, and the resolver over them. */
function deps(catalogs: Record<string, ImageModelCatalog>) {
  const lookup = (engine: string) => { assert(catalogs[engine], engine); return catalogs[engine]! }
  return {
    catalog: async (engine: string) => lookup(engine),
    resolve: async (config: ImageInferenceConfig) => resolveImageInference(config, lookup, testDocs.prompting),
  }
}

test('an empty model resolves to the catalog\'s default model, else the first installed one', () => tempDir(async (root) => {
  const store = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const session = await store.create({ name: 'Default model', engine: 'sdxl' })
  const withDefault = await sessionInference(store, session.id, testDocs, deps({ sdxl: catalogOf('sdxl', [PONY, NOVA], 'sdxl/nova.safetensors') }))
  assert(withDefault.engine === 'sdxl' && withDefault.model.name === 'sdxl/nova.safetensors' && withDefault.invalid === undefined, JSON.stringify(withDefault.model))
  const first = await sessionInference(store, session.id, testDocs, deps({ sdxl: catalogOf('sdxl', [PONY, NOVA], null) }))
  assert(first.model.name === 'sdxl/pony.safetensors', JSON.stringify(first.model))
  await store.setScopeConfig({ kind: 'session', id: session.id }, { engine: 'sdxl', model: 'sdxl/nova.safetensors' })
  const own = await sessionInference(store, session.id, testDocs, deps({ sdxl: catalogOf('sdxl', [PONY, NOVA], 'sdxl/pony.safetensors') }))
  assert(own.model.name === 'sdxl/nova.safetensors', 'the session\'s own model wins')
}))

test('no installed model on an engine that needs one is an invalid inference', () => tempDir(async (root) => {
  const store = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const session = await store.create({ name: 'None installed', engine: 'sdxl' })
  const active = await sessionInference(store, session.id, testDocs, deps({ sdxl: catalogOf('sdxl', [], null) }))
  assert(active.invalid?.[0]?.reason === `No ${active.definition.short} model is installed: download one in Models.`, JSON.stringify(active.invalid))
  assert(active.edit.invalid?.length, 'an edit that runs the generation setup is refused the same way')
}))

test('a session\'s size is its own, else its folder\'s, else Auto', () => tempDir(async (root) => {
  const store = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const folder = await store.createFolder({ name: 'Wide', config: { size: { width: 832, height: 1216 } } })
  const inherits = await store.create({ name: 'Inherits', engine: 'sdxl', folder: folder.id })
  const own = await store.create({ name: 'Own', engine: 'sdxl', folder: folder.id })
  await store.setScopeConfig({ kind: 'session', id: own.id }, { size: { width: 1344, height: 896 } })
  const auto = await store.create({ name: 'Auto', engine: 'qwen-image' })
  assert(JSON.stringify(await sessionSize(store, inherits.id)) === JSON.stringify({ width: 832, height: 1216 }), 'the folder size reaches a session in it')
  assert(JSON.stringify(await sessionSize(store, own.id)) === JSON.stringify({ width: 1344, height: 896 }), 'the session\'s own size wins')
  assert(await sessionSize(store, auto.id) === null, 'no level sets a size: Auto')
}))

test('engineInference resolves the same session on another engine without saving it', () => tempDir(async (root) => {
  const store = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const folder = await store.createFolder({ name: 'Wide', config: { size: { width: 832, height: 1216 } } })
  const session = await store.create({ name: 'Two engines', engine: 'sdxl', folder: folder.id })
  await store.setScopeConfig({ kind: 'session', id: session.id }, { engine: 'sdxl', model: 'sdxl/nova.safetensors', steps: 12 })
  const both = deps({ sdxl: catalogOf('sdxl', [NOVA], 'sdxl/nova.safetensors'), 'qwen-image': catalogOf('qwen-image', [QWEN], 'qwen/qwen-image.safetensors') })
  const own = await sessionInference(store, session.id, testDocs, both)
  assert(own.engine === 'sdxl' && own.model.name === 'sdxl/nova.safetensors')
  const other = await engineInference(store, session.id, 'qwen-image', testDocs, both)
  assert(other.engine === 'qwen-image' && other.model.name === 'qwen/qwen-image.safetensors', JSON.stringify(other.model))
  assert((await store.get(session.id))?.config?.engine === 'sdxl', 'nothing is saved')
}))

test('a generation the session\'s setup refuses is not started, and nothing is recorded for it', () => tempDir(async (root) => {
  const files = createDiskFileStore(join(root, 'store'))
  const store = createImageSessionStore(files, () => {}, testWorkspaceConfiguration)
  const session = await store.create({ name: 'Refused', engine: 'sdxl' })
  const setupDeps = deps({ sdxl: catalogOf('sdxl', [], null) })
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  const conductor = startFakeConductor({ output: new Uint8Array() })
  try {
    const jobs = createScratchJobs({
      store, policies: async () => TEST_POLICIES, workspaceId: () => 'w-test',
      loadWorkflow: (name) => loadWorkflow(name, directory), seed: () => 1,
      inference: (sessionId) => sessionInference(store, sessionId, testDocs, setupDeps),
    } as unknown as ScratchJobDeps)
    await rejects(() => jobs.start({
      kind: 'generate', sessionId: session.id, prompt: 'an elf ranger', label: 'Refused', tags: [],
      origin: { by: 'agent', request: 'an elf ranger', messageId: null, model: null },
    }), 'model is installed')
    assert((await store.catalog(session.id)).length === 0, 'the refused image was never recorded')
  } finally { conductor.close() }
}))
