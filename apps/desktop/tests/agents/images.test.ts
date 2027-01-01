import { test } from 'bun:test'
import { Buffer } from 'node:buffer'
import { createPluginBackends, type PluginBackend } from '../../src/server/plugins/backend.ts'
import type { PluginManifest } from '../../src/lib/plugins/contracts.ts'
import { imageLibraryServerCapability } from '../../src/lib/plugins/capabilities/image-library.ts'
import { createMakeBackend } from '../../src/plugins/image-edit/make/server/module.ts'
import { TEST_POLICIES } from '../support/settings.ts'
import type { MakeBackend } from '../../src/plugins/image-edit/make/server/context.ts'
import type { ScratchImageMetadata } from '../../src/plugins/image-edit/make/contracts/types.ts'

/** Attached pictures reach models that take images: the plugin's attachment adapter exposes a picture, and
 * the plugin backend dispatcher forwards it (or null when the adapter has none, or the image cannot be read). */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const manifest: PluginManifest = {
  id: 'fixture', contractVersion: 1, version: 1, label: 'Fixture', description: '', colors: { light: '#000', dark: '#fff' },
  sectionId: 'fixture', basePath: '/fixture', workspace: 'optional',
  agents: [{ id: 'fixture', subject: 'fixture-subject', document: 'fixture.json' }],
  requirements: { services: [], modelGroups: [], proxyAgents: [] },
  capabilities: { provides: [{ id: 'fixture-cap', version: 1 }], requires: [] },
  api: { modules: [], paths: [] },
}

function backendWith(image: PluginBackend['attachments'][string]['image']): PluginBackend {
  return {
    id: 'fixture', context: {}, subjects: [],
    capabilities: [{ id: 'fixture-cap', version: 1, value: null }],
    attachments: { 'fixture-kind': { capability: { id: 'fixture-cap', version: 1 }, describe: async () => 'a fixture attachment', image } },
  }
}

test('a plugin backend forwards its attachment adapter\'s picture', async () => {
  const bindings = createPluginBackends([manifest], [backendWith(async () => ({ data: 'YWJj', mimeType: 'image/png' }))])
  const image = await bindings.attachmentImage('fixture', { kind: 'fixture-kind' }, TEST_POLICIES)
  assert(image?.data === 'YWJj' && image.mimeType === 'image/png')
})

test('an attachment adapter with no image() yields no picture, never an error', async () => {
  const bindings = createPluginBackends([manifest], [backendWith(undefined)])
  const image = await bindings.attachmentImage('fixture', { kind: 'fixture-kind' }, TEST_POLICIES)
  assert(image === null)
})

test('an unknown attachment kind yields no picture', async () => {
  const bindings = createPluginBackends([manifest], [backendWith(async () => ({ data: 'x', mimeType: 'image/png' }))])
  const image = await bindings.attachmentImage('fixture', { kind: 'other-kind' }, TEST_POLICIES)
  assert(image === null)
})

function fakeImages(meta: ScratchImageMetadata | null, bytes: Uint8Array | null) {
  return {
    metadata: async () => meta,
    readImage: async () => bytes,
  } as unknown as MakeBackend['images']
}

const SESSION_ID = '0196c1d0-0000-7000-8000-000000000001'
const IMAGE_ID = '0196c1d0-0000-7000-8000-000000000002'

const baseMeta: ScratchImageMetadata = {
  schemaVersion: 1, kind: 'scratch-image', id: IMAGE_ID, sessionId: SESSION_ID,
  status: 'complete', workflow: 'generate', prompt: 'a cat', parameters: {},
  label: 'A cat', tags: [], sourceImageId: null, origin: { by: 'user' },
  session: { name: 'Session' }, image: { file: 'image.png', type: 'image/png', width: 512, height: 512, bytes: 3, sha256: 'x' },
  createdAt: 0,
} as unknown as ScratchImageMetadata

test('the scratch-image attachment adapter reads the real bytes and media type', async () => {
  const backend = await createMakeBackend(
    { images: fakeImages(baseMeta, new Uint8Array([1, 2, 3])), scratchJobs: { cancel: async () => {}, start: async () => { throw new Error('unused') }, get: async () => null, list: () => [] } as unknown as MakeBackend['scratchJobs'] },
    undefined,
  )
  const adapter = backend.attachments['scratch-image']
  const image = await adapter.image!({ kind: 'scratch-image', sessionId: SESSION_ID, imageId: IMAGE_ID }, TEST_POLICIES)
  assert(image !== null)
  assert(image.mimeType === 'image/png', `expected image/png, got ${image.mimeType}`)
  assert(image.data === Buffer.from([1, 2, 3]).toString('base64'))
})

test('the scratch-image attachment adapter yields no picture for an unfinished or missing image', async () => {
  const backend = await createMakeBackend(
    { images: fakeImages({ ...baseMeta, status: 'running', image: null } as unknown as ScratchImageMetadata, null), scratchJobs: { cancel: async () => {}, start: async () => { throw new Error('unused') }, get: async () => null, list: () => [] } as unknown as MakeBackend['scratchJobs'] },
    undefined,
  )
  const adapter = backend.attachments['scratch-image']
  const image = await adapter.image!({ kind: 'scratch-image', sessionId: SESSION_ID, imageId: IMAGE_ID }, TEST_POLICIES)
  assert(image === null)
})
