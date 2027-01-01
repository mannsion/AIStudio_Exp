import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { QWEN_ENGINE } from '../support/agent-docs.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createDiskFileStore, type FileStore } from '../../src/server/storage/file-store.ts'
import type { WorkspaceConfiguration } from '../../src/server/policies/configuration.ts'
import type { AgentMessage } from '../../src/lib/agents/types.ts'
import type { ScratchImageMetadata } from '../../src/plugins/image-edit/make/contracts/types.ts'
import { TEST_WORKSPACE_CONFIGURATION } from '../support/settings.ts'
import { desktopBootstrap } from '../../src/lib/policies/bootstrap.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function equal(actual: unknown, expected: unknown, message: string) { assert(JSON.stringify(actual) === JSON.stringify(expected), message) }
async function rejects(operation: () => unknown | Promise<unknown>) { try { await operation() } catch { return }; throw new Error('Expected current input policy to reject the change') }
const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (character) => character.charCodeAt(0))
const long = 'Historic context, complete prompts and activity must remain available. '.repeat(3)
const dimensions = { width: 1344, height: 1024, steps: 60, seed: 42 }

function messages(): AgentMessage[] {
  return [0, 1].map((index) => ({
    id: crypto.randomUUID(), role: index ? 'assistant' : 'user', content: long, createdAt: index + 1, status: 'done',
    attachments: [0, 1].map(() => ({ kind: 'scratch-image', sessionId: crypto.randomUUID(), imageId: crypto.randomUUID() })),
    turn: { phase: 'complete', model: 'historic-provider/historic-model', startedAt: 1, finishedAt: 2, contextTokens: 100, reasoning: long,
      activity: [0, 1].map(() => ({ id: crypto.randomUUID(), kind: 'generate', label: long, status: 'done', detail: long, imageId: null, targetId: null, at: 1 })),
    },
  }))
}
function lowerLimits(current: WorkspaceConfiguration): WorkspaceConfiguration {
  const next = structuredClone(current)
  Object.assign(next.policies.validation, { nameChars: 8, labelChars: 8, descriptionChars: 16, longTextChars: 32, promptChars: 16, instructionChars: 16, summaryChars: 16, errorChars: 12, modelChars: 16, activityLabelChars: 8, tagChars: 4, tagCount: 1 })
  Object.assign(next.policies.agents, { attachments: 1, activityEntries: 1, reasoningSavedChars: 16 })
  Object.assign(next.policies.history, { messages: 1 })
  next.policies.images.dimensions = { min: 512, max: 512, multiple: 32 }
  next.policies.images.steps = { min: 1, max: 4 }
  next.creation.imageSession.settings = { steps: 4, seed: null }
  return next
}
async function fixture(run: (context: { files: FileStore; current(): WorkspaceConfiguration; replace(value: WorkspaceConfiguration): void; reads: { path: string; maxBytes: number }[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-history-policy-'))
  let config = structuredClone(TEST_WORKSPACE_CONFIGURATION)
  const reads: { path: string; maxBytes: number }[] = []
  const disk = createDiskFileStore(root)
  const files: FileStore = { ...disk, read: (path, maxBytes) => { reads.push({ path, maxBytes }); return disk.read(path, maxBytes) } }
  try { await run({ files, current: () => config, replace: (value) => { config = value }, reads }) } finally { await rm(root, { recursive: true, force: true }) }
}
function image(sessionId: string, sessionName: string, prompt = long): ScratchImageMetadata {
  return { schemaVersion: 1, kind: 'scratch-image', id: crypto.randomUUID(), session: { id: sessionId, name: sessionName }, status: 'running', operation: 'generate', label: 'A long historical image label', tags: ['archival-a', 'archival-b'], workflow: 'qwen-image-generate', prompt, parameters: dimensions, sourceImageId: null, replayOf: null, variationOf: null, origin: { by: 'agent', request: long, messageId: null, model: 'historical-model' }, image: null, error: null, createdAt: Date.now(), finishedAt: null }
}

test('lowered policies preserve image-session history, metadata and gallery while rejecting new over-limit input', () => fixture(async ({ files, current, replace, reads }) => {
  const store = createImageSessionStore(files, () => {}, async () => current())
  const session = await store.create({ name: 'An archival image session name', description: long, tags: ['archival-a', 'archival-b'], settings: { steps: dimensions.steps, seed: dimensions.seed }, engine: QWEN_ENGINE })
  const images = [image(session.id, session.name), image(session.id, session.name)]
  for (const entry of images) { await store.beginImage(entry); await store.completeImage(session.id, entry.id, PNG, dimensions) }
  const conversation = messages()
  await store.appendMessages(session.id, conversation)
  await store.setMemory(session.id, { summary: long, through: conversation[0].id, compactedAt: 3 })
  let before = (await store.get(session.id))!
  const metadata = await Promise.all(images.map((entry) => store.metadata(session.id, entry.id)))
  const gallery = await store.catalog(session.id)
  replace(lowerLimits(current()))
  equal(await store.get(session.id), before, 'lowered limits cannot reinterpret a saved session')
  assert((await store.list()).some((item) => item.id === session.id && item.imageCount === 2))
  await rejects(() => store.create({ name: 'A newly invalid session name', engine: QWEN_ENGINE }))
  await rejects(() => store.update({ sessionId: session.id, expectedRevision: before.revision, name: 'Another over-limit name' }))
  await rejects(() => store.beginImage({ ...image(session.id, 'Old', 'x'.repeat(33)), label: 'New', tags: [], origin: { by: 'user', action: 'variation' } }))
  before = await store.update({ sessionId: session.id, expectedRevision: before.revision, settings: { ...before.settings, steps: 4 } })
  assert(before.settings.steps === 4 && before.settings.seed === dimensions.seed, 'a session settings form keeps its other values while changing a valid leaf')
  await rejects(() => store.update({ sessionId: session.id, expectedRevision: before.revision, settings: { ...before.settings, steps: 5 } }))

  const storage = structuredClone(current())
  Object.assign(storage.policies.storage, { sessionBytes: 128, indexBytes: 128, metadataBytes: 128, scratchImageBytes: PNG.byteLength - 1 })
  replace(storage)
  reads.length = 0
  equal(await store.get(session.id), before, 'existing session reads use independent admission bounds')
  equal(await store.catalog(session.id), gallery, 'the old gallery index stays readable')
  equal(await Promise.all(images.map((entry) => store.metadata(session.id, entry.id))), metadata, 'historical metadata stays intact')
  assert((await store.images(session.id)).total === 2 && (await store.images(null)).total === 2)
  await files.remove(`scratch/images/${session.id}/index.json`)
  assert((await store.images(session.id)).total === 2, 'a lost derived index cannot hide historical images under a lower cache write cap')
  equal(await store.readImage(session.id, images[0].id), PNG, 'old scratch images remain readable')
  const updated = await store.update({ sessionId: session.id, expectedRevision: before.revision, description: 'Kept.' })
  assert(updated.description === 'Kept.' && updated.name === before.name)
  for (const field of ['settings', 'tags', 'messages', 'memory', 'currentImageId'] as const) equal(updated[field], before[field], `session ${field} stays intact on an unrelated edit`)
  assert((await store.list()).find((item) => item.id === session.id)?.imageCount === 2)
  for (const file of ['session.json', 'index.json', 'metadata.json']) assert(reads.some((read) => read.path.endsWith(file) && read.maxBytes > 128), `${file} is bounded independently of mutable write limits`)
  assert(reads.every((read) => read.maxBytes === (read.path.endsWith('.png') ? desktopBootstrap.storage.binaryReadBytes : desktopBootstrap.storage.documentReadBytes)), 'session history reads retain the independent bootstrap admission ceilings')
}))
