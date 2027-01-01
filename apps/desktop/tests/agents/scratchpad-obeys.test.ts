import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { imageSession } from '../../src/plugins/image-edit/make/server/agent/tools.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import { sessionInference } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'

/**
 * The image agent does what the request says: generate takes no size (the image gets the session's), and edit runs only
 * when the request asks to edit ("edit it"), not for a change worded any other way or for "don't edit it".
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const option = (name: string): ImageModelOption =>
  ({ id: `rec-${name}`, name, title: name.split('/').pop()!.replace('.safetensors', ''), family: 'illustrious', familyLabel: 'Illustrious', lineage: ['illustrious', 'sdxl'], triggerWords: [], tags: [], nsfw: false })

const CATALOG: ImageModelCatalog = {
  engine: 'sdxl', models: [option('sdxl/nova.safetensors')], loras: [], vaes: [], standardVae: null,
  defaultModel: 'sdxl/nova.safetensors', standardModel: null, error: null, blocked: [],
}

const REFUSAL = 'Not an edit: the user did not ask to edit, so this is a new image. Call generate with the whole prompt and the change in it. Nothing was changed.'

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-obeys-test-'))
  const images = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  const session = await images.create({ name: 'Lighthouse', engine: 'sdxl' })
  await images.setScopeConfig({ kind: 'session', id: session.id }, { size: { width: 1024, height: 768 } })
  const started: Record<string, unknown>[] = []
  const activity: AgentActivity[] = []
  const catalogs = () => CATALOG
  const services = {
    plugins: { owner: 'image-edit', own: () => ({ make: { images, scratchJobs: {
      start: async (input: Record<string, unknown>) => {
        started.push(input)
        const outputId = crypto.randomUUID()
        return { job: { outputId }, finished: Promise.resolve({ phase: 'complete', outputId, error: null }) }
      },
      cancel: async () => {},
    } } }) },
    imageCatalog: async () => CATALOG,
    resolveImageInference: async (config: ImageInferenceConfig) => resolveImageInference(config, catalogs, testDocs.prompting),
  }
  const inference = await sessionInference(images, session.id, testDocs, {
    catalog: async () => CATALOG,
    resolve: async (config) => resolveImageInference(config, catalogs, testDocs.prompting),
  })
  const context = {
    sessionId: 'image-scratchpad:s', ownerId: session.id, messageId: crypto.randomUUID(), request: 'a lighthouse at dusk', model: 'test / vision',
    catalog: testDocs.catalog, policies: TEST_POLICIES, signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0,
    unfinished: new Set(), tools: new Map(), toolsets: ['image-session'], ask: async () => '{"score": 5}',
    record: (item: Omit<AgentActivity, 'id' | 'at'>) => { const id = crypto.randomUUID(); activity.push({ ...item, id, at: Date.now() }); return id },
    update: (id: string, patch: Partial<AgentActivity>) => { Object.assign(activity.find((item) => item.id === id)!, patch) },
    profileId: 'image-scratchpad', subject: { kind: 'image-session', id: session.id }, services,
    imageInference: inference, images: true, docs: testDocs,
  } as unknown as ToolsetContext
  imageSession.register!(context)
  let call = 0
  const tool = (name: string, data: Record<string, unknown>) => { const found = context.tools.get(name)!; return found.run({ data: v.parse(found.input, data), toolCallId: `call-${++call}` }).then((result) => result.output as Record<string, JsonValue>) }
  return { context, started, tool, close: () => rm(root, { recursive: true, force: true }) }
}

test('generate takes no width or height: the image gets the session size', async () => {
  const f = await fixture()
  try {
    const schema = f.context.tools.get('generate')!.input
    assert(!v.safeParse(schema, { prompt: 'a lighthouse', width: 512, height: 512 }).success, 'width and height are not inputs')
    f.context.request = 'a lighthouse, 1920x1080'
    await f.tool('generate', { prompt: 'a lighthouse at dusk', label: 'Lighthouse' })
    const input = f.started.at(-1)!
    assert(input.kind === 'generate' && input.width === undefined && input.height === undefined, `the session size decides: ${JSON.stringify(input.width)}x${JSON.stringify(input.height)}`)
  } finally { await f.close() }
})

test('edit runs only when the request asks to edit', async () => {
  const f = await fixture()
  try {
    const image = crypto.randomUUID()
    const edit = () => f.tool('edit', { instruction: 'make it darker', image })
    for (const request of ['make it darker', "don't edit it, make a new one"]) {
      f.context.request = request
      const before = f.started.length
      const refused = await edit()
      assert(refused.ok === false && refused.error === REFUSAL, `${request}: ${JSON.stringify(refused)}`)
      assert(f.started.length === before, `${request}: nothing is queued`)
    }
    f.context.request = 'edit it: darker'
    const ran = await edit()
    assert(ran.ok !== false && f.started.at(-1)?.kind === 'edit', JSON.stringify(ran))
  } finally { await f.close() }
})
