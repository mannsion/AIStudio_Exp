import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { imageSession, layoutRefusal } from '../../src/plugins/image-edit/make/server/agent/tools.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import { sessionInference } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import type { EngineLayout } from '../../src/lib/engines/types.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'

/**
 * The image agent's layout boxes: they reach the job as given, and an engine without layout (or whose edits take none) refuses them.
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

const LAYOUT = [
  { noun: 'person', box: [100, 200, 900, 500], desc: 'a tall woman in a red coat' },
  { noun: 'lamp', box: [300, 600, 700, 800], desc: 'a brass street lamp' },
]

/** `layout`: the engine's layout for the session's engine and its edit engine (the real SDXL engine declares none). */
async function fixture(layout?: EngineLayout) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-make-layout-test-'))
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
    // left out when the engine is overridden below: the setup then never re-resolves over the override
    ...(layout ? {} : { resolveImageInference: async (config: ImageInferenceConfig) => resolveImageInference(config, catalogs, testDocs.prompting) }),
  }
  const resolved = await sessionInference(images, session.id, testDocs, {
    catalog: async () => CATALOG,
    resolve: async (config) => resolveImageInference(config, catalogs, testDocs.prompting),
  })
  const inference = layout
    ? { ...resolved, definition: { ...resolved.definition, layout }, edit: { ...resolved.edit, definition: { ...resolved.edit.definition, layout, editing: { mode: 'instruction' } } } }
    : resolved
  const context = {
    sessionId: 'image-scratchpad:s', ownerId: session.id, messageId: crypto.randomUUID(), request: 'edit it: a lamp on the right', model: 'test / vision',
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
  return { started, tool, close: () => rm(root, { recursive: true, force: true }) }
}

test('a layout reaches the generate job as the agent wrote it', async () => {
  const f = await fixture({ format: 'flux3', edits: false, maxBoxes: 8 })
  try {
    const made = await f.tool('generate', { prompt: '{{0}} stands beside {{1}}', layout: LAYOUT, knowledge: false })
    assert(made.ok !== false, JSON.stringify(made))
    const input = f.started.at(-1)!
    assert(input.kind === 'generate', 'a generate job was queued')
    const layout = input.layout as { noun: string; box: number[]; desc: string }[]
    assert(layout.length === 2 && layout[0].noun === 'person' && layout[1].box.join() === '300,600,700,800' && layout[1].desc === 'a brass street lamp', JSON.stringify(layout))
  } finally { await f.close() }
})

test('a layout with more boxes than the engine takes is refused', async () => {
  const f = await fixture({ format: 'flux3', edits: false, maxBoxes: 1 })
  try {
    const refused = await f.tool('generate', { prompt: '{{0}} and {{1}}', layout: LAYOUT, knowledge: false })
    assert(refused.ok === false && f.started.length === 0, JSON.stringify(refused))
  } finally { await f.close() }
})

test('a layout on an engine without layout is refused in one sentence', async () => {
  const f = await fixture()
  try {
    const refused = await f.tool('generate', { prompt: '{{0}} stands beside {{1}}', layout: LAYOUT, knowledge: false })
    assert(refused.ok === false && typeof refused.error === 'string' && refused.error.includes('takes no layout boxes'), JSON.stringify(refused))
    assert(f.started.length === 0, 'nothing is queued')
  } finally { await f.close() }
})

test('an edit layout on an engine whose layout takes no edits is refused', async () => {
  const f = await fixture({ format: 'flux3', edits: false, maxBoxes: 8 })
  try {
    const refused = await f.tool('edit', { instruction: '{{0}} stands on the left', layout: LAYOUT.slice(0, 1), image: crypto.randomUUID() })
    assert(refused.ok === false && typeof refused.error === 'string' && refused.error.includes('edits take no layout boxes'), JSON.stringify(refused))
    assert(f.started.length === 0, 'nothing is queued')
  } finally { await f.close() }
})

test('layoutRefusal: no layout, no edit rows, and a layout that fits', () => {
  const elements = LAYOUT.map((item) => ({ ...item, box: item.box as [number, number, number, number] }))
  assert(layoutRefusal(undefined, 'Engine', elements, '{{0}}', false)?.includes('takes no layout boxes'))
  assert(layoutRefusal({ format: 'flux3', edits: false, maxBoxes: 8 }, 'Engine', elements, '{{0}}', true)?.includes('edits take no layout boxes'))
  assert(layoutRefusal({ format: 'flux3', edits: true, maxBoxes: 8 }, 'Engine', elements, '{{0}} and {{1}}', true) === null)
})
