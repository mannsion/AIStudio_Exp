import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { join } from 'node:path'
import { imageSession } from '../../src/plugins/image-edit/make/server/agent/tools.ts'
import { leaderboard, nextTrial, ranked, treeKey, trialLabel } from '../../src/plugins/image-edit/make/server/agent/lora-search.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createScratchJobs } from '../../src/plugins/image-edit/make/server/session-jobs.ts'
import { sessionInference } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import type { LoraStep } from '../../src/lib/image-inference/loras.ts'
import type { LoraTrial } from '../../src/plugins/image-edit/make/contracts/types.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { startFakeConductor } from '../support/fake-conductor.ts'

/**
 * The LoRA search (lora-search.ts): the order it tries combinations in (no LoRAs, each alone, sweeps, pairs, refinements,
 * each once), and a whole search run through the real scratch jobs against a fake ComfyUI whose pictures depend only on the
 * LoRAs that take effect, rated by a stand-in judge: a LoRA that does nothing is found out and left out, the leaderboard
 * leads with the best pair, and the winner becomes the session's LoRAs.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const SEARCH = TEST_POLICIES.images.loraSearch
const base = (name: string, strength: number): LoraStep[] => [{ kind: 'base', name, strength }]
const trial = (loras: LoraStep[], mean: number | null, extra: Partial<LoraTrial> = {}): LoraTrial =>
  ({ key: treeKey(loras), label: trialLabel(loras), loras, images: [], scores: mean === null ? [] : [mean], mean, ...extra })

test('the search tries no LoRAs first, then each alone, the best at other strengths, pairs of them, then refinements, each once', () => {
  const candidates = ['a', 'b', 'c']
  const search = { ...SEARCH, finalists: 2, sweep: [0.5], shares: [0.5, 0.7] }
  assert(JSON.stringify(nextTrial({ candidates, trials: [] }, search)) === '[]', 'no LoRAs first')
  const trials = [trial([], 4)]
  assert(JSON.stringify(nextTrial({ candidates, trials }, search)) === JSON.stringify(base('a', search.strength)), 'then each alone')
  trials.push(trial(base('a', search.strength), 6), trial(base('b', search.strength), 7), trial(base('c', search.strength), null, { inert: true }))
  // c did nothing: never tried again; the two best (b, a) are swept, then paired
  assert(JSON.stringify(nextTrial({ candidates, trials }, search)) === JSON.stringify(base('b', 0.5)), 'the best one swept first')
  trials.push(trial(base('b', 0.5), 5), trial(base('a', 0.5), 5))
  const pair = nextTrial({ candidates, trials }, search)!
  assert(pair.length === 1 && pair[0].kind === 'group' && pair[0].members.map((member) => member.name).join() === 'b,a' && pair[0].strength === 0.96, JSON.stringify(pair))
  trials.push(trial(pair, 8))
  // refinements around the leader: a stronger and a weaker pair, its other shares, never c
  const refinement = nextTrial({ candidates, trials }, search)!
  assert(refinement[0].kind === 'group' && refinement[0].strength === 1.1, JSON.stringify(refinement))
  let guard = 0
  for (let next = refinement; next; next = nextTrial({ candidates, trials }, search)!) {
    assert(!JSON.stringify(next).includes('"c"'), 'a LoRA that did nothing never comes back')
    trials.push(trial(next, 3))
    if (++guard > 200) throw new Error('the search never runs out')
  }
  assert(new Set(trials.map((item) => item.key)).size === trials.length, 'every combination once')
  assert(ranked(trials)[0].key === treeKey(pair) && leaderboard({ trials }).at(-1)!.startsWith('Left out: c 0.8'), leaderboard({ trials }).join(' | '))
})

/** The grey of a picture by the LoRAs that took effect in it: far apart for different LoRAs, the same for the same ones (whatever the seed). */
const GREY: Record<string, number> = { '': 50, ink: 100, neon: 150, 'ink+neon': 200 }

/** A PNG the store takes (signature first, IEND last): flat grey from the LoRAs, and `text` in a chunk for the stand-in judge. */
function pngWith(loras: string, text: string): Uint8Array {
  const png = encodePng({ width: 8, height: 8, channels: 3, data: new Uint8Array(8 * 8 * 3).fill(GREY[loras] ?? 250) })
  const data = new TextEncoder().encode(`lora=${text}`)
  const chunk = new Uint8Array(12 + data.length)
  new DataView(chunk.buffer).setUint32(0, data.length)
  chunk.set(new TextEncoder().encode('tEXt'), 4)
  chunk.set(data, 8)
  const iend = png.length - 12
  return new Uint8Array([...png.slice(0, iend), ...chunk, ...png.slice(iend)])
}

const option = (name: string, extra: Partial<ImageModelOption> = {}): ImageModelOption =>
  ({ id: `rec-${name}`, name, title: name.split('/').pop()!.replace('.safetensors', ''), family: 'illustrious', familyLabel: 'Illustrious', lineage: ['illustrious', 'sdxl'], triggerWords: [], tags: [], nsfw: false, ...extra })

const CATALOG: ImageModelCatalog = {
  engine: 'sdxl', models: [option('sdxl/nova.safetensors')],
  loras: [option('sdxl/ink.safetensors', { tags: ['ink'] }), option('sdxl/neon.safetensors', { tags: ['neon'] }), option('sdxl/dud.safetensors')],
  vaes: [], standardVae: null, defaultModel: 'sdxl/nova.safetensors', standardModel: null, error: null, blocked: [],
}

/** The judge's score for a picture: from the LoRAs that took effect in it (ink and neon together do the goal best). */
const SCORES: Record<string, number> = { '': 4, ink: 6, neon: 5, 'ink+neon': 8 }

test('a LoRA search finds the best pair, leaves out a LoRA that does nothing, and gives the session the winner', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-lora-search-test-'))
  // the fake ComfyUI's picture: the seed and the LoRAs that take effect (dud's weights do not fit, so it changes nothing)
  const conductor = startFakeConductor({
    outputFor: (graph) => {
      const nodes = Object.values(graph as Record<string, { class_type: string; inputs: Record<string, unknown> }>)
      const loras = nodes.filter((node) => node.class_type.startsWith('LoraLoader')).map((node) => String(node.inputs.lora_name).split('/').pop()!.replace('.safetensors', '')).filter((name) => name !== 'dud').sort()
      const seed = nodes.find((node) => node.class_type === 'KSampler')?.inputs.seed
      return pngWith(loras.join('+'), `${loras.join('+')}|${seed}`)
    },
  })
  try {
    const images = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
    const session = await images.create({ name: 'Neon streets', engine: 'sdxl' })
    await images.setScopeConfig({ kind: 'session', id: session.id }, { size: { width: 1024, height: 1024 } })
    // the session hands the agent the LoRA choice (/config "Its choice"): what a LoRA search needs
    const resolve = async (config: ImageInferenceConfig) => resolveImageInference({ ...config, agent: { ...config.agent, loraPolicy: 'free' } }, () => CATALOG, testDocs.prompting)
    const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
    let seed = 1
    const scratchJobs = createScratchJobs({
      store: images, inference: async () => { throw new Error('the search passes its own') }, policies: async () => TEST_POLICIES,
      workspaceId: () => 'w-test', loadWorkflow: (name) => loadWorkflow(name, directory), seed: () => ++seed,
    })
    const activity: AgentActivity[] = []
    const judged: string[] = []
    const services = {
      plugins: { owner: 'image-edit', own: () => ({ make: { images, scratchJobs } }) },
      imageCatalog: async () => CATALOG, resolveImageInference: resolve,
    }
    const inference = await sessionInference(images, session.id, testDocs, { catalog: async () => CATALOG, resolve })
    const context = {
      sessionId: 'image-scratchpad:s', ownerId: session.id, messageId: crypto.randomUUID(), request: 'Find the best LoRAs for neon streets', model: 'test / vision',
      catalog: testDocs.catalog, policies: TEST_POLICIES, signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0,
      unfinished: new Set(), tools: new Map(), toolsets: ['image-session'],
      // the stand-in judge reads which LoRAs took effect from the picture itself
      ask: async (input: { images?: { data: string }[] }) => {
        const text = new TextDecoder().decode(Uint8Array.from(atob(input.images![0].data), (c) => c.charCodeAt(0)))
        const tag = /lora=([^|]*)\|/.exec(text)?.[1] ?? ''
        judged.push(tag)
        return JSON.stringify({ score: SCORES[tag] ?? 5, verdict: 'Judged.', strengths: [], problems: [], fixes: [] })
      },
      record: (item: Omit<AgentActivity, 'id' | 'at'>) => { const id = crypto.randomUUID(); activity.push({ ...item, id, at: Date.now() }); return id },
      update: (id: string, patch: Partial<AgentActivity>) => { Object.assign(activity.find((item) => item.id === id)!, patch) },
      profileId: 'image-scratchpad', subject: { kind: 'image-session', id: session.id }, services,
      imageInference: inference, images: true, docs: testDocs,
    } as unknown as ToolsetContext
    imageSession.register!(context)
    let call = 0
    const tool = (data: Record<string, unknown>) => { const found = context.tools.get('try_loras')!; return found.run({ data: v.parse(found.input, data), toolCallId: `call-${++call}` }).then((result) => result.output as Record<string, JsonValue>) }

    const first = await tool({ goal: 'a neon-lit street at night', prompt: '1girl, neon street, night, rain', count: 9 })
    assert(String(first.started).includes('3 LoRAs') && (first.tried as Record<string, JsonValue>).loras === 'no LoRAs' && (first.tried as Record<string, JsonValue>).mean === 4, JSON.stringify(first))
    let last = first
    for (let index = 0; index < 20 && !last.done; index++) last = await tool({})
    assert(last.done === 'reached its count' && last.tried && typeof last.winner === 'string', JSON.stringify(last))
    const board = last.leaderboard as string[]
    assert(board[0].startsWith('1. ink + neon (50/50)') && board[0].includes('8/10'), board.join(' | '))
    assert(board.at(-1)!.startsWith('Left out: dud 0.8: does nothing on this engine'), board.join(' | '))
    assert(String(last.setup).startsWith('The session now uses ink + neon (50/50)'), String(last.setup))
    // the winner is the session's LoRA tree now; the task is the session's last task
    const after = await images.get(session.id)
    const tree = after!.config?.loras ?? []
    assert(tree.length === 1 && tree[0].kind === 'group' && tree[0].members.map((member) => member.name).join() === 'sdxl/ink.safetensors,sdxl/neon.safetensors', JSON.stringify(tree))
    assert(after!.task == null && after!.lastTask?.kind === 'loras' && after!.lastTask.done === 9, JSON.stringify(after!.lastTask).slice(0, 200))
    // every image of a combination was made from the same prompt and the same seeds
    const made = (await images.catalog(session.id)).filter((entry) => entry.status === 'complete')
    assert(made.length === 18 && judged.length === 18, `${made.length} images, ${judged.length} judged`)
    const metas = await Promise.all(made.map((entry) => images.metadata(session.id, entry.id)))
    assert(new Set(metas.map((meta) => meta!.prompt.split(',').slice(-4).join(','))).size === 1, 'one prompt')
    assert(new Set(metas.map((meta) => meta!.parameters.seed)).size === 2, 'two seeds for all of them')
  } finally {
    conductor.close()
    await rm(root, { recursive: true, force: true })
  }
})
