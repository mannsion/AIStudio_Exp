import { test } from 'bun:test'
import * as v from 'valibot'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { createModelScout, videoScoutLine, VIDEO_ROLES } from '../../src/server/model-scout/index.ts'
import { civitaiBaseModels, nativeFamilies, scoutFamilies, scoutPlace } from '../../src/server/model-scout/rules.ts'
import { checkpointNotes } from '../../src/server/model-scout/video.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'
import { weightroomConfiguration } from '../../src/lib/engines/weightroom.ts'

/**
 * The model scout on a video engine (MiniMax H3, Video › Scratch's host): the engine is its one line, searches are narrowed
 * to the engine's families and Civitai base model and to the LoRA role (or the model, control and embedding roles), the Hub
 * is searched without the image task, downloads refuse what the engine cannot load and note what a page says of the
 * checkpoint a file was made for. Fake Weightroom; not run by the author (the main session runs checks).
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const TOOLSET = 'video-scratch'
const SCOUT_TOOLS = ['search_store', 'catalog_search', 'survey_models', 'read_store_page', 'library_models', 'research_notes', 'note_model', 'download_model']

/** The shipped catalog with the control and embeddings declarations the video engine carries and a toolset that offers the scout. */
const catalog = {
  ...TEST_CATALOG,
  engines: TEST_CATALOG.engines.map((engine) => engine.id === 'minimax-h3' && engine.runtime === 'comfyui-video'
    ? { ...engine, control: { stage: 'minimax-h3-control', patch: 'minimax_h3_fun_control_2.0.safetensors', types: ['depth', 'pose'], version: '2.0' }, embeddings: { stage: 'minimax-h3-embeddings', names: ['grain'] } }
    : engine),
  toolsets: [...TEST_CATALOG.toolsets.filter((entry) => entry.id !== TOOLSET), { id: TOOLSET, label: 'Video scratch', description: 'test', subjects: [], tools: Object.fromEntries(SCOUT_TOOLS.map((name) => [name, true])) }],
} as unknown as typeof TEST_CATALOG

/** Weightroom's families for the video engine: H3 (with its Civitai and Hub aliases), its audio VAE child (no alias), Wan and SDXL. */
const FAMILIES = [
  { id: 'minimax-h3', label: 'MiniMax H3', modality: 'video', aliases: { civitaiBaseModel: ['MiniMax H3'], hfBaseModel: ['MiniMaxAI/MiniMax-H3'], hfTags: ['minimax-h3'] } },
  { id: 'minimax-h3-audio', label: 'MiniMax H3 audio', parent: 'minimax-h3', modality: 'audio', aliases: { pathHints: ['minimax_h3_audio'] } },
  { id: 'wan2.2', label: 'Wan 2.2', modality: 'video', aliases: { civitaiBaseModel: ['Wan Video 2.2 I2V-A14B'] } },
  { id: 'sdxl', label: 'SDXL', modality: 'image', aliases: { civitaiBaseModel: ['SDXL 1.0'] } },
  { id: 'minimax-music3', label: 'MiniMax Music 3', modality: 'audio', aliases: { civitaiBaseModel: ['MiniMax Music 3'] } },
  { id: 'minimax-music3-text', label: 'MiniMax Music 3 text encoder', parent: 'minimax-music3', modality: 'text', aliases: { pathHints: ['minimax_music3_text_encoder'] } },
]

type Call = Record<string, unknown>
type Spec = { name: string; kind: string; family: string | null; text?: string; nsfw?: boolean; size?: number }
const MODELS: Record<string, Spec> = {
  701: { name: 'Neon Rain', kind: 'lora', family: 'minimax-h3', text: 'Trained for FL2VA, first and last frame shots. Pruned checkpoint.' },
  702: { name: 'Wan Rain', kind: 'lora', family: 'wan2.2' },
  703: { name: 'H3 Ref2VA pruned', kind: 'checkpoint', family: 'minimax-h3', text: 'Ref2VA checkpoint, pruned.' },
  704: { name: 'Fun Control 2.0', kind: 'model-patch', family: 'minimax-h3' },
  705: { name: 'Grain Embedding', kind: 'embedding', family: 'minimax-h3' },
  706: { name: 'SDXL Rain', kind: 'lora', family: 'sdxl' },
  707: { name: 'H3 Audio VAE', kind: 'vae', family: 'minimax-h3-audio' },
  708: { name: 'Mystery', kind: 'lora', family: null },
  709: { name: 'Huge', kind: 'lora', family: 'minimax-h3', size: 50e9 },
  710: { name: 'Lo-fi Songs', kind: 'checkpoint', family: 'minimax-music3', text: 'A Music 3 finetune for lo-fi beats.' },
}

function fakeStore() {
  const calls = { search: [] as Call[], downloads: [] as Call[] }
  const hit = (id: string) => ({
    source: 'civitai', id, name: MODELS[id].name, kind: MODELS[id].kind, family: MODELS[id].family, baseModel: MODELS[id].family === 'minimax-h3' ? 'MiniMax H3' : 'Other',
    tags: ['video'], nsfw: false, stats: { downloads: 100, rating: 4.8, ratingCount: 10, at: '' },
  })
  const client = {
    taxonomy: async () => ({ kinds: [], families: FAMILIES, targets: [] }),
    installed: async () => ({ models: {}, versions: {} }),
    search: async (query: Call) => { calls.search.push(query); return { hits: Object.keys(MODELS).map(hit), next: null } },
    sourceModel: async (_source: string, id: string) => ({
      source: 'civitai', id, name: MODELS[id].name, kind: MODELS[id].kind, family: MODELS[id].family, tags: ['video'], nsfw: false, url: `https://civitai.com/models/${id}`,
      description: MODELS[id].text ?? '', stats: { downloads: 100, rating: 4.8, at: '' },
      versions: [{ id: `${id}0`, name: 'v1', baseModel: 'MiniMax H3', family: MODELS[id].family, kind: MODELS[id].kind, triggerWords: [], files: [{ path: 'a.safetensors', name: 'a.safetensors', size: MODELS[id].size ?? 200_000_000, sha256: null }], images: [] }],
    }),
    resolve: async ({ ref }: { ref: string }) => ({
      resolution: {}, installed: {}, classification: undefined,
      fits: [{ target: ref.startsWith('civitai:706') || ref.startsWith('civitai:702') ? 'comfyui/wan' : ref.startsWith('civitai:710') ? 'comfyui/minimax-music3' : 'comfyui/minimax-h3', level: 'native', reason: 'family match' }],
    }),
    download: async (body: Call) => { calls.downloads.push(body); return { id: 'job-1', state: 'running', progress: { stage: 'downloading', bytesDone: 1, bytesTotal: 2, speed: 1, eta: 1 }, modelIds: [] } },
    job: async () => ({ id: 'job-1', state: 'done', progress: { stage: 'done', bytesDone: 2, bytesTotal: 2, speed: 0, eta: null }, modelIds: ['rec-h3-neon', 'rec-song'] }),
    jobAction: async () => ({}),
    notes: async () => ({ items: [], total: 0, next: null }),
  }
  return { client, calls }
}

/** A host running a video engine (MiniMax H3) gives the scout: its toolset, the engine as the one line, its current H3 LoRAs as what is in use; the words are the shared scout doc's. */
const scout = createModelScout({
  toolset: TOOLSET,
  roles: VIDEO_ROLES,
  line: async (context) => videoScoutLine(context),
  active: () => ({ summary: 'MiniMax H3 · Quality · LoRAs: none', model: null, preset: null }),
  use: 'add_lora', doc: 'toolsets/model-scout',
})

/** The same host making songs too: MiniMax Music 3's checkpoints are its `music` role. */
const afterDownloads: (string | null)[] = []
const songScout = createModelScout({
  toolset: TOOLSET, roles: VIDEO_ROLES, music: 'minimax-music3',
  line: async (context) => videoScoutLine(context),
  active: () => ({ summary: 'MiniMax H3 · Quality · LoRAs: none; songs on MiniMax Music 3', model: null, preset: null }),
  use: 'add_lora', doc: 'toolsets/model-scout',
  afterDownload: (_context, _installed, role) => { afterDownloads.push(role) },
})

const SONG = { id: 'rec-song', name: 'music3/lofi_songs.safetensors', title: 'Lo-fi Songs · v1', family: 'minimax-music3', familyLabel: 'MiniMax Music 3', lineage: ['minimax-music3'], triggerWords: [], tags: [], nsfw: false }

function fixture(host = scout) {
  const store = fakeStore()
  const activity: AgentActivity[] = []
  const context = {
    sessionId: 'video:s', ownerId: 'scratch', messageId: crypto.randomUUID(), request: 'find a neon LoRA', model: 'test / text',
    catalog, policies: TEST_POLICIES, signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0,
    unfinished: new Set(), tools: new Map(), toolsets: [TOOLSET], ask: async () => '',
    record: (item: Omit<AgentActivity, 'id' | 'at'>) => { const id = crypto.randomUUID(); activity.push({ ...item, id, at: Date.now() }); return id },
    update: (id: string, patch: Partial<AgentActivity>) => { Object.assign(activity.find((item) => item.id === id)!, patch) },
    profileId: 'video', subject: { kind: 'video-scratch', id: 'scratch' }, images: false, docs: testDocs, imageInference: null,
    services: {
      modelStore: async () => store.client, allowNsfw: async () => false, refreshImageCatalogs: () => {},
      imageCatalog: async (engine: string) => ({ engine, models: engine === 'minimax-music3' ? [SONG] : [], loras: [], vaes: [], standardVae: null, defaultModel: null, standardModel: null, error: null, blocked: [] }),
    },
  } as unknown as ToolsetContext
  host.register(context)
  let call = 0
  const tool = (name: string, data: Record<string, unknown>) => { const found = context.tools.get(name)!; return found.run({ data: v.parse(found.input, data), toolCallId: `call-${++call}` }).then((result) => result.output as Record<string, JsonValue>) }
  return { context, store, activity, tool }
}

test('the video host: the engine is its one line, the scout declares its tools and its subagent', async () => {
  const f = fixture()
  const line = videoScoutLine(f.context)
  assert(line.line === null && line.lines.length === 0 && line.title === 'MiniMax H3' && line.engine.id === 'minimax-h3', JSON.stringify(line.title))
  for (const name of SCOUT_TOOLS) assert(f.context.tools.get(name)?.agent === 'scout', `${name} is the scout's`)
  const [subagent] = await scout.subagents(f.context)
  assert(subagent?.id === 'scout' && subagent.instructions.includes('MiniMax H3'), JSON.stringify(subagent))
  assert(f.context.tools.get('search_store')!.input !== undefined)
  let refused = false
  try { v.parse(f.context.tools.get('search_store')!.input, { role: 'vae' }) } catch { refused = true }
  assert(refused, 'a role the host does not offer is refused')
})

test('a video search is narrowed to the engine\'s families and Civitai base model, and to the role asked', async () => {
  const f = fixture()
  const loras = await f.tool('search_store', { role: 'lora', query: 'neon' })
  const query = f.store.calls.search[0]
  assert(JSON.stringify(query.family) === '["minimax-h3"]', `the audio VAE family has no alias and is not searched: ${JSON.stringify(query.family)}`)
  assert(JSON.stringify(query.baseModels) === '["MiniMax H3"]' && JSON.stringify(query.kind) === '["lora"]' && query.q === 'neon', JSON.stringify(query))
  const refs = (loras.hits as Record<string, JsonValue>[]).map((hit) => hit.ref)
  assert(JSON.stringify(refs) === '["civitai:701","civitai:708","civitai:709"]', `LoRAs of H3 (and one of unknown family); Wan, SDXL, checkpoints and patches are left out: ${JSON.stringify(refs)}`)
  assert((loras.hits as Record<string, JsonValue>[])[0].fit === 'native' && loras.line === 'MiniMax H3', JSON.stringify(loras.hits))

  await f.tool('search_store', { role: 'model' })
  assert(JSON.stringify([...f.store.calls.search[1].kind as string[]].sort()) === '["checkpoint","diffusion-model"]', JSON.stringify(f.store.calls.search[1].kind))
  const patches = await f.tool('search_store', { role: 'control' })
  assert(JSON.stringify(f.store.calls.search[2].kind) === '["model-patch"]' && (patches.hits as Record<string, JsonValue>[]).map((hit) => hit.ref).join() === 'civitai:704', JSON.stringify(patches))
  const embeddings = await f.tool('search_store', { role: 'embedding' })
  assert(JSON.stringify(f.store.calls.search[3].kind) === '["embedding"]' && (embeddings.hits as Record<string, JsonValue>[]).map((hit) => hit.ref).join() === 'civitai:705', JSON.stringify(embeddings))
  const link = f.activity.find((item) => item.kind === 'search')!.link
  assert(link?.includes('family=minimax-h3') && link.includes('kind=lora'), String(link))
})

test('rules on a video engine: roles and families, no lines', () => {
  const registry = engineRegistry(catalog)
  const engine = registry.video.find((item) => item.id === 'minimax-h3')!
  const ground = {
    engine: engine.id, roles: { model: registry.role(engine.id, 'model')!, lora: registry.role(engine.id, 'lora')!, control: registry.role(engine.id, 'control')!, embedding: registry.role(engine.id, 'embedding')! },
    aliased: true, prompting: testDocs.prompting, lines: [], line: null, families: FAMILIES,
  }
  assert(JSON.stringify(scoutFamilies(ground, 'lora')) === '["minimax-h3"]' && JSON.stringify(scoutFamilies(ground, 'control')) === '["minimax-h3"]')
  assert(JSON.stringify(nativeFamilies(ground, ['minimax-h3'], 'lora')) === '["minimax-h3"]' && JSON.stringify(civitaiBaseModels(ground, ['minimax-h3'])) === '["MiniMax H3"]')
  const lora = scoutPlace(ground, { kind: 'lora', family: 'minimax-h3' })
  assert(lora.role === 'lora' && lora.usable && lora.fit === 'native' && lora.line === null, JSON.stringify(lora))
  assert(!scoutPlace(ground, { kind: 'lora', family: 'wan2.2' }).usable && !scoutPlace(ground, { kind: 'lora', family: 'sdxl' }).usable)
  assert(scoutPlace(ground, { kind: 'model-patch', family: 'minimax-h3' }).role === 'control' && scoutPlace(ground, { kind: 'embedding', family: 'minimax-h3' }).role === 'embedding')
  assert(scoutPlace(ground, { kind: 'vae', family: 'minimax-h3-audio' }).role === null, 'a VAE is the engine\'s own support file, not something the scout fetches')
})

test('a video download refuses another family, a kind with no role and an oversize file, and notes the checkpoint a page names', async () => {
  const f = fixture()
  const wan = await f.tool('download_model', { ref: 'civitai:702' })
  assert(wan.ok === false && String(wan.error).includes('does not load'), JSON.stringify(wan))
  const sdxl = await f.tool('download_model', { ref: 'civitai:706' })
  assert(sdxl.ok === false, JSON.stringify(sdxl))
  const vae = await f.tool('download_model', { ref: 'civitai:707' })
  assert(vae.ok === false && String(vae.error).includes('control patch or embedding'), JSON.stringify(vae))
  const huge = await f.tool('download_model', { ref: 'civitai:709' })
  assert(huge.ok === false && String(huge.error).includes('download limit'), JSON.stringify(huge))
  assert(f.store.calls.downloads.length === 0, 'nothing was downloaded')

  const got = await f.tool('download_model', { ref: 'civitai:701' })
  assert(got.ok === true && f.store.calls.downloads.length === 1, JSON.stringify(got))
  const warnings = got.warnings as string[]
  assert(warnings.some((note) => note.includes('FL2VA')) && warnings.some((note) => note.includes('pruned')), JSON.stringify(warnings))
  const page = await f.tool('read_store_page', { ref: 'civitai:701' })
  assert((page.warnings as string[]).some((note) => note.includes('FL2VA')) && page.usable === true && page.role === 'lora', JSON.stringify(page).slice(0, 400))
})

test('checkpoint notes read a page\'s words: task, pruned or full, turbo, unknown family', () => {
  assert(checkpointNotes('lora', 'Made for Ref2VA', true).some((note) => note.includes('Ref2VA')))
  assert(checkpointNotes('lora', 'Works with FL2VA and Ref2VA', true).length === 0, 'both tasks named: nothing to warn about')
  assert(checkpointNotes('lora', 'full precision model', true).some((note) => note.includes('full checkpoint')))
  assert(checkpointNotes('lora', '8 step turbo LoRA', true).some((note) => note.includes('turbo')))
  assert(checkpointNotes('lora', 'plain', false).some((note) => note.includes('not confirmed')))
  assert(checkpointNotes('model', 'FL2VA checkpoint', true).some((note) => note.includes('frames task')))
  assert(checkpointNotes('control', 'FL2VA', true).length === 0)
})

test('Weightroom is configured with the video engine\'s roles, its control patch and its embeddings', () => {
  const rules = weightroomConfiguration(engineRegistry(catalog), { allowed: false }).rules!
  const has = (kind: string, family: string) => rules.some((rule) => rule.kinds.includes(kind) && rule.families.some((item) => ('within' in item ? item.within : item.is) === family))
  assert(has('lora', 'minimax-h3') && has('diffusion-model', 'minimax-h3') && has('text-encoder', 'qwen3-vl-32b') && has('vae', 'minimax-h3') && has('vae', 'minimax-h3-audio'), JSON.stringify(rules))
  assert(has('model-patch', 'minimax-h3') && has('embedding', 'minimax-h3'), JSON.stringify(rules))
})

test('a host that makes songs: the music role searches, places and installs MiniMax Music 3 checkpoints for the music engine', async () => {
  const f = fixture(songScout)
  const songs = await f.tool('search_store', { role: 'music', query: 'lofi' })
  const query = f.store.calls.search[0]
  assert(JSON.stringify(query.family) === '["minimax-music3"]' && JSON.stringify(query.baseModels) === '["MiniMax Music 3"]', `the text encoder family has no alias and is not searched: ${JSON.stringify(query)}`)
  assert(JSON.stringify([...query.kind as string[]].sort()) === '["checkpoint","diffusion-model"]', JSON.stringify(query.kind))
  const hits = songs.hits as Record<string, JsonValue>[]
  assert(hits.map((hit) => hit.ref).join() === 'civitai:710' && hits[0].role === 'music' && hits[0].fit === 'native', JSON.stringify(hits))
  // an H3 checkpoint search leaves the song model out, and the song search leaves H3's out
  const models = await f.tool('search_store', { role: 'model' })
  assert(!(models.hits as Record<string, JsonValue>[]).some((hit) => hit.ref === 'civitai:710'), JSON.stringify(models.hits))

  const got = await f.tool('download_model', { ref: 'civitai:710' })
  assert(got.ok === true && got.engine === 'minimax-music3' && JSON.stringify(got.installed).includes('music3/lofi_songs.safetensors'), JSON.stringify(got))
  assert(afterDownloads.at(-1) === 'music', 'the host is told the download is a song model (no H3 copy is made of it)')
  const page = await f.tool('read_store_page', { ref: 'civitai:710' })
  assert(page.role === 'music' && page.usable === true, JSON.stringify(page).slice(0, 300))
  const library = await f.tool('library_models', {})
  assert(JSON.stringify(library.song_models).includes('music3/lofi_songs.safetensors'), JSON.stringify(library))
  const vae = await f.tool('download_model', { ref: 'civitai:707' })
  assert(vae.ok === false && String(vae.error).includes('embedding or song model'), JSON.stringify(vae))
})

test('a host without a music engine refuses the music role', async () => {
  const f = fixture()
  const refused = await f.tool('search_store', { role: 'music' })
  assert(refused.ok === false && String(refused.error).includes('takes no song models'), JSON.stringify(refused))
  const ground = { engine: 'minimax-h3', roles: { model: engineRegistry(catalog).role('minimax-h3', 'model')!, lora: engineRegistry(catalog).role('minimax-h3', 'lora')! }, prompting: testDocs.prompting, lines: [], line: null, families: FAMILIES }
  const song = scoutPlace(ground, { kind: 'checkpoint', family: 'minimax-music3' })
  assert(song.role === 'model' && !song.usable, 'without the music role a song checkpoint is a model H3 does not load')
})
