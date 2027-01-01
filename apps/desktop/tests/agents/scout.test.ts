import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { imageSession } from '../../src/plugins/image-edit/make/server/agent/tools.ts'
import { scoutSubagents } from '../../src/plugins/image-edit/make/server/agent/scout-tools.ts'
import { civitaiBaseModels, contentShows, scoutContent, scoutFamilies, scoutPlace } from '../../src/plugins/image-edit/make/domain/scout.ts'
import { engineLines } from '../../src/lib/image-inference/lines.ts'
import { changesBetween } from '../../src/plugins/image-edit/make/server/agent/judge.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import { sessionInference } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import type { ToolsetContext } from '../../src/server/agents/toolsets/types.ts'
import type { AgentActivity } from '../../src/lib/agents/types.ts'
import type { JsonValue } from '../../src/server/agents/tools.ts'
import type { ScratchImageMetadata } from '../../src/plugins/image-edit/make/contracts/types.ts'
import type { ScopeConfig } from '../../src/plugins/image-edit/make/contracts/types.ts'
import { TEST_POLICIES, testWorkspaceConfiguration } from '../support/settings.ts'
import { testDocs } from '../support/agent-docs.ts'

/**
 * The image agent's reach beyond its prompt: it sees its session's line and what is installed for it, switches its model
 * and builds its LoRA tree one step at a time, and hands its model scout tasks; the scout researches the
 * session's line through a fake Weightroom (searches narrowed to the line, the catalog of models seen before, surveys of
 * many pages, research notes, pages, downloads), with each step tagged as the scout's and linked to the page.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const option = (name: string, family: string, lineage: string[], extra: Partial<ImageModelOption> = {}): ImageModelOption =>
  ({ id: `rec-${name}`, name, title: name.split('/').pop()!, family, familyLabel: family, lineage, triggerWords: [], nsfw: false, ...extra })

function catalogFor(engine: string, loras: ImageModelOption[] = []): ImageModelCatalog {
  const models: Record<string, ImageModelOption[]> = {
    sdxl: [option('sdxl/nova.safetensors', 'illustrious', ['illustrious', 'sdxl']), option('sdxl/pony.safetensors', 'pony', ['pony', 'sdxl'])],
    krea2: [option('krea2/redcraft.safetensors', 'krea2', ['krea2'])],
  }
  return {
    engine, models: models[engine] ?? [], loras: engine === 'sdxl' ? [option('sdxl/ink.safetensors', 'illustrious', ['illustrious', 'sdxl'], { triggerWords: ['ink sketch'] }), option('sdxl/style.safetensors', 'illustrious', ['illustrious', 'sdxl']), ...loras] : loras,
    vaes: engine === 'sdxl' ? [option('sdxl/sdxl_vae.safetensors', 'sdxl', ['sdxl'])] : [], standardVae: null, defaultModel: models[engine]?.[0]?.name ?? null, standardModel: null, error: null, blocked: [],
  }
}

type Job = { id: string; state: string; progress: Record<string, unknown>; modelIds: string[]; error?: string }
type Call = Record<string, unknown>

/** Weightroom's families as its taxonomy gives them: SDXL with Illustrious (NoobAI under it) and Pony under it, FLUX apart. */
const FAMILIES = [
  { id: 'sdxl', label: 'SDXL', modality: 'image', aliases: { civitaiBaseModel: ['SDXL 1.0'] } },
  { id: 'illustrious', label: 'Illustrious', parent: 'sdxl', modality: 'image', aliases: { civitaiBaseModel: ['Illustrious'] } },
  { id: 'noobai', label: 'NoobAI', parent: 'illustrious', modality: 'image', aliases: { civitaiBaseModel: ['NoobAI'] } },
  { id: 'pony', label: 'Pony', parent: 'sdxl', modality: 'image', aliases: { civitaiBaseModel: ['Pony'] } },
  { id: 'flux1-dev', label: 'FLUX.1 [dev]', modality: 'image', aliases: { civitaiBaseModel: ['Flux.1 D'] } },
]
const BASE: Record<string, string> = { illustrious: 'Illustrious', pony: 'Pony' }
/** The store's models: LoRAs for Illustrious (one adult), a Pony and an Illustrious checkpoint, and 888, a LoRA that fits only FLUX. */
const MODELS: Record<string, { name: string; kind: string; family: string; nsfw?: boolean }> = {
  777: { name: 'Mecha Armor', kind: 'lora', family: 'illustrious' }, 555: { name: 'Old Armor', kind: 'lora', family: 'illustrious' },
  333: { name: 'Night Armor', kind: 'lora', family: 'illustrious', nsfw: true }, 444: { name: 'Pony Mecha', kind: 'checkpoint', family: 'pony' },
  222: { name: 'Nova Mecha', kind: 'checkpoint', family: 'illustrious' }, 888: { name: 'Wrong Engine', kind: 'lora', family: 'illustrious' },
}

function fakeStore() {
  const calls = { search: [] as Call[], catalog: [] as Call[], digests: [] as Call[], notes: [] as Call[], saved: [] as Call[], downloads: [] as Call[], timeouts: [] as unknown[] }
  const hit = (id: string, extra: Call = {}) => {
    const model = MODELS[id]
    return {
      source: 'civitai', id, name: model.name, kind: model.kind, family: model.family, baseModel: BASE[model.family], tags: ['armor', 'lora'], nsfw: model.nsfw ?? false,
      stats: { downloads: 5000, rating: 4.9, ratingCount: 120, at: '' }, civitai: { type: model.kind === 'lora' ? 'LORA' : 'Checkpoint', baseModels: [BASE[model.family]] }, ...extra,
    }
  }
  const hits = () => [hit('777', { notes: { notes: 1, recommended: 1, promising: 0, rejected: 0, updatedAt: '2026-10-10T00:00:00Z' } }), hit('555'), hit('333'), hit('444'), hit('222')]
  const civitaiModel = (id: string) => ({
    source: 'civitai', id, name: MODELS[id].name, kind: MODELS[id].kind, family: MODELS[id].family, tags: ['armor'], nsfw: false, url: `https://civitai.com/models/${id}`,
    description: '<p>Use <b>mecha armor</b> at 0.8.</p>', stats: { downloads: 5000, rating: 4.9, at: '' },
    versions: [{ id: `${id}0`, name: 'v2', baseModel: BASE[MODELS[id].family], family: MODELS[id].family, kind: MODELS[id].kind, triggerWords: ['mecha armor'], files: [{ path: 'a.safetensors', name: 'a.safetensors', size: 220_000_000, sha256: null }],
      images: [{ url: 'u', nsfwLevel: 1, kind: 'image', width: 832, height: 1216, meta: { prompt: '1girl, mecha armor, cockpit', negativePrompt: 'lowres', steps: 28, cfgScale: 5, sampler: 'Euler a' } }] }],
  })
  const digest = (id: string) => ({
    source: 'civitai', id, name: MODELS[id].name, kind: MODELS[id].kind, family: MODELS[id].family, url: '', creator: 'ana', downloads: 5000, rating: 4.9, ratingCount: 120, likes: 300,
    tags: ['armor'], nsfw: false, baseModels: [BASE[MODELS[id].family]], versions: 2,
    newest: { id: `${id}0`, name: 'v2', publishedAt: '2026-09-20T00:00:00Z', baseModel: BASE[MODELS[id].family], family: MODELS[id].family, triggerWords: ['mecha armor'], earlyAccess: false, sizeBytes: 220_000_000 },
    description: 'Use mecha armor at 0.8.',
    examples: {
      prompts: 3, adult: 0, images: 4, themes: [{ term: 'mecha armor', count: 3 }, { term: 'cockpit', count: 1 }], loras: [{ name: 'Glow', count: 2 }],
      recipe: { steps: 28, cfg: 5, sampler: 'euler_ancestral', schedule: { kind: 'scheduler', scheduler: 'karras' } },
    },
  })
  const note = { id: 'n1', source: 'civitai', modelId: '777', versionId: null, modelName: 'Mecha Armor', kind: 'lora', family: 'illustrious', nsfw: false, author: 'AIStudio model scout', topic: 'mecha armor on Illustrious', verdict: 'recommended', text: 'Clean plating in every example.', prompting: 'mecha armor', strength: 0.8, createdAt: '2026-10-10T00:00:00Z', updatedAt: '2026-10-10T00:00:00Z' }
  const client = {
    taxonomy: async () => ({ kinds: [], families: FAMILIES, targets: [] }),
    installed: async () => ({ models: { 'civitai:555': ['rec-x'] }, versions: {} }),
    search: async (query: Call) => { calls.search.push(query); return { hits: hits(), next: 'cursor-2' } },
    catalog: async (query: Call) => {
      calls.catalog.push(query)
      return { items: [{ hit: hits()[0], seenAt: '2026-10-10T00:00:00Z', detailAt: '2026-10-10T00:00:00Z', description: 'Mecha armor for Illustrious, best at 0.8.' }, { hit: hits()[3], seenAt: '2026-10-10T00:00:00Z', detailAt: null }], total: 2, next: null }
    },
    digests: async (request: { models: { source: string; id: string }[] }) => {
      calls.digests.push(request)
      return { items: request.models.map(({ source, id }) => MODELS[id] ? { source, id, research: { digest: digest(id), notes: id === '777' ? [note] : [] } } : { source, id, error: `Civitai has no model ${id}.` }) }
    },
    notes: async (query: Call) => { calls.notes.push(query); return { items: [{ ...note, model: null }], total: 1, next: null } },
    saveNote: async (input: Call) => { calls.saved.push(input); return { ...note, ...input, id: 'n2' } },
    sourceModel: async (_source: string, id: string) => civitaiModel(id),
    resolve: async ({ ref }: { ref: string }) => ({
      resolution: {}, installed: {}, classification: undefined,
      fits: [{ target: ref.startsWith('civitai:888') ? 'comfyui/flux1-dev' : 'comfyui/sdxl-illustrious', level: 'native', reason: 'family match' }, { target: 'comfyui/krea2', level: 'incompatible', reason: 'another family' }],
    }),
    download: async (body: Call): Promise<Job> => { calls.downloads.push(body); return { id: 'job-1', state: 'running', progress: { stage: 'downloading', bytesDone: 1, bytesTotal: 2, speed: 50_000_000, eta: 3 }, modelIds: [] } },
    job: async (): Promise<Job> => ({ id: 'job-1', state: 'done', progress: { stage: 'done', bytesDone: 2, bytesTotal: 2, speed: 0, eta: null }, modelIds: ['rec-sdxl/mecha.safetensors'] }),
    jobAction: async () => ({}),
  }
  return { client, calls }
}

/** `engine`: the session's engine (SDXL by default); `installs`: a checkpoint the library has once something was downloaded. */
const freeLoras = (config: ImageInferenceConfig): ImageInferenceConfig => ({ ...config, agent: { ...config.agent, loraPolicy: 'free' } })

async function fixture(options: { engine?: string; installs?: ImageModelOption; empty?: boolean } = {}) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-scout-test-'))
  const images = createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration)
  // the session runs on SDXL: the engine the agent works on
  const session = await images.create({ name: 'Mecha', engine: options.engine ?? 'sdxl', concept: 'mecha pilots in armour' })
  const store = fakeStore()
  let downloaded = false
  const catalogs = (engine: string) => {
    const full = catalogFor(engine, downloaded && engine === 'sdxl' ? [option('sdxl/mecha.safetensors', 'illustrious', ['illustrious', 'sdxl'])] : [])
    // `empty`: the engine has no model installed until something is downloaded
    const catalog = options.empty && engine === (options.engine ?? 'sdxl') ? { ...full, models: [], defaultModel: null } : full
    return downloaded && options.installs && engine === (options.engine ?? 'sdxl') ? { ...catalog, models: [...catalog.models, options.installs] } : catalog
  }
  const started: { engine: string; model: string | null; loras: string[]; seed?: number | null }[] = []
  const activity: AgentActivity[] = []
  const services = {
    plugins: { owner: 'image-edit', own: () => ({ make: { images, scratchJobs: {
      start: async (input: { seed?: number | null; inference: { engine: string; model: { name: string | null }; loras: { name: string }[] } }) => {
        started.push({ engine: input.inference.engine, model: input.inference.model.name, loras: input.inference.loras.map((lora) => lora.name), seed: input.seed })
        const outputId = crypto.randomUUID()
        return { job: { outputId }, finished: Promise.resolve({ phase: 'complete', outputId, error: null }) }
      },
      cancel: async () => {},
    } } }) },
    imageCatalog: async (engine: string) => catalogs(engine),
    // these sessions hand the agent the LoRA choice (/config "Its choice"), the LoRA tools' case
    resolveImageInference: async (config: ImageInferenceConfig) => resolveImageInference(freeLoras(config), catalogs, testDocs.prompting),
    refreshImageCatalogs: () => { downloaded = true },
    modelStore: async (options?: { timeoutMs?: number }) => { store.calls.timeouts.push(options?.timeoutMs); return store.client },
    allowNsfw: async () => false,
  }
  // the image engine the session's setup resolves to, as the image agent's turn starts with it
  const inference = await sessionInference(images, session.id, testDocs, {
    catalog: async (engine) => catalogs(engine),
    resolve: async (config) => resolveImageInference(freeLoras(config), catalogs, testDocs.prompting),
  })
  const context = {
    sessionId: 'image-scratchpad:s', ownerId: session.id, messageId: crypto.randomUUID(), request: 'a mecha pilot', model: 'test / vision',
    catalog: testDocs.catalog, policies: TEST_POLICIES, signal: new AbortController().signal, calls: new Map(), toolCalls: 0, resultTokens: 0, runs: 0,
    unfinished: new Set(), tools: new Map(), toolsets: ['image-session'], ask: async () => '{"score": 5}',
    record: (item: Omit<AgentActivity, 'id' | 'at'>) => { const id = crypto.randomUUID(); activity.push({ ...item, id, at: Date.now() }); return id },
    update: (id: string, patch: Partial<AgentActivity>) => { Object.assign(activity.find((item) => item.id === id)!, patch) },
    profileId: 'image-scratchpad', subject: { kind: 'image-session', id: session.id }, services,
    imageInference: inference, images: true, docs: testDocs,
  } as unknown as ToolsetContext
  imageSession.register!(context)
  let call = 0
  // parsed as the tool provider parses a call, so defaults apply
  const tool = (name: string, data: Record<string, unknown>) => { const found = context.tools.get(name)!; return found.run({ data: v.parse(found.input, data), toolCallId: `call-${++call}` }).then((result) => result.output as Record<string, JsonValue>) }
  // the session's own setup, as saved (what the agent's tools changed)
  const saved = async (): Promise<ScopeConfig> => (await images.get(session.id))!.config ?? {}
  return { context, store, started, activity, tool, images, sessionId: session.id, saved, close: () => rm(root, { recursive: true, force: true }) }
}

test('the agent works on its session\'s engine: models lists that engine, the model is the user\'s (no tool switches it), and the LoRA tree is saved to the session', async () => {
  const f = await fixture()
  try {
    const listed = await f.tool('models', {})
    const engines = listed.engines as Record<string, JsonValue>[]
    assert(engines.length === 1 && engines[0].id === 'sdxl', JSON.stringify(listed).slice(0, 300))
    const models = engines[0].models as Record<string, JsonValue>[]
    assert(models.length === 2 && models[0].name === 'sdxl/nova.safetensors', `the engine's models are listed: ${JSON.stringify(models)}`)
    assert(((engines[0].loras as Record<string, JsonValue>[])[0].trigger_words as string[])[0] === 'ink sketch', 'LoRAs come with their trigger words')
    await f.tool('add_base_lora', { name: 'INK.safetensors', strength: 0.7 })
    assert(JSON.stringify((await f.saved()).loras).includes('sdxl/ink.safetensors'), 'the LoRA tool saves into the session\'s own setup')
    await f.tool('generate', { prompt: '1girl, mecha pilot, holding helmet', label: 'Pilot', negative: 'lowres' })
    assert(f.started.at(-1)?.engine === 'sdxl' && f.started.at(-1)?.loras.includes('sdxl/ink.safetensors'), `the generation runs on the session's engine with the session's LoRA: ${JSON.stringify(f.started)}`)
  } finally { await f.close() }
})

test('seed "new" asks for a fresh seed; no seed leaves the session default; a number is used as given', async () => {
  const f = await fixture()
  try {
    await f.tool('generate', { prompt: 'a lighthouse at dusk', label: 'Default' })
    assert(f.started.at(-1)?.seed === undefined, 'no seed: the session default decides')
    await f.tool('generate', { prompt: 'a lighthouse at dusk', label: 'Fresh', seed: 'new' })
    assert(f.started.at(-1)?.seed === null, `"new" is a fresh seed even over a fixed session seed: ${JSON.stringify(f.started.at(-1))}`)
    await f.tool('generate', { prompt: 'a lighthouse at dusk', label: 'Fixed', seed: '1234' })
    assert(f.started.at(-1)?.seed === 1234, 'a number is used as given')
  } finally { await f.close() }
})

const SCOUT_TOOLS = ['search_store', 'catalog_search', 'survey_models', 'read_store_page', 'library_models', 'research_notes', 'note_model', 'download_model']

test('the scout is the agent\'s subagent: its own instructions on the session\'s engine, and tools the agent itself is not offered', async () => {
  const f = await fixture()
  try {
    const [scout] = await scoutSubagents(f.context)
    assert(scout?.id === 'scout' && scout.start.name === 'scout_models' && scout.report.name === 'scout_report', JSON.stringify(scout))
    assert(scout.instructions.includes('model scout') && scout.instructions.includes('SDXL') && scout.instructions.includes('hides adult content'), scout.instructions)
    for (const name of SCOUT_TOOLS) assert(f.context.tools.get(name)?.agent === 'scout', `${name} is the scout's`)
    assert(!f.context.tools.get('rate')?.agent, 'the agent\'s own tools stay its own')
  } finally { await f.close() }
})

test('the scout searches its session\'s engine: LoRAs and models made for it, every LoRA with wide; other engines, kinds and hidden content are left out', async () => {
  const f = await fixture()
  try {
    const loraRole = engineRegistry(f.context.catalog).role('sdxl', 'lora')!
    const found = await f.tool('search_store', { role: 'lora', query: 'mecha armor', sort: 'Most Downloaded' })
    const query = f.store.calls.search[0]
    assert(query.q === 'mecha armor' && JSON.stringify(query.family) === '["illustrious","noobai"]' && JSON.stringify(query.baseModels) === '["Illustrious","NoobAI"]', JSON.stringify(query))
    assert(JSON.stringify(query.kind) === JSON.stringify(loraRole.kinds) && query.nsfw === false && query.sort === 'Most Downloaded', JSON.stringify(query))
    const hits = found.hits as Record<string, JsonValue>[]
    assert(JSON.stringify(hits.map((hit) => hit.ref)) === '["civitai:777","civitai:555"]', `the checkpoints and the adult LoRA are left out: ${JSON.stringify(hits)}`)
    assert(hits[0].fit === 'native' && hits[0].notes === '1 recommended' && hits[0].page === 'civitai/777' && hits[0].installed === false, JSON.stringify(hits[0]))
    assert(hits[1].installed === true && JSON.stringify(hits[0].tags) === '["armor"]', 'installed models are marked; generic tags go')
    assert(found.next === 'cursor-2' && String(found.left_out).startsWith('3 '), JSON.stringify(found))
    assert(f.store.calls.timeouts.every((timeout) => timeout === TEST_POLICIES.images.scout.researchMs), 'the scout\'s calls may wait behind Weightroom\'s gate')
    const search = f.activity.find((item) => item.kind === 'search')!
    assert(search.agent === 'scout' && search.status === 'done' && search.link?.includes('q=mecha+armor') && search.link.includes('kind=lora') && search.link.includes('family=illustrious'), JSON.stringify(search))

    const models = await f.tool('search_store', { role: 'model' })
    const modelQuery = f.store.calls.search[1]
    assert(JSON.stringify(modelQuery.family) === '["illustrious"]' && JSON.stringify(modelQuery.baseModels) === '["Illustrious"]' && modelQuery.sort === 'Highest Rated', `models: exactly the preset line of the model in use, NoobAI is a line of its own: ${JSON.stringify(modelQuery)}`)
    assert(JSON.stringify((models.hits as Record<string, JsonValue>[]).map((hit) => hit.ref)) === '["civitai:222"]', JSON.stringify(models))

    await f.tool('search_store', { role: 'lora', wide: true, cursor: 'cursor-2' })
    assert(JSON.stringify(f.store.calls.search[2].family) === '["sdxl","illustrious","noobai","pony"]' && f.store.calls.search[2].cursor === 'cursor-2', JSON.stringify(f.store.calls.search[2]))

    const adult = await f.tool('search_store', { role: 'lora', content: 'nsfw' })
    assert(adult.ok === false && String(adult.error).includes('NSFW setting'), JSON.stringify(adult))
    assert(f.activity.some((item) => item.kind === 'search' && item.status === 'failed'), 'a refused search shows as failed')
  } finally { await f.close() }
})

test('the scout looks through what was seen before, surveys many pages at once, and keeps and reads research notes in the model library', async () => {
  const f = await fixture()
  try {
    const scout = TEST_POLICIES.images.scout
    const seen = await f.tool('catalog_search', { query: 'mecha', role: 'lora' })
    const catalogQuery = f.store.calls.catalog[0]
    assert(catalogQuery.q === 'mecha' && JSON.stringify(catalogQuery.family) === '["illustrious","noobai"]' && catalogQuery.lineage === false && catalogQuery.content === 'sfw' && catalogQuery.limit === scout.catalogLimit, JSON.stringify(catalogQuery))
    const seenHits = seen.hits as Record<string, JsonValue>[]
    assert(seen.total === 2 && seenHits.length === 1 && String(seenHits[0].about).includes('best at 0.8') && seenHits[0].page_read === true, JSON.stringify(seen))

    const survey = await f.tool('survey_models', { refs: 'civitai:777, civitai:444 civitai:999,civitai:777' })
    const asked = f.store.calls.digests[0] as { models: unknown; terms: number; descriptionChars: number; exclude: string[] }
    assert(JSON.stringify(asked.models) === '[{"source":"civitai","id":"777"},{"source":"civitai","id":"444"},{"source":"civitai","id":"999"}]', `each model once: ${JSON.stringify(asked)}`)
    assert(asked.terms === scout.exampleTerms && asked.descriptionChars === scout.descriptionChars && asked.exclude.includes('masterpiece'), 'the line\'s quality tags are no theme')
    const [lora, pony, missing] = survey.models as Record<string, JsonValue>[]
    assert(lora.themes === 'mecha armor ×3, cockpit ×1' && lora.settings === 'steps 28 · cfg 5 · euler_ancestral · karras' && lora.loras_used === 'Glow ×2', JSON.stringify(lora))
    assert(lora.fit === 'native' && (lora.newest as Record<string, JsonValue>).triggers === 'mecha armor' && (lora.notes as Record<string, JsonValue>[])[0].verdict === 'recommended', JSON.stringify(lora))
    assert(String(pony.left_out).includes('SDXL › Pony') && missing.error === 'Civitai has no model 999.', JSON.stringify([pony, missing]))
    const tooMany = await f.tool('survey_models', { refs: Array.from({ length: scout.surveyMax + 1 }, (_, index) => `civitai:${index + 1}`).join(',') })
    assert(tooMany.ok === false && String(tooMany.error).includes(`At most ${scout.surveyMax}`), JSON.stringify(tooMany))
    const bad = await f.tool('survey_models', { refs: 'mecha armor' })
    assert(bad.ok === false && String(bad.error).includes('not a model ref'), JSON.stringify(bad))

    const noted = await f.tool('note_model', { ref: 'civitai:777', verdict: 'recommended', topic: 'mecha armor on Illustrious', why: 'Clean plating in every example.', prompting: 'mecha armor, cockpit', strength: 0.8 })
    const saved = f.store.calls.saved[0]
    assert(noted.ok === true && String(noted.noted).includes('recommended'), JSON.stringify(noted))
    assert(saved.author === 'AIStudio model scout' && saved.source === 'civitai' && saved.modelId === '777' && saved.text === 'Clean plating in every example.' && saved.strength === 0.8, JSON.stringify(saved))
    assert(f.activity.some((item) => item.kind === 'note' && item.link === 'civitai/777' && item.status === 'done'))

    const notes = await f.tool('research_notes', { query: 'armor', role: 'lora' })
    const notesQuery = f.store.calls.notes[0]
    assert(notesQuery.q === 'armor' && JSON.stringify(notesQuery.family) === '["illustrious","noobai"]' && notesQuery.lineage === false && notesQuery.limit === scout.notesLimit, JSON.stringify(notesQuery))
    const [first] = notes.notes as Record<string, JsonValue>[]
    assert(first.ref === 'civitai:777' && first.verdict === 'recommended' && first.strength === 0.8 && first.verdict === 'recommended', JSON.stringify(first))
    await f.tool('research_notes', { ref: 'civitai:777' })
    assert(f.store.calls.notes[1].model === '777' && !('family' in f.store.calls.notes[1]), 'one model\'s notes are not narrowed by family')

    const library = await f.tool('library_models', {})
    assert(JSON.stringify((library.models as Record<string, JsonValue>[]).map((item) => item.name)) === '["sdxl/nova.safetensors"]', JSON.stringify(library))
    assert(((library.loras as Record<string, JsonValue>[])[0].trigger_words as string[])[0] === 'ink sketch', 'installed LoRAs come with their trigger words')
  } finally { await f.close() }
})

test('the scout reads a page with examples, fit and notes, and downloads only what runs on its engine', async () => {
  const f = await fixture()
  try {
    const page = await f.tool('read_store_page', { ref: 'civitai:777' })
    const example = (page.examples as Record<string, JsonValue>[])[0]
    assert(String(page.text).includes('mecha armor at 0.8') && example.settings === 'steps 28 · cfg 5 · Euler a', JSON.stringify(page).slice(0, 600))
    assert(((page.version as Record<string, JsonValue>).fits as Record<string, JsonValue>[]).some((fit) => fit.target === 'comfyui/sdxl-illustrious'), 'it says which engines the version fits')
    assert(page.usable === true && (page.notes as Record<string, JsonValue>[])[0].verdict === 'recommended', JSON.stringify(page).slice(0, 600))
    assert(f.activity.find((item) => item.kind === 'store-page')?.link === 'civitai/777')

    const wrong = await f.tool('download_model', { ref: 'civitai:888' })
    assert(wrong.ok === false && String(wrong.error).includes('does not fit SDXL'), JSON.stringify(wrong))
    const notRef = await f.tool('download_model', { ref: '777' })
    assert(notRef.ok === false && String(notRef.error).includes('not a model ref'), JSON.stringify(notRef))
    const got = await f.tool('download_model', { ref: 'civitai:777' })
    assert(got.ok === true && (got.installed as Record<string, JsonValue>[])[0]?.name === 'sdxl/mecha.safetensors', JSON.stringify(got))
    assert(f.store.calls.downloads.length === 1 && f.store.calls.downloads[0].ref === 'civitai:777@7770', JSON.stringify(f.store.calls.downloads))
    const download = f.activity.find((item) => item.kind === 'download')!
    assert(download.status === 'done' && download.agent === 'scout' && download.link === 'civitai/777', JSON.stringify(download))
    const used = await f.tool('add_base_lora', { name: 'sdxl/mecha.safetensors', strength: 0.8 })
    assert(used.ok === true, 'the agent can use what the scout installed at once')
  } finally { await f.close() }
})

test('a turn that started on an engine with no model installed runs the one installed during it, without the agent choosing it', async () => {
  const f = await fixture({ empty: true, installs: option('sdxl/noob.safetensors', 'noobai', ['noobai', 'illustrious', 'sdxl']) })
  try {
    assert(String((f.context.imageInference!.invalid ?? [])[0]?.reason).includes('model is installed'), JSON.stringify(f.context.imageInference!.invalid))
    // a model of the engine arrives in the library while the turn runs (the scout's download, or the user's)
    f.context.services.refreshImageCatalogs!()
    await f.tool('generate', { prompt: '1girl, mecha pilot', label: 'Pilot' })
    assert(f.started.at(-1)?.model === 'sdxl/noob.safetensors', `the run takes the engine's new model: ${JSON.stringify(f.started)}`)
    assert(!f.context.imageInference!.invalid?.length, 'the turn holds the setup that runs now')
  } finally { await f.close() }
})

test('scout rules: content within the NSFW setting; exact families per role and line; where a found model belongs', () => {
  assert(scoutContent('any', false) === 'sfw' && scoutContent('nsfw', false) === null && scoutContent('nsfw', true) === 'nsfw' && scoutContent('sfw', true) === 'sfw')
  assert(contentShows('any', true) && contentShows('sfw', false) && !contentShows('sfw', true) && contentShows('nsfw', true) && !contentShows('nsfw', false))
  const registry = engineRegistry(testDocs.catalog)
  const lines = engineLines(testDocs.prompting)
  const ground = (line: string | null) => ({
    engine: 'sdxl', roles: { model: registry.role('sdxl', 'model')!, lora: registry.role('sdxl', 'lora')! }, prompting: testDocs.prompting, lines,
    line: line ? lines.find((item) => item.id === line)! : null, families: FAMILIES,
  })
  const own = ground('sdxl:sdxl')
  assert(JSON.stringify(scoutFamilies(own, 'model')) === '["sdxl"]', 'the engine\'s own line: models of no family with a line of its own')
  assert(JSON.stringify(scoutFamilies(own, 'lora')) === '["sdxl","illustrious","noobai","pony"]', 'its LoRAs: every one made for it or a line under it')
  assert(JSON.stringify(scoutFamilies(ground('sdxl:noobai'), 'lora')) === '["noobai"]')
  assert(JSON.stringify(scoutFamilies(ground(null), 'model')) === '["sdxl","illustrious","noobai","pony"]', 'a session without a line: any line of its engine')
  assert(JSON.stringify(civitaiBaseModels(own, ['illustrious', 'pony'])) === '["Illustrious","Pony"]')
  const place = scoutPlace(ground('sdxl:illustrious'), { kind: 'lora', family: 'pony' })
  assert(place.role === 'lora' && place.usable && place.fit === 'compatible' && place.line === 'SDXL › Pony', JSON.stringify(place))
  const noobai = scoutPlace(ground('sdxl:illustrious'), { kind: 'checkpoint', family: 'noobai' })
  assert(noobai.role === 'model' && !noobai.usable && noobai.line === 'SDXL › Illustrious › NoobAI', JSON.stringify(noobai))
  assert(!scoutPlace(ground('sdxl:illustrious'), { kind: 'vae', family: 'sdxl' }).usable && !scoutPlace(ground('sdxl:illustrious'), { kind: 'lora', family: 'flux1-dev' }).usable)
  const unknown = scoutPlace(ground('sdxl:sdxl'), { kind: 'checkpoint', family: null })
  assert(unknown.usable && unknown.line === null, 'a model of no known family is the engine\'s own line\'s')
})

test('changes between two attempts name the settings and the prompt and negative phrases that differ, with the score change', () => {
  const meta = (prompt: string, parameters: Record<string, string | number>) => ({ workflow: 'sdxl-generate', prompt, parameters, origin: { by: 'agent' } }) as unknown as ScratchImageMetadata
  const before = { image: 'a', label: '', score: 5, at: 0, prompt: '', meta: meta('1girl, pilot suit, helmet', { seed: 1, steps: 28, extra_lora: 'sdxl/ink.safetensors', extra_lora_strength: 0.6, negative: 'lowres, blurry' }) }
  const changes = changesBetween(before, meta('1girl, pilot suit, holding helmet, cockpit', { seed: 2, steps: 28, extra_lora: 'sdxl/ink.safetensors', extra_lora_strength: 0.8, negative: 'lowres' }), 7.5, testDocs.catalog, 8)
  assert(changes.score === '5 → 7.5 (+2.5)', String(changes.score))
  assert(JSON.stringify(changes.settings) === JSON.stringify({ seed: '1 → 2' }), JSON.stringify(changes.settings))
  assert(JSON.stringify(changes.lora_reweighted) === '["sdxl/ink.safetensors 0.6 → 0.8"]', JSON.stringify(changes.lora_reweighted))
  assert(JSON.stringify(changes.prompt_added) === '["holding helmet","cockpit"]' && JSON.stringify(changes.prompt_removed) === '["helmet"]', JSON.stringify(changes))
  assert(JSON.stringify(changes.negative_removed) === '["blurry"]' && !('negative_added' in changes), JSON.stringify(changes))
})

test('changes between two attempts name LoRAs added and removed from the stack', () => {
  const meta = (prompt: string, parameters: Record<string, unknown>) => ({ workflow: 'sdxl-generate', prompt, parameters, origin: { by: 'agent' } }) as unknown as ScratchImageMetadata
  const before = { image: 'a', label: '', score: 5, at: 0, prompt: '', meta: meta('1girl', { loras: [{ name: 'sdxl/ink.safetensors', strength: 0.8 }] }) }
  const changes = changesBetween(before, meta('1girl', { loras: [{ name: 'sdxl/style.safetensors', strength: 0.5 }] }), 6, testDocs.catalog, 8)
  // an added LoRA comes with its strength, so attribution can tie the score to how strongly it was used
  assert(JSON.stringify(changes.lora_added) === '["sdxl/style.safetensors@0.5"]' && JSON.stringify(changes.lora_removed) === '["sdxl/ink.safetensors"]', JSON.stringify(changes))
})

test('the LoRA tree tools build and edit a tree (base, group, step, remove, clear), each change saved to the session', async () => {
  const f = await fixture()
  try {
    const added = await f.tool('add_base_lora', { name: 'sdxl/ink.safetensors', strength: 0.8 })
    assert(String(added.loras).includes('ink') && String(added.loras).includes('0.8'), JSON.stringify(added))
    assert(JSON.stringify((await f.saved()).loras).includes('sdxl/ink.safetensors'), 'the base LoRA is in the session\'s setup')
    const grouped = await f.tool('add_lora_group', { names: 'sdxl/ink.safetensors, sdxl/style.safetensors', shares: '', strength: 0.9 })
    assert(grouped.ok === false, 'a name already in the tree is refused')
    await f.tool('remove_lora', { name: 'sdxl/ink.safetensors' })
    const group = await f.tool('add_lora_group', { names: 'sdxl/ink.safetensors, sdxl/style.safetensors', shares: '70,30', strength: 0.9 })
    assert(group.ok === true && String(group.loras).includes('group('), JSON.stringify(group))
    assert((await f.saved()).loras?.some((step) => step.kind !== 'base'), 'the group is saved to the session\'s setup')
    const stepped = await f.tool('set_lora_step', { position: 1, strength: 0.5 })
    assert(stepped.ok === true, JSON.stringify(stepped))
    const cleared = await f.tool('clear_loras', {})
    assert(cleared.ok === true && cleared.loras === '', JSON.stringify(cleared))
    assert((await f.saved()).loras === undefined || (await f.saved()).loras?.length === 0, 'clearing leaves the session without LoRAs')
  } finally { await f.close() }
})

test('a LoRA that is not installed comes with the scout task that gets it: its name, the version its model\'s examples used, the line', async () => {
  const { scoutTaskFor } = await import('../../src/plugins/image-edit/make/server/agent/engine-tools.ts')
  const docs = { loras: [{ name: 'FLUX.1-Turbo-Alpha', weight: 1, count: 9, versionId: 981051 }] } as never
  const task = scoutTaskFor('flux.1-turbo-alpha', 'FLUX.1', { title: 'Some FLUX checkpoint', docs })
  assert(task.includes('"flux.1-turbo-alpha"') && task.includes('Civitai model version 981051') && task.includes('for FLUX.1') && task.includes('the examples of Some FLUX checkpoint use it'), task)
  const plain = scoutTaskFor('Unknown LoRA', 'SDXL › Illustrious', null)
  assert(!plain.includes('version') && plain.includes('for SDXL › Illustrious') && plain.includes('Only this LoRA'), plain)
})
