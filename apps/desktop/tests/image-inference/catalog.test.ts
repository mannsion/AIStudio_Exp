import { test } from 'bun:test'
import { TEST_CATALOG } from '../support/settings.ts'
import { loraMatchesModel, preferredModel, sortLoras } from '../../src/lib/image-inference/catalog.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { engineModelVariant, imageModelCatalog } from '../../src/server/image-inference/catalog.ts'
import { publish } from '../../src/server/events/bus.ts'
import type { WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { type ModelPage, type Taxonomy, WeightroomUnavailableError, type WeightroomClient } from '../../src/server/weightroom/client.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

type Summary = ModelPage['items'][number]
const summary = (input: Partial<Summary> & Pick<Summary, 'name' | 'kind' | 'family' | 'links'>): Summary => ({
  id: crypto.randomUUID(), version: 'v1', tags: [], nsfw: false, triggerWords: [], createdAt: '', updatedAt: '',
  format: 'safetensors', precision: null, size: 1, source: 'civitai', sourceRef: 'civitai:1@1', confidence: 1, ...input,
} as Summary)
const link = (folder: string, name: string) => ({ view: 'comfyui' as const, folder, name })

const taxonomy = {
  kinds: [], targets: [],
  families: [
    { id: 'sdxl', label: 'SDXL', modality: 'image', aliases: {} },
    { id: 'illustrious', label: 'Illustrious XL', parent: 'sdxl', modality: 'image', aliases: {} },
    { id: 'noobai', label: 'NoobAI XL', parent: 'illustrious', modality: 'image', aliases: {} },
    { id: 'pony', label: 'Pony Diffusion', parent: 'sdxl', modality: 'image', aliases: {} },
    { id: 'qwen-image', label: 'Qwen-Image', modality: 'image', aliases: {} },
    { id: 'qwen-image-2.1', label: 'Qwen-Image 2.1', parent: 'qwen-image', modality: 'image', aliases: {} },
  ],
} as unknown as Taxonomy

/** A weightroom that answers from fixed pages and records what was asked. */
function fakeWeightroom(pages: Record<string, Summary[]>, asked: unknown[] = []): () => WeightroomClient {
  return () => ({
    health: async () => { throw new Error('unused') },
    ensure: async () => { throw new Error('unused') },
    jobs: async () => [],
    models: async (query = {}) => {
      asked.push(query)
      const items = pages[`${query.target}|${query.kind}`] ?? []
      return { items, total: items.length, facets: { kinds: {}, families: {}, sources: {} } }
    },
    taxonomy: async () => taxonomy,
  })
}

const workflows = async (name: string) => ({
  name, parameters: { model: name.startsWith('qwen') ? { type: 'string', default: 'qwen_image_2.1_bf16.safetensors' } : { type: 'string', required: true } }, outputs: {}, graph: {},
}) as WorkflowDefinition

test('an engine\'s catalog lists the fitting models and LoRAs by their ComfyUI names, with family labels and lineage', async () => {
  const asked: { target?: string; kind?: string; view?: string }[] = []
  const catalog = await imageModelCatalog('sdxl', {
    catalog: async () => TEST_CATALOG, loadWorkflow: workflows,
    standardModel: async (stage) => stage === 'sdxl' ? { as: 'vae/sdxl/sdxl_vae.safetensors', title: 'SDXL VAE (standard)' } : null,
    weightroom: fakeWeightroom({
      'comfyui/sdxl-illustrious|checkpoint': [
        summary({ name: 'Pony Realism', kind: 'checkpoint', family: 'pony', links: [link('checkpoints', 'sdxl/pony/realism.safetensors')] }),
        summary({ name: 'Nova Anime XL', version: 'IL v19.0', kind: 'checkpoint', family: 'noobai', links: [link('checkpoints', 'sdxl/illustrious/nova.safetensors'), link('diffusion_models', 'elsewhere.safetensors')] }),
        summary({ name: 'stabilityai/sdxl-base', version: '6f5909a', source: 'hf', kind: 'checkpoint', family: 'sdxl', links: [link('checkpoints', 'sdxl/base.safetensors')] }),
      ],
      'comfyui/sdxl-illustrious|vae': [
        summary({ name: 'sdxl_vae', kind: 'vae', family: 'sdxl', source: 'hf', links: [link('vae', 'sdxl/sdxl_vae.safetensors')] }),
        summary({ name: 'Anime VAE', kind: 'vae', family: 'sdxl', links: [link('vae', 'sdxl/anime.safetensors')] }),
      ],
      'comfyui/sdxl-illustrious|lora': [
        summary({ name: 'Chastity set', kind: 'lora', family: 'illustrious', triggerWords: ['chastity belt'], links: [link('loras', 'sdxl/illustrious/set.safetensors')] }),
        summary({ name: 'Pony style', kind: 'lora', family: 'pony', links: [link('loras', 'sdxl/pony/style.safetensors')] }),
      ],
    }, asked),
  })
  assert(asked.every((query) => query.target === 'comfyui/sdxl-illustrious' && query.view === 'comfyui') && asked.map((query) => query.kind).join() === 'checkpoint,lora,vae')
  assert(catalog.error === null && catalog.models.map((model) => model.name).join() === 'sdxl/pony/realism.safetensors,sdxl/illustrious/nova.safetensors,sdxl/base.safetensors', 'one option per link in the loader\'s folder')
  const nova = catalog.models[1]
  assert(nova.title === 'Nova Anime XL · IL v19.0' && nova.familyLabel === 'NoobAI XL' && nova.lineage.join() === 'noobai,illustrious,sdxl')
  assert(catalog.models[2].title === 'stabilityai/sdxl-base', 'Hub commits are not shown as versions')
  assert(catalog.defaultModel === 'sdxl/illustrious/nova.safetensors', 'SDXL defaults to the first Illustrious-lineage checkpoint, not the first listed')
  assert(catalog.loras[0].triggerWords.join() === 'chastity belt')
  const sorted = sortLoras(nova, catalog.loras)
  assert(loraMatchesModel(nova, catalog.loras[0]) && !loraMatchesModel(nova, catalog.loras[1]) && sorted[0].family === 'illustrious', 'LoRAs for the model\'s family first')
  assert(preferredModel(engineRegistry(TEST_CATALOG).imageEngine('sdxl'), []) === null)
  assert(catalog.vaes.map((vae) => vae.name).join() === 'sdxl/sdxl_vae.safetensors,sdxl/anime.safetensors')
  assert(catalog.standardVae?.name === 'sdxl/sdxl_vae.safetensors' && catalog.standardVae.installed && catalog.standardVae.title === 'SDXL VAE (standard)', 'the standard VAE comes from the manifest, named inside the VAE folder')
})

test('Qwen\'s default is its workflow\'s; weightroom being down is reported, not thrown', async () => {
  const qwen = await imageModelCatalog('qwen-image', {
    catalog: async () => TEST_CATALOG, loadWorkflow: workflows,
    weightroom: fakeWeightroom({
      'comfyui/qwen-image-2.1|diffusion-model': [summary({ name: 'Comfy-Org/Qwen-Image-2.1', kind: 'diffusion-model', family: 'qwen-image-2.1', source: 'hf', links: [link('diffusion_models', 'qwen_image_2.1_bf16.safetensors')] })],
    }),
  })
  assert(qwen.defaultModel === 'qwen_image_2.1_bf16.safetensors' && qwen.models[0].familyLabel === 'Qwen-Image 2.1' && qwen.loras.length === 0)
  assert(qwen.vaes.length === 0 && qwen.standardVae === null, 'Qwen takes no VAE override')
  const down = await imageModelCatalog('sdxl', { catalog: async () => TEST_CATALOG, loadWorkflow: workflows, weightroom: () => { throw new WeightroomUnavailableError() } })
  assert(down.error?.includes("isn't answering") && down.models.length === 0 && down.defaultModel === null)
  const qwenDown = await imageModelCatalog('qwen-image', { catalog: async () => TEST_CATALOG, loadWorkflow: workflows, weightroom: () => { throw new WeightroomUnavailableError() } })
  assert(qwenDown.defaultModel === 'qwen_image_2.1_bf16.safetensors', 'the workflow default still runs')
})

test('a missing standard model stays the default (the run fetches it), never replaced by another installed file', async () => {
  const krea = (installed: Summary[]) => imageModelCatalog('krea2', {
    catalog: async () => TEST_CATALOG,
    loadWorkflow: async (name) => ({ name, parameters: { model: { type: 'string', default: 'krea2/krea2_turbo_fp8_scaled.safetensors' } }, outputs: {}, graph: {} }) as WorkflowDefinition,
    weightroom: fakeWeightroom({ 'comfyui/krea2|diffusion-model': installed }),
  })
  const redcraft = summary({ name: 'RedCraft', kind: 'diffusion-model', family: 'krea2', links: [link('diffusion_models', 'krea2/redcraft.safetensors')] })
  const standIn = await krea([redcraft])
  assert(standIn.defaultModel === 'krea2/krea2_turbo_fp8_scaled.safetensors', 'the pinned standard model runs and is fetched, not another installed file')
  assert(standIn.standardModel?.name === 'krea2/krea2_turbo_fp8_scaled.safetensors' && !standIn.standardModel.installed)
  const standard = await krea([redcraft, summary({ name: 'Krea 2 Turbo', kind: 'diffusion-model', family: 'krea2', links: [link('diffusion_models', 'krea2/krea2_turbo_fp8_scaled.safetensors')] })])
  assert(standard.defaultModel === 'krea2/krea2_turbo_fp8_scaled.safetensors' && standard.standardModel?.installed, 'the standard model when installed')
  const none = await krea([])
  assert(none.defaultModel === 'krea2/krea2_turbo_fp8_scaled.safetensors' && none.models.length === 0, 'with nothing installed the standard one stays named')
})

test('the cached library lists are read again when weightroom reports a model change', async () => {
  const pages: Record<string, Summary[]> = { 'comfyui/krea2|diffusion-model': [] }
  const asked: unknown[] = []
  const deps = { catalog: async () => TEST_CATALOG, loadWorkflow: workflows, weightroom: fakeWeightroom(pages, asked), cache: true }
  assert((await imageModelCatalog('krea2', deps)).models.length === 0)
  pages['comfyui/krea2|diffusion-model'] = [summary({ name: 'LUSTIFY!', kind: 'diffusion-model', family: 'krea2', links: [link('diffusion_models', 'krea2/lustify.safetensors')] })]
  const reads = asked.length
  assert((await imageModelCatalog('krea2', deps)).models.length === 0 && asked.length === reads, 'served from the cache until a change')
  publish('global', 'weightroom.changed', { jobs: true, models: false })
  assert((await imageModelCatalog('krea2', deps)).models.length === 0, 'job progress alone keeps the cache')
  publish('global', 'weightroom.changed', { jobs: false, models: true })
  assert((await imageModelCatalog('krea2', deps)).models[0]?.title.startsWith('LUSTIFY!'), 'a library change is read at once')
})

test('each new image engine names its workflow\'s standard model and steps, and an installed model of its family is the default', async () => {
  const { loadWorkflow } = await import('../../src/server/comfy/workflows.ts')
  const standards: [engine: string, model: string, steps: number][] = [
    ['flux3-klein', 'flux3-klein/flux3-image-klein-int8-convrot.safetensors', 16],
    ['moss-image', 'moss-image/moss_image_sft_int8_convrot.safetensors', 50],
    ['anima', 'anima/anima-aesthetic-v1.1.safetensors', 30],
    ['z-image', 'z-image/z_image_turbo_int8_convrot.safetensors', 8],
    ['ponyv7', 'ponyv7/pony-v7-base.safetensors', 30],
    ['chroma', 'chroma/Chroma1-HD-fp8mixed.safetensors', 26],
  ]
  for (const [engine, model, steps] of standards) {
    const none = await imageModelCatalog(engine, { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: fakeWeightroom({}) })
    assert(none.defaultModel === model && none.standardModel?.name === model && !none.standardModel.installed && none.models.length === 0, `${engine}: the standard model stays named`)
    assert(none.defaultSteps === steps && none.editSteps === steps, `${engine}: the workflows' own steps`)
    // until it is installed, its family's sizes come with it, so a first run can size itself before fetching it
    const sizes = none.standardModel.sizes
    assert(sizes?.from === 'family' && sizes.native.join('x') === (engine === 'chroma' ? '1152x1152' : engine === 'flux3-klein' ? '2048x2048' : '1024x1024'), `${engine}: its family's sizes: ${JSON.stringify(sizes)}`)
  }
  const turbo = summary({ name: 'Z-Image Turbo', kind: 'diffusion-model', family: 'z-image', links: [link('diffusion_models', 'z-image/z_image_turbo_int8_convrot.safetensors')] })
  const found = await imageModelCatalog('z-image', { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: fakeWeightroom({ 'comfyui/z-image|diffusion-model': [turbo] }) })
  assert(found.defaultModel === 'z-image/z_image_turbo_int8_convrot.safetensors' && found.standardModel?.installed === true && found.models.length === 1, 'an installed standard model is the default')
  assert(found.standardModel.sizes === undefined, 'an installed standard model answers with its own record')
})

test('the two tier-2 engines name their own standard models, steps and licences: HiDream-O1 generates on Dev (28 steps) and edits on Full (50), Ideogram 4 generates alone (20 steps)', async () => {
  const { loadWorkflow } = await import('../../src/server/comfy/workflows.ts')
  const hidream = await imageModelCatalog('hidream-o1', { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: fakeWeightroom({}) })
  assert(hidream.defaultModel === 'hidream-o1/hidream_o1_image_dev_fp8_scaled.safetensors' && hidream.standardModel?.name === 'hidream-o1/hidream_o1_image_dev_fp8_scaled.safetensors' && !hidream.standardModel.installed, 'HiDream-O1: the Dev checkpoint is the standard model, not installed yet')
  assert(hidream.defaultSteps === 28 && hidream.editSteps === 50, 'HiDream-O1: 28 steps to generate on Dev, 50 to edit on Full')
  const ideogram = await imageModelCatalog('ideogram4', { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: fakeWeightroom({}) })
  assert(ideogram.defaultModel === 'ideogram4_int8_convrot.safetensors' && ideogram.standardModel?.name === 'ideogram4_int8_convrot.safetensors' && !ideogram.standardModel.installed, 'Ideogram 4: its conditional DiT is the standard model, not installed yet')
  assert(ideogram.defaultSteps === 20 && ideogram.editSteps === null, 'Ideogram 4: 20 steps and no edit steps')
  assert(TEST_CATALOG.engines.find((engine) => engine.id === 'hidream-o1')?.license?.name === 'MIT' && TEST_CATALOG.engines.find((engine) => engine.id === 'ideogram4')?.license?.name === 'Ideogram Non-Commercial Model Agreement', 'each names its licence')
})

test('MiniMax H3 Image names its INT8 ConvRot DiT as the standard model, runs 6 steps to draw and to edit, and names its licence', async () => {
  const { loadWorkflow } = await import('../../src/server/comfy/workflows.ts')
  const h3 = await imageModelCatalog('minimax-h3-image', { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: fakeWeightroom({}) })
  assert(h3.defaultModel === 'minimax-h3-image/minimax_h3_image_pruned_bf16.safetensors' && h3.standardModel?.name === h3.defaultModel && !h3.standardModel.installed, 'the pinned DiT is the standard model, not installed yet')
  assert(h3.defaultSteps === 6 && h3.editSteps === 6, '6 steps to draw and to edit')
  assert(TEST_CATALOG.engines.find((engine) => engine.id === 'minimax-h3-image')?.license?.name === 'MiniMax-H3-Image Community License Agreement', 'it names its licence')
})

test('a converted copy is never an option: its source is chosen, and the engine asks Weightroom for the copy by the source\'s name', async () => {
  const source = summary({ name: 'Pixel Qwen', kind: 'diffusion-model', family: 'qwen-image-2.1', links: [link('diffusion_models', 'qwen-image/pixel.safetensors')] })
  const copy = summary({ name: 'Pixel Qwen', kind: 'diffusion-model', family: 'qwen-image-2.1', links: [link('diffusion_models', 'qwen-image/pixel.int8-convrot.safetensors')], derivedFrom: { record: source.id, recipe: 'int8-convrot' } })
  const pages = { 'comfyui/qwen-image-2.1|diffusion-model': [source, copy] }
  const catalog = await imageModelCatalog('qwen-image', { catalog: async () => TEST_CATALOG, loadWorkflow: workflows, weightroom: fakeWeightroom(pages) })
  assert(catalog.models.map((model) => model.name).join() === 'qwen-image/pixel.safetensors', JSON.stringify(catalog.models))
  const asked: string[] = []
  const answers = [
    { state: 'converting', format: 'INT8 ConvRot', job: { progress: { bytesDone: 5, bytesTotal: 20 } } },
    { state: 'present', record: { id: copy.id, links: copy.links } },
  ]
  const weightroom = () => ({ ...fakeWeightroom(pages)(), variant: async (id: string, recipe: string) => { asked.push(`${id}|${recipe}`); return answers.shift() } }) as unknown as WeightroomClient
  const engine = engineRegistry(TEST_CATALOG).imageEngine('qwen-image')
  const deps = { catalog: async () => TEST_CATALOG, loadWorkflow: workflows, weightroom }
  const converting = await engineModelVariant(engine, 'qwen-image/pixel.safetensors', 'int8-convrot', deps)
  assert(converting?.state === 'converting' && converting.title === 'Pixel Qwen' && converting.format === 'INT8 ConvRot' && converting.progress?.value === 5 && converting.progress.max === 20, JSON.stringify(converting))
  const present = await engineModelVariant(engine, 'qwen-image/pixel.safetensors', 'int8-convrot', deps)
  assert(present?.state === 'present' && present.name === 'qwen-image/pixel.int8-convrot.safetensors', JSON.stringify(present))
  assert(asked.length === 2 && asked[0] === `${source.id}|int8-convrot`, asked.join())
  assert(await engineModelVariant(engine, 'qwen-image/pixel.int8-convrot.safetensors', 'int8-convrot', deps) === null, 'a copy is not converted again')
  assert(await engineModelVariant(engine, 'qwen-image/unknown.safetensors', 'int8-convrot', deps) === null, 'a name Weightroom does not have runs as it is')
})

/** The shipped H3 video engine, narrowed to the video runtime (its presets and licence line are video fields). */
function h3Engine() {
  const engine = TEST_CATALOG.engines.find((item) => item.id === 'minimax-h3')
  assert(engine && engine.runtime === 'comfyui-video', 'the shipped catalog declares the H3 video engine')
  return engine
}

test('the shipped H3 engine names its licence and carries the ladder: Sketch, Blocking, Take, Final, then the kept presets, every sparse block verbose', () => {
  const engine = h3Engine()
  assert(engine.license?.name === 'MiniMax H3 Community License Agreement' && engine.license.url === 'https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE' && engine.license.note === 'Made with MiniMax H3', JSON.stringify(engine.license))
  const presets = engine.h3Presets ?? []
  assert(presets.map((preset) => preset.id).join() === 'sketch,blocking,take,final,draft,review,turbo-nsfw,dense-final,master,fasth3', presets.map((preset) => preset.id).join())
  // Turbo NSFW: Scratch's mode as a take preset, the 8-step turbo LoRAs at 0.55 over 12 dense steps
  const turbo = presets.find((preset) => preset.id === 'turbo-nsfw')!
  assert(turbo.frames.steps === 12 && turbo.references.steps === 12 && turbo.frames.sparse === null && [...turbo.frames.loras, ...turbo.references.loras].every((lora) => lora.strength === 0.55), JSON.stringify(turbo))
  const blocks = presets.flatMap((preset) => [preset.frames.sparse, preset.references.sparse])
  assert(blocks.some((block) => block !== null) && blocks.every((block) => block === null || block.verbose === true), 'every sparse block logs whether its kernel ran')
})

test('the ladder samples as the plan sets it: Blocking 12 steps on 0.8 turbo LoRAs, Take 20 steps with none, Final dense, the 8-step Frames presets on the 768p file at 6/3, no 544p file', () => {
  const engine = h3Engine()
  const presets = engine.h3Presets ?? []
  const preset = (id: string) => presets.find((item) => item.id === id)!
  const blocking = preset('blocking')
  assert(blocking.frames.steps === 12 && blocking.references.steps === 12, 'Blocking takes 12 steps')
  assert(blocking.frames.loras.map((lora) => `${lora.name}@${lora.strength}`).join() === 'minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors@0.8', 'the Frames task runs the 8-step turbo LoRA at 0.8')
  assert(blocking.references.loras.map((lora) => `${lora.name}@${lora.strength}`).join() === 'minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors@0.8', 'the References task runs its 8-step turbo LoRA at 0.8')
  const take = preset('take')
  assert(take.frames.steps === 20 && take.references.steps === 20 && take.frames.loras.length === 0 && take.references.loras.length === 0, 'Take: 20 steps, no LoRA')
  assert(take.frames.sparse?.start === 0.4 && take.frames.sparse?.end === 0.9 && take.references.sparse?.start === 0.4 && take.references.sparse?.end === 0.9, 'Take: sparse attention from 40% to 90% of the steps')
  const final = preset('final')
  assert(final.frames.steps === 25 && final.references.steps === 25 && final.frames.sparse === null && final.references.sparse === null, 'Final: 25 steps, dense')
  for (const id of ['blocking', 'draft', 'review']) {
    const frames = preset(id).frames
    assert(frames.loras[0]?.stage === 'minimax-h3-fl2va-turbo-8-768' && JSON.stringify(frames.shift) === '{"video":6,"audio":3}', `${id}: Frames on the 768p file at shift 6/3`)
  }
  assert(!JSON.stringify(engine).includes('minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16'), 'no shipped H3 setting names the 544p 8-step Frames file')
})

test('Qwen-Image\'s model role takes GGUF beside safetensors, safetensors first', () => {
  const qwen = TEST_CATALOG.engines.find((engine) => engine.id === 'qwen-image')
  assert(JSON.stringify(qwen?.roles.find((role) => role.role === 'model')?.formats) === '["safetensors","gguf"]', 'the model role accepts safetensors and gguf')
})

test('FLUX 3 Klein lists only 4B text encoders, and the uncensored one only where NSFW is allowed', async () => {
  const { modelPolicyFor } = await import('../../src/server/models-policy/policy.ts')
  const pages = {
    'comfyui/flux3-klein|text-encoder': [
      summary({ name: 'qwen3vl_4b_bf16', kind: 'text-encoder', family: 'qwen3-vl', source: 'hf', links: [link('text_encoders', 'qwen3vl_4b_bf16.safetensors')] }),
      summary({ name: 'qwen3vl_8b_int8_convrot', kind: 'text-encoder', family: 'qwen3-vl', source: 'hf', links: [link('text_encoders', 'qwen3vl_8b_int8_convrot.safetensors')] }),
      summary({ name: 'Sakura uncensored', kind: 'text-encoder', family: 'qwen3-vl', source: 'hf', nsfw: true, links: [link('text_encoders', 'Sakura-TextEncoder-Qwen3VL-4B-Uncensored-bf16-8.27GiB.safetensors')] }),
    ],
  }
  const families = { ...taxonomy, families: [...taxonomy.families, { id: 'qwen3-vl', label: 'Qwen3-VL', modality: 'text', aliases: {} }] } as unknown as Taxonomy
  const client = () => ({ ...fakeWeightroom(pages)(), taxonomy: async () => families })
  const read = (nsfw: boolean) => imageModelCatalog('flux3-klein', {
    catalog: async () => TEST_CATALOG, loadWorkflow: workflows, standardModel: async () => null, weightroom: client, policy: async () => modelPolicyFor({ nsfw }),
  })
  const off = await read(false)
  assert(off.textEncoders?.map((one) => one.name).join() === 'qwen3vl_4b_bf16.safetensors', JSON.stringify(off.textEncoders))
  assert(off.blocked?.some((one) => one.name === 'Sakura-TextEncoder-Qwen3VL-4B-Uncensored-bf16-8.27GiB.safetensors'), 'a hidden encoder is named so a saved choice of it can be refused')
  const on = await read(true)
  assert(on.textEncoders?.map((one) => one.name).join() === 'qwen3vl_4b_bf16.safetensors,Sakura-TextEncoder-Qwen3VL-4B-Uncensored-bf16-8.27GiB.safetensors', JSON.stringify(on.textEncoders))
})
