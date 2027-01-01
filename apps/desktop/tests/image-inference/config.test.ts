import { test } from 'bun:test'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import {
  inferenceEngines, parseImageInferenceConfig as parseImageInferenceConfigWith, resolveImageInference,
} from '../../src/lib/image-inference/config.ts'
import { activeImageInference } from '../../src/server/image-inference/active.ts'
import { createImageInferenceStore } from '../../src/server/image-inference/config-store.ts'
import { withSettingsFixture, TEST_CATALOG, TEST_POLICIES, TEST_IMAGE_INFERENCE as DEFAULT_IMAGE_INFERENCE } from '../support/settings.ts'
import { prompting, testDocs } from '../support/agent-docs.ts'
import { stepsFromEntries } from '../../src/lib/image-inference/loras.ts'

const parseImageInferenceConfig = (value: unknown) => parseImageInferenceConfigWith(value, TEST_CATALOG, TEST_POLICIES)

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function throws(operation: () => unknown) {
  try { operation() } catch { return }
  throw new Error('Expected operation to throw')
}

const option = (name: string, family: string | null, lineage: string[], extra: Partial<ImageModelOption> = {}): ImageModelOption =>
  ({ id: `id-${name}`, name, title: name, family, familyLabel: family, lineage, triggerWords: [], nsfw: false, ...extra })

const sdxlCatalog: ImageModelCatalog = {
  engine: 'sdxl', error: null, defaultModel: 'sdxl/nova.safetensors', standardModel: null,
  vaes: [option('sdxl/sdxl_vae.safetensors', 'sdxl', ['sdxl'], { title: 'sdxl_vae' }), option('sdxl/anime.safetensors', 'sdxl', ['sdxl'])],
  standardVae: { name: 'sdxl/sdxl_vae.safetensors', title: 'SDXL VAE (standard)', installed: true },
  models: [option('sdxl/pony.safetensors', 'pony', ['pony', 'sdxl']), option('sdxl/nova.safetensors', 'illustrious', ['illustrious', 'sdxl'], { title: 'Nova Anime XL' })],
  loras: [option('sdxl/ink.safetensors', 'illustrious', ['illustrious', 'sdxl'], { title: 'Ink style', triggerWords: ['ink sketch'] })],
}

const qwenCatalog: ImageModelCatalog = { engine: 'qwen-image', error: null, defaultModel: null, standardModel: null, models: [], loras: [option('qwen/detail.safetensors', 'qwen-image', ['qwen-image'])], vaes: [], standardVae: null }
const catalogs = (engine: string) => engine === 'sdxl' ? sdxlCatalog : qwenCatalog
const same = { use: 'generation' } as const

test('image inference configs require an explicit edit choice and reject invalid values without replacing them', () => {
  throws(() => parseImageInferenceConfig(undefined))
  throws(() => parseImageInferenceConfig({ engine: 'flux-9', model: '', loras: [], edit: same }))
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: 'a.safetensors', loras: [{ name: 'b.safetensors', strength: 0.7 }], edit: same }).loras[0]?.strength === 0.7)
  // the legacy single `lora` field is still accepted on input, and normalized into `loras` (no `lora` key on the output).
  const legacy = parseImageInferenceConfig({ engine: 'sdxl', model: 'a.safetensors', lora: { name: 'b.safetensors', strength: 0.7 }, edit: same })
  assert(legacy.loras.length === 1 && legacy.loras[0].strength === 0.7 && !('lora' in legacy))
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: 'a.safetensors', lora: null, edit: same }).loras.length === 0)
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: '../../etc/passwd', loras: [], edit: same }))
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [{ name: 'b', strength: 3 }], edit: same }))
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [{ name: '', strength: 1 }], edit: same }))
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [{ name: 'dup', strength: 1 }, { name: 'dup', strength: 0.5 }], edit: same }), 'duplicate LoRA names are rejected')
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: Array.from({ length: 8 }, (_, index) => ({ name: `l${index}`, strength: 0.2 })), edit: same }).loras.length === 8, 'stacks have no cap (past the experimental size they only warn)')
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], extra: true, edit: same }))
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [] }))
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: ' sdxl/a.safetensors ', loras: [], edit: same }).model === 'sdxl/a.safetensors')
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], edit: { use: 'engine', engine: 'flux-9', model: '', loras: [] } }))
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], edit: { use: 'other' } }))
})

test('image inference edit engines follow the explicit choice across generation engine changes', () => {
  assert(DEFAULT_IMAGE_INFERENCE.edit.use === 'generation')
  const configured = parseImageInferenceConfig({ engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], edit: { use: 'engine', engine: 'qwen-image', model: '', loras: [] } })
  assert(configured.edit.use === 'engine' && configured.edit.engine === 'qwen-image' && configured.edit.model === '' && configured.edit.loras.length === 0)
  const changedGeneration = parseImageInferenceConfig({ ...configured, engine: 'qwen-image' })
  // compared field by field: the one-time LoRA strength upgrade (`loraStrengthFollows`) may sit at another place among the keys
  const sorted = (value: object) => JSON.stringify(value, Object.keys(value).sort())
  assert(sorted(changedGeneration.edit) === sorted(configured.edit), `generation changes do not reinterpret an explicit edit setting: ${JSON.stringify(configured.edit)} → ${JSON.stringify(changedGeneration.edit)}`)
  const redraw = parseImageInferenceConfig({ engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], edit: same })
  assert(redraw.edit.use === 'generation' && inferenceEngines(redraw).join() === 'sdxl', 'SDXL re-draws when chosen')
  assert(inferenceEngines(configured).join() === 'sdxl,qwen-image')

  const active = resolveImageInference({ ...configured, loras: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.5 }]), edit: { use: 'engine', engine: 'qwen-image', model: '', loras: stepsFromEntries([{ name: 'qwen/detail.safetensors', strength: 0.6 }]), vae: '' } }, catalogs, prompting)
  assert(active.engine === 'sdxl' && active.loras[0]?.name === 'sdxl/ink.safetensors' && active.preset.id === 'illustrious')
  assert(active.edit.engine === 'qwen-image' && active.edit.model.name === null && active.edit.preset.id === 'qwen-image' && active.edit.loras[0]?.strength === 0.6, 'edits resolve against their own engine')
  const shared = resolveImageInference({ ...redraw, loras: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.5 }]) }, catalogs, prompting)
  assert(shared.edit.engine === 'sdxl' && shared.edit.model.name === 'sdxl/nova.safetensors' && shared.edit.loras[0]?.title === 'Ink style', 'same as generation: same model and LoRA stack')
})

test('a config resolves against the catalog: default model, family preset, LoRA stack trigger words', () => {
  const chosen = resolveImageInference({ engine: 'sdxl', model: 'sdxl/pony.safetensors', loras: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.5 }]), vae: '', edit: same }, catalogs, prompting)
  assert(chosen.preset.id === 'pony' && chosen.model.family === 'pony' && chosen.loras[0]?.triggerWords.join() === 'ink sketch' && chosen.loras[0].title === 'Ink style')
  const empty = resolveImageInference({ engine: 'sdxl', model: '', loras: [], vae: '', edit: same }, catalogs, prompting)
  assert(empty.model.name === 'sdxl/nova.safetensors' && empty.preset.id === 'illustrious' && empty.model.title === 'Nova Anime XL', 'an empty choice runs the default')
  const offline = resolveImageInference({ engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: stepsFromEntries([{ name: 'gone.safetensors', strength: 1 }]), vae: '', edit: same }, () => null, prompting)
  assert(offline.model.name === 'sdxl/nova.safetensors' && offline.preset.id === 'sdxl' && offline.loras[0]?.triggerWords.length === 0, 'without weightroom the names stay and the engine preset applies')
  const qwen = resolveImageInference(DEFAULT_IMAGE_INFERENCE, () => null, prompting)
  assert(qwen.engine === 'qwen-image' && qwen.model.name === null && qwen.preset.id === 'qwen-image')
  const stack = resolveImageInference({ engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.8 }, { name: 'other.safetensors', strength: 0.3 }]), vae: '', edit: same }, catalogs, prompting)
  assert(stack.loras.length === 2 && stack.loras[0].title === 'Ink style' && stack.loras[1].name === 'other.safetensors' && stack.loras[1].title === null, 'a stack resolves each entry, installed or not')
})

test('SDXL VAE: the standard one by default once installed, the checkpoint\'s own on request or until then, or a chosen one', () => {
  const base = { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], edit: same } as const
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], edit: same }).vae === '', 'an unspecified VAE uses the engine standard')
  assert(resolveImageInference({ ...base, vae: '' }, catalogs, prompting).vae?.name === 'sdxl/sdxl_vae.safetensors')
  const missing = (engine: string) => engine === 'sdxl' ? { ...sdxlCatalog, standardVae: { ...sdxlCatalog.standardVae!, installed: false } } : qwenCatalog
  assert(resolveImageInference({ ...base, vae: '' }, missing, prompting).vae === null, 'not installed yet: the checkpoint\'s own')
  assert(resolveImageInference({ ...base, vae: null }, catalogs, prompting).vae === null)
  const anime = resolveImageInference({ ...base, vae: 'sdxl/anime.safetensors' }, catalogs, prompting)
  assert(anime.vae?.name === 'sdxl/anime.safetensors' && anime.edit.vae?.name === 'sdxl/anime.safetensors', 'same-as-generation edits use the same VAE')
  assert(resolveImageInference({ ...DEFAULT_IMAGE_INFERENCE, vae: 'x.safetensors' }, catalogs, prompting).vae === null, 'engines without a VAE override ignore it')
})

test('the agent keeps its own inherited config and other workspace preferences survive', () => withSettingsFixture(async ({ engine }) => {
    await engine.update('workspace', 'workspace/settings', (value) => ({ ...value as object, nsfw: true }))
    const store = createImageInferenceStore(engine)
    assert((await store.get('image-scratchpad')).engine === 'qwen-image', 'defaults before anything is saved')
    await store.set('image-scratchpad', { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], vae: '', edit: { use: 'engine', engine: 'qwen-image', model: '', loras: [], vae: '' } })
    assert((await store.get('image-scratchpad')).model === 'sdxl/nova.safetensors')
    const saved = (await engine.read('workspace', 'workspace/settings')).value as Record<string, unknown>
    assert(saved.nsfw === true, 'unrelated workspace preferences are kept')
    assert((await createImageInferenceStore(engine).get('image-scratchpad')).engine === 'sdxl')
    await withSettingsFixture(async ({ engine: other }) => {
      assert((await createImageInferenceStore(other).get('image-scratchpad')).engine === 'qwen-image', 'another workspace inherits its own global defaults')
    })

    await store.set('image-scratchpad', { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: stepsFromEntries([{ name: 'sdxl/ink.safetensors', strength: 0.8 }]), vae: '', edit: { use: 'engine', engine: 'qwen-image', model: '', loras: [], vae: '' } })
    const asked: string[] = []
    const docs = { title: 'Ink', url: null, creator: null, baseModel: null, family: null, triggerWords: [], tags: [], text: 'Use "ink sketch" for line art.', examples: [{ prompt: '1girl, ink sketch', negative: null }], loras: [], loraSample: 0 }
    const active = await activeImageInference('image-scratchpad', testDocs, { store, catalog: async (engine) => catalogs(engine), modelDocs: async (id) => { asked.push(id); return { docs, sizes: null } } })
    assert(asked.includes('id-sdxl/ink.safetensors') && active.loras[0]?.docs === docs && active.edit.loras.length === 0, 'the LoRA stack brings its weightroom docs')
    assert(asked.includes('id-sdxl/nova.safetensors') && active.model.docs === docs, 'so does the model itself (its page and example prompts)')
    assert(active.engine === 'sdxl' && active.preset.id === 'illustrious', 'runs read the saved config, resolved against the catalog')
    assert(active.edit.engine === 'qwen-image' && active.edit.preset.id === 'qwen-image', 'edits resolve against their engine\'s catalog')

    // what runs send is the preset's sampling over the workflow's own defaults: Qwen's preset sets none, so its workflow's show
    const asked2: string[] = []
    const filled = await activeImageInference('image-scratchpad', testDocs, { store, catalog: async (engine) => catalogs(engine), workflowSampling: async (workflow) => { asked2.push(workflow); return { sampler: 'euler', scheduler: 'simple', cfg: 1 } } })
    assert(filled.sampling.sampler === 'euler_ancestral' && filled.sampling.cfg === 5, 'Illustrious\'s own sampling wins over the workflow defaults')
    assert(filled.edit.sampling.sampler === 'euler' && filled.edit.sampling.cfg === 1, 'Qwen edits run (and are described with) the edit workflow\'s defaults')
    assert(asked2.join() === 'sdxl-generate,qwen-image-edit', asked2.join())
}))

test('clip skip resolves from the config, else the preset; engines without one have none', () => {
  const base = { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], vae: '', edit: same } as const
  assert(resolveImageInference({ ...base, clipSkip: null }, catalogs, prompting).clipSkip === 2, 'Illustrious samples with clip_layer -2')
  assert(resolveImageInference({ ...base, clipSkip: 1 }, catalogs, prompting).clipSkip === 1)
  assert(resolveImageInference({ ...DEFAULT_IMAGE_INFERENCE, clipSkip: 2 }, catalogs, prompting).clipSkip === null)
  assert(parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], edit: same }).clipSkip === null)
  throws(() => parseImageInferenceConfig({ engine: 'sdxl', model: 'a', loras: [], clipSkip: 0, edit: same }))
})

test('a second pass choice parses within the policies\' bounds and defaults to none; edits carry none', () => {
  const base = { engine: 'sdxl', model: 'a.safetensors', loras: [], edit: same }
  assert(parseImageInferenceConfig(base).refine === null, 'left out: the engine\'s default')
  assert(parseImageInferenceConfig({ ...base, refine: { mode: 'off' } }).refine?.mode === 'off')
  const on = parseImageInferenceConfig({ ...base, refine: { mode: 'on', scale: 2, strength: 0.4, upscaler: 'latent' } }).refine
  assert(on?.mode === 'on' && on.scale === 2 && on.steps === null && on.upscaler === 'latent')
  throws(() => parseImageInferenceConfig({ ...base, refine: { mode: 'on', scale: 0.9, strength: 0.4, upscaler: 'art' } }))
  throws(() => parseImageInferenceConfig({ ...base, refine: { mode: 'on', scale: 2, strength: 0.99, upscaler: 'art' } }))
  throws(() => parseImageInferenceConfig({ ...base, refine: { mode: 'maybe' } }))
  throws(() => parseImageInferenceConfig({ ...base, edit: { use: 'engine', engine: 'sdxl', model: '', loras: [], refine: { mode: 'off' } } }))
})
