import { test } from 'bun:test'
import * as v from 'valibot'
import { join } from 'node:path'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import { planEdit, planGeneration } from '../../src/lib/image-inference/plan.ts'
import {
  createRefineChoiceSchema, looksRealistic, modelLookOf, outputSize, parseSecondPass, refineChoiceOf, refinedSize, refineOfParameters, refineParameters, refineStages, resolveRefine, resolveUpscaler, type RefineSettings, upscalerLabel, UPSCALER_FILES, UPSCALER_STAGE,
} from '../../src/lib/image-inference/refine.ts'
import { loadWorkflow, resolveGraph, resolveParameters } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { prompting, sdxlEngine } from '../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function throws(operation: () => unknown, match?: string) {
  try { operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const DEFAULT: RefineSettings = { scale: 1.5, strength: 0.35, upscaler: 'art', steps: null }
const ratio = (size: { width: number; height: number }) => size.width / size.height
type Values = Record<string, string | number | boolean | null>

test('the second pass keeps the drawn shape exactly where a size of that shape fits the scale', () => {
  const h3 = { width: 1344, height: 768 }
  const half = refinedSize(h3, 1.5)
  assert(half.width === 2016 && half.height === 1152 && ratio(half) === ratio(h3), `${half.width}×${half.height}`)
  const twice = refinedSize(h3, 2)
  assert(twice.width === 2688 && twice.height === 1536 && ratio(twice) === ratio(h3), `${twice.width}×${twice.height}`)
  const portrait = refinedSize({ width: 832, height: 1216 }, 1.5)
  assert(portrait.width === 1248 && portrait.height === 1824, `${portrait.width}×${portrait.height}`)
  assert(refinedSize({ width: 1024, height: 1024 }, 1.5).width === refinedSize({ width: 1024, height: 1024 }, 1.5).height, 'a square stays square')
  // a scale the exact shape has no size for within 4% falls back to each side on its own step
  const odd = refinedSize({ width: 832, height: 1216 }, 1.4)
  assert(odd.width % 16 === 0 && odd.height % 16 === 0 && Math.abs(ratio(odd) / ratio({ width: 832, height: 1216 }) - 1) < 0.01, `${odd.width}×${odd.height}`)
  // sides snap to the step asked for
  const wide = refinedSize(h3, 1.5, 64)
  assert(wide.width % 64 === 0 && wide.height % 64 === 0, `${wide.width}×${wide.height}`)
})

test('a second pass past the policy\'s largest image is refused with the way out; without one the size is the drawn one', () => {
  const bounds = { max: 4096, multiple: 16 }
  const size = outputSize({ width: 1344, height: 768 }, { scale: 3 }, bounds)
  assert(size.width === 4032 && size.height === 2304, `${size.width}×${size.height}`)
  throws(() => outputSize({ width: 1344, height: 768 }, { scale: 3.2 }, bounds), 'past the 4096 pixel limit')
  assert(outputSize({ width: 1344, height: 768 }, null, bounds).width === 1344 && outputSize({ width: 1344, height: 768 }, undefined).height === 768)
})

test('a choice resolves against the engine\'s declared default: none follows it, off turns it off, on sets it', () => {
  assert(resolveRefine(undefined, null) === null && resolveRefine(undefined, refineChoiceOf(DEFAULT)) === null, 'an engine without a second pass has none')
  assert(JSON.stringify(resolveRefine(DEFAULT, null)) === JSON.stringify(DEFAULT) && JSON.stringify(resolveRefine(DEFAULT, undefined)) === JSON.stringify(DEFAULT))
  assert(resolveRefine(DEFAULT, { mode: 'off' }) === null)
  const set = resolveRefine(DEFAULT, { mode: 'on', scale: 2, strength: 0.4, upscaler: 'latent', steps: 12 })
  assert(set?.scale === 2 && set.strength === 0.4 && set.upscaler === 'latent' && set.steps === 12)
})

test('the choice\'s schema is bounded by the policies', () => {
  const schema = createRefineChoiceSchema(TEST_POLICIES)
  const { scale, strength } = TEST_POLICIES.images.refine
  assert(v.safeParse(schema, { mode: 'off' }).success)
  const parsed = v.parse(schema, { mode: 'on', scale: 1.5, strength: 0.35, upscaler: 'art' })
  assert(parsed.mode === 'on' && parsed.steps === null, 'steps default to none')
  assert(!v.safeParse(schema, { mode: 'on', scale: scale.min - 0.05, strength: 0.35, upscaler: 'art' }).success, 'below the scale bounds')
  assert(!v.safeParse(schema, { mode: 'on', scale: scale.max + 0.5, strength: 0.35, upscaler: 'art' }).success, 'above the scale bounds')
  assert(!v.safeParse(schema, { mode: 'on', scale: 1.5, strength: strength.max + 0.05, upscaler: 'art' }).success, 'a redraw too strong')
  assert(!v.safeParse(schema, { mode: 'on', scale: 1.5, strength: 0.35, upscaler: 'fast' }).success, 'an upscaler it does not know')
  assert(!v.safeParse(schema, { mode: 'on', scale: 1.5, strength: 0.35, upscaler: 'art', steps: TEST_POLICIES.images.steps.max + 1 }).success, 'steps follow the steps policy')
})

test('a second pass written in words is read against the one in use', () => {
  const policies = TEST_POLICIES
  const choice = (text: string, current: Parameters<typeof parseSecondPass>[2] = null) => parseSecondPass(text, DEFAULT, current, policies)
  assert('choice' in choice('off') && (choice('off') as { choice: { mode: string } }).choice.mode === 'off')
  assert((choice('default') as { choice: unknown }).choice === null)
  assert((choice('on', { mode: 'off' }) as { choice: unknown }).choice === null, 'on after off is the engine\'s own')
  const wider = (choice('2 0.4 photo') as { choice: { mode: 'on'; scale: number; strength: number; upscaler: string } }).choice
  assert(wider.mode === 'on' && wider.scale === 2 && wider.strength === 0.4 && wider.upscaler === 'photo')
  const keptStrength = (choice('1.75', refineChoiceOf({ ...DEFAULT, strength: 0.3 })) as { choice: { scale: number; strength: number } }).choice
  assert(keptStrength.scale === 1.75 && keptStrength.strength === 0.3, 'what the words do not name stays')
  assert((choice('1.5 0.35 art') as { choice: unknown }).choice === null, 'the engine\'s own settings are stored as none')
  assert('error' in choice('9'), 'the scale is bounded')
  assert('error' in choice('1.5 0.99'), 'so is the strength')
  assert('error' in choice('sharper'), 'an unknown word is refused')
  assert('error' in parseSecondPass('2', undefined, null, policies), 'an engine without a second pass says so')
})

test('a run plans its second pass beside the first pass\'s size and sampling, and none without one', () => {
  const input = { prompt: '1girl', width: 1344, height: 768, seed: 7, steps: 28 }
  const plain = planGeneration(sdxlEngine(), input)
  assert(!Object.keys(plain.parameters).some((key) => key.startsWith('refine_')), 'no second pass: no refine parameters')
  const art = planGeneration(sdxlEngine({ refine: DEFAULT }), input).parameters
  assert(art.width === 1344 && art.height === 768 && art.steps === 28, 'the drawn size stays the first pass\'s')
  assert(art.refine_scale === 1.5 && art.refine_width === 2016 && art.refine_height === 1152 && art.refine_strength === 0.35 && art.refine_steps === 28, JSON.stringify(art))
  assert(art.refine_model === UPSCALER_FILES.art && art.sampler === 'euler_ancestral' && art.cfg === 5, 'the art upscaler model, the first pass\'s sampler and cfg')
  const latent = planGeneration(sdxlEngine({ refine: { ...DEFAULT, upscaler: 'latent', steps: 12 } }), input).parameters
  assert(!('refine_model' in latent) && latent.refine_steps === 12, 'the latent upscale loads no model; the pass\'s own steps win')
  throws(() => planGeneration(sdxlEngine({ refine: { ...DEFAULT, scale: 3 } }), { ...input, bounds: { max: 3000, multiple: 16 } }), 'past the 3000 pixel limit')
  const edit = planEdit({ ...sdxlEngine({ refine: DEFAULT }), edit: sdxlEngine() }, { mode: 'img2img', prompt: '1girl', denoise: 0.4, seed: 1 })
  assert(!Object.keys(edit.parameters).some((key) => key.startsWith('refine_')), 'edits never make a second pass')
})

test('the planned parameters read back as the second pass, and an upscale model asks for its stage', () => {
  const parameters = refineParameters({ ...DEFAULT, upscaler: 'photo' }, { width: 2016, height: 1152 }, 28)
  const back = refineOfParameters(parameters)
  assert(back?.settings.upscaler === 'photo' && back.settings.scale === 1.5 && back.output.width === 2016 && back.output.height === 1152, JSON.stringify(back))
  assert(refineOfParameters({ width: 832, height: 1216 }) === null, 'a run without one has none')
  assert(refineOfParameters(refineParameters({ ...DEFAULT, upscaler: 'latent' }, { width: 2016, height: 1152 }, 28))?.settings.upscaler === 'latent')
  assert(refineStages(parameters).join() === UPSCALER_STAGE && refineStages(refineParameters({ ...DEFAULT, upscaler: 'latent' }, { width: 2016, height: 1152 }, 28)).length === 0)
})

test('SDXL declares its default second pass, its workflows run it, and engines without one get none', async () => {
  const registry = engineRegistry(TEST_CATALOG)
  const sdxl = registry.imageEngine('sdxl')
  assert(sdxl.refine?.scale === 1.5 && sdxl.refine.strength === 0.35 && sdxl.refine.upscaler === 'auto', JSON.stringify(sdxl.refine))
  for (const engine of registry.image.filter((item) => item.refine)) {
    const workflows = [engine.workflows.generate, ...(engine.control ? [engine.control.workflow] : [])]
    for (const name of workflows) {
      const declared = Object.keys((await loadWorkflow(name, directory)).parameters)
      for (const parameter of ['refine_scale', 'refine_width', 'refine_height', 'refine_strength', 'refine_steps', 'refine_model']) assert(declared.includes(parameter), `${name} declares ${parameter}`)
    }
  }
  assert(registry.imageEngine('qwen-image').refine === undefined, 'only SDXL has one now')
  const base: ImageInferenceConfig = { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' } }
  const resolve = (config: ImageInferenceConfig) => resolveImageInference(config, () => null, prompting)
  assert(resolve(base).refine?.scale === 1.5 && resolve({ ...base, refine: null }).refine?.upscaler === 'auto', 'none follows the engine\'s default')
  assert(resolve({ ...base, refine: { mode: 'off' } }).refine === null, 'an explicit off wins over the default')
  assert(resolve({ ...base, refine: refineChoiceOf({ ...DEFAULT, scale: 2 }) }).refine?.scale === 2)
  assert(resolve(base).edit.refine === null, 'edits never have one')
  assert(resolve({ ...base, engine: 'qwen-image', refine: refineChoiceOf(DEFAULT) }).refine === null, 'an engine without a second pass ignores the choice')
})

test('the SDXL workflows run the second pass on the latent or on an upscaled picture, with the first pass\'s seed and sampling', async () => {
  for (const name of ['sdxl-generate', 'sdxl-control']) {
    const workflow = await loadWorkflow(name, directory)
    const off = resolveGraph(workflow, resolveParameters(workflow, { prompt: '1girl', model: 'a.safetensors' }, () => 3) as Values)
    assert(!off['20'] && !off['21'] && !off['22'] && !off['23'] && !off['24'] && !off['25'] && !off['26'], `${name}: no second pass nodes without refine_scale`)
    assert(JSON.stringify(off['15'].inputs.images) === '["14",0]', `${name}: the first pass's decode is the output`)

    const latent = resolveGraph(workflow, resolveParameters(workflow, { prompt: '1girl', model: 'a.safetensors', refine_scale: 1.5, refine_width: 2016, refine_height: 1152, refine_strength: 0.3, refine_steps: 20 }, () => 3) as Values)
    assert(latent['20'].class_type === 'LatentUpscale' && latent['20'].inputs.width === 2016 && latent['20'].inputs.height === 1152 && JSON.stringify(latent['20'].inputs.samples) === '["13",0]', `${name}: the latent is enlarged to the exact target`)
    assert(!latent['21'] && !latent['22'] && !latent['23'] && !latent['24'], `${name}: no upscale model`)
    const second = latent['25'].inputs
    assert(latent['25'].class_type === 'KSampler' && JSON.stringify(second.latent_image) === '["20",0]' && second.denoise === 0.3 && second.steps === 20, `${name}: a second sampler on the enlarged latent`)
    assert(second.seed === latent['13'].inputs.seed && second.cfg === latent['13'].inputs.cfg && second.sampler_name === latent['13'].inputs.sampler_name && second.scheduler === latent['13'].inputs.scheduler, `${name}: same seed, cfg, sampler and scheduler`)
    assert(JSON.stringify(second.model) === JSON.stringify(latent['13'].inputs.model) && JSON.stringify(second.positive) === '["10",0]' && JSON.stringify(second.negative) === '["11",0]', `${name}: same model chain and plain conditioning`)
    assert(latent['26'].class_type === 'VAEDecodeTiled' && JSON.stringify(latent['26'].inputs.samples) === '["25",0]' && JSON.stringify(latent['15'].inputs.images) === '["26",0]', `${name}: decoded tiled, and that is the output`)

    const model = resolveGraph(workflow, resolveParameters(workflow, { prompt: '1girl', model: 'a.safetensors', loras: [{ name: 'x.safetensors', strength: 0.6 }], refine_scale: 1.5, refine_width: 2016, refine_height: 1152, refine_model: UPSCALER_FILES.art }, () => 3) as Values)
    assert(model['21'].inputs.model_name === UPSCALER_FILES.art && JSON.stringify(model['22'].inputs.image) === '["14",0]', `${name}: the first pass is decoded and enlarged by the upscale model`)
    assert(model['23'].inputs.width === 2016 && model['23'].inputs.height === 1152 && JSON.stringify(model['23'].inputs.image) === '["22",0]', `${name}: scaled to the exact target`)
    assert(model['24'].class_type === 'VAEEncodeTiled' && JSON.stringify(model['24'].inputs.pixels) === '["23",0]' && JSON.stringify(model['25'].inputs.latent_image) === '["24",0]', `${name}: encoded again and sampled`)
    assert(JSON.stringify(model['25'].inputs.model) === '["2_0",0]', `${name}: through the LoRA chain`)
    assert(Object.values(model).every((node) => !('_when' in node) && !('_otherwise' in node)), `${name}: the markers never reach ComfyUI`)
  }
})

test('the upscaler is decided from the checkpoint: photo for a realistic one, art for the rest, as chosen otherwise', () => {
  assert(looksRealistic({ tags: ['base model', 'realistic'] }) && looksRealistic({ tags: ['Photorealistic'] }) && looksRealistic({ tags: ['realism'] }) && looksRealistic({ tags: ['photography'] }), 'realism tags')
  assert(looksRealistic({ tags: ['anime'], summary: 'A photo-realistic Illustrious merge with natural skin.' }), 'the profile\'s summary says so')
  assert(!looksRealistic({ tags: ['anime', 'style', 'illustrious'] }) && !looksRealistic(null) && !looksRealistic({}), 'anime, and nothing known')
  assert(!looksRealistic({ tags: ['semi-realistic', 'surrealism', 'unrealistic'] }) && !looksRealistic({ tags: ['anime'], summary: 'Not photorealistic: flat colors.' }), 'semi-realistic and negations are not realism')
  assert(resolveUpscaler('auto', { tags: ['realistic'] }) === 'photo' && resolveUpscaler('auto', { tags: ['anime'] }) === 'art' && resolveUpscaler('auto', undefined) === 'art')
  assert(resolveUpscaler('art', { tags: ['realistic'] }) === 'art' && resolveUpscaler('photo', null) === 'photo' && resolveUpscaler('latent', null) === 'latent', 'an explicit choice is kept')
  assert(upscalerLabel('auto', { tags: ['realistic'] }) === 'photo upscaler, automatic' && upscalerLabel('auto') === 'automatic upscaler' && upscalerLabel('latent') === 'latent upscale')
})

test('an automatic second pass enlarges with the model the checkpoint\'s facts pick, and records that model', () => {
  const input = { prompt: '1girl', width: 1344, height: 768, seed: 7, steps: 28 }
  const auto: RefineSettings = { ...DEFAULT, upscaler: 'auto' }
  const real = planGeneration(sdxlEngine({ refine: auto, model: { name: 'sdxl/real.safetensors', title: null, family: 'illustrious', tags: ['realistic'] } }), input).parameters
  const anime = planGeneration(sdxlEngine({ refine: auto, model: { name: 'sdxl/nova.safetensors', title: null, family: 'illustrious', tags: ['anime'] } }), input).parameters
  const summed = planGeneration(sdxlEngine({ refine: auto, profile: { schema: 1, model: 'm', at: '', inputs: '', summary: 'A photorealistic checkpoint.' } }), input).parameters
  assert(real.refine_model === UPSCALER_FILES.photo && anime.refine_model === UPSCALER_FILES.art && summed.refine_model === UPSCALER_FILES.photo, `${real.refine_model}, ${anime.refine_model}, ${summed.refine_model}`)
  assert(refineOfParameters(real)?.settings.upscaler === 'photo', 'a replay reads the model that ran, never auto')
  assert(modelLookOf({ model: { tags: undefined, docs: { tags: ['realistic'] } } }).tags?.[0] === 'realistic', 'the page\'s tags when the catalog gave none')
  assert(refineParameters(auto, { width: 2016, height: 1152 }, 28, { tags: ['photography'] }).refine_model === UPSCALER_FILES.photo)
  const schema = createRefineChoiceSchema(TEST_POLICIES)
  assert(v.safeParse(schema, { mode: 'on', scale: 1.5, strength: 0.35, upscaler: 'auto' }).success, 'auto is a choice')
  const words = parseSecondPass('1.5 0.35 auto', DEFAULT, null, TEST_POLICIES) as { choice: { upscaler: string } }
  assert(words.choice.upscaler === 'auto', 'and an agent can write it')
})
