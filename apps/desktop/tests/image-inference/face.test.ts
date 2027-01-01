import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import * as v from 'valibot'
import { join } from 'node:path'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { resolveImageInference, type ImageInferenceConfig, parseImageInferenceConfig as parseConfig } from '../../src/lib/image-inference/config.ts'
import {
  createFaceChoiceSchema, FACE_MODEL, FACE_STAGE, faceChoiceOf, faceChoiceText, faceOfParameters, faceParameters, faceStages, parseFacePass, resolveFace, type FaceSettings,
} from '../../src/lib/image-inference/face.ts'
import { engineSummary, generationGuide } from '../../src/lib/image-inference/instructions.ts'
import { planEdit, planGeneration } from '../../src/lib/image-inference/plan.ts'
import { BUILT_IN, inferenceConfigOf, mergeLevels, ownOverrides } from '../../src/plugins/image-edit/make/domain/scopes.ts'
import { carryOver } from '../../src/lib/picture-setup/resolve.ts'
import { loadWorkflow, resolveGraph, resolveParameters } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { prompting, sdxlEngine, testDocs } from '../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const DEFAULT: FaceSettings = { strength: 0.4, size: 1024, padding: 3, threshold: 0.5, feather: 5, steps: null }
type Values = Record<string, string | number | boolean | null>
const parseImageInferenceConfig = (value: unknown) => parseConfig(value, TEST_CATALOG, TEST_POLICIES)

test('a face choice resolves against the engine\'s declared default: none follows it, off turns it off, on sets it', () => {
  assert(resolveFace(undefined, null) === null && resolveFace(undefined, faceChoiceOf(DEFAULT)) === null, 'an engine without a face pass has none')
  assert(JSON.stringify(resolveFace(DEFAULT, null)) === JSON.stringify(DEFAULT) && JSON.stringify(resolveFace(DEFAULT, undefined)) === JSON.stringify(DEFAULT))
  assert(resolveFace(DEFAULT, { mode: 'off' }) === null)
  const set = resolveFace(DEFAULT, { mode: 'on', strength: 0.3, size: 768, padding: 2, threshold: 0.4, feather: 8, steps: 12 })
  assert(set?.strength === 0.3 && set.size === 768 && set.padding === 2 && set.steps === 12)
})

test('the choice\'s schema is bounded by the policies', () => {
  const schema = createFaceChoiceSchema(TEST_POLICIES)
  const bounds = TEST_POLICIES.images.face
  assert(v.safeParse(schema, { mode: 'off' }).success)
  const parsed = v.parse(schema, { mode: 'on', ...DEFAULT })
  assert(parsed.mode === 'on' && parsed.steps === null, 'steps default to none')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, strength: bounds.strength.max + 0.05 }).success, 'a redraw too strong')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, size: bounds.size.max + 8 }).success, 'a redraw too large')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, size: 1001 }).success, 'the redraw size is a multiple of 8')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, padding: bounds.padding.min - 0.1 }).success, 'padding below its bound')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, threshold: 1.5 }).success, 'a detector confidence above 1')
  assert(!v.safeParse(schema, { mode: 'on', ...DEFAULT, steps: TEST_POLICIES.images.steps.max + 1 }).success, 'steps follow the steps policy')
})

test('a face pass choice parses in a config and defaults to none; edits carry none', () => {
  const same = { use: 'generation' } as const
  const base = { engine: 'sdxl', model: 'a.safetensors', loras: [], edit: same }
  assert(parseImageInferenceConfig(base).face === null, 'left out: the engine\'s default')
  assert(parseImageInferenceConfig({ ...base, face: { mode: 'off' } }).face?.mode === 'off')
  const on = parseImageInferenceConfig({ ...base, face: { mode: 'on', ...DEFAULT, strength: 0.3 } }).face
  assert(on?.mode === 'on' && on.strength === 0.3 && on.steps === null)
  let refused = false
  try { parseImageInferenceConfig({ ...base, edit: { use: 'engine', engine: 'sdxl', model: '', loras: [], face: { mode: 'off' } } }) } catch { refused = true }
  assert(refused, 'an edit choice takes none')
})

test('a face pass in words is read against the one in use', () => {
  const choice = (text: string, current: Parameters<typeof parseFacePass>[2] = null) => parseFacePass(text, DEFAULT, current, TEST_POLICIES)
  assert((choice('off') as { choice: { mode: string } }).choice.mode === 'off')
  assert((choice('default') as { choice: unknown }).choice === null)
  assert((choice('on', { mode: 'off' }) as { choice: unknown }).choice === null, 'on after off is the engine\'s own')
  const wider = (choice('0.3 768 2.5') as { choice: FaceSettings & { mode: 'on' } }).choice
  assert(wider.mode === 'on' && wider.strength === 0.3 && wider.size === 768 && wider.padding === 2.5)
  const kept = (choice('0.25', faceChoiceOf({ ...DEFAULT, size: 768 })) as { choice: FaceSettings }).choice
  assert(kept.strength === 0.25 && kept.size === 768, 'what the words do not name stays')
  assert((choice('0.4 1024 3') as { choice: unknown }).choice === null, 'the engine\'s own settings are stored as none')
  assert('error' in choice('9') && 'error' in choice('0.4 5000') && 'error' in choice('sharper') && 'error' in choice('0.4 1024 3 1'), 'bounds and unknown words are refused')
  assert('error' in parseFacePass('0.4', undefined, null, TEST_POLICIES), 'an engine without a face pass says so')
  assert(faceChoiceText(null) === 'the engine\'s face pass' && faceChoiceText({ mode: 'off' }) === 'no face pass' && faceChoiceText(faceChoiceOf(DEFAULT)).startsWith('face pass strength 0.4'))
})

test('SDXL declares its default face pass, its workflows run it, and the detector is in the manifest', async () => {
  const registry = engineRegistry(TEST_CATALOG)
  const sdxl = registry.imageEngine('sdxl')
  assert(JSON.stringify(sdxl.face) === JSON.stringify(DEFAULT), JSON.stringify(sdxl.face))
  for (const engine of registry.image.filter((item) => item.face)) {
    for (const name of [engine.workflows.generate, ...(engine.control ? [engine.control.workflow] : [])]) {
      const declared = Object.keys((await loadWorkflow(name, directory)).parameters)
      for (const parameter of ['face_model', 'face_strength', 'face_size', 'face_steps', 'face_padding', 'face_threshold', 'face_feather']) assert(declared.includes(parameter), `${name} declares ${parameter}`)
    }
  }
  assert(registry.imageEngine('qwen-image').face === undefined, 'only SDXL has one')
  const manifest = JSON.parse(await readFile(join(directory, '..', '..', 'models', 'comfyui.json'), 'utf8')) as { stages: Record<string, { ref: string; as: string; sha256: string; unsafe?: boolean }[]> }
  const detector = manifest.stages[FACE_STAGE]?.[0]
  assert(detector && detector.as === `ultralytics/${FACE_MODEL}` && detector.unsafe === true && /^hf:Bingsu\/adetailer@[0-9a-f]{40}:face_yolov8m\.pt$/.test(detector.ref) && /^[0-9a-f]{64}$/.test(detector.sha256), JSON.stringify(detector))
  const base: ImageInferenceConfig = { engine: 'sdxl', model: 'sdxl/nova.safetensors', loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' } }
  const resolve = (config: ImageInferenceConfig) => resolveImageInference(config, () => null, prompting)
  assert(resolve(base).face?.size === 1024 && resolve({ ...base, face: null }).face?.strength === 0.4, 'none follows the engine\'s default')
  assert(resolve({ ...base, face: { mode: 'off' } }).face === null, 'an explicit off wins over the default')
  assert(resolve({ ...base, face: faceChoiceOf({ ...DEFAULT, strength: 0.3 }) }).face?.strength === 0.3)
  assert(resolve(base).edit.face === null, 'edits never have one')
  assert(resolve({ ...base, engine: 'qwen-image', face: faceChoiceOf(DEFAULT) }).face === null, 'an engine without a face pass ignores the choice')
})

test('a run plans its face pass beside the first pass\'s steps and records it; none without one, none for edits', () => {
  const input = { prompt: '1girl', width: 1344, height: 768, seed: 7, steps: 28 }
  const plain = planGeneration(sdxlEngine(), input).parameters
  assert(!Object.keys(plain).some((key) => key.startsWith('face_')), 'no face pass: no face parameters')
  const p = planGeneration(sdxlEngine({ face: DEFAULT }), input).parameters
  assert(p.face_model === FACE_MODEL && p.face_strength === 0.4 && p.face_size === 1024 && p.face_steps === 28 && p.face_padding === 3 && p.face_threshold === 0.5 && p.face_feather === 5, JSON.stringify(p))
  assert(p.width === 1344 && p.height === 768, 'the size is unchanged')
  assert(planGeneration(sdxlEngine({ face: { ...DEFAULT, steps: 14 } }), input).parameters.face_steps === 14, 'the pass\'s own steps win')
  const both = planGeneration(sdxlEngine({ face: DEFAULT, refine: { scale: 1.5, strength: 0.35, upscaler: 'latent', steps: null } }), input).parameters
  assert(both.refine_scale === 1.5 && both.face_model === FACE_MODEL, 'beside a second pass')
  const edit = planEdit({ ...sdxlEngine({ face: DEFAULT }), edit: sdxlEngine() }, { mode: 'img2img', prompt: '1girl', denoise: 0.4, seed: 1 })
  assert(!Object.keys(edit.parameters).some((key) => key.startsWith('face_')), 'edits never make a face pass')
  assert(engineSummary(sdxlEngine({ face: DEFAULT })).endsWith(' · face pass') && !engineSummary(sdxlEngine()).includes('face pass'), 'the summary mentions it')
})

test('the planned parameters read back as the face pass, and the detector asks for its stage', () => {
  const parameters = faceParameters({ ...DEFAULT, strength: 0.3 }, 28)
  const back = faceOfParameters(parameters)
  assert(back?.strength === 0.3 && back.size === 1024 && back.steps === 28 && back.padding === 3 && back.feather === 5, JSON.stringify(back))
  assert(faceOfParameters({ width: 832, height: 1216 }) === null, 'a run without one has none')
  assert(faceStages(parameters).join() === FACE_STAGE && faceStages({ width: 1 }).length === 0)
})

test('the guide says faces are redrawn for the agent, and only while the engine has a face pass', () => {
  const on = generationGuide({ ...sdxlEngine({ face: DEFAULT }), edit: sdxlEngine() }, testDocs)
  assert(on.includes('redraws it at a size the model draws well') && on.includes('face-fixing words'), on)
  assert(!generationGuide({ ...sdxlEngine(), edit: sdxlEngine() }, testDocs).includes('face-fixing'), 'none without a face pass')
})

test('the SDXL workflows run the face pass after the second pass, or after the first pass when that is off, with the first pass\'s seed and sampling', async () => {
  for (const name of ['sdxl-generate', 'sdxl-control']) {
    const workflow = await loadWorkflow(name, directory)
    const base = { prompt: '1girl', model: 'a.safetensors', loras: [{ name: 'x.safetensors', strength: 0.6 }] }
    const off = resolveGraph(workflow, resolveParameters(workflow, base, () => 3) as Values)
    assert(!off['30'] && !off['31'], `${name}: no face nodes without face_model`)
    assert(JSON.stringify(off['15'].inputs.images) === '["14",0]', `${name}: the first pass's decode is the output`)

    const first = resolveGraph(workflow, resolveParameters(workflow, { ...base, face_model: FACE_MODEL }, () => 3) as Values)
    assert(first['30'].class_type === 'UltralyticsDetectorProvider' && first['30'].inputs.model_name === FACE_MODEL, `${name}: the detector is loaded`)
    const detailer = first['31']
    assert(detailer.class_type === 'FaceDetailer' && JSON.stringify(detailer.inputs.image) === '["14",0]' && JSON.stringify(detailer.inputs.bbox_detector) === '["30",0]', `${name}: it redraws the first pass's decode`)
    assert(JSON.stringify(first['15'].inputs.images) === '["31",0]', `${name}: and is the output`)
    assert(detailer.inputs.denoise === 0.4 && detailer.inputs.guide_size === 1024 && detailer.inputs.max_size === 1024 && detailer.inputs.bbox_crop_factor === 3 && detailer.inputs.bbox_threshold === 0.5 && detailer.inputs.feather === 5 && detailer.inputs.steps === 28, `${name}: the defaults`)
    assert(detailer.inputs.seed === first['13'].inputs.seed && detailer.inputs.cfg === first['13'].inputs.cfg && detailer.inputs.sampler_name === first['13'].inputs.sampler_name && detailer.inputs.scheduler === first['13'].inputs.scheduler, `${name}: same seed, cfg, sampler and scheduler`)
    assert(JSON.stringify(detailer.inputs.model) === '["2_0",0]' && JSON.stringify(detailer.inputs.clip) === '["3",0]' && JSON.stringify(detailer.inputs.vae) === JSON.stringify(first['14'].inputs.vae), `${name}: through the LoRA chain, the clip skip and the first pass's VAE`)
    assert(JSON.stringify(detailer.inputs.positive) === '["10",0]' && JSON.stringify(detailer.inputs.negative) === '["11",0]' && !('sam_model_opt' in detailer.inputs), `${name}: the plain prompts, no SAM`)

    const both = resolveGraph(workflow, resolveParameters(workflow, { ...base, face_model: FACE_MODEL, face_size: 768, face_strength: 0.3, refine_scale: 1.5, refine_width: 2016, refine_height: 1152 }, () => 3) as Values)
    assert(JSON.stringify(both['31'].inputs.image) === '["26",0]' && both['31'].inputs.guide_size === 768 && both['31'].inputs.denoise === 0.3, `${name}: after the second pass`)
    assert(Object.values(both).every((node) => !('_when' in node) && !('_otherwise' in node)), `${name}: the markers never reach ComfyUI`)
  }
})

test('a face pass is a setup field: it comes down from a folder, a value equal to the inherited one is not stored, runs read it, and it stays behind on another engine', () => {
  const folder = { ref: { kind: 'folder' as const, id: 'f1', label: 'Elves' }, config: { engine: 'sdxl', face: { mode: 'off' as const } } }
  const merged = mergeLevels([folder])
  assert(merged.value.face?.mode === 'off' && merged.sources.face?.kind === 'folder' && BUILT_IN.face === null, 'the folder\'s choice comes down; no level sets it: the engine\'s default')
  const setup = { inherited: merged.value, inheritedEngine: 'sdxl' }
  assert(Object.keys(ownOverrides(merged.value, setup)).length === 0, 'equal to the inherited one: nothing stored')
  assert(JSON.stringify(ownOverrides({ ...merged.value, face: faceChoiceOf(DEFAULT) }, setup)) === JSON.stringify({ face: faceChoiceOf(DEFAULT) }), 'a different choice is stored')
  assert(inferenceConfigOf(merged.value).face?.mode === 'off' && inferenceConfigOf(merged.value).engine === 'sdxl', 'runs read it from the resolved setup')
  const config = { face: { mode: 'off' as const }, edit: { use: 'generation' as const } }
  const carried = carryOver(config)
  assert(carried !== null && !('face' in carried) && carried.edit?.use === 'generation', 'on another engine the face pass belongs to the old engine; the edit choice carries')
})
