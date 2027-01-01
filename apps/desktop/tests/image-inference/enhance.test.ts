import { test } from 'bun:test'
import { join } from 'node:path'
import { planEnhance, planResize } from '../../src/lib/image-inference/plan.ts'
import { editSizeText, parseTarget, targetBox } from '../../src/plugins/image-edit/domain/sizes.ts'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowValue } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { defaultInference, recipeInference } from '../support/agent-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function throws(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const PNG = { name: 'a.png', bytes: new Uint8Array([1, 2, 3]) }

/** The default (Qwen) inference with the enhance workflow its engine declares (the catalog names it `qwen-image-enhance`). */
function enhancing(base: ReturnType<typeof defaultInference> = defaultInference()) {
  return { ...base, definition: { ...base.definition, workflows: { ...base.definition.workflows, enhance: 'qwen-image-enhance' } } }
}

const input = { width: 2048, height: 1536, crop: false, strength: 0.3, steps: 12, seed: 7, refineMegapixels: 4.3 }

test('an enhancement is planned on the engine\'s enhance workflow, with the redraw on and no LoRAs', () => {
  const base = defaultInference()
  const withLoras = { ...enhancing(base), loraTree: [{ kind: 'base' as const, name: 'style.safetensors', strength: 0.8 }], loras: [{ name: 'style.safetensors', strength: 0.8, title: null, triggerWords: [] }] }
  const run = planEnhance(withLoras, { ...input, prompt: '  Bring out the fabric.  ' })
  assert(run.workflow === 'qwen-image-enhance', run.workflow)
  assert(run.parameters.refine === true && run.parameters.denoise === 0.3 && run.parameters.steps === 12 && run.parameters.seed === 7, JSON.stringify(run.parameters))
  assert(run.parameters.width === 2048 && run.parameters.height === 1536 && !('crop' in run.parameters), 'a box with the picture\'s shape does not crop')
  assert((run.parameters.loras as unknown[]).length === 0, 'enhancing never applies the board\'s LoRAs')
  assert(run.parameters.sampler === 'euler' && run.parameters.scheduler === 'simple', 'euler and simple unless the model\'s recipe names a scheduler')
  assert(run.parameters.prompt === 'Bring out the fabric.', 'the prompt is trimmed; left out, the workflow\'s own stands')
  assert(!('prompt' in planEnhance(enhancing(), input).parameters))
})

test('a strength of 0 is the upscale alone and loads no model; a target above the redraw cap redraws smaller, then upscales again', () => {
  const none = planEnhance(enhancing(), { ...input, strength: 0 })
  assert(none.parameters.refine === false && !('model' in none.parameters) && !('denoise' in none.parameters) && none.parameters.second_pass === undefined, JSON.stringify(none.parameters))
  assert(none.parameters.refine_width === 2048 && none.parameters.refine_height === 1536, 'no redraw: one pass straight to the target')
  const big = planEnhance(enhancing(), { ...input, width: 4096, height: 4096 })
  const { refine_width: rw, refine_height: rh } = big.parameters as { refine_width: number; refine_height: number }
  assert(big.parameters.refine === true && big.parameters.second_pass === true && big.parameters.denoise === 0.3, JSON.stringify(big.parameters))
  assert(rw === rh && rw % 32 === 0 && rw * rh <= 4.3e6 && rw >= 2048, `redraw size ${rw}x${rh}`)
  const wide = planEnhance(enhancing(), { ...input, width: 6144, height: 3456 }).parameters as { refine_width: number; refine_height: number }
  assert(wide.refine_width % 32 === 0 && wide.refine_height % 32 === 0 && wide.refine_width * wide.refine_height <= 4.3e6 && Math.abs(wide.refine_width / wide.refine_height - 16 / 9) < 0.05, `${wide.refine_width}x${wide.refine_height}`)
  const edge = planEnhance(enhancing(), { ...input, width: 2048, height: 2048 })
  assert(edge.parameters.refine === true && edge.parameters.second_pass === false && edge.parameters.refine_width === 2048, '4.19 MP is still under 4.3: one pass')
  assert(planEnhance(enhancing(), { ...input, crop: true }).parameters.crop === 'center')
})

test('the upscaler file is sent when named, else the workflow\'s own photo upscaler stands', () => {
  assert(!('upscaler' in planEnhance(enhancing(), input).parameters))
  assert(planEnhance(enhancing(), { ...input, upscaler: '4xHFA2k_ludvae_realplksr_dysample.safetensors' }).parameters.upscaler === '4xHFA2k_ludvae_realplksr_dysample.safetensors')
  assert(planEnhance(enhancing(), { ...input, strength: 0, upscaler: 'x.safetensors' }).parameters.upscaler === 'x.safetensors', 'also without the redraw')
})

test('a model recipe that names a scheduler is used; an engine without an enhance workflow, or a strength outside 0..1, is refused', () => {
  const named = enhancing(recipeInference({ modelSampling: { steps: 20, cfg: 1, sampler: 'euler', from: 'model', basis: 'Test', sources: [], schedule: { kind: 'scheduler', scheduler: 'beta' } } }) as unknown as ReturnType<typeof defaultInference>)
  assert(planEnhance(named, input).parameters.scheduler === 'beta')
  const base = defaultInference()
  const { enhance: _enhance, ...workflows } = base.definition.workflows
  throws(() => planEnhance({ ...base, definition: { ...base.definition, workflows } }, input), 'no enhance workflow')
  throws(() => planEnhance(enhancing(), { ...input, strength: 1.5 }), 'between 0 and 1')
})

test('a resize is planned on the model-free workflow', () => {
  const run = planResize({ width: 512, height: 384, crop: true })
  assert(run.workflow === 'image-resize' && run.parameters.width === 512 && run.parameters.crop === 'center')
  assert(!('crop' in planResize({ width: 512, height: 384, crop: false }).parameters))
})

test('size text parses to boxes, scales, long sides, shapes and same; garbage and absurd scales are refused', () => {
  const source = { width: 1000, height: 500 }
  assert(JSON.stringify(parseTarget('2048x1024', source)) === '{"kind":"box","width":2048,"height":1024}')
  assert(parseTarget(' 1.5X ', source).kind === 'scale' && parseTarget('4096', source).kind === 'long' && parseTarget('16:9', source).kind === 'shape' && parseTarget('Same', source).kind === 'same')
  throws(() => parseTarget('big', source), 'is none of them')
  throws(() => parseTarget('40x', source), 'at most')
  assert(editSizeText('2x', source) === '2000x1000' && editSizeText('4000', source) === '4000x2000' && editSizeText('16:9', source) === '16:9')
})

test('target boxes keep the shape (contain), cut the middle (crop) or stretch, snapped to the grid and the bounds', () => {
  const source = { width: 1000, height: 500 }
  const bounds = { min: 64, max: 8192, multiple: 32 }
  const box = parseTarget('2048x2048', source)
  const contain = targetBox(box, source, 'contain', bounds)
  assert(contain.width === 2048 && contain.height === 1024 && !contain.crop, JSON.stringify(contain))
  const crop = targetBox(box, source, 'crop', bounds)
  assert(crop.width === 2048 && crop.height === 2048 && crop.crop)
  const stretch = targetBox(box, source, 'stretch', bounds)
  assert(stretch.width === 2048 && stretch.height === 2048 && !stretch.crop)
  assert(targetBox(parseTarget('2048x1024', source), source, 'crop', bounds).crop === false, 'the picture\'s own shape needs no crop')
  const doubled = targetBox(parseTarget('2x', source), source, 'contain', bounds)
  assert(doubled.width === 2016 && doubled.height === 992, `2x of 1000x500 snaps to the 32 grid: ${JSON.stringify(doubled)}`)
  const clamped = targetBox(parseTarget('16x', { width: 2000, height: 1000 }), { width: 2000, height: 1000 }, 'contain', bounds)
  assert(clamped.width === 8192 && clamped.height === 4096, `a too large scale keeps the shape inside the bound: ${JSON.stringify(clamped)}`)
  throws(() => targetBox(parseTarget('99999x100', source), source, 'contain', bounds), 'between')
  throws(() => targetBox(parseTarget('16:9', source), source, 'contain', bounds), 'sets no size')
})

test('the enhance workflow loads, and drops its redraw nodes while refine is off', async () => {
  const definition = await loadWorkflow('qwen-image-enhance', directory)
  const on = resolveGraph(definition, resolveParameters(definition, { image: PNG }, () => 1) as Record<string, string | number | boolean | null>)
  assert(on['1'] && on['23'] && on['12'] && on['13'], 'the redraw is part of the graph by default')
  assert(JSON.stringify(on['14'].inputs.image) === '["13",0]' && !('6_0' in on), 'decoded output, no LoRA nodes without LoRAs')
  assert(JSON.stringify(on['2'].inputs.model) === '["6a",0]' && JSON.stringify(on['6a'].inputs.model) === '["1",0]', 'an empty LoRA list passes the model through')
  assert(on['12'].inputs.latent_image && JSON.stringify(on['11'].inputs['images.image_1']) === '["22",0]')
  const values = resolveParameters(definition, { image: PNG, refine: false }, () => 1) as Record<string, string | number | boolean | null>
  const off = resolveGraph(definition, values)
  assert(Object.keys(off).sort().join() === '10,14,15,20,21,22', Object.keys(off).sort().join())
  assert(JSON.stringify(off['14'].inputs.image) === '["22",0]', 'the scaled picture goes straight to the output')
  const two = resolveGraph(definition, resolveParameters(definition, { image: PNG, second_pass: true, upscaler: 'art.safetensors', refine_width: 1024, refine_height: 768, width: 4096, height: 3072 }, () => 1) as Record<string, string | number | boolean | null>)
  assert(JSON.stringify(two['24'].inputs.image) === '["13",0]' && JSON.stringify(two['25'].inputs.image) === '["24",0]' && JSON.stringify(two['14'].inputs.image) === '["25",0]', 'redraw, upscale again, scale to the target')
  assert(two['22'].inputs.width === 1024 && two['25'].inputs.width === 4096 && two['25'].inputs.crop === 'center' && two['20'].inputs.model_name === 'art.safetensors' && two['24'].inputs.upscale_model[0] === '20', 'the redraw size first, the target last, one upscaler')
  assert(!('24' in on) && !('25' in on), 'one pass has no second pass')
  const withLoras = resolveGraph(definition, { ...values, refine: true, loras: [{ name: 'a', strength: 1 }, { name: 'b', strength: 0.5 }] as unknown as string })
  assert(withLoras['6_1'] && JSON.stringify(withLoras['6_1'].inputs.model) === '["6_0",0]', 'LoRAs chain when given')
})

test('the resize workflow loads and scales the one image it is given', async () => {
  const definition = await loadWorkflow('image-resize', directory)
  const values = resolveParameters(definition, { image: PNG, width: 512, height: 256 }) as Record<string, WorkflowValue>
  const graph = resolveGraph(definition, { ...values, image: 'aistudio/a.png' } as Record<string, string | number | boolean | null>)
  assert(Object.keys(graph).sort().join() === '10,11,14,15', Object.keys(graph).join())
  assert(graph['11'].inputs.width === 512 && graph['11'].inputs.upscale_method === 'lanczos' && graph['11'].inputs.crop === 'disabled')
})
