import { test } from 'bun:test'
import { join } from 'node:path'
import type { ModelSampling } from '../../../../infrastructure/weightroom/packages/core/src/sampling.ts'
import type { ActiveImageEngine } from '../../src/lib/image-inference/config.ts'
import { resolveActiveImageInference } from '../../src/server/image-inference/active.ts'
import { planEdit, planGeneration, runSteps } from '../../src/lib/image-inference/plan.ts'
import { recipeKind, recipeSampling, resolveRecipe } from '../../src/lib/image-inference/recipe.ts'
import { generationGuide } from '../../src/lib/image-inference/instructions.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { sdxlEngine, testDocs } from '../support/agent-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!

/** What Weightroom reports for a checkpoint whose own example images were made with Euler a, Karras, 30 steps, cfg 7. */
const KARRAS: ModelSampling = {
  steps: 30, cfg: 7, sampler: 'euler_ancestral', schedule: { kind: 'scheduler', scheduler: 'karras' }, from: 'examples', basis: 'Its example images', sources: [],
}
const PATTERN: ModelSampling = { ...KARRAS, schedule: { kind: 'flow', shift: { kind: 'constant', mu: 0 }, nodes: [1, 0.5, 0.25] } }
const input = { prompt: '1girl, portrait', width: 1344, height: 768, seed: 7 }

/** An SDXL choice on named-scheduler workflows (the server marks them), with the checkpoint's recipe attached. */
function sdxl(overrides: Partial<ActiveImageEngine> = {}) {
  // `sampling` is what the server fills in: the preset's sampling over the workflow's own defaults (active.ts)
  const sampling = { sampler: 'euler_ancestral', scheduler: 'normal', cfg: 5, clip_layer: -2 }
  const choice = { schedulerWorkflows: ['sdxl-generate', 'sdxl-edit'], workflowSteps: 28, modelSampling: KARRAS, sampling, ...overrides }
  return { ...sdxlEngine(choice), edit: sdxlEngine(choice) }
}

test('a named-scheduler workflow runs the checkpoint\'s recipe: steps, sampler, cfg and its scheduler', () => {
  const run = planGeneration(sdxl(), input)
  const p = run.parameters
  assert(p.steps === 30 && p.sampler === 'euler_ancestral' && p.cfg === 7 && p.scheduler === 'karras' && p.recipe_basis === 'model', JSON.stringify(p))
  assert(!('sigmas' in p), 'a named scheduler workflow plans no sigmas')
  const without = planGeneration(sdxl({ modelSampling: null }), input).parameters
  assert(without.steps === 28 && without.scheduler === 'normal' && without.cfg === 5 && without.sampler === 'euler_ancestral', `no recipe: the preset and the workflow's defaults stand, ${JSON.stringify(without)}`)
  assert(without.recipe_basis === 'workflow' || without.recipe_basis === 'preset', String(without.recipe_basis))
  assert(runSteps(sdxl(), {}) === 30 && runSteps(sdxl({ modelSampling: null }), {}) === 28, 'the State and the gallery header say what runs')
})

test('the recipe\'s precedence on SDXL: the run\'s steps, /config Steps, the model, the preset, the workflow', () => {
  assert(planGeneration(sdxl(), { ...input, steps: 12 }).parameters.steps === 12, 'the run\'s own steps win')
  const config = planGeneration(sdxl({ steps: 20, configSteps: 20 }), input).parameters
  assert(config.steps === 20 && config.recipe_basis === 'config' && config.sampler === 'euler_ancestral' && config.scheduler === 'karras', 'Steps in /config beat the model\'s, which still sets the rest')
  assert(resolveRecipe(sdxl()).basis === 'model' && planGeneration(sdxl({ steps: 24 }), input).parameters.steps === 30, 'the model\'s recipe comes before the preset\'s steps')
  const base = sdxl()
  const preset = { ...base.preset, sampling: { ...base.preset.sampling, steps: 24 } }
  assert(planGeneration(sdxl({ modelSampling: null, preset }), input).parameters.steps === 24, 'without a recipe the preset\'s steps run')
})

test('a recipe\'s step pattern on a named-scheduler workflow keeps the preset\'s scheduler and says so in the recorded basis', () => {
  const p = planGeneration(sdxl({ modelSampling: PATTERN }), input).parameters
  assert(p.steps === 30 && p.sampler === 'euler_ancestral' && p.cfg === 7 && p.scheduler === 'normal', JSON.stringify(p))
  assert(typeof p.recipe_basis === 'string' && p.recipe_basis.includes('scheduler normal kept') && p.recipe_basis.startsWith('model'), String(p.recipe_basis))
  // the recipe is optional here: a run never fails for lack of one
  planGeneration(sdxl({ modelSampling: null }), input)
})

test('the second pass and the face pass reuse the resolved sampler, scheduler and cfg; their steps follow the first pass\'s', () => {
  const refine = { scale: 1.5, strength: 0.35, upscaler: 'latent' as const, steps: null }
  const face = { strength: 0.4, size: 1024, padding: 3, threshold: 0.5, feather: 5, steps: null }
  const p = planGeneration(sdxl({ refine, face }), input).parameters
  assert(p.sampler === 'euler_ancestral' && p.scheduler === 'karras' && p.cfg === 7, 'the workflow reads sampler, scheduler and cfg once for all three samplers')
  assert(p.refine_steps === 30 && p.face_steps === 30, `${p.refine_steps}, ${p.face_steps}`)
  assert(planGeneration(sdxl({ refine: { ...refine, steps: 12 }, face: { ...face, steps: 15 } }), input).parameters.refine_steps === 12)
  assert(planGeneration(sdxl({ refine: { ...refine, steps: 12 }, face: { ...face, steps: 15 } }), input).parameters.face_steps === 15)
})

test('a distilled engine (no negative prompt) takes the recipe\'s steps and sampler but not its cfg, which there is the guidance its workflow sets', () => {
  const active = sdxl()
  const distilled = { ...active.definition, guidance: false }
  const recipe = resolveRecipe(active)
  assert(recipeSampling({ ...active, definition: distilled }, recipe, 'scheduler').cfg === undefined, 'no cfg for a distilled engine')
  assert(recipeSampling({ ...active, definition: distilled }, recipe, 'sigmas').cfg === 7, 'the sigma path (Qwen-Image) is unchanged')
  assert(recipeSampling(active, recipe, 'scheduler').cfg === 7, 'SDXL has a real cfg')
})

test('an edit takes the recipe too, and the guide states what runs', () => {
  const inference = sdxl()
  const edit = planEdit(inference, { mode: 'img2img', prompt: '1girl', denoise: 0.4, seed: 1 }).parameters
  assert(edit.steps === 30 && edit.sampler === 'euler_ancestral' && edit.scheduler === 'karras' && edit.cfg === 7, JSON.stringify(edit))
  assert(recipeKind(inference, 'sdxl-generate') === 'scheduler' && recipeKind(inference, 'qwen-image-generate') === null)
  const guide = generationGuide(inference, testDocs)
  assert(guide.includes('scheduler karras') && guide.includes('30 steps') && !guide.includes('exact step schedule'), guide)
})

test('the server marks the workflows that run a named scheduler: SDXL\'s do, Qwen-Image\'s (sigmas) do not', async () => {
  const parameters = async (name: string) => Object.keys((await loadWorkflow(name, directory)).parameters)
  const marked = async (engine: string, workflow: string) => {
    const config = { engine, model: '', loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' as const } }
    const catalog = { engine, models: [], loras: [], vaes: [], standardVae: null, defaultModel: null, standardModel: null, error: null }
    const active = await resolveActiveImageInference(config, testDocs, { catalog: async () => catalog, workflowParameters: parameters })
    return { scheduler: active.schedulerWorkflows ?? [], sigmas: active.sigmaWorkflows ?? [], workflow, editScheduler: active.edit.schedulerWorkflows ?? [] }
  }
  const sdxlMarked = await marked('sdxl', 'sdxl-generate')
  assert(sdxlMarked.scheduler.includes('sdxl-generate') && sdxlMarked.editScheduler.includes('sdxl-edit') && sdxlMarked.sigmas.length === 0, JSON.stringify(sdxlMarked))
  const qwen = await marked('qwen-image', 'qwen-image-generate')
  assert(qwen.sigmas.includes('qwen-image-generate') && !qwen.scheduler.includes('qwen-image-generate'), JSON.stringify(qwen))
})

test('a recipe sampler or scheduler ComfyUI does not have is never sent: the preset and the workflow stand', () => {
  // Weightroom's learned recipes: a Flux 3 Klein LoRA's "euler_simple" (Civitai's glued name), MOSS-Image's "flow_match" (a diffusers class)
  const bad: ModelSampling = { ...KARRAS, sampler: 'euler_simple', schedule: { kind: 'scheduler', scheduler: 'flow_match' } }
  const p = planGeneration(sdxl({ modelSampling: bad }), input).parameters
  assert(p.sampler === 'euler_ancestral' && p.scheduler === 'normal' && p.steps === 30 && p.cfg === 7, JSON.stringify(p))
  const recipe = resolveRecipe(sdxl({ modelSampling: bad }))
  assert(recipe.sampler === 'euler_ancestral' && recipe.scheduler === null, JSON.stringify({ sampler: recipe.sampler, scheduler: recipe.scheduler }))
})
