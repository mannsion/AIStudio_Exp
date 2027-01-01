import { test } from 'bun:test'
import { planEdit, planGeneration } from '../../src/lib/image-inference/plan.ts'
import { resolveRecipe } from '../../src/lib/image-inference/recipe.ts'
import { stepsFromEntries } from '../../src/lib/image-inference/loras.ts'
import { defaultInference, recipeInference, TEST_SAMPLING } from '../support/agent-docs.ts'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const generation = { prompt: 'A lighthouse.', width: 1024, height: 1024, seed: 1 }
const turbo = { name: 'qwen/turbo.safetensors', strength: 0.5, title: 'Turbo', triggerWords: [], sampling: { ...TEST_SAMPLING, steps: 6, cfg: 1, loraStrength: 1, basis: 'Its model page' } }

test('recipe precedence: agent steps, /config Steps, turbo LoRA, model, preset', () => {
  const inference = recipeInference({ loras: [turbo], loraTree: stepsFromEntries([{ name: turbo.name, strength: 0.5 }]) })
  assert(resolveRecipe(inference, { steps: 9 }).basis === 'agent' && resolveRecipe(inference, { steps: 9 }).steps === 9, 'the run\'s own steps win')
  assert(resolveRecipe({ ...inference, configSteps: 12 }).basis === 'config' && resolveRecipe({ ...inference, configSteps: 12 }).steps === 12, '/config Steps next')
  const lora = resolveRecipe(inference)
  assert(lora.basis === 'turbo-lora' && lora.steps === 6 && lora.turbo?.strength === 1, 'a turbo LoRA outranks the model')
  const model = resolveRecipe(recipeInference())
  assert(model.basis === 'model' && model.steps === 40 && model.cfg === 1, 'the model\'s own recipe')
  const bare = resolveRecipe(recipeInference({ modelSampling: null }), { defaultSteps: 20 })
  assert(bare.basis !== 'model' && bare.basis !== 'turbo-lora', 'without a model recipe the preset or workflow decides')
})

test('a sigmas workflow gets sigmas, sampler, cfg and the turbo LoRA\'s fixed strength', () => {
  const inference = recipeInference({ loras: [turbo], loraTree: stepsFromEntries([{ name: turbo.name, strength: 0.5 }]) })
  const run = planGeneration(inference, generation)
  const sigmas = String(run.parameters.sigmas).split(',')
  assert(sigmas.length === 7 && sigmas.every((value) => /^\d\.\d{6}$/.test(value)), 'six steps make seven six-decimal sigmas')
  assert(run.parameters.steps === 6 && run.parameters.cfg === 1 && run.parameters.sampler === 'euler' && run.parameters.recipe_basis === 'turbo-lora', 'recipe values and basis')
  const loras = run.parameters.loras as { name: string; strength: number }[]
  assert(loras[0].strength === 1, 'the turbo LoRA runs at its fixed strength')
  assert(planGeneration(inference, { ...generation, steps: 4 }).parameters.steps === 4, 'the agent\'s steps change the schedule')
})

test('an edit plans its schedule at its own output size', () => {
  const edit = (width: number, height: number) => planEdit(recipeInference(), { mode: 'instruction', instruction: 'Turn.', keepFrame: false, seed: 1, size: { width, height } })
  assert(edit(1024, 1024).parameters.sigmas !== edit(2048, 2048).parameters.sigmas, 'the size shifts the schedule')
})

test('a model without a recipe still runs: the workflow\'s own sampling, the basis saying so (the user chose the model; nothing refuses or switches it)', () => {
  const empty = recipeInference({ modelSampling: null })
  const run = planGeneration(empty, { ...generation, steps: 8 })
  assert(run.parameters.steps === 8 && typeof run.parameters.scheduler === 'string' && !('sigmas' in run.parameters), JSON.stringify(run.parameters))
  assert(String(run.parameters.recipe_basis).includes('no recipe is known for the model'), String(run.parameters.recipe_basis))
})

test('a recipe that names a scheduler (a merge\'s own examples) runs ComfyUI\'s scheduler: no sigmas, the scheduler sent', async () => {
  const simple = { ...TEST_SAMPLING, steps: 5, from: 'examples' as const, basis: 'Its example images', schedule: { kind: 'scheduler' as const, scheduler: 'simple' } }
  const run = planGeneration(recipeInference({ modelSampling: simple }), { prompt: 'A lighthouse.', width: 1024, height: 1024, seed: 1 })
  assert(run.parameters.scheduler === 'simple' && run.parameters.steps === 5 && !('sigmas' in run.parameters), JSON.stringify(run.parameters))
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  const workflow = await loadWorkflow('qwen-image-generate', directory)
  const graph = resolveGraph(workflow, resolveParameters(workflow, { prompt: 'x', scheduler: 'simple', steps: 5 }, () => 1) as Record<string, string | number | boolean | null>)
  assert(!graph['12e'] && graph['12f'].class_type === 'BasicScheduler' && JSON.stringify(graph['12'].inputs.sigmas) === '["12f",0]', 'without sigmas the sampler takes BasicScheduler\'s')
})


test('a LoRA that leads its recipe without a fixed strength (Qwen-Image 2.1 Turbo) sets its steps and keeps the strength chosen', () => {
  const lead = { name: 'qwen/turbo_lora.safetensors', strength: 0.8, title: 'Turbo LoRA', triggerWords: [], sampling: { ...TEST_SAMPLING, steps: 8, cfg: 1, leads: true, basis: 'Its model page' } }
  const inference = recipeInference({ loras: [lead], loraTree: stepsFromEntries([{ name: lead.name, strength: 0.8 }]) })
  const recipe = resolveRecipe(inference)
  assert(recipe.basis === 'turbo-lora' && recipe.steps === 8 && recipe.turbo?.name === lead.name && recipe.turbo.strength === null, JSON.stringify(recipe))
  const run = planGeneration(inference, generation)
  const loras = run.parameters.loras as { name: string; strength: number }[]
  assert(run.parameters.steps === 8 && run.parameters.recipe_basis === 'turbo-lora' && loras[0].strength === 0.8, JSON.stringify(run.parameters))
  assert(resolveRecipe(recipeInference()).steps === 40, 'without it, the model\'s own 40 steps')
})

test('a .gguf model loads through model_gguf with model sent empty; any other file is sent as model', () => {
  const gguf = 'qwen-2.1/abenzerps-UC-Q4_K_M.gguf'
  const base = defaultInference().model
  const run = planGeneration(recipeInference({ model: { ...base, name: gguf } }), generation).parameters
  assert(run.model_gguf === gguf && run.model === '', JSON.stringify(run))
  const edit = planEdit(recipeInference({ model: { ...base, name: gguf } }), { mode: 'instruction', instruction: 'Turn the coat red.', keepFrame: false, seed: 1, size: { width: 1024, height: 1024 } }).parameters
  assert(edit.model_gguf === gguf && edit.model === '', JSON.stringify(edit))
  assert(planGeneration(recipeInference({ model: { ...base, name: 'qwen-2.1/Model.GGUF' } }), generation).parameters.model_gguf === 'qwen-2.1/Model.GGUF', 'the extension is read without case')
  const plain = planGeneration(recipeInference({ model: { ...base, name: 'qwen-2.1/qwen_image_2.1_int8_convrot.safetensors' } }), generation).parameters
  assert(plain.model === 'qwen-2.1/qwen_image_2.1_int8_convrot.safetensors' && !('model_gguf' in plain), JSON.stringify(plain))
})
