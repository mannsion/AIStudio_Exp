import { test } from 'bun:test'
import { resolveImageInference, type ImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import type { ImageModelCatalog } from '../../src/lib/image-inference/catalog.ts'
import { planGeneration, runSteps } from '../../src/lib/image-inference/plan.ts'
import { resolveRecipe } from '../../src/lib/image-inference/recipe.ts'
import { imageModelCatalog } from '../../src/server/image-inference/catalog.ts'
import type { WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { WeightroomUnavailableError } from '../../src/server/weightroom/client.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import { prompting, recipeInference, sdxlEngine, TEST_SIZES } from '../support/agent-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** What the model catalog reports for FLUX.1 [dev]: its workflows' own default steps (28), nothing installed. */
const fluxCatalog: ImageModelCatalog = {
  engine: 'flux1-dev', models: [], loras: [], vaes: [], standardVae: null, defaultModel: null, standardModel: null, error: null, defaultSteps: 28, editSteps: 28,
}
const fluxConfig: ImageInferenceConfig = { engine: 'flux1-dev', model: '', loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' } }
const flux = () => ({ ...resolveImageInference(fluxConfig, (engine) => engine === 'flux1-dev' ? fluxCatalog : null, prompting), sizes: TEST_SIZES })

test('a new FLUX.1 [dev] session runs its engine default steps, not the session\'s 40', () => {
  const inference = flux()
  assert(inference.workflowSteps === 28 && inference.edit.workflowSteps === 28, 'generation and edits carry the workflows\' own default steps')
  assert(runSteps(inference, { fallbackSteps: 40 }) === 28, 'the session default (Qwen-Image\'s 40) does not replace the engine default')
  const run = planGeneration(inference, { prompt: 'A lighthouse.', width: 1024, height: 1024, seed: 1, fallbackSteps: 40 })
  assert(run.parameters.steps === 28, `the run sends 28 steps, not ${run.parameters.steps}`)
})

test('step order: the run, /config or preset, an owner setting, the engine default, then the session default', () => {
  const inference = flux()
  assert(runSteps(inference, { steps: 12, fallbackSteps: 40 }) === 12, 'the run\'s own steps win')
  assert(runSteps({ ...inference, steps: 20 }, { fallbackSteps: 40 }) === 20, '/config Steps or the preset\'s come next')
  assert(runSteps(inference, { defaultSteps: 40 }) === 40, 'an owner\'s own Steps setting comes before the engine default')
  assert(runSteps({ ...inference, workflowSteps: null }, { fallbackSteps: 40 }) === 40, 'the session default only when the workflow declares no steps')
  const sdxl = { ...sdxlEngine({ workflowSteps: 28 }), edit: sdxlEngine() }
  assert(runSteps(sdxl, { fallbackSteps: 40 }) === 28, 'SDXL runs its own 28 too')
})

test('a recipe workflow resolves the same order after the model\'s recipe and the preset', () => {
  const bare = recipeInference({ modelSampling: null, workflowSteps: 40 })
  const engine = resolveRecipe(bare, { fallbackSteps: 30 })
  assert(engine.steps === 40 && engine.basis === 'workflow', 'the engine workflow\'s default before the session default')
  const owner = resolveRecipe(bare, { defaultSteps: 25, fallbackSteps: 30 })
  assert(owner.steps === 25 && owner.basis === 'default' && owner.basisLabel === 'the Steps setting', 'an owner\'s own Steps setting before the engine default')
  const session = resolveRecipe(recipeInference({ modelSampling: null, workflowSteps: null }), { fallbackSteps: 30 })
  assert(session.steps === 30 && session.basis === 'session', 'the session default last')
  const model = resolveRecipe(recipeInference({ workflowSteps: 28 }), { fallbackSteps: 30 })
  assert(model.steps === 40 && model.basis === 'model', 'the model\'s own recipe still leads')
})

test('the model catalog reports the generate and edit workflows\' own default steps', async () => {
  const loadWorkflow = async (name: string) => ({
    name, parameters: { model: { type: 'string', required: true }, steps: { type: 'integer', default: name.endsWith('-edit') ? 24 : 28 } }, outputs: {}, graph: {},
  }) as WorkflowDefinition
  const down = await imageModelCatalog('flux1-dev', { catalog: async () => TEST_CATALOG, loadWorkflow, weightroom: () => { throw new WeightroomUnavailableError() } })
  assert(down.defaultSteps === 28 && down.editSteps === 24, `generate 28 and edit 24, got ${down.defaultSteps} and ${down.editSteps}`)
})
