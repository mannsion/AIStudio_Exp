import { test } from 'bun:test'
import type { ModelSampling } from '../../../../infrastructure/weightroom/packages/core/src/sampling.ts'
import { predictionFactsOf } from '../../src/lib/image-inference/config.ts'
import { planEdit, planGeneration, runSteps } from '../../src/lib/image-inference/plan.ts'
import { resolveRecipe } from '../../src/lib/image-inference/recipe.ts'
import { predictionFacts } from '../../src/server/image-inference/catalog.ts'
import { sdxlEngine, TEST_SAMPLING } from '../support/agent-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

type Facts = { prediction?: 'v' | 'eps' | null; predictionFrom?: 'record' | 'name' | null; zsnr?: boolean; predictionKeys?: boolean | null }

const NOOB = { name: 'noobai/NoobAI-XL-Vpred-v1.0.safetensors', title: 'NoobAI-XL V-Pred · v1.0', family: 'noobai' }
/** A v-prediction checkpoint as Weightroom's record reports it: the header carries the keys, and zero terminal SNR is set. */
const VPRED: Facts = { prediction: 'v', predictionFrom: 'record', zsnr: true, predictionKeys: true }
const input = { prompt: '1girl, portrait', width: 832, height: 1216, seed: 7 }

/** An SDXL choice on the named-scheduler workflows (as the server marks them) with a checkpoint's facts and recipe; generation and edits alike. */
function sdxl(facts: Facts, extra: { modelSampling?: ModelSampling | null; sampling?: Record<string, string | number> } = {}) {
  const choice = { model: { ...NOOB, ...facts }, schedulerWorkflows: ['sdxl-generate', 'sdxl-edit'], workflowSteps: 28, ...extra }
  return { ...sdxlEngine(choice), edit: sdxlEngine(choice) }
}

const V_BASIS = 'v-prediction; Euler on a normal schedule, RescaleCFG 0.2 for v-prediction (zero terminal SNR)'

test('a v-prediction SDXL checkpoint samples Euler on a normal schedule, RescaleCFG 0.2, 30 steps and cfg 5 with no recipe to say more', () => {
  const run = planGeneration(sdxl(VPRED), input).parameters
  assert(run.steps === 30 && run.sampler === 'euler' && run.scheduler === 'normal' && run.cfg === 5 && run.rescale_cfg === 0.2, JSON.stringify(run))
  assert(run.recipe_basis === V_BASIS, String(run.recipe_basis))
  assert(!('v_prediction' in run) && !('sd3_shift' in run), 'the header has the keys, so ComfyUI switches itself')
  assert(runSteps(sdxl(VPRED), {}) === 30, 'runSteps and the planned run agree')
})

test('a v-prediction cfg without a recipe is the preset\'s held to 4–5; the checkpoint\'s own recipe cfg stands as it is', () => {
  const hot = planGeneration(sdxl(VPRED, { sampling: { sampler: 'euler_ancestral', scheduler: 'normal', cfg: 7 } }), input).parameters
  assert(hot.cfg === 5, `the preset's 7 is held to 5: ${hot.cfg}`)
  const cold = planGeneration(sdxl(VPRED, { sampling: { sampler: 'euler_ancestral', scheduler: 'normal', cfg: 3 } }), input).parameters
  assert(cold.cfg === 4, `the preset's 3 is held to 4: ${cold.cfg}`)
  const recipe: ModelSampling = { ...TEST_SAMPLING, steps: 28, cfg: 4.5, sampler: 'euler_ancestral', schedule: { kind: 'scheduler', scheduler: 'karras' }, from: 'override', basis: 'Set on this model', sources: [] }
  const own = planGeneration(sdxl(VPRED, { modelSampling: recipe }), input).parameters
  assert(own.cfg === 4.5 && own.steps === 28 && own.sampler === 'euler' && own.scheduler === 'normal', JSON.stringify(own))
  assert(own.recipe_basis === 'model; Euler on a normal schedule, RescaleCFG 0.2 for v-prediction (zero terminal SNR)', String(own.recipe_basis))
})

test('a v-prediction checkpoint whose header lacks the keys (the record says so) sets ModelSamplingDiscrete with its zsnr', () => {
  const run = planGeneration(sdxl({ ...VPRED, predictionKeys: false }), input).parameters
  assert(run.v_prediction === true && run.zsnr === true, JSON.stringify(run))
  const noZsnr = planGeneration(sdxl({ prediction: 'v', predictionFrom: 'record', zsnr: false, predictionKeys: false }), input).parameters
  assert(noZsnr.v_prediction === true && noZsnr.zsnr === false, JSON.stringify(noZsnr))
  const keysUnknown = planGeneration(sdxl({ prediction: 'v', predictionFrom: 'record', zsnr: true, predictionKeys: null }), input).parameters
  assert(!('v_prediction' in keysUnknown) && keysUnknown.rescale_cfg === 0.2, 'when the record does not say, ComfyUI\'s own switch is relied on')
})

test('a guess from the name runs the v-prediction rules, sends no ModelSamplingDiscrete and says it is a guess', () => {
  const facts = predictionFacts({}, ['noobai/NoobAI-XL-Vpred-v1.0.safetensors'])
  assert(facts.prediction === 'v' && facts.predictionFrom === 'name' && facts.zsnr === false && facts.predictionKeys === null, JSON.stringify(facts))
  const run = planGeneration(sdxl(facts), input).parameters
  assert(run.rescale_cfg === 0.2 && run.sampler === 'euler' && run.scheduler === 'normal' && !('v_prediction' in run), JSON.stringify(run))
  assert(String(run.recipe_basis).includes('guessed from the name'), String(run.recipe_basis))
})

test('an eps checkpoint, or one the record gives no prediction for, keeps the preset\'s sampler and the workflow\'s steps', () => {
  const eps = planGeneration(sdxl({ prediction: 'eps', predictionFrom: 'record', predictionKeys: true }), input).parameters
  assert(eps.sampler === 'euler_ancestral' && eps.steps === 28 && !('rescale_cfg' in eps) && eps.recipe_basis === 'workflow', JSON.stringify(eps))
  const unknown = planGeneration(sdxl({}), input).parameters
  assert(unknown.sampler === 'euler_ancestral' && !('rescale_cfg' in unknown) && !('v_prediction' in unknown), JSON.stringify(unknown))
})

const BIGASP: ModelSampling = {
  ...TEST_SAMPLING, steps: 30, cfg: 4.5, sampler: 'dpmpp_2m', schedule: { kind: 'flow', shift: { kind: 'constant', mu: Math.log(3) } },
  from: 'override', basis: 'Set on this model', sources: [],
}

test('a flow-matching SDXL checkpoint (bigASP v2.5) runs ModelSamplingSD3 with its shift, Euler on a normal schedule', () => {
  const run = planGeneration(sdxl({}, { modelSampling: BIGASP }), input).parameters
  assert(run.sd3_shift === 3 && run.sampler === 'euler' && run.scheduler === 'normal' && run.steps === 30 && run.cfg === 4.5, JSON.stringify(run))
  assert(!('rescale_cfg' in run) && !('v_prediction' in run), JSON.stringify(run))
  assert(run.recipe_basis === 'model; Euler on a normal schedule, ModelSamplingSD3 shift 3 for flow matching', String(run.recipe_basis))
})

test('a flow-matching checkpoint pairs Beta with shift 1 and Normal with 3–6, and holds a preset cfg with no recipe cfg to 3–6', () => {
  const beta: ModelSampling = { ...BIGASP, schedule: { kind: 'flow', shift: { kind: 'constant', mu: 0 } } }
  const shiftOne = planGeneration(sdxl({}, { modelSampling: beta }), input).parameters
  assert(shiftOne.sd3_shift === 1 && shiftOne.scheduler === 'beta' && shiftOne.sampler === 'euler', JSON.stringify(shiftOne))
  assert(shiftOne.recipe_basis === 'model; Euler on a beta schedule, ModelSamplingSD3 shift 1 for flow matching', String(shiftOne.recipe_basis))
  const noCfg: ModelSampling = { ...BIGASP, cfg: null }
  const held = planGeneration(sdxl({}, { modelSampling: noCfg, sampling: { sampler: 'dpmpp_2m_sde', scheduler: 'karras', cfg: 2.5 } }), input).parameters
  assert(held.cfg === 3 && held.sd3_shift === 3, `the v2 preset's 2.5 is held to the v2.5 range: ${held.cfg}`)
})

test('a flow schedule that is a step pattern gets no shift: its scheduler stays the preset\'s and the basis says so', () => {
  const pattern: ModelSampling = { ...BIGASP, schedule: { kind: 'flow', shift: { kind: 'constant', mu: Math.log(3) }, nodes: [1, 0.5, 0.25] } }
  const run = planGeneration(sdxl({}, { modelSampling: pattern }), input).parameters
  assert(!('sd3_shift' in run) && run.scheduler === 'normal' && run.sampler === 'dpmpp_2m', JSON.stringify(run))
  assert(String(run.recipe_basis).includes('scheduler normal kept'), String(run.recipe_basis))
})

test('the family rules are for SDXL checkpoints only: another engine with a flow recipe gets none', () => {
  const other = { ...sdxl({}, { modelSampling: BIGASP }), engine: 'flux1-dev' }
  const run = planGeneration(other, input).parameters
  assert(!('sd3_shift' in run) && run.sampler === 'dpmpp_2m', JSON.stringify(run))
  assert(resolveRecipe(other).rules === null && resolveRecipe(other).shift === null, 'no rule resolves for it')
})

test('an img2img edit of a v-prediction checkpoint runs the same rules and flags as its generation', () => {
  const inference = sdxl({ ...VPRED, predictionKeys: false })
  const run = planEdit(inference, { mode: 'img2img', prompt: 'A lighthouse.', denoise: 0.4, seed: 3 }).parameters
  assert(run.steps === 30 && run.sampler === 'euler' && run.scheduler === 'normal' && run.cfg === 5 && run.rescale_cfg === 0.2, JSON.stringify(run))
  assert(run.v_prediction === true && run.zsnr === true, JSON.stringify(run))
})

test('the library reads the record\'s own prediction first and guesses from a name only when the record has none', () => {
  const recorded = predictionFacts({ prediction: 'eps', zsnr: true, predictionKeys: true }, ['vpred'])
  assert(recorded.prediction === 'eps' && recorded.predictionFrom === 'record' && recorded.zsnr === true && recorded.predictionKeys === true, JSON.stringify(recorded))
  const dashed = predictionFacts({}, ['Some v-pred 1.0'])
  assert(dashed.prediction === 'v' && dashed.predictionFrom === 'name', JSON.stringify(dashed))
  assert(Object.keys(predictionFacts({}, ['Illustrious XL 2.0', 'illustrious/model.safetensors'])).length === 0, 'nothing when neither says: no keys at all')
  const carried = predictionFactsOf({ prediction: 'v', predictionFrom: 'name', zsnr: false, predictionKeys: null })
  assert(Object.keys(carried).length === 4 && carried.prediction === 'v', 'predictionFactsOf keeps what the option has')
  assert(Object.keys(predictionFactsOf({})).length === 0, 'and nothing it does not')
})
