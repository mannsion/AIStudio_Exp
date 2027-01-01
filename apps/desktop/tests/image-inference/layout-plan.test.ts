import { test } from 'bun:test'
import assert from 'node:assert/strict'
import type { ImageEngine } from '../../src/lib/engines/index.ts'
import type { LayoutElement } from '../../src/lib/image-inference/layout.ts'
import { planEdit, planGeneration } from '../../src/lib/image-inference/plan.ts'
import { planEditRun, type PlanContext } from '../../src/server/picture-jobs/plan.ts'
import { prompting, recipeInference, sdxlEngine } from '../support/agent-docs.ts'

const CAT: LayoutElement[] = [{ noun: 'cat', box: [0, 0, 500, 500], desc: 'a grey cat' }]
const LAYOUT = { format: 'flux3' as const, edits: true, maxBoxes: 4, params: { slg: true } }

/** SDXL's engine with a layout declared (or not) and the caps a test sets. */
const withLayout = (extra: Partial<ImageEngine> = {}) => {
  const definition = { ...prompting.sdxl.definition, layout: LAYOUT, ...extra }
  return { ...sdxlEngine({ definition }), edit: sdxlEngine({ definition }) }
}

test('a layout generation composes the caption with its elements and adds the engine\'s parameters', () => {
  const run = planGeneration(withLayout(), { prompt: 'A cat {{0}} on a sofa.', layout: CAT, width: 1024, height: 1024, seed: 1, steps: 20 })
  assert.ok(run.prompt.includes('<cat_1>') && !run.prompt.includes('{{0}}'), run.prompt)
  assert.ok(run.prompt.endsWith('[{"id":"cat_1","bbox":[0,0,500,500],"desc":"a grey cat"}]'), run.prompt)
  assert.equal(run.parameters.prompt, run.prompt)
  assert.equal(run.parameters.slg, true)
  const plain = planGeneration(withLayout(), { prompt: 'A cat on a sofa.', width: 1024, height: 1024, seed: 1, steps: 20 })
  assert.equal(plain.parameters.slg, undefined)
  assert.ok(!plain.prompt.includes('bbox'))
})

test('an engine without a layout refuses boxes in one sentence', () => {
  const engine = sdxlEngine()
  assert.throws(() => planGeneration({ ...engine, edit: engine }, { prompt: 'A cat {{0}}.', layout: CAT, width: 1024, height: 1024, seed: 1, steps: 20 }),
    new RegExp(`^Error: ${prompting.sdxl.definition.label.replace(/[[\]().]/g, '\\$&')} cannot place things by boxes\\.$`))
})

test('a layout problem and the token cap refuse the run', () => {
  const inference = withLayout()
  assert.throws(() => planGeneration(inference, { prompt: 'A cat.', layout: CAT, width: 1024, height: 1024, seed: 1, steps: 20 }), /never cited/)
  assert.throws(() => planGeneration(withLayout({ promptTokens: 20 }), { prompt: 'A cat {{0}}.', layout: CAT, width: 1024, height: 1024, seed: 1, steps: 20 }), /Over the cap/)
  // the same short caption with no layout stays under it
  planGeneration(withLayout({ promptTokens: 20 }), { prompt: 'A cat.', width: 1024, height: 1024, seed: 1, steps: 20 })
})

test('an instruction edit writes edit rows only on an engine whose layout takes edits', () => {
  const base = recipeInference()
  const layout: LayoutElement[] = [{ noun: 'cat', box: [0, 0, 500, 500], desc: 'a grey cat', from: { picture: 0, box: [100, 100, 600, 600] } }]
  const input = { mode: 'instruction' as const, instruction: 'Move the cat {{0}}.', keepFrame: false, layout, seed: 1, size: { width: 1024, height: 1024 } }
  const edit = (layoutSpec: typeof LAYOUT | undefined) => ({ ...base, edit: { ...base.edit, definition: { ...base.edit.definition, layout: layoutSpec } } })
  const run = planEdit(edit(LAYOUT), input)
  assert.ok(run.prompt.endsWith('[{"id":"cat_1","from":"ref_image_0","src_bbox":[100,100,600,600],"tgt_bbox":[0,0,500,500],"desc":"a grey cat"}]'), run.prompt)
  assert.equal(run.parameters.slg, true)
  assert.throws(() => planEdit(edit({ ...LAYOUT, edits: false }), input), /cannot place things by boxes in an edit/)
  assert.throws(() => planEdit(edit(undefined), input), /cannot place things by boxes/)
})

function png(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(57)
  bytes.set([137, 80, 78, 71, 13, 10, 26, 10])
  const view = new DataView(bytes.buffer)
  view.setUint32(16, width)
  view.setUint32(20, height)
  bytes.set([0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130], bytes.length - 12)
  return bytes
}

const CONTEXT: PlanContext = { bounds: { min: 64, max: 4096, multiple: 16 }, enhance: { steps: 8, refineMegapixels: 2, maxEdge: 4096 } }

test('an img2img edit job plans the edit workflow with the instruction as the prompt and a clamped denoise', () => {
  const inference = { ...sdxlEngine(), edit: sdxlEngine() }
  const job = { op: 'edit' as const, engine: 'sdxl', instruction: '1girl, red dress', seed: 3, image: { name: 'a.png', bytes: png(1024, 1024) } }
  const base = planEditRun(inference, job, CONTEXT)
  assert.equal(base.workflow, prompting.sdxl.definition.workflows.edit)
  assert.ok(base.prompt.includes('1girl, red dress'))
  assert.equal(base.parameters.denoise, 0.55)
  assert.equal(planEditRun(inference, { ...job, denoise: 0.99 }, CONTEXT).parameters.denoise, 0.85)
  assert.equal(planEditRun(inference, { ...job, denoise: 0.1 }, CONTEXT).parameters.denoise, 0.2)
  assert.equal(planEditRun(inference, { ...job, denoise: 0.4 }, CONTEXT).parameters.denoise, 0.4)
  const other = { name: 'b.png', bytes: png(64, 64) }
  assert.throws(() => planEditRun(inference, { ...job, references: [other] }, CONTEXT), /take no reference pictures/)
  assert.throws(() => planEditRun(inference, { ...job, keepIdentity: true }, CONTEXT), /no keep-identity edit/)
  assert.throws(() => planEditRun(inference, { ...job, layout: CAT }, CONTEXT), /cannot place things by boxes/)
  assert.throws(() => planEditRun(inference, { ...job, control: { type: 'pose', pose: {} as never } }, CONTEXT), /no ControlNet guide/)
})
