import { test } from 'bun:test'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { planKandinskyEnhance } from '../../src/lib/image-inference/plan.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const PNG = { name: 'a.png', bytes: new Uint8Array([1, 2, 3]) }
type Values = Record<string, string | number | boolean | null>

const compileWith = (workflow: WorkflowDefinition, values: Record<string, unknown>) =>
  resolveGraph(workflow, resolveParameters(workflow, values as never, () => 3) as Values)

const compileEdit = (workflow: WorkflowDefinition, values: Record<string, unknown>, uploads: Record<string, string> = {}) =>
  resolveGraph(workflow, {
    ...(resolveParameters(workflow, { image: PNG, ...values } as never, () => 3) as Values),
    image: 'aistudio/a.png',
    ...uploads,
  })

test('Ideogram 4.6 generate and edit workflows compile with magic_prompt & snapback toggles', async () => {
  const gen = await loadWorkflow('ideogram46-generate', directory)
  const gOn = compileWith(gen, { prompt: 'Studio mug.', magic_prompt: true })
  assert(gOn['4m']?.class_type === 'LoraLoader' && gOn.mp?.class_type === 'Ideogram46MagicPrompt')
  assert(JSON.stringify(gOn['10'].inputs.text) === '["mp",0]')

  const gOff = compileWith(gen, { prompt: '{"high_level_description":"Mug"}', magic_prompt: false })
  assert(!gOff['4m'] && !gOff.mp && JSON.stringify(gOff['10'].inputs.text) === '["p",0]')

  const edit = await loadWorkflow('ideogram46-edit', directory)
  const eOn = compileEdit(edit, { prompt: 'Change mug to red.', magic_prompt: false, snapback: true })
  assert(eOn['17'].class_type === 'ReferenceMultiLatent' && eOn.sb?.class_type === 'Ideogram46Snapback')
  const eNoSnap = compileEdit(edit, { prompt: 'Change mug to red.', magic_prompt: true, snapback: false })
  assert(!eNoSnap.sb && JSON.stringify(eNoSnap['16'].inputs.images) === '["15",0]')
})

test('Ming-Image 0.2 generate, edit, and layer-decompose workflows compile cleanly', async () => {
  const gen = await loadWorkflow('ming-image-generate', directory)
  const g = compileWith(gen, { prompt: 'Minimal poster.' })
  assert(g['3'].inputs.type === 'qwen_image' && g['2s'].class_type === 'ModelSamplingFlux')

  const edit = await loadWorkflow('ming-image-edit', directory)
  const e = compileEdit(edit, { prompt: 'Make header teal.', reference: PNG }, { reference: 'aistudio/ref.png' })
  assert(e['10'].class_type === 'TextEncodeMingImageEdit' && JSON.stringify(e['10'].inputs['images.image_2']) === '["r1",0]')

  const layer = await loadWorkflow('ming-image-layer-decompose', directory)
  const d = compileEdit(layer, { layers: 5, prompt: 'Split foreground and background' })
  assert(d['2'].inputs.type === 'lumina2' && d['11'].inputs.layers === 5 && d['13'].class_type === 'LatentCutToBatch')
})

test('SenseNova-U1.6 generate and edit compile with turbo & self_correction branches', async () => {
  for (const name of ['sensenova-u16-generate', 'sensenova-u16-edit']) {
    const wf = await loadWorkflow(name, directory)
    const fn = name.endsWith('-edit') ? (v: Record<string, unknown>) => compileEdit(wf, v) : (v: Record<string, unknown>) => compileWith(wf, v)
    const fast = fn({ prompt: 'Poster.', turbo: true, self_correction: false })
    assert(fast['2t']?.class_type === 'LoraLoaderModelOnly' && !fast.sc_start && JSON.stringify(fast['16'].inputs.images) === '["15",0]')
    const qualitySc = fn({ prompt: 'Poster.', turbo: false, self_correction: true })
    assert(!qualitySc['2t'] && qualitySc.sc_start?.class_type === 'StartLoop' && qualitySc.sc_decode?.class_type === 'SenseNovaInterleaveDecode')
    assert(JSON.stringify(qualitySc['16'].inputs.images) === '["sw",0]')
  }
})

test('Kandinsky ImageSR 2.0 workflow and planner scale & creativity mapping', async () => {
  const wf = await loadWorkflow('kandinsky-imagesr-enhance', directory)
  const graph = compileEdit(wf, { scale: 'x2', creativity: 6, width: 2048, height: 2048, crop: 'disabled' })
  assert(graph['2'].class_type === 'LoadKandinskyImageSR' && graph['2'].inputs.model === '/models/diffusers/kandinsky-imagesr')
  assert(graph['3'].inputs.scale === 'x2' && graph['3'].inputs.creativity === 6)

  const p1 = planKandinskyEnhance({ width: 1024, height: 1024, crop: false, strength: 0.5, sourceWidth: 1024, sourceHeight: 1024 })
  assert(p1.parameters.scale === 'x1' && p1.parameters.creativity === 4)
  const p2 = planKandinskyEnhance({ width: 2048, height: 2048, crop: true, strength: 0.75, sourceWidth: 1024, sourceHeight: 1024 })
  assert(p2.parameters.scale === 'x2' && p2.parameters.creativity === 6 && p2.parameters.crop === 'center')
  const p4 = planKandinskyEnhance({ width: 4096, height: 4096, crop: false, strength: 1, sourceWidth: 1024, sourceHeight: 1024 })
  assert(p4.parameters.scale === 'x4' && p4.parameters.creativity === 8)
})
