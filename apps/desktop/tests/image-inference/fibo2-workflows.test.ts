import { test } from 'bun:test'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { editStyleOf, pictureName } from '../../src/lib/image-inference/edit-style.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const PNG = { name: 'a.png', bytes: new Uint8Array([1, 2, 3]) }
type Values = Record<string, string | number | boolean | null>

const compileWith = (workflow: WorkflowDefinition, values: Record<string, unknown>) => resolveGraph(workflow, resolveParameters(workflow, values as never, () => 3) as Values)

/** A compile of an edit: its pictures are uploaded as parameters, and `uploads` names the ones the graph loads. */
const compileEdit = (workflow: WorkflowDefinition, values: Record<string, unknown>, uploads: Record<string, string> = {}) => resolveGraph(workflow, {
  ...(resolveParameters(workflow, { image: PNG, ...values } as never, () => 3) as Values), image: 'aistudio/a.png', ...uploads,
})

test('Fibo 2.0 generate compiles with and without LoRAs, and the sampler reads the encoder\'s latent', async () => {
  const generate = await loadWorkflow('fibo2-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!Object.values(plain).some((node) => node.class_type === 'LoraLoaderModelOnly'), 'no LoRA unless set')
  assert(plain['3'].inputs.type === 'fibo2' && plain['10'].class_type === 'TextEncodeFibo2' && plain['10'].inputs.prompt === 'A lighthouse.', 'the fibo2 text encoder feeds TextEncodeFibo2')
  assert(!Object.keys(plain['10'].inputs).some((name) => name.startsWith('images.')), 'a generation encodes no pictures')
  assert(JSON.stringify(plain['2a'].inputs.model) === '["1",0]' && JSON.stringify(plain['14'].inputs.model) === '["2a",0]', 'the sampler reads the attention kernel on the model')
  assert(JSON.stringify(plain['14'].inputs.positive) === '["10",0]' && JSON.stringify(plain['14'].inputs.negative) === '["10",1]' && JSON.stringify(plain['14'].inputs.latent_image) === '["10",2]', 'positive, negative and latent come from the encoder')
  assert(plain['14'].inputs.steps === 30 && plain['14'].inputs.cfg === 5, 'the dev checkpoint\'s own settings')
  const loras = compileWith(generate, { prompt: 'A lighthouse.', loras: [{ name: 'a.safetensors', strength: 0.8 }, { name: 'b.safetensors', strength: 0.4 }] })
  assert(loras['2_0'].inputs.lora_name === 'a.safetensors' && JSON.stringify(loras['2_1'].inputs.model) === '["2_0",0]' && JSON.stringify(loras['2a'].inputs.model) === '["2_1",0]', 'two LoRAs chain, and the attention kernel reads the last one')
})

test('Fibo 2.0 edit names its pictures image_1… and drops the references that are not given', async () => {
  const edit = await loadWorkflow('fibo2-edit', directory)
  const source = compileEdit(edit, { prompt: 'Make the coat red.' })
  const inputs = source['10'].inputs
  assert(JSON.stringify(inputs['images.image_1']) === '["5",0]' && !source['21'] && !('images.image_2' in inputs) && !source.r1 && !source.r2 && !source.r3, 'the source alone is image_1')
  assert(JSON.stringify(inputs.vae) === '["4",0]' && inputs.width === 0 && inputs.height === 0, 'the encoder gets the VAE, and the size is automatic')
  assert(source['14'].inputs.steps === 4 && source['14'].inputs.cfg === 1, 'the edit turbo checkpoint\'s own settings')
  const referenced = compileEdit(edit, { prompt: 'Put the coat from <image_2> on <image_1>.', reference: PNG, reference_3: PNG }, { reference: 'aistudio/r.png', reference_3: 'aistudio/r3.png' })
  assert(referenced.r1.inputs.image === 'aistudio/r.png' && JSON.stringify(referenced['10'].inputs['images.image_2']) === '["r1",0]', 'the first reference is image_2')
  assert(!referenced.r2 && !('images.image_3' in referenced['10'].inputs) && JSON.stringify(referenced['10'].inputs['images.image_4']) === '["r3",0]', 'a reference left out leaves its slot empty')
})

test('Fibo 2.0 masked edit greys the masked region of the one picture before it is encoded', async () => {
  const edit = await loadWorkflow('fibo2-edit-mask', directory)
  const graph = compileEdit(edit, { prompt: 'A red hat on <image_1>.', mask: PNG }, { mask: 'aistudio/m.png' })
  assert(graph['6'].class_type === 'LoadImageMask' && graph['6'].inputs.image === 'aistudio/m.png', 'the mask is loaded')
  assert(graph['7'].inputs.color === 0x808080, 'the fill is (128, 128, 128)')
  assert(JSON.stringify(graph['8'].inputs.destination) === '["5",0]' && JSON.stringify(graph['8'].inputs.mask) === '["6",0]' && graph['8'].inputs.resize_source === true, 'the grey is composited over the source through the mask')
  assert(JSON.stringify(graph['10'].inputs['images.image_1']) === '["8",0]' && !('images.image_2' in graph['10'].inputs), 'the greyed picture is the only picture encoded')
  assert(JSON.stringify(graph['14'].inputs.latent_image) === '["10",2]', 'the sampler reads the encoder\'s latent')
})

test('Fibo 2.0 names an edit\'s pictures <image_N> from 1', () => {
  assert(editStyleOf('fibo2') === 'tagged' && editStyleOf('flux3-klein') === 'caption' && editStyleOf('qwen-image') === 'instruction')
  assert(pictureName('tagged', 0) === '<image_1>' && pictureName('tagged', 2) === '<image_3>')
  assert(pictureName('caption', 0) === '<ref_image_0>' && pictureName('instruction', 0) === 'image 1')
})

test('Fibo 2.0 edit resizes the source to the output size when the planner asks (scale, crop), as every edit engine does', async () => {
  const edit = await loadWorkflow('fibo2-edit', directory)
  const scaled = compileEdit(edit, { prompt: 'Make the coat red.', width: 1024, height: 576, scale: true, crop: 'center' })
  assert(scaled['21'].class_type === 'ImageScale' && scaled['21'].inputs.width === 1024 && scaled['21'].inputs.crop === 'center', 'the source is resized')
  assert(JSON.stringify(scaled['10'].inputs['images.image_1']) === '["21",0]', 'the resized source is image_1')
})
