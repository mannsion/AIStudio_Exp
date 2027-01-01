import { tmpdir } from 'node:os'
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { loadWorkflow, resolveGraph, resolveParameters, type WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match?: string) {
  try { await operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const PNG = { name: 'a.png', bytes: new Uint8Array([1, 2, 3]) }
type Values = Record<string, string | number | boolean | null>

/** A checkpoint, two optional LoRAs in a chain, an optional VAE that falls back to the checkpoint's, an optional second image. */
const definition: WorkflowDefinition = {
  name: 'optional-test',
  parameters: {
    model: { type: 'string', default: 'base.safetensors' },
    lora_a: { type: 'string', default: '' },
    lora_b: { type: 'string' },
    vae: { type: 'string', default: '' },
    reference: { type: 'image' },
    tiled: { type: 'boolean', default: false },
  },
  outputs: { image: { node: '9', kind: 'images' } },
  graph: {
    '1': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: '{{model}}' } },
    '2': { class_type: 'LoraLoader', inputs: { model: ['1', 0], clip: ['1', 1], lora_name: '{{lora_a}}' }, _when: 'lora_a', _otherwise: ['model', 'clip'] },
    '3': { class_type: 'LoraLoader', inputs: { model: ['2', 0], clip: ['2', 1], lora_name: '{{lora_b}}' }, _when: 'lora_b', _otherwise: ['model', 'clip'] },
    '4': { class_type: 'VAELoader', inputs: { vae_name: '{{vae}}' }, _when: 'vae', _otherwise: [['1', 2]] },
    '5': { class_type: 'LoadImage', inputs: { image: '{{reference}}' }, _when: 'reference' },
    '6': { class_type: 'Tiler', inputs: { vae: ['4', 0] }, _when: 'tiled', _otherwise: ['vae'] },
    '7': { class_type: 'Encode', inputs: { clip: ['3', 1], image_2: ['5', 0] } },
    '8': { class_type: 'KSampler', inputs: { model: ['3', 0], positive: ['7', 0] } },
    '9': { class_type: 'Decode', inputs: { samples: ['8', 0], vae: ['6', 0] } },
  },
}

test('optional nodes are dropped while their parameter is empty, and links pass through or fall back', () => {
  const values = resolveParameters(definition, {}) as Values
  assert(values.lora_b === null && values.reference === null, 'parameters a node is conditional on may stay empty')
  const graph = resolveGraph(definition, values)
  assert(!graph['2'] && !graph['3'] && !graph['4'] && !graph['5'] && !graph['6'], 'every empty optional node is dropped')
  assert(JSON.stringify(graph['8'].inputs.model) === '["1",0]', 'a chain of dropped LoRAs passes the checkpoint model through')
  assert(JSON.stringify(graph['7'].inputs.clip) === '["1",1]', 'and its CLIP, slot by slot')
  assert(JSON.stringify(graph['9'].inputs.vae) === '["1",2]', 'a dropped VAE loader falls back to the checkpoint VAE, through a dropped pass-through node')
  assert(!('image_2' in graph['7'].inputs), 'a link without a fallback is removed with its input')
  assert(Object.values(graph).every((node) => !('_when' in node) && !('_otherwise' in node)), 'the markers never reach ComfyUI')
})

test('optional nodes stay, and keep their links, when their parameter has a value', () => {
  const values = resolveParameters(definition, { lora_b: 'b.safetensors', vae: 'v.safetensors', tiled: true, reference: PNG }) as Values
  const graph = resolveGraph(definition, { ...values, reference: 'aistudio/a.png' })
  assert(!graph['2'] && graph['3'].inputs.lora_name === 'b.safetensors', 'only the empty LoRA is dropped')
  assert(JSON.stringify(graph['3'].inputs.model) === '["1",0]' && JSON.stringify(graph['8'].inputs.model) === '["3",0]', 'the kept LoRA is rewired past the dropped one')
  assert(JSON.stringify(graph['9'].inputs.vae) === '["6",0]' && JSON.stringify(graph['6'].inputs.vae) === '["4",0]', 'kept nodes keep their links')
  assert(JSON.stringify(graph['7'].inputs.image_2) === '["5",0]' && graph['5'].inputs.image === 'aistudio/a.png')
})

test('a workflow is refused when an optional node names no parameter or an unusable fallback', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'aistudio-workflow-test-'))
  try {
    const write = (name: string, graph: unknown) => writeFile(join(folder, `${name}.json`), JSON.stringify({ parameters: { a: { type: 'string', default: '' } }, outputs: {}, graph }), 'utf8')
    await write('unknown-parameter', { '1': { class_type: 'X', inputs: {}, _when: 'b' } })
    await rejects(() => loadWorkflow('unknown-parameter', folder), '_when must name a declared parameter')
    await write('bad-fallback', { '1': { class_type: 'X', inputs: { model: 'text' }, _when: 'a', _otherwise: ['model'] } })
    await rejects(() => loadWorkflow('bad-fallback', folder), '_otherwise')
    await write('fallback-without-when', { '1': { class_type: 'X', inputs: { model: ['2', 0] }, _otherwise: ['model'] } })
    await rejects(() => loadWorkflow('fallback-without-when', folder), '_otherwise')
    await write('no-default', { '1': { class_type: 'X', inputs: { name: '{{a}}' } } })
    const plain = await loadWorkflow('no-default', folder)
    await rejects(() => resolveParameters({ ...plain, parameters: { a: { type: 'string' } } }, {}), "'a' needs a value or a default")
  } finally {
    await rm(folder, { recursive: true, force: true })
  }
})

test('SDXL workflows: checkpoint VAE and no LoRA by default; LoRA stack on model and CLIP, VAE override, img2img denoise', async () => {
  const generate = await loadWorkflow('sdxl-generate', directory)
  await rejects(() => resolveParameters(generate, { prompt: '1girl' }), "'model' is required")
  const plain = resolveGraph(generate, resolveParameters(generate, { prompt: '1girl', model: 'sdxl/a.safetensors' }, () => 3) as Values)
  assert(!Object.values(plain).some((node) => node.class_type === 'LoraLoader' || node.class_type === 'VAELoader'))
  assert(JSON.stringify(plain['14'].inputs.vae) === '["1",2]' && JSON.stringify(plain['13'].inputs.model) === '["1",0]' && JSON.stringify(plain['3'].inputs.clip) === '["1",1]')
  assert(plain['3'].inputs.stop_at_clip_layer === -2 && plain['13'].inputs.sampler_name === 'euler_ancestral' && plain['13'].inputs.cfg === 5, 'Illustrious-friendly defaults')
  assert(plain['12'].inputs.width === 832 && plain['12'].inputs.height === 1216 && plain['13'].inputs.steps === 28)

  const full = resolveGraph(generate, resolveParameters(generate, { prompt: '1girl', model: 'a.safetensors', vae: 'sdxl/vae.safetensors', loras: [{ name: 'style.safetensors', strength: 0.6 }] }, () => 3) as Values)
  assert(full['2_0'].inputs.lora_name === 'style.safetensors' && full['2_0'].inputs.strength_model === 0.6 && full['2_0'].inputs.strength_clip === 0.6)
  assert(JSON.stringify(full['13'].inputs.model) === '["2_0",0]' && JSON.stringify(full['3'].inputs.clip) === '["2_0",1]' && JSON.stringify(full['14'].inputs.vae) === '["4",0]')

  // A chain of two LoRAs: model and CLIP are threaded copy to copy, each applied at its own strength.
  const chained = resolveGraph(generate, resolveParameters(generate, { prompt: 'x', model: 'a.safetensors', loras: [{ name: 'a.safetensors', strength: 0.8 }, { name: 'b.safetensors', strength: 0.4 }] }, () => 3) as Values)
  assert(JSON.stringify(chained['2_0'].inputs.model) === '["1",0]' && JSON.stringify(chained['2_0'].inputs.clip) === '["1",1]', 'the first copy reads the checkpoint')
  assert(JSON.stringify(chained['2_1'].inputs.model) === '["2_0",0]' && JSON.stringify(chained['2_1'].inputs.clip) === '["2_0",1]', 'the second copy chains from the first')
  assert(chained['2_1'].inputs.lora_name === 'b.safetensors' && chained['2_1'].inputs.strength_model === 0.4)
  assert(JSON.stringify(chained['13'].inputs.model) === '["2_1",0]' && JSON.stringify(chained['3'].inputs.clip) === '["2_1",1]', 'downstream links point at the last copy')
  assert(!chained['2'], 'the unindexed node id never appears in the resolved graph')

  const edit = await loadWorkflow('sdxl-edit', directory)
  const graph = resolveGraph(edit, { ...resolveParameters(edit, { image: PNG, prompt: '1girl', model: 'a.safetensors', denoise: 0.4 }, () => 3) as Values, image: 'aistudio/a.png' })
  assert(graph['13'].inputs.denoise === 0.4 && JSON.stringify(graph['13'].inputs.latent_image) === '["6",0]' && JSON.stringify(graph['6'].inputs.vae) === '["1",2]')
  await rejects(() => resolveParameters(edit, { image: PNG, prompt: 'x', model: 'a', denoise: 1.5 }), 'at most 1')
})

test('Qwen workflows take an optional LoRA stack after the model (and after the consistency LoRA), then the attention kernel', async () => {
  const generate = await loadWorkflow('qwen-image-generate', directory)
  const plain = resolveGraph(generate, resolveParameters(generate, { sigmas: '1, 0.5, 0', prompt: 'A test.' }, () => 1) as Values)
  assert(!plain['6_0'] && JSON.stringify(plain['6a'].inputs.model) === '["1",0]' && JSON.stringify(plain['2'].inputs.model) === '["6a",0]', 'no LoRA by default')
  assert(plain['6a'].class_type === 'ModelAttentionBackend' && plain['6a'].inputs.attention === 'pytorch attention' && plain['1'].inputs.weight_dtype === 'default', 'PyTorch attention and no cast unless the engine sets them')
  const withLora = resolveGraph(generate, resolveParameters(generate, { sigmas: '1, 0.5, 0', prompt: 'A test.', attention: 'comfy kitchen attention', loras: [{ name: 'qwen-2.1/x.safetensors', strength: 0.8 }] }, () => 1) as Values)
  assert(withLora['6_0'].class_type === 'LoraLoaderModelOnly' && withLora['6_0'].inputs.strength_model === 0.8 && JSON.stringify(withLora['6a'].inputs.model) === '["6_0",0]' && withLora['6a'].inputs.attention === 'comfy kitchen attention')

  const consistency = await loadWorkflow('qwen-image-edit-consistency', directory)
  const chained = resolveGraph(consistency, { ...resolveParameters(consistency, { sigmas: '1, 0.5, 0', image: PNG, prompt: 'Fix the wrist.', loras: [{ name: 'x.safetensors', strength: 1 }] }, () => 1) as Values, image: 'aistudio/a.png' })
  assert(JSON.stringify(chained['6_0'].inputs.model) === '["5",0]' && JSON.stringify(chained['6a'].inputs.model) === '["6_0",0]' && JSON.stringify(chained['2'].inputs.model) === '["6a",0]', 'consistency LoRA, then the stack, then the attention kernel')
  assert(!chained['16'] && !('images.image_2' in chained['11'].inputs), 'no reference image without one')
})

test('_each resolves 0, 1, 2 and 4 LoRAs: dropped when empty, chained in order otherwise, downstream rewired to the last copy', async () => {
  const definition: WorkflowDefinition = {
    name: 'each-test',
    parameters: { model: { type: 'string', default: 'base.safetensors' }, loras: { type: 'loras', default: [] } },
    outputs: { image: { node: '3', kind: 'images' } },
    graph: {
      '1': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: '{{model}}' } },
      '2': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['1', 0], lora_name: '{{item.name}}', strength_model: '{{item.strength}}' }, _each: 'loras', _chain: { model: 0 }, _otherwise: ['model'] },
      '3': { class_type: 'KSampler', inputs: { model: ['2', 0] } },
    },
  }
  const graphFor = (loras: { name: string; strength: number }[]) => resolveGraph(definition, resolveParameters(definition, { loras } as never))

  const empty = graphFor([])
  assert(!empty['2_0'] && !empty['2'], 'an empty list drops the _each node like a _when node with no value')
  assert(JSON.stringify(empty['3'].inputs.model) === '["1",0]', 'and its link falls back through _otherwise')

  const one = graphFor([{ name: 'a.safetensors', strength: 0.8 }])
  assert(Object.keys(one).filter((id) => id.startsWith('2_')).length === 1, 'one entry makes one copy')
  assert(one['2_0'].inputs.lora_name === 'a.safetensors' && one['2_0'].inputs.strength_model === 0.8 && JSON.stringify(one['2_0'].inputs.model) === '["1",0]')
  assert(JSON.stringify(one['3'].inputs.model) === '["2_0",0]')

  const two = graphFor([{ name: 'a.safetensors', strength: 0.8 }, { name: 'b.safetensors', strength: 0.4 }])
  assert(JSON.stringify(two['2_0'].inputs.model) === '["1",0]' && JSON.stringify(two['2_1'].inputs.model) === '["2_0",0]', 'copy i>0 chains from the previous copy')
  assert(JSON.stringify(two['3'].inputs.model) === '["2_1",0]')

  const four = graphFor([0, 1, 2, 3].map((index) => ({ name: `l${index}.safetensors`, strength: [0, 0.1, 0.2, 0.3][index] })))
  for (let index = 1; index < 4; index++) assert(JSON.stringify(four[`2_${index}`].inputs.model) === `["2_${index - 1}",0]`, `copy ${index} chains from copy ${index - 1}`)
  assert(four['2_3'].inputs.lora_name === 'l3.safetensors' && four['2_3'].inputs.strength_model === 0.3)
  assert(JSON.stringify(four['3'].inputs.model) === '["2_3",0]', 'the last copy feeds downstream nodes')
  assert(Object.values(four).every((node) => !('_each' in node) && !('_chain' in node)), 'the markers never reach ComfyUI')
})

test('edit workflows: the source is resized, cropped or extended before it is encoded, or a new frame is sampled', async () => {
  const qwen = await loadWorkflow('qwen-image-edit', directory)
  const graphOf = (workflow: Awaited<ReturnType<typeof loadWorkflow>>, values: Record<string, unknown>) =>
    resolveGraph(workflow, { ...resolveParameters(workflow, { image: PNG, prompt: 'Edit.', ...values } as never, () => 1) as Values, image: 'aistudio/a.png' })
  const plain = graphOf(qwen, {})
  assert(!plain['17'] && !plain['18'] && !plain['19'] && !plain['20'], 'nothing added without a size')
  assert(JSON.stringify(plain['11'].inputs['images.image_1']) === '["10",0]' && JSON.stringify(plain['12'].inputs.latent_image) === '["11",2]', 'the source as it is, sampled on its own latent')
  const extended = graphOf(qwen, { width: 1280, height: 800, extend: true, fit_width: 563, fit_height: 800 })
  assert(extended['17'].class_type === 'ImageScale' && extended['17'].inputs.width === 563 && extended['17'].inputs.height === 800 && JSON.stringify(extended['17'].inputs.image) === '["10",0]', JSON.stringify(extended['17']))
  assert(!extended['18'] && JSON.stringify(extended['11'].inputs['images.image_1']) === '["17",0]', 'the source alone, at its placed size, is the reference (Qwen-Image centers it)')
  assert(extended['20'].class_type === 'EmptyLatentImage' && extended['20'].inputs.width === 1280 && JSON.stringify(extended['12'].inputs.latent_image) === '["20",0]', 'sampled in a new frame around it')
  const cropped = graphOf(qwen, { width: 1280, height: 800, scale: true, crop: 'center' })
  assert(!cropped['17'] && JSON.stringify(cropped['18'].inputs.image) === '["10",0]' && cropped['18'].inputs.crop === 'center')
  const reframed = graphOf(qwen, { width: 1280, height: 800, reframe: true })
  assert(!reframed['18'] && !reframed['20'] && reframed['19'].class_type === 'EmptyLatentImage' && JSON.stringify(reframed['12'].inputs.latent_image) === '["19",0]', 'a new frame, the source as a reference')

  const krea = await loadWorkflow('krea2-edit', directory)
  const kreaFrame = graphOf(krea, { width: 1280, height: 800, reframe: true })
  assert(JSON.stringify(kreaFrame['15'].inputs.latent_image) === '["22",0]' && kreaFrame['22'].inputs.width === 1280 && kreaFrame['17'].class_type === 'PreviewImage')
  const kreaScaled = graphOf(krea, { width: 1280, height: 800, scale: true, crop: 'center' })
  assert(JSON.stringify(kreaScaled['6'].inputs.pixels) === '["21",0]' && JSON.stringify(kreaScaled['9'].inputs.image) === '["21",0]' && JSON.stringify(kreaScaled['15'].inputs.latent_image) === '["14",0]')
  const kreaExtended = graphOf(krea, { width: 1280, height: 800, extend: true, fit_width: 563, fit_height: 800, offset_x: 358, blur_width: 53, blur_height: 33 })
  assert(kreaExtended['20'].class_type === 'ImageCompositeMasked' && kreaExtended['20'].inputs.x === 358 && kreaExtended['20a'].inputs.width === 53 && kreaExtended['20a'].inputs.crop === 'center' && kreaExtended['20b'].inputs.width === 1280 && kreaExtended['20c'].inputs.width === 563, 'Krea 2 continues a small cover copy scaled up behind the placed source')
  assert(JSON.stringify(kreaExtended['6'].inputs.pixels) === '["20",0]' && JSON.stringify(kreaExtended['15'].inputs.latent_image) === '["14",0]', 'the canvas is the reference and sets the frame')
  const kreaPlain = graphOf(krea, {})
  assert(JSON.stringify(kreaPlain['6'].inputs.pixels) === '["5",0]' && JSON.stringify(kreaPlain['17'].inputs.images) === '["16",0]', 'without a size the source goes straight in')

  const sdxl = await loadWorkflow('sdxl-edit', directory)
  const sdxlPlain = graphOf(sdxl, { model: 'a.safetensors', denoise: 0.4 })
  assert(!sdxlPlain['18'] && JSON.stringify(sdxlPlain['6'].inputs.pixels) === '["5",0]')
  const sdxlScaled = graphOf(sdxl, { model: 'a.safetensors', denoise: 0.4, width: 1344, height: 768, scale: true, crop: 'center' })
  assert(JSON.stringify(sdxlScaled['6'].inputs.pixels) === '["18",0]' && sdxlScaled['18'].inputs.height === 768)
})

test('every workflow names each node once: a repeated id silently replaces the earlier node when the file is read', async () => {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    if (!entry.name.endsWith('.json')) continue
    const text = await readFile(join(directory, entry.name), 'utf8')
    const graph = text.slice(text.indexOf('"graph"'))
    const ids = [...graph.matchAll(/^\s*"([A-Za-z0-9_]+)": \{ "class_type"/gm)].map((match) => match[1])
    const repeated = ids.filter((id, index) => ids.indexOf(id) !== index)
    assert(!repeated.length, `${entry.name} repeats node ${repeated.join(', ')}`)
  }
})

test('SDXL patch nodes after the LoRA chain compile only when set; the sampler, the second pass and the face pass read the patched model', async () => {
  const generate = await loadWorkflow('sdxl-generate', directory)
  const compile = (workflow: WorkflowDefinition, values: Record<string, unknown>) => resolveGraph(workflow, resolveParameters(workflow, values as never, () => 3) as Values)
  const plain = compile(generate, { prompt: '1girl', model: 'a.safetensors' })
  assert(!Object.values(plain).some((node) => ['ModelSamplingSD3', 'ModelSamplingDiscrete', 'RescaleCFG'].includes(node.class_type)), 'no patch node unless one is set')
  assert(JSON.stringify(plain['13'].inputs.model) === '["1",0]', 'the sampler reads the checkpoint, as before')

  const shifted = compile(generate, { prompt: '1girl', model: 'a.safetensors', sd3_shift: 3 })
  assert(shifted.sd3.class_type === 'ModelSamplingSD3' && shifted.sd3.inputs.shift === 3 && JSON.stringify(shifted.sd3.inputs.model) === '["1",0]', 'ModelSamplingSD3 reads the checkpoint')
  assert(JSON.stringify(shifted['13'].inputs.model) === '["sd3",0]' && !('dv' in shifted) && !('rc' in shifted), 'the sampler reads it; the other patches are absent')

  const patched = compile(generate, { prompt: '1girl', model: 'a.safetensors', v_prediction: true, zsnr: true, rescale_cfg: 0.2, refine_scale: 1.5, refine_width: 1248, refine_height: 1824, face_model: 'f.pt' })
  assert(patched.dv.class_type === 'ModelSamplingDiscrete' && patched.dv.inputs.sampling === 'v_prediction' && patched.dv.inputs.zsnr === true && JSON.stringify(patched.dv.inputs.model) === '["1",0]', 'ModelSamplingDiscrete sets v-prediction and zsnr on the checkpoint')
  assert(patched.rc.class_type === 'RescaleCFG' && patched.rc.inputs.multiplier === 0.2 && JSON.stringify(patched.rc.inputs.model) === '["dv",0]', 'RescaleCFG reads it, after the sampling is set')
  assert(['13', '25', '31'].every((id) => JSON.stringify(patched[id].inputs.model) === '["rc",0]'), 'the first pass, the second pass and the face pass all sample the patched model')

  const traced = compile(generate, { prompt: '1girl', model: 'a.safetensors', rescale_cfg: 0.2, trace: true })
  assert(JSON.stringify(traced.tr.inputs.model) === '["rc",0]' && JSON.stringify(traced['13'].inputs.model) === '["tr",0]' && JSON.stringify(traced.ts.inputs.model) === '["tr",0]', 'the trace sits after the patches, in front of the sampler')

  const chained = compile(generate, { prompt: 'x', model: 'a.safetensors', loras: [{ name: 'a.safetensors', strength: 0.8 }, { name: 'b.safetensors', strength: 0.4 }], sd3_shift: 2.5 })
  assert(JSON.stringify(chained.sd3.inputs.model) === '["2_1",0]' && JSON.stringify(chained['13'].inputs.model) === '["sd3",0]', 'the patches come after the last LoRA of the chain')

  const edit = await loadWorkflow('sdxl-edit', directory)
  const edited = resolveGraph(edit, { ...(resolveParameters(edit, { image: PNG, prompt: '1girl', model: 'a.safetensors', denoise: 0.4, v_prediction: true, rescale_cfg: 0.2 }, () => 3) as Values), image: 'aistudio/a.png' })
  assert(JSON.stringify(edited['13'].inputs.model) === '["rc",0]' && edited.dv.inputs.sampling === 'v_prediction' && edited.dv.inputs.zsnr === false, 'an img2img edit takes the same nodes')
  const plainEdit = resolveGraph(edit, { ...(resolveParameters(edit, { image: PNG, prompt: '1girl', model: 'a.safetensors', denoise: 0.4 }, () => 3) as Values), image: 'aistudio/a.png' })
  assert(!('dv' in plainEdit) && !('rc' in plainEdit) && JSON.stringify(plainEdit['13'].inputs.model) === '["1",0]', 'and none of them unless set')

  const control = await loadWorkflow('sdxl-control', directory)
  const controlled = compile(control, { prompt: '1girl', model: 'a.safetensors', sd3_shift: 3, refine_scale: 1.5, refine_width: 1248, refine_height: 1824, face_model: 'f.pt' })
  assert(['13', '25', '31'].every((id) => JSON.stringify(controlled[id].inputs.model) === '["sd3",0]'), 'a ControlNet generation takes the same patch in all three passes')
})

test('a GGUF Qwen-Image DiT loads through UnetLoaderGGUF; the UNETLoader drops out and every consumer takes the loader kept', async () => {
  const gguf = 'qwen-2.1/abenzerps-UC-Q4_K_M.gguf'
  const generate = await loadWorkflow('qwen-image-generate', directory)
  const graph = resolveGraph(generate, resolveParameters(generate, { sigmas: '1, 0.5, 0', prompt: 'A test.', model: '', model_gguf: gguf }, () => 1) as Values)
  assert(!graph['1'] && graph['1g'].class_type === 'UnetLoaderGGUF' && graph['1g'].inputs.unet_name === gguf, 'the GGUF loader replaces the UNETLoader')
  assert(JSON.stringify(graph['6a'].inputs.model) === '["1g",0]', 'the attention kernel reads the GGUF model')
  const plain = resolveGraph(generate, resolveParameters(generate, { sigmas: '1, 0.5, 0', prompt: 'A test.' }, () => 1) as Values)
  assert(!plain['1g'] && plain['1'].class_type === 'UNETLoader' && JSON.stringify(plain['6a'].inputs.model) === '["1",0]', 'any other file keeps the UNETLoader as before')

  const edit = await loadWorkflow('qwen-image-edit', directory)
  const edited = resolveGraph(edit, { ...(resolveParameters(edit, { image: PNG, prompt: 'Edit.', model: '', model_gguf: gguf }, () => 1) as Values), image: 'aistudio/a.png' })
  assert(!edited['1'] && JSON.stringify(edited['6a'].inputs.model) === '["1g",0]', 'the edit loads the GGUF model the same way')
})

test('a GGUF Krea 2 DiT loads through UnetLoaderGGUF in every Krea 2 workflow', async () => {
  const gguf = 'krea2/museByStableYogi_v40Q8Extended.gguf'
  // the node that takes the model first: the attention kernel, or the control workflow's control LoRA (the keyframe's edit patch drops out without a reference)
  for (const [name, consumer, extra] of [['krea2-generate', '2a', {}], ['krea2-edit', '2a', { image: PNG }], ['krea2-control', 'c20', {}], ['krea2-keyframe', '2a', {}]] as const) {
    const workflow = await loadWorkflow(name, directory)
    const values = resolveParameters(workflow, { prompt: 'A test.', model: '', model_gguf: gguf, ...extra }, () => 1) as Values
    const graph = resolveGraph(workflow, 'image' in extra ? { ...values, image: 'aistudio/a.png' } : values)
    assert(!graph['1'] && graph['1g'].class_type === 'UnetLoaderGGUF' && graph['1g'].inputs.unet_name === gguf, `${name}: the GGUF loader replaces the UNETLoader`)
    assert(JSON.stringify(graph[consumer].inputs.model) === '["1g",0]', `${name}: the model's first consumer reads the GGUF model`)
    const plainValues = resolveParameters(workflow, { prompt: 'A test.', ...extra }, () => 1) as Values
    const plain = resolveGraph(workflow, 'image' in extra ? { ...plainValues, image: 'aistudio/a.png' } : plainValues)
    assert(!plain['1g'] && plain['1'].class_type === 'UNETLoader' && JSON.stringify(plain[consumer].inputs.model) === '["1",0]', `${name}: any other file keeps the UNETLoader`)
  }
})

/** A compile of one workflow: optional nodes resolved, parameters defaulted. */
const compileWith = (workflow: WorkflowDefinition, values: Record<string, unknown>) => resolveGraph(workflow, resolveParameters(workflow, values as never, () => 3) as Values)

/** A compile of an edit: its source is uploaded as `image`, and `uploads` names any other picture the graph loads. */
const compileEdit = (workflow: WorkflowDefinition, values: Record<string, unknown>, uploads: Record<string, string> = {}) => resolveGraph(workflow, {
  ...(resolveParameters(workflow, { image: PNG, ...values } as never, () => 3) as Values), image: 'aistudio/a.png', ...uploads,
})

test('FLUX 3 Image Klein workflows compile with their optional nodes: the LoRA chain, the merge and trace, and the source, extend and reference pictures of its edit', async () => {
  const generate = await loadWorkflow('flux3-klein-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!Object.values(plain).some((node) => ['LoraLoaderModelOnly', 'AIStudioMerge', 'AIStudioMergeTrace', 'AIStudioMergeTraceSave'].includes(node.class_type)), 'no LoRA, merge or trace unless set')
  assert(JSON.stringify(plain['2a'].inputs.model) === '["1",0]' && JSON.stringify(plain['14'].inputs.model) === '["2a",0]', 'the sampler reads the attention kernel on the checkpoint')
  const loras = compileWith(generate, { prompt: 'A lighthouse.', loras: [{ name: 'a.safetensors', strength: 0.8 }, { name: 'b.safetensors', strength: 0.4 }] })
  assert(loras['2_0'].inputs.lora_name === 'a.safetensors' && JSON.stringify(loras['2_1'].inputs.model) === '["2_0",0]' && JSON.stringify(loras['2a'].inputs.model) === '["2_1",0]', 'two LoRAs chain, and the attention kernel reads the last one')
  const traced = compileWith(generate, { prompt: 'A lighthouse.', merge: '{"nodes":[]}', trace: true })
  assert(traced.mg.inputs.recipe === '{"nodes":[]}' && JSON.stringify(traced['2a'].inputs.model) === '["mg",0]' && JSON.stringify(traced['14'].inputs.model) === '["tr",0]' && JSON.stringify(traced.ts.inputs.model) === '["tr",0]', 'the merge feeds the attention kernel, and the trace sits in front of the sampler')

  const edit = await loadWorkflow('flux3-klein-edit', directory)
  const source = compileEdit(edit, { prompt: 'A lighthouse.' })
  assert(JSON.stringify(source['17'].inputs['images.image0']) === '["5",0]' && !('images.image1' in source['17'].inputs) && !source.r1, 'the source alone is the first reference picture')
  const extended = compileEdit(edit, { prompt: 'A lighthouse.', width: 1280, height: 800, extend: true, fit_width: 563, fit_height: 800 })
  assert(extended['20'].inputs.width === 563 && JSON.stringify(extended['17'].inputs['images.image0']) === '["20",0]', 'extend places the source at its fitted size')
  const scaled = compileEdit(edit, { prompt: 'A lighthouse.', width: 1280, height: 800, scale: true, crop: 'center' })
  assert(scaled['21'].inputs.width === 1280 && JSON.stringify(scaled['17'].inputs['images.image0']) === '["21",0]', 'scale resizes the source before it is encoded')
  const referenced = compileEdit(edit, { prompt: 'A lighthouse.', reference: PNG }, { reference: 'aistudio/r.png' })
  assert(referenced.r1.inputs.image === 'aistudio/r.png' && JSON.stringify(referenced['17'].inputs['images.image1']) === '["r1",0]' && !referenced.r2, 'a reference picture is the second image of the reference multi-latent')
})

test('MOSS-Image workflows compile with their optional nodes: the LoRA chain, the SLG patch, the merge and trace, and the size of its edit', async () => {
  const generate = await loadWorkflow('moss-image-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!plain.slg && !plain.tr && !plain.mg && !plain['2_0'], 'no SLG, trace, merge or LoRA unless set')
  assert(JSON.stringify(plain['14'].inputs.model) === '["2a",0]', 'the sampler reads the attention kernel')
  const slg = compileWith(generate, { prompt: 'A lighthouse.', slg: true, trace: true, loras: [{ name: 'a.safetensors', strength: 1 }] })
  assert(slg.slg.inputs.single_layers === '22' && JSON.stringify(slg.slg.inputs.model) === '["2a",0]' && JSON.stringify(slg.tr.inputs.model) === '["slg",0]' && JSON.stringify(slg['14'].inputs.model) === '["tr",0]', 'SLG sits after the attention kernel, and the trace after SLG')

  const edit = await loadWorkflow('moss-image-edit', directory)
  const plainEdit = compileEdit(edit, { prompt: 'A lighthouse.' })
  assert(JSON.stringify(plainEdit['6'].inputs.pixels) === '["5",0]' && JSON.stringify(plainEdit['13'].inputs.model) === '["2a",0]' && plainEdit['13'].inputs.denoise === 0.55, 'an edit without a size encodes the source as it is, with the default denoise')
  const sized = compileEdit(edit, { prompt: 'A lighthouse.', width: 1024, height: 1280, scale: true, crop: 'center', slg: true })
  assert(sized['18'].inputs.width === 1024 && JSON.stringify(sized['6'].inputs.pixels) === '["18",0]' && JSON.stringify(sized['13'].inputs.model) === '["slg",0]', 'a size scales the source, and SLG sits on the edit too')
})

test('Anima workflows compile with their optional nodes: the second pass (latent or 4x model), the face pass, the LoRA chain and trace, and the size of its edit', async () => {
  const generate = await loadWorkflow('anima-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!plain['20'] && !plain['21'] && !plain['25'] && !plain['26'] && !plain['30'] && !plain['31'], 'no second pass and no face pass unless set')
  assert(JSON.stringify(plain['15'].inputs.images) === '["14",0]', 'the first pass is the picture')
  const latent = compileWith(generate, { prompt: 'A lighthouse.', refine_scale: 1.5, refine_strength: 0.35, refine_steps: 30, refine_width: 1536, refine_height: 1536 })
  assert(latent['20'].class_type === 'LatentUpscale' && latent['20'].inputs.width === 1536 && JSON.stringify(latent['25'].inputs.latent_image) === '["20",0]' && latent['25'].inputs.denoise === 0.35 && !latent['21'], 'a latent second pass upscales the first pass and redraws it at its strength')
  assert(JSON.stringify(latent['15'].inputs.images) === '["26",0]' && JSON.stringify(latent['26'].inputs.samples) === '["25",0]', 'the second pass is the picture')
  const upscaled = compileWith(generate, { prompt: 'A lighthouse.', refine_scale: 1.5, refine_model: 'photo.pth', refine_strength: 0.35, refine_steps: 30 })
  assert(upscaled['22'].class_type === 'ImageUpscaleWithModel' && JSON.stringify(upscaled['22'].inputs.image) === '["14",0]' && JSON.stringify(upscaled['24'].inputs.pixels) === '["23",0]' && JSON.stringify(upscaled['25'].inputs.latent_image) === '["24",0]', 'a 4x model upscales the first picture, and the second pass samples its encoding')
  const faced = compileWith(generate, { prompt: 'A lighthouse.', face_model: 'bbox/face_yolov8m.pt', face_strength: 0.4, face_size: 1024, face_steps: 30, face_padding: 3, face_threshold: 0.5, face_feather: 5 })
  assert(faced['30'].class_type === 'UltralyticsDetectorProvider' && JSON.stringify(faced['31'].inputs.bbox_detector) === '["30",0]' && JSON.stringify(faced['15'].inputs.images) === '["31",0]' && faced['31'].inputs.denoise === 0.4, 'the face pass redraws the faces its detector finds')
  const traced = compileWith(generate, { prompt: 'A lighthouse.', trace: true, loras: [{ name: 'a.safetensors', strength: 1 }] })
  assert(JSON.stringify(traced['13'].inputs.model) === '["tr",0]' && JSON.stringify(traced.tr.inputs.model) === '["2a",0]' && JSON.stringify(traced['2_0'].inputs.model) === '["1",0]', 'the trace sits in front of the first pass, after the LoRA chain')

  const edit = await loadWorkflow('anima-edit', directory)
  assert(JSON.stringify(compileEdit(edit, { prompt: 'A lighthouse.' })['6'].inputs.pixels) === '["5",0]', 'an edit without a size encodes the source as it is')
  const sized = compileEdit(edit, { prompt: 'A lighthouse.', width: 1024, height: 1024, scale: true, crop: 'center' })
  assert(sized['18'].class_type === 'ImageScale' && JSON.stringify(sized['6'].inputs.pixels) === '["18",0]', 'a size scales the source before it is encoded')
})

test('Z-Image workflows compile with their optional nodes: the negative prompt, the LoRA chain and shift, the trace, the control pre-processors, and the size of its edit', async () => {
  const generate = await loadWorkflow('z-image-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!plain['11'] && JSON.stringify(plain['14'].inputs.negative) === '["12",0]', 'no negative prompt: the sampler takes the zeroed conditioning')
  assert(JSON.stringify(plain['14'].inputs.model) === '["ms",0]' && plain.ms.inputs.shift === 3, 'the sampler reads the shift on the checkpoint')
  const negative = compileWith(generate, { prompt: 'A lighthouse.', negative: 'blurry', loras: [{ name: 'a.safetensors', strength: 0.5 }] })
  assert(negative['11'].inputs.text === 'blurry' && JSON.stringify(negative['14'].inputs.negative) === '["11",0]' && JSON.stringify(negative.ms.inputs.model) === '["2a",0]' && JSON.stringify(negative['2a'].inputs.model) === '["2_0",0]', 'a negative prompt is encoded, and the LoRA chain runs before the shift')
  const traced = compileWith(generate, { prompt: 'A lighthouse.', trace: true })
  assert(JSON.stringify(traced['14'].inputs.model) === '["tr",0]' && JSON.stringify(traced.tr.inputs.model) === '["ms",0]' && traced.ts.class_type === 'AIStudioMergeTraceSave', 'the trace sits after the shift, in front of the sampler')

  const control = await loadWorkflow('z-image-control', directory)
  const posed = resolveGraph(control, { ...(resolveParameters(control, { prompt: 'A lighthouse.', control_image: PNG, pre_pose: true } as never, () => 3) as Values), control_image: 'aistudio/c.png' })
  assert(posed.c1.inputs.image === 'aistudio/c.png' && posed.c3.class_type === 'DWPreprocessor' && JSON.stringify(posed.c9.inputs.image) === '["c3",0]' && !posed.c4 && !posed.c7 && posed.c8.inputs.name === 'z-image/Z-Image-Turbo-Fun-Controlnet-Union.safetensors', 'a pose pre-processor draws the picture the control patch reads')
  const drawn = resolveGraph(control, resolveParameters(control, { prompt: 'A lighthouse.', pose_json: '{"people":[]}' } as never, () => 3) as Values)
  assert(drawn.c7a.class_type === 'AIStudioPoseFromJSON' && JSON.stringify(drawn.c9.inputs.image) === '["c7",0]' && !drawn.c1 && !drawn.c3, 'a pose from JSON needs no picture')
  assert(JSON.stringify(drawn['14'].inputs.model) === '["ms",0]' && JSON.stringify(drawn.c9.inputs.model) === '["6a",0]', 'the control patch sits between the attention kernel and the shift')

  const edit = await loadWorkflow('z-image-edit', directory)
  const sized = compileEdit(edit, { prompt: 'A lighthouse.', width: 1024, height: 1024, scale: true, crop: 'center' })
  assert(sized['18'].class_type === 'ImageScale' && JSON.stringify(sized['6'].inputs.pixels) === '["18",0]' && JSON.stringify(compileEdit(edit, { prompt: 'A lighthouse.' })['6'].inputs.pixels) === '["5",0]', 'a size scales the source; without one the source is encoded as it is')
})

test('Pony V7 workflows compile with their optional nodes: the trace after the shift, the merge under the LoRA chain, and the size of its edit', async () => {
  const generate = await loadWorkflow('ponyv7-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!plain.tr && !plain.ts && !plain.mg && JSON.stringify(plain['14'].inputs.model) === '["2b",0]', 'the sampler reads the shift, with no trace or merge')
  const traced = compileWith(generate, { prompt: 'A lighthouse.', trace: true, merge: '{"nodes":[]}', loras: [{ name: 'a.safetensors', strength: 1 }] })
  assert(JSON.stringify(traced['14'].inputs.model) === '["tr",0]' && JSON.stringify(traced.tr.inputs.model) === '["2b",0]' && JSON.stringify(traced['2_0'].inputs.model) === '["mg",0]' && JSON.stringify(traced.mg.inputs.model) === '["1",0]', 'the merge feeds the LoRA chain, and the trace sits after the shift')

  const edit = await loadWorkflow('ponyv7-edit', directory)
  assert(JSON.stringify(compileEdit(edit, { prompt: 'A lighthouse.' })['13'].inputs.model) === '["2b",0]', 'an edit samples the shifted model')
  const sized = compileEdit(edit, { prompt: 'A lighthouse.', width: 1024, height: 1024, scale: true, crop: 'center' })
  assert(sized['18'].class_type === 'ImageScale' && JSON.stringify(sized['6'].inputs.pixels) === '["18",0]', 'a size scales the source before it is encoded')
})

test('Chroma1-HD workflows compile with their optional nodes: the trace in front of the guider, the LoRA chain and merge, and the size of its edit', async () => {
  const generate = await loadWorkflow('chroma-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(!plain.tr && !plain.ts && JSON.stringify(plain['12c'].inputs.model) === '["2b",0]', 'the guider reads the shift, with no trace')
  const traced = compileWith(generate, { prompt: 'A lighthouse.', trace: true, loras: [{ name: 'a.safetensors', strength: 1 }] })
  assert(JSON.stringify(traced['12c'].inputs.model) === '["tr",0]' && JSON.stringify(traced.tr.inputs.model) === '["2b",0]' && JSON.stringify(traced['2_0'].inputs.model) === '["1",0]', 'the trace sits after the shift, in front of the guider')

  const edit = await loadWorkflow('chroma-edit', directory)
  assert(JSON.stringify(compileEdit(edit, { prompt: 'A lighthouse.' })['12c'].inputs.model) === '["2b",0]', 'an edit guides the shifted model')
  const sized = compileEdit(edit, { prompt: 'A lighthouse.', width: 1152, height: 1152, scale: true, crop: 'center' })
  assert(sized['18'].class_type === 'ImageScale' && JSON.stringify(sized['6'].inputs.pixels) === '["18",0]', 'a size scales the source before it is encoded')
})

test('Ideogram 4 workflows compile with the unconditional twin as the negative pass, a LoRA chain on the conditional model, and the file, size, steps and cfg the run sends', async () => {
  const generate = await loadWorkflow('ideogram4-generate', directory)
  const plain = compileWith(generate, { prompt: '{"high_level_description":"A lighthouse."}' })
  assert(!plain['2_0'] && JSON.stringify(plain['3'].inputs.model) === '["1",0]', 'no LoRA by default: the late low-cfg window reads the conditional model')
  assert(plain['4'].inputs.unet_name === 'ideogram4_unconditional_int8_convrot.safetensors' && JSON.stringify(plain['13'].inputs.model_negative) === '["4",0]', 'the unconditional twin runs the negative pass')
  assert(JSON.stringify(plain['13'].inputs.negative) === '["8",0]' && JSON.stringify(plain['8'].inputs.conditioning) === '["7",0]', 'and reads the prompt with its text zeroed')
  assert(plain['13'].inputs.cfg === 7 && plain['3'].inputs.cfg === 3 && plain['3'].inputs.start_percent === 0.7 && plain['10'].inputs.steps === 20 && plain['10'].inputs.std === 1.75, 'cfg 7, the template window at cfg 3, and the default schedule')
  const lora = compileWith(generate, { prompt: 'A lighthouse.', steps: 48, std: 1.5, loras: [{ name: 'a.safetensors', strength: 0.5 }, { name: 'b.safetensors', strength: 1 }] })
  assert(JSON.stringify(lora['2_1'].inputs.model) === '["2_0",0]' && lora['2_1'].inputs.lora_name === 'b.safetensors' && JSON.stringify(lora['3'].inputs.model) === '["2_1",0]', 'the LoRAs chain on the conditional model, and the window reads the last one')
  assert(JSON.stringify(lora['13'].inputs.model_negative) === '["4",0]' && lora['10'].inputs.steps === 48 && lora['10'].inputs.std === 1.5, 'the twin keeps no LoRA, and the steps and schedule come from the run')
  const fp8 = compileWith(generate, { prompt: 'A lighthouse.', model: 'ideogram4_fp8_scaled.safetensors', uncond: 'ideogram4_unconditional_fp8_scaled.safetensors', width: 1344, height: 768, cfg: 5 })
  assert(fp8['1'].inputs.unet_name === 'ideogram4_fp8_scaled.safetensors' && fp8['4'].inputs.unet_name === 'ideogram4_unconditional_fp8_scaled.safetensors' && fp8['9'].inputs.width === 1344 && fp8['10'].inputs.height === 768 && fp8['13'].inputs.cfg === 5, 'the fp8 files, size and cfg come from the run')
  await rejects(() => compileWith(generate, { prompt: 'A lighthouse.', width: 1000 }), 'must be a multiple of 16')
})

test('HiDream-O1 generate workflow compiles with its optional nodes: the Dev default, the Full recipe, the flow sigmas or a named scheduler, and the LoRA chain', async () => {
  const generate = await loadWorkflow('hidream-o1-generate', directory)
  const dev = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(dev['1'].inputs.ckpt_name === 'hidream-o1/hidream_o1_image_dev_fp8_scaled.safetensors' && dev['8'].class_type === 'SamplerLCM' && dev['8'].inputs.noise_clip_std === 2.5 && dev['3'].inputs.noise_scale === 7.6, 'the Dev default samples with LCM at a noise scale of 7.6')
  assert(!dev['10'] && !dev['2'] && JSON.stringify(dev['11'].inputs.sigmas) === '["9",0]' && dev['9'].inputs.scheduler === 'normal' && JSON.stringify(dev['11'].inputs.model) === '["3",0]' && JSON.stringify(dev['3'].inputs.model) === '["1",0]', 'with no LoRA and no sigmas, the schedule is BasicScheduler normal on the noise-scaled checkpoint')
  const chained = compileWith(generate, { prompt: 'A lighthouse.', loras: [{ name: 'a.safetensors', strength: 0.5 }, { name: 'b.safetensors', strength: 0.8 }] })
  assert(chained['2_0'].inputs.lora_name === 'a.safetensors' && chained['2_0'].inputs.strength_model === 0.5 && JSON.stringify(chained['2_0'].inputs.model) === '["1",0]' && JSON.stringify(chained['2_1'].inputs.model) === '["2_0",0]' && JSON.stringify(chained['3'].inputs.model) === '["2_1",0]', 'the LoRAs chain in order, and the noise scale reads the last one')

  const full = compileWith(generate, { prompt: 'A lighthouse.', negative: 'blurry', sampler: 'uni_pc', steps: 50, cfg: 5, model: 'hidream-o1/hidream_o1_image_bf16.safetensors', sigmas: '1.0,0.5,0.0' })
  assert(!full['3'] && !full['8'] && full['7'].inputs.sampler_name === 'uni_pc' && JSON.stringify(full['11'].inputs.sampler) === '["7",0]' && JSON.stringify(full['11'].inputs.model) === '["1",0]', 'the Full sampler runs on the noise scale the checkpoint sets, with no LCM')
  assert(full['1'].inputs.ckpt_name === 'hidream-o1/hidream_o1_image_bf16.safetensors' && full['5'].inputs.text === 'blurry' && full['10'].inputs.sigmas === '1.0,0.5,0.0' && JSON.stringify(full['11'].inputs.sigmas) === '["10",0]' && full['11'].inputs.cfg === 5 && full['11'].inputs.noise_seed === 3 && full['6'].inputs.width === 2048, 'the Full checkpoint, the negative prompt, the flow sigmas, cfg 5 and the seed reach the sampler')
  const named = compileWith(generate, { prompt: 'A lighthouse.', sampler: 'uni_pc', steps: 50, cfg: 5, scheduler: 'karras' })
  assert(!named['10'] && named['9'].inputs.scheduler === 'karras' && named['9'].inputs.steps === 50 && JSON.stringify(named['11'].inputs.sigmas) === '["9",0]', 'a named scheduler runs through BasicScheduler')
})

test('HiDream-O1 edit workflow compiles with its references and size: the source is picture 1, scale, crop, extend and reframe set the source and the frame, and the sampler switch applies', async () => {
  const edit = await loadWorkflow('hidream-o1-edit', directory)
  const plain = compileEdit(edit, { prompt: 'Make it night.', width: 1024, height: 1024 })
  assert(plain['6'].inputs.image === 'aistudio/a.png' && !plain['6s'] && !plain['6f'] && !plain.ref2 && JSON.stringify(plain.refs.inputs['images.image_1']) === '["6",0]' && !plain.refs.inputs['images.image_2'] && plain['8'].inputs.width === 1024, 'the source alone is picture 1, sampled on a canvas of the output size')
  assert(JSON.stringify(plain['12'].inputs.positive) === '["refs",0]' && JSON.stringify(plain['12'].inputs.negative) === '["refs",1]' && plain['1'].inputs.ckpt_name === 'hidream-o1/hidream_o1_image_bf16.safetensors' && plain['9'].inputs.sampler_name === 'uni_pc' && plain['12'].inputs.cfg === 5 && !plain['3'], 'the edit defaults to the Full checkpoint: uni_pc at cfg 5, with no LCM noise scale')
  const scaled = compileEdit(edit, { prompt: 'Make it night.', width: 1024, height: 1024, scale: true, crop: 'center' }, { reference: 'aistudio/r.png', reference_9: 'aistudio/r9.png' })
  assert(scaled['6s'].class_type === 'ImageScale' && scaled['6s'].inputs.crop === 'center' && JSON.stringify(scaled['6s'].inputs.image) === '["6",0]' && JSON.stringify(scaled.refs.inputs['images.image_1']) === '["6s",0]', 'a size scales and crops the source before it is referenced')
  assert(scaled.ref2.inputs.image === 'aistudio/r.png' && JSON.stringify(scaled.refs.inputs['images.image_2']) === '["ref2",0]' && scaled.ref10.inputs.image === 'aistudio/r9.png' && JSON.stringify(scaled.refs.inputs['images.image_10']) === '["ref10",0]' && !scaled.ref3, 'the first reference is picture 2, and reference_9 is picture 10')
  const extended = compileEdit(edit, { prompt: 'Make it night.', width: 1280, height: 800, extend: true, fit_width: 563, fit_height: 800 })
  assert(extended['6f'].inputs.width === 563 && extended['6f'].inputs.height === 800 && JSON.stringify(extended.refs.inputs['images.image_1']) === '["6f",0]' && !extended['6s'] && extended['8'].inputs.width === 1280, 'extend fits the source to its place, which is picture 1, and samples the new frame')
  const reframed = compileEdit(edit, { prompt: 'Make it night.', width: 1024, height: 1024, reframe: true, sampler: 'lcm', steps: 28, cfg: 1 })
  assert(!reframed['6f'] && !reframed['6s'] && JSON.stringify(reframed.refs.inputs['images.image_1']) === '["6",0]' && reframed['9l'].class_type === 'SamplerLCM' && JSON.stringify(reframed['12'].inputs.sampler) === '["9l",0]' && reframed['3'].inputs.noise_scale === 7.6 && reframed['12'].inputs.cfg === 1, 'reframe samples the new frame with the source as it is, and LCM takes the Dev noise scale')
  const sigma = compileEdit(edit, { prompt: 'Make it night.', steps: 50, sigmas: '1.0,0.0' })
  assert(sigma['11s'].inputs.sigmas === '1.0,0.0' && JSON.stringify(sigma['12'].inputs.sigmas) === '["11s",0]', 'a flow schedule from the recipe sets the sigmas')
})

test('MiniMax H3 Image workflows compile: the 6-step recipe with an empty negative, its own VAE, the LoRA chain, and an edit whose source is picture 1 and whose references follow in order up to picture 16', async () => {
  const generate = await loadWorkflow('minimax-h3-image-generate', directory)
  const plain = compileWith(generate, { prompt: 'A lighthouse.' })
  assert(plain['1'].inputs.unet_name === 'minimax-h3-image/minimax_h3_image_pruned_bf16.safetensors' && plain['3'].inputs.type === 'minimax' && plain['4'].inputs.vae_name === 'minimax-h3-image/minimax_h3_image_vae_fp16.safetensors', 'the INT8 ConvRot DiT, the H3 encoder as type minimax and the image VAE by default')
  assert(plain['14'].inputs.steps === 6 && plain['14'].inputs.cfg === 1 && plain['14'].inputs.sampler_name === 'euler' && plain['14'].inputs.scheduler === 'simple' && plain['10'].inputs.width === 4096 && plain['10'].inputs.height === 4096, 'six steps at cfg 1, euler/simple, on a 2048 x 2048 canvas by default')
  assert(JSON.stringify(plain['11'].inputs.conditioning) === '["10",0]' && JSON.stringify(plain['14'].inputs.negative) === '["11",0]' && JSON.stringify(plain['14'].inputs.latent_image) === '["10",1]' && !('images.image_1' in plain['10'].inputs), 'the negative is the zeroed prompt and the canvas is the conditioning node\'s latent')
  assert(!Object.values(plain).some((node) => node.class_type === 'LoraLoaderModelOnly') && JSON.stringify(plain['2a'].inputs.model) === '["1",0]', 'no LoRA unless set')
  const loras = compileWith(generate, { prompt: 'A lighthouse.', loras: [{ name: 'a.safetensors', strength: 0.8 }] })
  assert(loras['2_0'].inputs.lora_name === 'a.safetensors' && JSON.stringify(loras['2a'].inputs.model) === '["2_0",0]', 'a LoRA sits in front of the attention kernel')

  const edit = await loadWorkflow('minimax-h3-image-edit', directory)
  const source = compileEdit(edit, { prompt: 'Make it night.', width: 2048, height: 1536 })
  assert(JSON.stringify(source['10'].inputs['images.image_1']) === '["5",0]' && !('images.image_2' in source['10'].inputs) && !source.r1 && source['10'].inputs.width === 2048 && source['10'].inputs.height === 1536 && JSON.stringify(source['10'].inputs.vae) === '["4",0]', 'the source alone is picture 1, with the VAE wired, on a frame of the output size')
  const referenced = compileEdit(edit, { prompt: 'Make it night.', width: 2048, height: 2048, scale: true, crop: 'center' }, { reference: 'aistudio/r.png', reference_2: 'aistudio/r2.png', reference_15: 'aistudio/r15.png' })
  assert(JSON.stringify(referenced['10'].inputs['images.image_1']) === '["21",0]' && referenced['21'].inputs.crop === 'center', 'a size scales and crops the source before it is encoded')
  assert(JSON.stringify(referenced['10'].inputs['images.image_2']) === '["r1",0]' && JSON.stringify(referenced['10'].inputs['images.image_3']) === '["r2",0]' && JSON.stringify(referenced['10'].inputs['images.image_16']) === '["r15",0]' && referenced.r15.inputs.image === 'aistudio/r15.png' && !referenced.r3, 'references are pictures 2, 3 … 16 in their slots')
  const extended = compileEdit(edit, { prompt: 'Make it night.', width: 2560, height: 1536, extend: true, fit_width: 1536, fit_height: 1536 })
  assert(extended['20'].inputs.width === 1536 && JSON.stringify(extended['10'].inputs['images.image_1']) === '["20",0]' && !extended['21'] && extended['10'].inputs.width === 2560, 'extend fits the source to its place as picture 1 and samples the new frame')
  const reframed = compileEdit(edit, { prompt: 'Make it night.', width: 2048, height: 2048, reframe: true })
  assert(!reframed['20'] && !reframed['21'] && JSON.stringify(reframed['10'].inputs['images.image_1']) === '["5",0]', 'reframe samples a new frame with the source as it is')
  assert(edit.parameters.reference_15 && !('reference_16' in edit.parameters) && !('negative' in edit.parameters) && !('negative' in generate.parameters), 'fifteen references and no negative prompt on either workflow')
})

test('Krea PoseBridge routes drawn and extracted poses to its sampler', async () => {
  const workflow = await loadWorkflow('krea2-pose', directory)
  const drawn = resolveGraph(workflow, resolveParameters(workflow, { prompt: 'A person', pose_json: '{"people":[]}' } as never) as Values)
  assert(drawn.p4.class_type === 'AIStudioKreaPoseFromJSON' && !drawn.p3)
  assert(JSON.stringify(drawn.p6.inputs.pose_condition) === '["p4",0]' && drawn.p6.inputs.steps === 8)
  const extracted = resolveGraph(workflow, resolveParameters(workflow, { prompt: 'A person', control_image: PNG } as never) as unknown as Values)
  assert(extracted.p3.class_type === 'Krea2PoseExtractor' && !extracted.p4)
  assert(JSON.stringify(extracted.p6.inputs.pose_condition) === '["p3",0]')
})
