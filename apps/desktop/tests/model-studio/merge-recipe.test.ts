import { test } from 'bun:test'
import type { MergeExperiment, MergeRecipe, MergeSource } from '../../src/plugins/model-studio/contracts/merge.ts'
import { MERGE_ARCHITECTURES, architectureView, discoverBlocks } from '../../src/plugins/model-studio/domain/merge/architectures.ts'
import { compareSources, logicalTensors, quantizedLayout } from '../../src/plugins/model-studio/domain/merge/compat.ts'
import { compileMergeRecipe, recipeJson } from '../../src/plugins/model-studio/domain/merge/compile.ts'
import { estimateBytes, formatBytes } from '../../src/plugins/model-studio/domain/merge/estimate.ts'
import { cellValue, emptyWeights, setBand, setCell } from '../../src/plugins/model-studio/domain/merge/matrix.ts'
import { LORA_MERGE_METHODS, MERGE_METHODS, methodDefaults, paramProblems } from '../../src/plugins/model-studio/domain/merge/methods.ts'
import { defaultRecipe, recipeSummary, sweepRecipes, validateRecipe } from '../../src/plugins/model-studio/domain/merge/recipe.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PREFIX = 'model.diffusion_model.'
const tensor = (name: string, dtype: string, shape: number[]) => ({ name, dtype, shape })

/** A small Krea 2 file: 28 blocks of the real layer names, at the sizes given. */
function krea2Tensors(options: { prefix?: string; quant?: 'int8' | 'fp8-scaled' | 'fp8'; dim?: number } = {}) {
  const { prefix = '', quant, dim = 8 } = options
  const out: { name: string; dtype: string; shape: number[] }[] = []
  const weight = (name: string, shape: number[]) => {
    const key = `${prefix}${name}`
    if (!quant) { out.push(tensor(key, 'BF16', shape)); return }
    out.push(tensor(key, quant === 'int8' ? 'I8' : 'F8_E4M3', shape))
    if (quant === 'fp8') return
    const layer = key.slice(0, -'.weight'.length)
    out.push(tensor(`${layer}.comfy_quant`, 'U8', [64]), tensor(`${layer}.weight_scale`, 'F32', [1]))
  }
  for (let n = 0; n < 28; n++) {
    for (const name of ['wq', 'wk', 'wv', 'wo', 'gate']) weight(`blocks.${n}.attn.${name}.weight`, [dim, dim])
    for (const name of ['gate', 'up', 'down']) weight(`blocks.${n}.mlp.${name}.weight`, [dim, dim])
    out.push(tensor(`${prefix}blocks.${n}.attn.qknorm.qnorm.scale`, 'BF16', [dim]), tensor(`${prefix}blocks.${n}.prenorm.scale`, 'BF16', [dim]), tensor(`${prefix}blocks.${n}.mod.lin.weight`, 'BF16', [dim * 6, dim]))
  }
  out.push(tensor(`${prefix}first.weight`, 'BF16', [dim, 4]), tensor(`${prefix}last.linear.weight`, 'BF16', [4, dim]))
  return out
}

const source = (id: string, name: string, feeds: MergeSource['feeds'] = 'model'): MergeSource => ({
  id, record: `rec-${id}`, sha256: id === 'A' ? 'aa' : null, name, version: null, family: 'krea2',
  kind: feeds === 'lora' ? 'lora' : 'diffusion-model', feeds, folder: feeds === 'lora' ? 'loras' : 'diffusion_models', file: `krea2/${name}.safetensors`,
  precision: 'bf16', quantized: null, size: 1, triggerWords: [], mergedFrom: null,
})

const blocks = discoverBlocks('krea2', 'model', krea2Tensors().map((item) => item.name))
const view = architectureView('krea2', 'model', blocks)

const experiment = (sources: MergeSource[], mergeKind: MergeExperiment['mergeKind'] = 'model'): MergeExperiment => ({
  schemaVersion: 1, kind: 'merge-experiment', id: 'exp1', name: 'Krea Exp', createdAt: 0, updatedAt: 0, mergeKind, architecture: 'krea2', engine: 'krea2',
  sources, nextSource: sources.length, blocks: { model: blocks }, recipe: null, candidates: [],
  tests: { prompts: [], setup: { width: null, height: null, steps: null, sampler: null, cfg: null }, columns: [] }, saveForm: null, status: null, view: { candidate: null, compare: null },
})

const tied = (sources: MergeSource[]): MergeRecipe => {
  const base = defaultRecipe('model', 'krea2', sources, view)
  return {
    ...base,
    model: { mode: 'merge', method: 'ties', base: 'A', inputs: [{ source: 'B', weight: 1 }, { source: 'C', weight: 1 }], params: methodDefaults('ties'), weights: setBand(view, emptyWeights(view, 1), 'late', 0.8) },
  }
}

test('the method catalog matches the plan table', () => {
  const ids = Object.keys(MERGE_METHODS)
  assert(ids.length === 23, `${ids.length} methods`)
  assert(Object.entries(MERGE_METHODS).every(([id, method]) => method.id === id && method.inputs.min <= method.inputs.max && method.alphaLabel.length > 0 && method.description.length > 0))
  const group = (name: string) => Object.values(MERGE_METHODS).filter((method) => method.group === name).map((method) => method.id).join()
  assert(group('blend') === 'weighted_sum,slerp,geometric_sum,add_cosine_a,add_cosine_b,crossover,tensor_sum,top_k_tensor_sum')
  assert(group('difference') === 'add_difference,train_difference,add_opposite,clamped_add_opposite,add_perpendicular,multiply_quotient')
  assert(group('consensus') === 'task_arithmetic,ties,dare,della,breadcrumbs,model_stock' && group('average') === 'n_average,geometric_median' && group('structure') === 'rotate')
  const needsBase = Object.values(MERGE_METHODS).filter((method) => method.needsBase).map((method) => method.id).join()
  assert(needsBase === 'add_difference,train_difference,add_opposite,clamped_add_opposite,add_perpendicular,multiply_quotient,task_arithmetic,ties,dare,della,breadcrumbs,model_stock')
  assert(MERGE_METHODS.weighted_sum.alphaDefault === 0.5 && MERGE_METHODS.rotate.alphaDefault === 0 && MERGE_METHODS.rotate.slow === true && MERGE_METHODS.ties.alphaDefault === 1)
  assert(MERGE_METHODS.geometric_median.inputs.min === 3 && MERGE_METHODS.n_average.inputs.max === 8 && MERGE_METHODS.task_arithmetic.inputs.min === 1)
  assert(JSON.stringify(methodDefaults('ties')) === '{"k":0.2,"vote_sgn":false,"apply_stock":false,"apply_median":false}')
  assert(JSON.stringify(methodDefaults('della')) === '{"probability":0.9,"della_eps":0.1,"rescale":true,"ties":true,"k":1}')
  assert(JSON.stringify(methodDefaults('rotate')) === '{"alignment":1,"centralization":1}' && JSON.stringify(methodDefaults('breadcrumbs')) === '{"density":0.9,"gamma":0.01}')
  assert(Object.keys(LORA_MERGE_METHODS).join() === 'concat,sum,task_arithmetic,ties,dare,della,breadcrumbs' && methodDefaults('concat') !== undefined)
  assert(paramProblems('ties', { k: 0.3 }).length === 0 && paramProblems('ties', { k: 2 }).length === 1 && paramProblems('ties', { nope: 1 }).length === 1 && paramProblems('ties', { vote_sgn: 1 }).length === 1)
})

test('quantized layers fold into their layer and name their layout', () => {
  const strip = [PREFIX, 'diffusion_model.']
  const plain = logicalTensors(krea2Tensors({ prefix: PREFIX }), strip)
  assert(plain.get('blocks.0.attn.wq.weight')!.quantized === null && plain.get('blocks.0.attn.wq.weight')!.shape!.join() === '8,8')
  assert(plain.has('blocks.0.prenorm.scale') && plain.has('first.weight'))

  const int8 = logicalTensors(krea2Tensors({ prefix: PREFIX, quant: 'int8' }), strip)
  assert(int8.get('blocks.0.attn.wq.weight')!.quantized === 'int8-convrot' && int8.get('blocks.0.attn.wq.weight')!.shape!.join() === '8,8')
  assert(![...int8.keys()].some((key) => key.endsWith('.comfy_quant') || key.endsWith('.weight_scale')), 'side tensors are folded away')
  assert(int8.get('blocks.0.prenorm.scale')!.quantized === null, 'a norm "scale" is a real tensor')
  assert(quantizedLayout(krea2Tensors({ prefix: PREFIX, quant: 'int8' })) === 'int8-convrot')
  assert(quantizedLayout(krea2Tensors({ quant: 'fp8-scaled' })) === 'fp8-scaled' && quantizedLayout(krea2Tensors({ quant: 'fp8' })) === 'fp8' && quantizedLayout(krea2Tensors()) === null)

  const legacy = logicalTensors([tensor('scaled_fp8', 'F8_E4M3', [0]), tensor('blocks.0.attn.wq.weight', 'F8_E4M3', [8, 8]), tensor('blocks.0.attn.wq.scale_weight', 'F32', [1])], [])
  assert(legacy.size === 1 && legacy.get('blocks.0.attn.wq.weight')!.quantized === 'fp8-scaled')
  const nvfp4 = logicalTensors([tensor('a.weight', 'U8', [8, 4]), tensor('a.comfy_quant', 'U8', [10]), tensor('a.weight_scale', 'F8_E4M3', [8, 1]), tensor('a.weight_scale_2', 'F32', [1])], [])
  assert(nvfp4.get('a.weight')!.quantized === 'nvfp4' && nvfp4.get('a.weight')!.shape === null)
})

test('sources compare by logical tensors, whatever their precision or prefix', () => {
  const base = logicalTensors(krea2Tensors({ prefix: PREFIX }), [PREFIX])
  assert(compareSources(base, logicalTensors(krea2Tensors({ quant: 'int8' }), [])).ok, 'INT8 without the prefix matches bf16 with it')
  assert(compareSources(base, logicalTensors(krea2Tensors({ prefix: 'diffusion_model.', quant: 'fp8-scaled' }), ['diffusion_model.'])).ok)
  const wider = compareSources(base, logicalTensors(krea2Tensors({ dim: 16 }), []))
  assert(!wider.ok && wider.mismatched > 0 && wider.examples.length > 0 && wider.examples.length <= 5)
  const cut = krea2Tensors().filter((item) => !item.name.startsWith('blocks.27.'))
  const missing = compareSources(base, logicalTensors(cut, []))
  assert(!missing.ok && missing.missing === 11 && missing.mismatched === 0, `${missing.missing}`)
  const extra = compareSources(logicalTensors(cut, []), logicalTensors(krea2Tensors(), []))
  assert(extra.ok && extra.extra === 11, 'keys only the other file has are ignored')
})

test('RAM estimates: dtype, INT8 preview layers, formatting', () => {
  const tensors = logicalTensors([tensor('blocks.0.attn.wq.weight', 'BF16', [256, 256]), tensor('blocks.0.prenorm.scale', 'BF16', [256])], [])
  assert(estimateBytes(tensors, 'bf16', null) === (65536 + 256) * 2 && estimateBytes(tensors, 'fp32', null) === (65536 + 256) * 4)
  const preview = estimateBytes(tensors, 'bf16', ['^blocks\\.\\d+\\.attn\\.(wq|wk|wv|wo|gate)$'])
  assert(preview === 65536 + 256 * 4 + 512, `${preview}`)
  assert(formatBytes(0) === '0 B' && formatBytes(1536) === '1.5 KB' && formatBytes(5 * 1024 ** 3) === '5.0 GB' && formatBytes(840 * 1024 ** 2) === '840 MB')
})

test('a default recipe is valid; the problems are said in words', () => {
  const sources = [source('A', 'a'), source('B', 'b'), source('C', 'c')]
  const two = experiment(sources.slice(0, 2))
  const recipe = defaultRecipe('model', 'krea2', two.sources, view)
  assert(recipe.model.mode === 'merge' && recipe.model.method === 'weighted_sum' && recipe.model.inputs.length === 2 && recipe.textEncoder.mode === 'engine')
  assert(cellValue(recipe.model.weights, 'block.3', 'mlp') === 0.5 && validateRecipe(two, recipe).length === 0)
  assert(defaultRecipe('model', 'krea2', sources, view).model.mode === 'merge' && (defaultRecipe('model', 'krea2', sources, view).model as { method: string }).method === 'n_average')

  const full = experiment(sources)
  assert(validateRecipe(full, tied(sources)).length === 0)
  const noBase = { ...tied(sources), model: { ...(tied(sources).model as Extract<MergeRecipe['model'], { mode: 'merge' }>), base: null } }
  assert(validateRecipe(full, noBase).some((text) => text.includes('needs a base model')))
  const baseIsInput = { ...tied(sources), model: { ...(tied(sources).model as Extract<MergeRecipe['model'], { mode: 'merge' }>), base: 'B' } }
  assert(validateRecipe(full, baseIsInput).some((text) => text.includes('base is also an input')))
  const few = { ...tied(sources), model: { ...(tied(sources).model as Extract<MergeRecipe['model'], { mode: 'merge' }>), inputs: [{ source: 'B', weight: 1 }] } }
  assert(validateRecipe(full, few).some((text) => text.includes('needs at least 2')))
  assert(validateRecipe(two, tied(sources)).some((text) => text.includes('source C is not in this experiment')))
  const wrongKind = { ...recipe, textEncoder: { mode: 'keep', source: 'A' } as const }
  assert(validateRecipe(two, wrongKind).some((text) => text.includes('Text encoder')), 'a diffusion model cannot feed the text encoder')
  assert(validateRecipe(two, { ...recipe, model: { mode: 'engine' } as const }).some((text) => text.startsWith('Nothing to merge')))
  assert(validateRecipe(two, { ...recipe, architecture: 'flux1' }).some((text) => text.includes('experiment is Krea 2')))
  const flux = experiment(two.sources)
  assert(validateRecipe({ ...flux, architecture: 'flux1' }, { ...recipe, architecture: 'flux1', textEncoder: { mode: 'keep', source: 'A' } }).some((text) => text.includes('text encoders stay')))

  const loras = [source('A', 'style', 'lora'), source('B', 'light', 'lora')]
  const loraRecipe = defaultRecipe('lora', 'krea2', loras, view)
  assert(loraRecipe.kind === 'lora' && loraRecipe.loras.length === 2 && loraRecipe.lora!.method === 'sum')
  assert(validateRecipe(experiment(loras, 'lora'), loraRecipe).length === 0)
  assert(validateRecipe(experiment(loras, 'lora'), { ...loraRecipe, loras: [loraRecipe.loras[0]], lora: { ...loraRecipe.lora!, method: 'ties' } }).some((text) => text.includes('at least 2')))
})

test('the node recipe carries resolved sources, compiled rules and a stable key order', () => {
  const sources = [source('A', 'a'), source('B', 'b'), source('C', 'c'), source('D', 'extra')]
  const recipe: MergeRecipe = { ...tied(sources), output: { dtype: 'bf16', preview: 'int8', device: 'auto', seed: 7, clamp: true } }
  recipe.model = { ...(recipe.model as Extract<MergeRecipe['model'], { mode: 'merge' }>), weights: setCell(view, setBand(view, emptyWeights(view, 1), 'late', 0.8), 'block.0', 'attn_qk', 0.3) }
  const node = compileMergeRecipe({ experiment: experiment(sources), recipe, candidate: 'c1', label: 'Krea Exp · v1', previewLayers: MERGE_ARCHITECTURES.krea2.previewLayers })
  assert(node.v === 1 && node.kind === 'model' && node.tag === 'exp1/c1' && node.label === 'Krea Exp · v1' && node.arch === 'krea2' && node.layout === 'split')
  assert(node.dtype === 'bf16' && node.seed === 7 && node.clamp && node.clip_type === 'krea2' && node.lora_merge === null && node.loras.length === 0)
  assert(node.preview !== null && node.preview.groupsize === 256 && node.preview.convrot && node.preview.layers.length === 2)
  assert(Object.keys(node.sources).join() === 'A,B,C', 'only the sources it uses')
  assert(node.sources.A.folder === 'diffusion_models' && node.sources.A.file === 'krea2/a.safetensors' && node.sources.A.sha256 === 'aa' && node.sources.B.sha256 === null)
  assert(node.components.text_encoder.mode === 'engine' && node.components.vae.mode === 'engine')
  const model = node.components.model
  assert(model.mode === 'merge' && model.method === 'ties' && model.base === 'A' && model.inputs.length === 2 && model.inputs[0][0] === 'B')
  assert(model.mode === 'merge' && model.params.k === 0.2 && model.default === 1 && model.prefix === '' && model.strip.join() === `${PREFIX},diffusion_model.`)
  assert(model.mode === 'merge' && model.rules.some(([pattern, value]) => pattern === '^blocks\\.0\\..*?attn\\.(?:wq|wk|qknorm)\\.' && value === 0.3))
  assert(model.mode === 'merge' && model.rules.some(([pattern, value]) => pattern === '^blocks\\.25\\.' && value === 0.8))
  const json = recipeJson(node)
  assert(JSON.stringify(JSON.parse(json)) === json && Object.keys(JSON.parse(json))[0] === 'arch' && json.indexOf('"tag"') > json.indexOf('"seed"'), 'keys sorted, compact')
  assert(recipeJson(compileMergeRecipe({ experiment: experiment(sources), recipe, candidate: 'c1', label: 'Krea Exp · v1', previewLayers: null })).includes('"preview":null'))
  let failed = false
  try { compileMergeRecipe({ experiment: experiment(sources.slice(0, 2)), recipe, candidate: 'c1', label: 'x', previewLayers: null }) } catch { failed = true }
  assert(failed, 'a source the experiment lacks is an error')

  // a LoRA merge reads the LoRA files and leaves the components to the engine
  const loras = [source('A', 'style', 'lora'), source('B', 'light', 'lora')]
  const loraRecipe = defaultRecipe('lora', 'krea2', loras, view)
  const loraNode = compileMergeRecipe({ experiment: experiment(loras, 'lora'), recipe: { ...loraRecipe, lora: { ...loraRecipe.lora!, method: 'ties', rank: 64 } }, candidate: 'c2', label: 'LoRA', previewLayers: null })
  assert(loraNode.kind === 'lora' && loraNode.components.model.mode === 'engine' && loraNode.loras.length === 2 && loraNode.loras[0].folder === 'loras')
  assert(loraNode.lora_merge!.method === 'ties' && loraNode.lora_merge!.rank === 64 && loraNode.lora_merge!.rules.length === blocks.length)
})

test('a checkpoint recipe names prefixes per component', () => {
  const checkpoint = (id: string): MergeSource => ({ ...source(id, id.toLowerCase()), family: 'sdxl', kind: 'checkpoint', folder: 'checkpoints' })
  const sources = [checkpoint('A'), checkpoint('B')]
  const sdxlBlocks = discoverBlocks('sdxl', 'model', ['model.diffusion_model.input_blocks.0.0.weight', 'model.diffusion_model.middle_block.0.weight', 'model.diffusion_model.out.0.weight'])
  const sdxlView = architectureView('sdxl', 'model', sdxlBlocks)
  const exp: MergeExperiment = { ...experiment(sources), architecture: 'sdxl', engine: 'sdxl', blocks: { model: sdxlBlocks } }
  const recipe = defaultRecipe('model', 'sdxl', sources, sdxlView)
  assert(recipe.textEncoder.mode === 'keep' && recipe.vae.mode === 'keep' && validateRecipe(exp, recipe).length === 0)
  const node = compileMergeRecipe({ experiment: exp, recipe, candidate: 'c1', label: 'SDXL', previewLayers: null })
  assert(node.layout === 'checkpoint' && node.clip_type === null)
  const model = node.components.model
  assert(model.mode === 'merge' && model.prefix === 'model.diffusion_model.' && model.strip.join() === 'model.diffusion_model.')
  const vae = node.components.vae
  assert(vae.mode === 'keep' && vae.prefix === 'first_stage_model.' && node.components.text_encoder.mode === 'keep')
  assert(validateRecipe(exp, { ...recipe, vae: { mode: 'engine' } }).some((text) => text.includes('no separate engine copy')))
})

test('summaries are one line', () => {
  const sources = [source('A', 'a'), source('B', 'b'), source('C', 'c')]
  assert(recipeSummary(tied(sources), sources, view) === 'TIES k 0.2 · A base + B, C · λ 1 · late 0.8', recipeSummary(tied(sources), sources, view))
  assert(recipeSummary(tied(sources), sources) === 'TIES k 0.2 · A base + B, C · λ 1')
  const blend = defaultRecipe('model', 'krea2', sources.slice(0, 2), view)
  assert(recipeSummary(blend, sources) === 'Weighted sum · A + B · α 0.5')
  assert(recipeSummary({ ...blend, textEncoder: { mode: 'keep', source: 'B' }, loras: [{ source: 'C', strength: 1, clipStrength: 1, weights: null }] }, sources) === 'Weighted sum · A + B · α 0.5 · text encoder from B · +1 LoRA')
  const loraRecipe = defaultRecipe('lora', 'krea2', [source('A', 'style', 'lora'), source('B', 'light', 'lora')], view)
  assert(recipeSummary(loraRecipe, [source('A', 'style', 'lora'), source('B', 'light', 'lora')]) === 'LoRA Sum · style 1 + light 1 · full rank')
})

test('sweeps make one recipe per value, each labelled', () => {
  const sources = [source('A', 'a'), source('B', 'b')]
  const recipe = defaultRecipe('model', 'krea2', sources, view)
  const strength = sweepRecipes(recipe, { dimension: 'strength', values: [0.5, 1.5, 0.5] }, view)
  assert(strength.length === 2 && strength[0].label === 'strength ×0.5')
  const model = (item: { recipe: MergeRecipe }) => item.recipe.model as Extract<MergeRecipe['model'], { mode: 'merge' }>
  assert(model(strength[0]).weights.default === 0.25 && cellValue(model(strength[1]).weights, 'block.5', 'mlp') === 0.75)
  assert((recipe.model as Extract<MergeRecipe['model'], { mode: 'merge' }>).weights.default === 0.5, 'the source recipe is not changed')

  const shaped = { ...recipe, model: { ...(recipe.model as Extract<MergeRecipe['model'], { mode: 'merge' }>), weights: setCell(view, emptyWeights(view, 0.5), 'block.0', 'attn_qk', 0.3) } }
  const moved = sweepRecipes(shaped, { dimension: 'default', values: [0.8] }, view)
  assert(moved.length === 1 && model(moved[0]).weights.default === 0.8 && cellValue(model(moved[0]).weights, 'block.1', 'mlp') === 0.8 && cellValue(model(moved[0]).weights, 'block.0', 'attn_qk') === 0.3)

  const presets = sweepRecipes(recipe, { dimension: 'preset', presets: ['ramp_in', 'composition', 'nope'] }, view)
  assert(presets.map((item) => item.label).join() === 'Ramp in,Composition')
  assert(cellValue(model(presets[1]).weights, 'block.2', 'mlp') === 0.5 && cellValue(model(presets[1]).weights, 'block.20', 'mlp') === 0, 'a preset runs at the recipe\'s own strength')

  const ties = tied([...sources, source('C', 'c')])
  const ks = sweepRecipes(ties, { dimension: 'param', param: 'k', values: [0.1, 0.2, 0.5, 3] }, view)
  assert(ks.length === 4 && ks[0].label === 'Keep top 0.1' && model(ks[1]).params.k === 0.2 && model(ks[3]).params.k === 1, 'clamped to the parameter\'s range')
  assert(sweepRecipes(ties, { dimension: 'param', param: 'nope', values: [1] }, view).length === 0)
  assert(sweepRecipes({ ...recipe, model: { mode: 'engine' } }, { dimension: 'strength', values: [1] }, view).length === 0)
  const lora = defaultRecipe('lora', 'krea2', [source('A', 'style', 'lora'), source('B', 'light', 'lora')], view)
  const scaled = sweepRecipes(lora, { dimension: 'strength', values: [0.5] }, view)
  assert(scaled.length === 1 && scaled[0].recipe.lora!.weights.default === 0.5)
})
