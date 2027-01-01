import type {
  ComponentRecipe, LoraMergeRecipe, MergeArchitectureId, MergeComponent, MergeExperiment, MergeKind, MergeRecipe, MergeSource, MergeSweepSpec, MergeWeights,
} from '../../contracts/merge'
import { MERGE_ARCHITECTURES, MERGE_PRESETS, type ArchitectureView } from './architectures'
import { LORA_MERGE_METHODS, MERGE_METHODS, methodDefaults, methodSpec, paramProblems } from './methods'
import { applyPreset, bandAverages, emptyWeights, scaleWeights, setDefault, validPattern } from './matrix'
import { graphSummary, operationsOf, refsOf, updateOperation, validateGraph } from './graph'

/**
 * Recipes: the starting recipe for sources, what is wrong with a recipe (in plain words), a one-line summary, and the family
 * of recipes a sweep makes. Pure: the experiment's sources and the architecture's view come in as arguments.
 */

const round = (value: number) => Math.round(value * 1e4) / 1e4
const ALPHA_LIMIT = 4
const COMPONENT_NAMES: Record<MergeComponent, string> = { model: 'model', text_encoder: 'text encoder', vae: 'VAE' }

/**
 * A new recipe's output: bf16, and the fast INT8 ConvRot copy in RAM wherever the architecture has one (Krea 2, Qwen-Image 2.1:
 * half the RAM, test renders at the engine's own speed); a save always writes full precision.
 */
export function defaultOutput(architecture?: MergeArchitectureId): MergeRecipe['output'] {
  return { dtype: 'bf16', preview: architecture && MERGE_ARCHITECTURES[architecture].previewLayers ? 'int8' : 'full', device: 'auto', seed: 0, clamp: false }
}

/** A starting recipe: two diffusion models blend half and half (three or more average); text encoder and VAE stay with the engine (a checkpoint keeps A's). */
export function defaultRecipe(kind: MergeKind, architecture: MergeArchitectureId, sources: readonly MergeSource[], view: ArchitectureView): MergeRecipe {
  const spec = MERGE_ARCHITECTURES[architecture]
  const models = sources.filter((source) => source.feeds === 'model')
  const loras = sources.filter((source) => source.feeds === 'lora')
  if (kind === 'lora') {
    return {
      kind, architecture, model: { mode: 'engine' }, textEncoder: { mode: 'engine' }, vae: { mode: 'engine' },
      loras: loras.map((source) => ({ source: source.id, strength: 1, clipStrength: 1, weights: null })),
      lora: { method: 'sum', params: {}, rank: null, weights: emptyWeights(view, 1), base: null },
      output: defaultOutput(architecture),
    }
  }
  const method = models.length >= 3 ? MERGE_METHODS.n_average : MERGE_METHODS.weighted_sum
  const model: ComponentRecipe = {
    mode: 'merge', method: method.id, base: null, inputs: (models.length >= 3 ? models : models.slice(0, 2)).map((source) => ({ source: source.id, weight: 1 })),
    params: methodDefaults(method.id), weights: emptyWeights(view, method.alphaDefault),
  }
  const keep: ComponentRecipe = models[0] ? { mode: 'keep', source: models[0].id } : { mode: 'engine' }
  const other: ComponentRecipe = spec.layout === 'checkpoint' ? keep : { mode: 'engine' }
  return { kind, architecture, model, textEncoder: other, vae: other, loras: [], lora: null, output: defaultOutput(architecture) }
}

function weightProblems(label: string, weights: MergeWeights): string[] {
  const values = [weights.default, ...Object.values(weights.matrix).flatMap((cells) => Object.values(cells)), ...(weights.rules ?? []).map(([, alpha]) => alpha)]
  if (values.some((value) => !Number.isFinite(value))) return [`${label}: a weight is not a number.`]
  if (values.some((value) => Math.abs(value) > ALPHA_LIMIT)) return [`${label}: a weight is beyond ±${ALPHA_LIMIT}, which no merge needs.`]
  const unusable = (weights.rules ?? []).find(([pattern]) => !validPattern(pattern))
  if (unusable) return [`${label}: the rule "${unusable[0]}" is not a valid pattern.`]
  return []
}

/**
 * What is wrong with a recipe, in plain words; an empty list means it can be merged. A graph's warnings (an operation nothing
 * uses) are not problems; `graphNodesMax` is the policy's most operations in a graph.
 */
export function validateRecipe(experiment: MergeExperiment, recipe: MergeRecipe, options: { graphNodesMax?: number } = {}): string[] {
  const problems: string[] = []
  const spec = MERGE_ARCHITECTURES[recipe.architecture]
  const checkpoint = spec.layout === 'checkpoint'
  const sources = new Map(experiment.sources.map((source) => [source.id, source]))
  if (experiment.architecture && experiment.architecture !== recipe.architecture) problems.push(`The recipe is for ${MERGE_ARCHITECTURES[recipe.architecture].label} but the experiment is ${MERGE_ARCHITECTURES[experiment.architecture].label}.`)
  if (recipe.kind !== experiment.mergeKind) problems.push(recipe.kind === 'model' ? 'This experiment merges LoRAs, not models.' : 'This experiment merges models, not LoRAs.')

  const source = (id: string, feeds: string, where: string) => {
    const found = sources.get(id)
    if (!found) { problems.push(`${where}: source ${id} is not in this experiment.`); return }
    if (found.feeds !== feeds) problems.push(`${where}: ${found.name} (${id}) is a ${found.feeds === 'lora' ? 'LoRA' : found.kind.replace('-', ' ')}, not a ${feeds === 'model' && checkpoint ? 'checkpoint' : feeds.replace('_', ' ')}.`)
  }

  const component = (name: MergeComponent, value: ComponentRecipe) => {
    const label = COMPONENT_NAMES[name].replace(/^./, (letter) => letter.toUpperCase())
    const feeds = checkpoint ? 'model' : name
    if (value.mode === 'engine') {
      if (checkpoint) problems.push(`${label}: a checkpoint has no separate engine copy; keep a source's or merge them.`)
      return
    }
    if (value.mode === 'keep') { source(value.source, feeds, label); return }
    if (value.mode === 'graph') {
      for (const found of validateGraph(value, experiment.sources, { nodesMax: options.graphNodesMax })) if (found.level === 'error') problems.push(`${label}: ${found.problem}`)
      for (const id of refsOf(value)) source(id, feeds, label)
      return
    }
    const method = MERGE_METHODS[value.method]
    if (!method) { problems.push(`${label}: unknown method ${value.method}.`); return }
    const ids = value.inputs.map((item) => item.source)
    for (const id of ids) source(id, feeds, label)
    if (new Set(ids).size !== ids.length) problems.push(`${label}: a source is listed twice.`)
    if (ids.length < method.inputs.min) problems.push(`${label}: ${method.label} needs ${method.inputs.min === method.inputs.max ? `${method.inputs.min}` : `at least ${method.inputs.min}`} input${method.inputs.min === 1 ? '' : 's'}${method.needsBase ? ' besides the base' : ''}; it has ${ids.length}.`)
    if (ids.length > method.inputs.max) problems.push(`${label}: ${method.label} takes at most ${method.inputs.max} inputs; it has ${ids.length}.`)
    if (method.needsBase) {
      if (!value.base) problems.push(`${label}: ${method.label} needs a base model.`)
      else { source(value.base, feeds, `${label} base`); if (ids.includes(value.base)) problems.push(`${label}: the base is also an input.`) }
    }
    if (value.inputs.some((item) => !Number.isFinite(item.weight))) problems.push(`${label}: an input weight is not a number.`)
    problems.push(...paramProblems(value.method, value.params).map((text) => `${label}: ${text}`))
    problems.push(...weightProblems(label, value.weights))
  }

  if (recipe.kind === 'model') {
    component('model', recipe.model)
    component('text_encoder', recipe.textEncoder)
    component('vae', recipe.vae)
    if (recipe.model.mode === 'engine' && recipe.textEncoder.mode === 'engine' && recipe.vae.mode === 'engine' && recipe.loras.length === 0) problems.push('Nothing to merge: choose a method for the model, a text encoder or a VAE, or add a LoRA.')
    if (recipe.architecture === 'flux1' && recipe.textEncoder.mode !== 'engine') problems.push('FLUX.1 merges the diffusion model only for now: its text encoders stay with the engine.')
    if (recipe.lora) problems.push('A model merge has no LoRA merge settings.')
    for (const lora of recipe.loras) {
      source(lora.source, 'lora', 'LoRA')
      if (!Number.isFinite(lora.strength) || !Number.isFinite(lora.clipStrength)) problems.push('LoRA: a strength is not a number.')
      if (lora.weights) problems.push(...weightProblems('LoRA', lora.weights))
    }
  } else {
    for (const [name, value] of [['model', recipe.model], ['text_encoder', recipe.textEncoder], ['vae', recipe.vae]] as const) {
      if (value.mode !== 'engine') problems.push(`A LoRA merge leaves the ${COMPONENT_NAMES[name]} alone.`)
    }
    const merge = recipe.lora
    if (!merge) problems.push('A LoRA merge needs its method.')
    else {
      const method = LORA_MERGE_METHODS[merge.method]
      if (!method) problems.push(`Unknown LoRA merge method ${merge.method}.`)
      else {
        if (recipe.loras.length < method.inputs.min) problems.push(`${method.label} needs at least ${method.inputs.min} LoRA${method.inputs.min === 1 ? '' : 's'}; there ${recipe.loras.length === 1 ? 'is' : 'are'} ${recipe.loras.length}.`)
        if (recipe.loras.length > method.inputs.max) problems.push(`${method.label} takes at most ${method.inputs.max} LoRAs; there are ${recipe.loras.length}.`)
        problems.push(...paramProblems(merge.method, merge.params).map((text) => `LoRA merge: ${text}`))
      }
      if (merge.rank !== null && (!Number.isInteger(merge.rank) || merge.rank < 1)) problems.push('The LoRA rank must be a whole number of at least 1.')
      problems.push(...weightProblems('LoRA merge', merge.weights))
    }
    const ids = recipe.loras.map((lora) => lora.source)
    if (new Set(ids).size !== ids.length) problems.push('LoRA: a LoRA is listed twice.')
    for (const lora of recipe.loras) {
      source(lora.source, 'lora', 'LoRA')
      if (!Number.isFinite(lora.strength) || !Number.isFinite(lora.clipStrength)) problems.push('LoRA: a strength is not a number.')
    }
  }
  if (!['bf16', 'fp16', 'fp32'].includes(recipe.output.dtype)) problems.push('The output type must be bf16, fp16 or fp32.')
  if (!Number.isInteger(recipe.output.seed) || recipe.output.seed < 0) problems.push('The seed must be a whole number from 0.')
  return problems
}

const number = (value: number) => String(round(value))
const listLetters = (ids: readonly string[]) => ids.join(', ')

/** One line for a candidate's card: "TIES k 0.2 · A base + B, C · λ 1 · late 0.8". */
export function recipeSummary(recipe: MergeRecipe, sources: readonly MergeSource[], view?: ArchitectureView): string {
  const parts: string[] = []
  const nameOf = (id: string) => sources.find((source) => source.id === id)?.name ?? id
  if (recipe.kind === 'lora') {
    const merge = recipe.lora
    const method = merge ? LORA_MERGE_METHODS[merge.method] : null
    parts.push(method ? `LoRA ${method.label}` : 'LoRA merge')
    if (merge) {
      const shown = Object.entries(merge.params).filter(([name, value]) => typeof value === 'number' ? method?.params.some((param) => param.name === name) : method?.params.find((param) => param.name === name)?.default !== value)
      for (const [name, value] of shown) parts[0] += typeof value === 'number' ? ` ${name} ${number(value)}` : value ? ` ${name}` : ` no ${name}`
    }
    parts.push(recipe.loras.map((lora) => `${nameOf(lora.source)} ${number(lora.strength)}`).join(' + ') || 'no LoRAs')
    if (merge) parts.push(merge.rank === null ? 'full rank' : `rank ${merge.rank}`)
    if (merge && view) {
      const bands = bandAverages(view, merge.weights).filter((item) => Math.abs(item.value - merge.weights.default) > 0.005).slice(0, 3)
      if (bands.length) parts.push(bands.map((item) => `${item.label.toLowerCase()} ${number(item.value)}`).join(', '))
    }
    return parts.join(' · ')
  }
  const model = recipe.model
  if (model.mode === 'merge') {
    const method = MERGE_METHODS[model.method]
    let head = method.label
    for (const param of method.params) {
      const value = model.params[param.name] ?? param.default
      if (param.kind === 'number') head += ` ${param.name} ${number(Number(value))}`
      else if (value !== param.default) head += value ? ` ${param.name}` : ` no ${param.name}`
    }
    parts.push(head)
    const inputs = model.inputs.map((item) => item.source)
    parts.push(model.base ? `${model.base} base + ${listLetters(inputs)}` : listLetters(inputs).replace(/, /g, ' + '))
    parts.push(`${method.group === 'consensus' ? 'λ' : 'α'} ${number(model.weights.default)}`)
    if (view) {
      const bands = bandAverages(view, model.weights).filter((item) => Math.abs(item.value - model.weights.default) > 0.005).slice(0, 3)
      if (bands.length) parts.push(bands.map((item) => `${item.label.toLowerCase()} ${number(item.value)}`).join(', '))
    }
  } else if (model.mode === 'graph') parts.push(graphSummary(model, sources))
  else if (model.mode === 'keep') parts.push(`Keep ${model.source}`)
  else parts.push('Engine model')
  for (const [name, value] of [['text encoder', recipe.textEncoder], ['VAE', recipe.vae]] as const) {
    if (value.mode === 'merge') parts.push(`${name} ${MERGE_METHODS[value.method].label}`)
    else if (value.mode === 'graph') parts.push(`${name} ${graphSummary(value, sources)}`)
    else if (value.mode === 'keep') parts.push(`${name} from ${value.source}`)
  }
  if (recipe.loras.length) parts.push(`+${recipe.loras.length} LoRA${recipe.loras.length === 1 ? '' : 's'}`)
  return parts.join(' · ')
}

// ---- sweeps --------------------------------------------------------------------------------------------------------------

type Target = { weights: MergeWeights; params: Record<string, number | boolean>; method: string; node: string | null }

/** What a sweep changes: the LoRA merge, else the chosen operation of the model component (default: the output operation, or the only one). */
function targetOf(recipe: MergeRecipe, node?: string | null): Target | null {
  if (recipe.kind === 'lora') return recipe.lora ? { weights: recipe.lora.weights, params: recipe.lora.params, method: recipe.lora.method, node: null } : null
  const operations = operationsOf(recipe.model)
  const output = recipe.model.mode === 'graph' ? recipe.model.output : null
  const chosen = (node ? operations.find((item) => item.id === node) : null) ?? (output === null ? operations[0] : operations.find((item) => item.id === output))
  return chosen ? { weights: chosen.weights, params: chosen.params, method: chosen.method, node: chosen.id } : null
}

function withTarget(recipe: MergeRecipe, target: Target, patch: { weights?: MergeWeights; params?: Record<string, number | boolean> }): MergeRecipe {
  if (recipe.kind === 'lora') {
    const lora = recipe.lora as LoraMergeRecipe
    return { ...recipe, lora: { ...lora, ...(patch.weights ? { weights: patch.weights } : {}), ...(patch.params ? { params: patch.params } : {}) } }
  }
  if (target.node === null) return recipe
  return { ...recipe, model: updateOperation(recipe.model, target.node, patch) }
}

/**
 * The recipes of a sweep, each with the label its candidate gets. A sweep changes the matrix or parameter of the model
 * component's operation (`node`, else a graph's output operation), or of the LoRA merge; a recipe it cannot change gives none. The caller bounds how many it runs (`studio.merge.sweepMax`).
 */
export function sweepRecipes(recipe: MergeRecipe, spec: MergeSweepSpec, view: ArchitectureView, node?: string | null): { label: string; recipe: MergeRecipe }[] {
  const target = targetOf(recipe, node)
  if (!target) return []
  const out: { label: string; recipe: MergeRecipe }[] = []
  if (spec.dimension === 'preset') {
    const value = target.weights.default === 0 ? (methodSpec(target.method)?.alphaDefault ?? 1) : target.weights.default
    for (const id of [...new Set(spec.presets)]) {
      const preset = MERGE_PRESETS.find((item) => item.id === id)
      if (!preset) continue
      out.push({ label: preset.label, recipe: withTarget(recipe, target, { weights: applyPreset(view, target.weights, id, value) }) })
    }
    return out
  }
  const values = [...new Set(spec.values.filter((value) => Number.isFinite(value)).map(round))]
  if (spec.dimension === 'strength') {
    for (const value of values) out.push({ label: `strength ×${number(value)}`, recipe: withTarget(recipe, target, { weights: scaleWeights(target.weights, value) }) })
  } else if (spec.dimension === 'default') {
    for (const value of values) out.push({ label: `α ${number(value)}`, recipe: withTarget(recipe, target, { weights: setDefault(target.weights, value) }) })
  } else {
    const param = methodSpec(target.method)?.params.find((item) => item.name === spec.param)
    if (!param) return []
    for (const value of values) {
      const clamped = Math.min(param.max ?? Infinity, Math.max(param.min ?? -Infinity, value))
      out.push({
        label: `${param.label} ${number(clamped)}`,
        recipe: withTarget(recipe, target, { params: { ...target.params, [param.name]: param.kind === 'boolean' ? clamped >= 0.5 : clamped } }),
      })
    }
  }
  return out
}
