import type { ComponentRecipe, MergeComponent, MergeExperiment, MergeMethodId, MergeLora, MergeRecipe, LoraMergeMethodId } from '../../contracts/merge'
import { MERGE_ARCHITECTURES, architectureView, componentStrip } from './architectures'
import { compileRules } from './matrix'
import { isSourceRef, topoOrder } from './graph'

/**
 * The recipe the `model_merge` node takes (`AIStudioMerge` `recipe` input, plan §3.1): the experiment's recipe with its sources
 * resolved to files, every weight matrix compiled to ordered regex rules, and only the sources it uses.
 */

export type NodeRules = [string, number][]
export type NodeSource = { folder: string; file: string; sha256: string | null }
/** An input's own weight map: its weight times this α per key (`default` outside every rule). */
export type NodeWeightMap = { default: number; rules: NodeRules }
/** One operation of a graph component, inputs as `[ref, weight, weightMap | null]` (a ref is a source letter or an operation id). */
export type NodeGraphNode = {
  id: string; method: MergeMethodId; base: string | null; inputs: [string, number, NodeWeightMap | null][]
  params: Record<string, number | boolean>; default: number; rules: NodeRules
}
export type NodeComponent =
  | { mode: 'engine' }
  | { mode: 'keep'; source: string; prefix?: string }
  | {
    mode: 'merge'; method: MergeMethodId; base: string | null; inputs: [string, number][]; params: Record<string, number | boolean>
    default: number; rules: NodeRules; strip: string[]; prefix: string
  }
  | { mode: 'graph'; nodes: NodeGraphNode[]; output: string; strip: string[]; prefix: string }
export type NodeLora = { folder: string; file: string; sha256: string | null; strength: number; clip_strength: number; default: number; rules: NodeRules }
export type NodeRecipe = {
  v: 1
  kind: 'model' | 'lora'
  tag: string
  label: string
  arch: string
  layout: 'split' | 'checkpoint'
  dtype: 'bf16' | 'fp16' | 'fp32'
  device: 'auto' | 'cuda' | 'cpu'
  seed: number
  clamp: boolean
  preview: { format: 'int8_tensorwise'; convrot: true; groupsize: number; layers: string[] } | null
  clip_type: string | null
  sources: Record<string, NodeSource>
  components: Record<MergeComponent, NodeComponent>
  loras: NodeLora[]
  lora_merge: { method: LoraMergeMethodId; params: Record<string, number | boolean>; rank: number | null; default: number; rules: NodeRules } | null
}

const COMPONENTS: [MergeComponent, 'model' | 'textEncoder' | 'vae'][] = [['model', 'model'], ['text_encoder', 'textEncoder'], ['vae', 'vae']]

export function compileMergeRecipe(input: { experiment: MergeExperiment; recipe: MergeRecipe; candidate: string; label: string; previewLayers: string[] | null }): NodeRecipe {
  const { experiment, recipe, candidate, label, previewLayers } = input
  const architecture = MERGE_ARCHITECTURES[recipe.architecture]
  const checkpoint = architecture.layout === 'checkpoint'
  const known = new Map(experiment.sources.map((source) => [source.id, source]))
  const used = new Set<string>()
  const use = (id: string) => {
    if (!known.has(id)) throw new Error(`The recipe names source ${id}, which the experiment does not have.`)
    used.add(id)
    return id
  }
  const viewOf = (component: MergeComponent) => architectureView(recipe.architecture, component, experiment.blocks[component] ?? [])

  const component = (name: MergeComponent, value: ComponentRecipe): NodeComponent => {
    if (recipe.kind === 'lora' || value.mode === 'engine') return { mode: 'engine' }
    if (value.mode === 'keep') {
      use(value.source)
      return checkpoint ? { mode: 'keep', source: value.source, prefix: architecture.prefixes[name] } : { mode: 'keep', source: value.source }
    }
    if (value.mode === 'graph') {
      const view = viewOf(name)
      const order = topoOrder(value, true)
      const ids = new Set(order)
      if (!value.output) throw new Error('The recipe has no result: choose which operation is the output.')
      const ref = (id: string) => (ids.has(id) ? id : use(id))
      const nodes = order.map((id): NodeGraphNode => {
        const node = value.nodes.find((item) => item.id === id)!
        return {
          id: node.id, method: node.method, base: node.base === null ? null : ref(node.base),
          inputs: node.inputs.map((input): [string, number, NodeWeightMap | null] => [
            ref(input.ref), input.weight, input.weights ? { default: input.weights.default, rules: compileRules(view, input.weights) } : null,
          ]),
          params: { ...node.params }, default: node.weights.default, rules: compileRules(view, node.weights),
        }
      })
      const output = ids.has(value.output) ? value.output : isSourceRef(value.output) ? use(value.output) : value.output
      return { mode: 'graph', nodes, output, strip: checkpoint ? [architecture.prefixes[name]] : [...componentStrip(recipe.architecture, name)], prefix: checkpoint ? architecture.prefixes[name] : '' }
    }
    if (value.base !== null) use(value.base)
    const inputs = value.inputs.map((item): [string, number] => [use(item.source), item.weight])
    const rules = compileRules(viewOf(name), value.weights)
    return {
      mode: 'merge', method: value.method, base: value.base, inputs, params: { ...value.params }, default: value.weights.default, rules,
      strip: checkpoint ? [architecture.prefixes[name]] : [...componentStrip(recipe.architecture, name)], prefix: checkpoint ? architecture.prefixes[name] : '',
    }
  }

  const modelView = viewOf('model')
  const lora = (item: MergeLora): NodeLora => {
    const source = known.get(use(item.source))!
    return {
      folder: source.folder, file: source.file, sha256: source.sha256, strength: item.strength, clip_strength: item.clipStrength,
      default: item.weights?.default ?? 1, rules: item.weights ? compileRules(modelView, item.weights) : [],
    }
  }

  const components = Object.fromEntries(COMPONENTS.map(([name, key]) => [name, component(name, recipe[key])])) as Record<MergeComponent, NodeComponent>
  const loras = recipe.loras.map(lora)
  const mergeLora = recipe.kind === 'lora' && recipe.lora
    ? {
      method: recipe.lora.method, params: { ...recipe.lora.params }, rank: recipe.lora.rank, default: recipe.lora.weights.default,
      rules: compileRules(modelView, recipe.lora.weights),
    }
    : null
  if (recipe.kind === 'lora' && recipe.lora?.base) use(recipe.lora.base)

  const sources: Record<string, NodeSource> = {}
  for (const id of [...used].sort()) {
    const source = known.get(id)!
    sources[id] = { folder: source.folder, file: source.file, sha256: source.sha256 }
  }
  const preview = recipe.output.preview === 'int8' && previewLayers && previewLayers.length
    ? { format: 'int8_tensorwise' as const, convrot: true as const, groupsize: 256, layers: [...previewLayers] }
    : null

  return {
    v: 1,
    kind: recipe.kind,
    tag: `${experiment.id}/${candidate}`,
    label,
    arch: recipe.architecture,
    layout: architecture.layout,
    dtype: recipe.output.dtype,
    device: recipe.output.device,
    seed: recipe.output.seed,
    clamp: recipe.output.clamp,
    preview,
    clip_type: checkpoint ? null : architecture.clipType,
    sources,
    components,
    loras,
    lora_merge: mergeLora,
  }
}

const stable = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.map(stable)
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([key, item]) => [key, stable(item)]))
  }
  return value
}

/** The node's `recipe` input: compact JSON with the keys sorted at every level (the same recipe always gives the same text). */
export const recipeJson = (node: NodeRecipe): string => JSON.stringify(stable(node))
