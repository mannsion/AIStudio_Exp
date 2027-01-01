import { test } from 'bun:test'
import type { MergeExperiment, MergeRecipe, MergeSource } from '../../src/plugins/model-studio/contracts/merge.ts'
import { architectureView, discoverBlocks } from '../../src/plugins/model-studio/domain/merge/architectures.ts'
import { compileMergeRecipe } from '../../src/plugins/model-studio/domain/merge/compile.ts'
import {
  addOperation, autoLayout, connect, disconnect, graphSummary, layoutGraph, layoutSource, nextNodeId, operationsOf, OUTPUT_NODE, refsOf, removeOperation,
  setOperation, setOutput, toGraph, topoOrder, updateOperation, validateGraph, type MergeGraph,
} from '../../src/plugins/model-studio/domain/merge/graph.ts'
import { cloneWeights, compileRules, emptyWeights, scaleWeights, setBand } from '../../src/plugins/model-studio/domain/merge/matrix.ts'
import { defaultRecipe, recipeSummary, sweepRecipes, validateRecipe } from '../../src/plugins/model-studio/domain/merge/recipe.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const names = ['first.weight', 'last.linear.weight']
for (let n = 0; n < 28; n++) names.push(`blocks.${n}.attn.wq.weight`, `blocks.${n}.attn.wv.weight`, `blocks.${n}.mlp.up.weight`)
const blocks = discoverBlocks('krea2', 'model', names)
const view = architectureView('krea2', 'model', blocks)

const source = (id: string): MergeSource => ({
  id, record: `rec-${id}`, sha256: null, name: `Model ${id}`, version: null, family: 'krea2', kind: 'diffusion-model', feeds: 'model', folder: 'diffusion_models',
  file: `krea2/${id}.safetensors`, precision: 'bf16', quantized: null, size: 1, triggerWords: [], mergedFrom: null,
})
const sources = ['A', 'B', 'C', 'D', 'E'].map(source)

const experiment = (): MergeExperiment => ({
  schemaVersion: 1, kind: 'merge-experiment', id: 'exp1', name: 'Krea Exp', createdAt: 0, updatedAt: 0, mergeKind: 'model', architecture: 'krea2', engine: 'krea2',
  sources, nextSource: sources.length, blocks: { model: blocks }, recipe: null, candidates: [],
  tests: { prompts: [], setup: { width: null, height: null, steps: null, sampler: null, cfg: null }, columns: [] }, saveForm: null, status: null, view: { candidate: null, compare: null },
})

const empty: MergeGraph = { mode: 'graph', nodes: [], output: '' }

/** (A ⊕ B) → +(C − D): n1 blends A and B, n2 adds C's difference from the base D to n1. */
function twoStage(): MergeGraph {
  let { graph } = addOperation(empty, 'weighted_sum', view)
  graph = connect(connect(graph, { from: 'A', to: 'n1', slot: 0 }), { from: 'B', to: 'n1', slot: 1 })
  const added = addOperation(graph, 'add_difference', view)
  graph = connect(connect(connect(added.graph, { from: 'n1', to: 'n2', slot: 0 }), { from: 'C', to: 'n2', slot: 1 }), { from: 'D', to: 'n2', slot: 'base' })
  return setOutput(graph, 'n2')
}

test('graph operations build a two-stage recipe that validates and reads back as a sentence', () => {
  const graph = twoStage()
  assert(graph.nodes.map((node) => node.id).join() === 'n1,n2' && graph.output === 'n2')
  assert(nextNodeId(graph) === 'n3')
  assert(topoOrder(graph).join() === 'n1,n2' && topoOrder(graph, true).join() === 'n1,n2')
  assert(validateGraph(graph, sources).length === 0, JSON.stringify(validateGraph(graph, sources)))
  assert(graphSummary(graph, sources) === '(A ⊕ B @.5) → +(C − D)', graphSummary(graph, sources))
  assert(refsOf(graph).join() === 'A,B,C,D')
  assert(layoutSource(graph) === 'D', `layout source ${layoutSource(graph)}`)
})

test('the first operation becomes the output, and a TIES stage reads like the plan', () => {
  const first = addOperation(empty, 'ties', view)
  assert(first.graph.output === first.id)
  let graph = twoStage()
  const ties = addOperation(graph, 'ties', view)
  graph = connect(connect(connect(ties.graph, { from: 'n2', to: ties.id, slot: 0 }), { from: 'E', to: ties.id, slot: 1 }), { from: 'A', to: ties.id, slot: 'base' })
  graph = setOutput(setOperation(graph, ties.id, { params: { k: 0.2 } }), ties.id)
  assert(graphSummary(graph, sources) === '(A ⊕ B @.5) → +(C − D) → TIES{E} k .2', graphSummary(graph, sources))
})

test('loops and unknown models are refused when connecting', () => {
  const graph = twoStage()
  let message = ''
  try { connect(graph, { from: 'n2', to: 'n1', slot: 0 }) } catch (error) { message = (error as Error).message }
  assert(message.includes('loop'), `loop: ${message}`)
  message = ''
  try { connect(graph, { from: 'n1', to: 'n1', slot: 0 }) } catch (error) { message = (error as Error).message }
  assert(message.includes('loop'), 'a self connection loops')
  message = ''
  try { connect(graph, { from: 'zz', to: 'n1', slot: 0 }) } catch (error) { message = (error as Error).message }
  assert(message.includes('neither'), `unknown: ${message}`)
  message = ''
  try { connect(graph, { from: 'A', to: 'n9', slot: 0 }) } catch (error) { message = (error as Error).message }
  assert(message.includes('no operation'), `missing node: ${message}`)
})

test('removing, disconnecting and replacing keep the graph coherent', () => {
  const graph = twoStage()
  const without = removeOperation(graph, 'n2')
  assert(without.nodes.length === 1 && without.output === 'n1', 'the output moves to what the removed operation read')
  const cut = removeOperation(graph, 'n1')
  assert(cut.nodes[0].inputs.length === 1 && cut.nodes[0].inputs[0].ref === 'C', 'connections to a removed operation go with it')
  assert(disconnect(graph, { node: 'n2', slot: 'base' }).nodes[1].base === null)
  assert(disconnect(graph, { node: 'n1', slot: 0 }).nodes[0].inputs.map((input) => input.ref).join() === 'B')
  const swapped = connect(graph, { from: 'E', to: 'n1', slot: 1 })
  assert(swapped.nodes[0].inputs.map((input) => input.ref).join() === 'A,E', 'a slot inside the inputs replaces')
  const moved = setOperation(graph, 'n1', { method: 'slerp' })
  assert(moved.nodes[0].label === 'Spherical (SLERP)', 'a method change renames an operation that carried the old method name')
})

test('validateGraph names what is missing, what loops and what nothing uses', () => {
  const lone = addOperation(empty, 'ties', view).graph
  const problems = validateGraph(lone, sources)
  assert(problems.some((item) => item.level === 'error' && item.problem.includes('needs')), 'TIES needs inputs')
  assert(problems.some((item) => item.problem.includes('needs a base')), 'and a base')

  const graph = twoStage()
  const extra = addOperation(graph, 'weighted_sum', view)
  const unused = validateGraph(connect(connect(extra.graph, { from: 'A', to: extra.id, slot: 0 }), { from: 'E', to: extra.id, slot: 1 }), sources)
  assert(unused.length === 1 && unused[0].level === 'warning' && unused[0].node === 'n3', JSON.stringify(unused))

  const unknown = validateGraph(connect(graph, { from: 'Z', to: 'n1', slot: 1 }), sources)
  assert(unknown.some((item) => item.level === 'error' && item.problem.includes('neither an operation nor a model')), 'an unknown model')

  const looped: MergeGraph = { ...graph, nodes: graph.nodes.map((node) => (node.id === 'n1' ? { ...node, inputs: [{ ref: 'n2', weight: 1, weights: null }, node.inputs[1]] } : node)) }
  assert(validateGraph(looped, sources).some((item) => item.problem.includes('loop back')), 'a loop is an error')
  assert(validateGraph({ ...graph, output: '' }, sources).some((item) => item.problem.includes('Choose which')), 'no output')
  assert(validateGraph(graph, sources, { nodesMax: 1 }).some((item) => item.problem.includes('at most 1')), 'the policy bound')
})

test('layout puts sources in column 0, operations by depth and the result last', () => {
  const graph = twoStage()
  const layout = layoutGraph(graph, sources.slice(0, 4))
  assert(layout.columns[0].join() === 'A,B,C,D')
  assert(layout.columns[1].join() === 'n1' && layout.columns[2].join() === 'n2' && layout.columns[3].join() === OUTPUT_NODE)
  assert(layout.positions.n2.x > layout.positions.n1.x && layout.positions[OUTPUT_NODE].x > layout.positions.n2.x)
  const placed = autoLayout(graph, sources.slice(0, 4))
  assert(placed.nodes[1].position.x === layout.positions.n2.x && placed.positions?.A !== undefined)
})

test('a merge component reads and edits as a one-operation graph', () => {
  const recipe = defaultRecipe('model', 'krea2', sources.slice(0, 2), view)
  const ops = operationsOf(recipe.model)
  assert(ops.length === 1 && ops[0].id === 'n1' && ops[0].inputs.map((input) => input.ref).join() === 'A,B')
  const changed = updateOperation(recipe.model, 'n1', { method: 'slerp' })
  assert(changed.mode === 'merge' && changed.method === 'slerp', 'stays a merge')
  const mapped = updateOperation(recipe.model, 'n1', { inputs: [{ ref: 'A', weight: 1, weights: null }, { ref: 'B', weight: 1, weights: emptyWeights(view, 1) }] })
  assert(mapped.mode === 'graph' && mapped.output === 'n1', 'a per-input map needs a graph')
  const graph = toGraph(recipe.model, sources)
  assert(graph.mode === 'graph' && graph.nodes.length === 1 && graph.positions?.A !== undefined)
  assert(toGraph({ mode: 'keep', source: 'C' }, sources).output === 'C')
})

test('a graph compiles with per-input maps and the custom rules before the matrix', () => {
  const base = defaultRecipe('model', 'krea2', sources, view)
  let graph = twoStage()
  graph = setOperation(graph, 'n1', { weights: { ...emptyWeights(view, 0.5), rules: [['^blocks\\.19\\.', 0.3]] } })
  graph = {
    ...graph,
    nodes: graph.nodes.map((node) => (node.id === 'n2'
      ? { ...node, inputs: [node.inputs[0], { ...node.inputs[1], weights: setBand(view, emptyWeights(view, 1), 'early', 0) }] }
      : node)),
  }
  const recipe: MergeRecipe = { ...base, model: graph }
  assert(validateRecipe(experiment(), recipe).length === 0, validateRecipe(experiment(), recipe).join(' | '))
  const node = compileMergeRecipe({ experiment: experiment(), recipe, candidate: 'c1', label: 'x', previewLayers: null })
  const model = node.components.model
  assert(model.mode === 'graph' && model.output === 'n2')
  assert(model.nodes.map((item) => item.id).join() === 'n1,n2')
  assert(JSON.stringify(model.nodes[0].rules[0]) === JSON.stringify(['^blocks\\.19\\.', 0.3]), 'custom rules come first')
  assert(model.nodes[1].inputs[0][0] === 'n1' && model.nodes[1].inputs[0][2] === null)
  const map = model.nodes[1].inputs[1][2]
  assert(map !== null && map.default === 1 && map.rules.some(([pattern, alpha]) => pattern === '^blocks\\.0\\.' && alpha === 0), JSON.stringify(map))
  assert(model.nodes[1].base === 'D')
  assert(Object.keys(node.sources).join() === 'A,B,C,D', 'only the sources the output needs')
})

test('compile leaves an unused operation out, and validateRecipe judges a graph', () => {
  const base = defaultRecipe('model', 'krea2', sources, view)
  const graph = twoStage()
  const extra = addOperation(graph, 'weighted_sum', view)
  const withExtra = connect(connect(extra.graph, { from: 'A', to: extra.id, slot: 0 }), { from: 'E', to: extra.id, slot: 1 })
  const recipe: MergeRecipe = { ...base, model: withExtra }
  assert(validateRecipe(experiment(), recipe).length === 0, 'an unused operation is only a warning')
  const model = compileMergeRecipe({ experiment: experiment(), recipe, candidate: 'c1', label: 'x', previewLayers: null }).components.model
  assert(model.mode === 'graph' && model.nodes.length === 2)
  const broken: MergeRecipe = { ...base, model: connect(graph, { from: 'Z', to: 'n1', slot: 1 }) }
  assert(validateRecipe(experiment(), broken).length > 0)
  assert(recipeSummary(recipe, sources, view).includes('⊕'), recipeSummary(recipe, sources, view))
})

test('sweeps change the chosen or the output operation of a graph', () => {
  const recipe: MergeRecipe = { ...defaultRecipe('model', 'krea2', sources, view), model: twoStage() }
  const output = sweepRecipes(recipe, { dimension: 'default', values: [0.3] }, view)
  assert(output.length === 1)
  const outModel = output[0].recipe.model
  assert(outModel.mode === 'graph' && outModel.nodes[1].weights.default === 0.3 && outModel.nodes[0].weights.default === 0.5, 'the output operation (n2) moves')
  const chosen = sweepRecipes(recipe, { dimension: 'default', values: [0.3] }, view, 'n1')[0].recipe.model
  assert(chosen.mode === 'graph' && chosen.nodes[0].weights.default === 0.3 && chosen.nodes[1].weights.default === 1)
})

test('weights keep their custom rules through clone, scale and compile', () => {
  const weights = { ...emptyWeights(view, 1), rules: [['^blocks\\.19\\.', 0.4]] as [string, number][] }
  assert(cloneWeights(weights).rules?.[0][1] === 0.4 && cloneWeights(weights).rules !== weights.rules)
  assert(scaleWeights(weights, 0.5).rules?.[0][1] === 0.2)
  assert(cloneWeights(emptyWeights(view, 1)).rules === undefined, 'no rules key when there are none')
  const rules = compileRules(view, weights)
  assert(JSON.stringify(rules[0]) === JSON.stringify(['^blocks\\.19\\.', 0.4]), 'the user rule is first')
  const invalid = compileRules(view, { ...weights, rules: [['(', 0.5], ['^first\\.', 0.1]] })
  assert(JSON.stringify(invalid[0]) === JSON.stringify(['^first\\.', 0.1]), 'an invalid pattern is left out')
})
