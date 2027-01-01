import type { ComponentRecipe, MergeMethodId, MergeOpInput, MergeOpNode, MergeSource, MergeWeights } from '../../contracts/merge'
import type { ArchitectureView } from './architectures'
import { emptyWeights, shortNumber } from './matrix'
import { MERGE_METHODS, methodDefaults, paramProblems } from './methods'

/**
 * Recipe graphs: a model component made of several operations, each taking sources (letters) or other operations (`n1`, `n2` …)
 * as inputs, with the `output` operation as the result. Everything here is pure: the graph comes in, a new graph (or a list of
 * problems, a layout, a summary) goes out. A recipe in `merge` mode is a graph of one operation (`n1`) as far as the editor
 * is concerned (`operationsOf`, `updateOperation`, `toGraph`).
 */

export type MergeGraph = Extract<ComponentRecipe, { mode: 'graph' }>
export type GraphProblem = { node: string | null; problem: string; level: 'error' | 'warning' }
export type GraphLink = { from: string; to: string; slot: 'base' | number }
/** What `setOperation` / `updateOperation` may change (an operation's id never changes). */
export type OperationPatch = Partial<Omit<MergeOpNode, 'id'>>
export type GraphPoint = { x: number; y: number }
/**
 * Where everything sits on the canvas: `positions` has the source letters (column 0), every operation by id, and the reserved
 * key `OUTPUT_NODE` (the result, last column); `columns[i]` lists the ids of column i, top to bottom.
 */
export type GraphLayout = { positions: Record<string, GraphPoint>; columns: string[][]; width: number; height: number }

/** The id the layout gives the result terminal; no operation can have it (operations are `n1`, `n2` …). */
export const OUTPUT_NODE = 'output'
export const GRAPH_COLUMN_WIDTH = 300
export const GRAPH_ROW_HEIGHT = 140
/** The id the virtual operation of a `merge` recipe has. */
export const MERGE_NODE_ID = 'n1'

const SOURCE_REF = /^[A-Z]{1,3}$/
const ALPHA_LIMIT = 4
const round = (value: number) => Math.round(value * 1e4) / 1e4

/** Whether a reference names a source (a letter) rather than an operation. */
export const isSourceRef = (ref: string): boolean => SOURCE_REF.test(ref)

/** The references an operation reads: its inputs, then its base. */
export const dependenciesOf = (node: MergeOpNode): string[] => [...node.inputs.map((input) => input.ref), ...(node.base ? [node.base] : [])]

const nodeMap = (graph: MergeGraph): Map<string, MergeOpNode> => new Map(graph.nodes.map((node) => [node.id, node]))

/** The ids of every operation the given one depends on, directly or not. */
function ancestorsOf(graph: MergeGraph, id: string): Set<string> {
  const byId = nodeMap(graph)
  const seen = new Set<string>()
  const visit = (current: string) => {
    const node = byId.get(current)
    if (!node) return
    for (const dep of dependenciesOf(node)) if (byId.has(dep) && !seen.has(dep)) { seen.add(dep); visit(dep) }
  }
  visit(id)
  return seen
}

/** The operations the result needs (the output and everything under it). */
export function reachableNodes(graph: MergeGraph): Set<string> {
  const byId = nodeMap(graph)
  if (!byId.has(graph.output)) return new Set()
  const seen = new Set<string>([graph.output])
  for (const id of ancestorsOf(graph, graph.output)) seen.add(id)
  return seen
}

/**
 * Operation ids with every operation after the ones it reads. `reachableOnly` keeps just what the output needs. A loop does not
 * throw here (`validateGraph` reports it): each operation of it appears once.
 */
export function topoOrder(graph: MergeGraph, reachableOnly = false): string[] {
  const byId = nodeMap(graph)
  const done = new Set<string>()
  const order: string[] = []
  const visit = (id: string) => {
    if (done.has(id)) return
    done.add(id)
    const node = byId.get(id)
    if (!node) return
    for (const dep of dependenciesOf(node)) if (byId.has(dep)) visit(dep)
    order.push(id)
  }
  if (reachableOnly) visit(graph.output)
  else for (const node of graph.nodes) visit(node.id)
  return order
}

/** The operations of the first loop found (in order around it), or null. */
function findCycle(graph: MergeGraph): string[] | null {
  const byId = nodeMap(graph)
  const state = new Map<string, 1 | 2>()
  const path: string[] = []
  let found: string[] | null = null
  const visit = (id: string) => {
    if (found) return
    state.set(id, 1)
    path.push(id)
    for (const dep of dependenciesOf(byId.get(id)!)) {
      if (!byId.has(dep)) continue
      if (state.get(dep) === 1) { found = path.slice(path.indexOf(dep)); return }
      if (!state.has(dep)) visit(dep)
      if (found) return
    }
    path.pop()
    state.set(id, 2)
  }
  for (const node of graph.nodes) if (!state.has(node.id)) visit(node.id)
  return found
}

/** The next free operation id (`n1`, `n2` …): one past the highest number the graph holds. */
export function nextNodeId(graph: MergeGraph): string {
  let top = 0
  for (const node of graph.nodes) {
    const found = /^n(\d+)$/.exec(node.id)
    if (found) top = Math.max(top, Number(found[1]))
  }
  return `n${top + 1}`
}

// ---- layout -----------------------------------------------------------------------------------------------------------------

/**
 * Columns by depth: sources (the letters in `sources`, and any the graph names) in column 0, an operation one column right of
 * the deepest thing it reads, the result after them all. Rows inside a column follow the rows of what each reads, so edges
 * cross as little as a simple pass can manage; shorter columns are centered on the tallest.
 */
export function layoutGraph(graph: MergeGraph, sources: readonly Pick<MergeSource, 'id'>[]): GraphLayout {
  const byId = nodeMap(graph)
  const letters = new Set<string>(sources.map((source) => source.id))
  for (const node of graph.nodes) for (const ref of dependenciesOf(node)) if (!byId.has(ref) && isSourceRef(ref)) letters.add(ref)
  if (isSourceRef(graph.output)) letters.add(graph.output)

  const depth = new Map<string, number>()
  const depthOf = (id: string, guard: Set<string>): number => {
    const known = depth.get(id)
    if (known !== undefined) return known
    const node = byId.get(id)
    if (!node || guard.has(id)) return 0
    guard.add(id)
    const value = 1 + Math.max(0, ...dependenciesOf(node).map((ref) => (byId.has(ref) ? depthOf(ref, guard) : 0)))
    guard.delete(id)
    depth.set(id, value)
    return value
  }
  for (const node of graph.nodes) depthOf(node.id, new Set())
  const last = Math.max(0, ...depth.values())

  const columns: string[][] = Array.from({ length: last + 2 }, () => [])
  columns[0] = [...letters].sort()
  for (const node of graph.nodes) columns[depth.get(node.id) ?? 1].push(node.id)
  columns[last + 1] = [OUTPUT_NODE]

  const row = new Map<string, number>()
  columns[0].forEach((id, at) => row.set(id, at))
  for (let at = 1; at < columns.length; at++) {
    const keyed = columns[at].map((id, order) => {
      const refs = id === OUTPUT_NODE ? [graph.output] : dependenciesOf(byId.get(id)!)
      const rows = refs.map((ref) => row.get(ref)).filter((value): value is number => value !== undefined)
      return { id, order, mean: rows.length ? rows.reduce((sum, value) => sum + value, 0) / rows.length : Number.POSITIVE_INFINITY }
    })
    keyed.sort((a, b) => (a.mean === b.mean ? a.order - b.order : a.mean < b.mean ? -1 : 1))
    columns[at] = keyed.map((item) => item.id)
    columns[at].forEach((id, index) => row.set(id, index))
  }
  const tallest = Math.max(1, ...columns.map((column) => column.length))
  const positions: Record<string, GraphPoint> = {}
  columns.forEach((column, at) => {
    const offset = (tallest - column.length) / 2
    column.forEach((id, index) => { positions[id] = { x: at * GRAPH_COLUMN_WIDTH, y: round((index + offset) * GRAPH_ROW_HEIGHT) } })
  })
  return { positions, columns, width: columns.length * GRAPH_COLUMN_WIDTH, height: tallest * GRAPH_ROW_HEIGHT }
}

/** The graph with every operation at its automatic place (and the sources' and the result's places in `positions`). */
export function autoLayout(graph: MergeGraph, sources: readonly Pick<MergeSource, 'id'>[]): MergeGraph {
  const { positions } = layoutGraph(graph, sources)
  return {
    ...graph,
    nodes: graph.nodes.map((node) => ({ ...node, position: positions[node.id] ?? node.position })),
    positions: Object.fromEntries(Object.entries(positions).filter(([id]) => !graph.nodes.some((node) => node.id === id))),
  }
}

// ---- reading and converting components ----------------------------------------------------------------------------------------

const methodLabel = (method: MergeMethodId) => MERGE_METHODS[method]?.label ?? method

function virtualNode(component: Extract<ComponentRecipe, { mode: 'merge' }>): MergeOpNode {
  return {
    id: MERGE_NODE_ID, label: methodLabel(component.method), method: component.method, base: component.base,
    inputs: component.inputs.map((input) => ({ ref: input.source, weight: input.weight, weights: null })),
    params: { ...component.params }, weights: component.weights, position: { x: 0, y: 0 },
  }
}

/** The operations of a component: a graph's own, the one virtual `n1` of a `merge`, none for `keep` and `engine`. */
export function operationsOf(component: ComponentRecipe): MergeOpNode[] {
  if (component.mode === 'graph') return component.nodes
  if (component.mode === 'merge') return [virtualNode(component)]
  return []
}

/**
 * Any component as a graph: `merge` becomes one operation `n1`, `keep` a graph without operations whose output is that source,
 * `engine` an empty graph (output: the first model source, else empty). Operations are placed on the canvas.
 */
export function toGraph(component: ComponentRecipe, sources: readonly MergeSource[]): MergeGraph {
  if (component.mode === 'graph') return component
  if (component.mode === 'merge') return autoLayout({ mode: 'graph', nodes: [virtualNode(component)], output: MERGE_NODE_ID }, sources)
  if (component.mode === 'keep') return { mode: 'graph', nodes: [], output: component.source }
  return { mode: 'graph', nodes: [], output: sources.find((source) => source.feeds === 'model')?.id ?? '' }
}

/** The source letters a component reads, sorted (for a graph: those the output needs). */
export function refsOf(component: ComponentRecipe): string[] {
  const refs = new Set<string>()
  if (component.mode === 'keep') refs.add(component.source)
  else if (component.mode === 'merge') {
    if (component.base) refs.add(component.base)
    for (const input of component.inputs) refs.add(input.source)
  } else if (component.mode === 'graph') {
    const needed = reachableNodes(component)
    const byId = nodeMap(component)
    if (!byId.has(component.output) && isSourceRef(component.output)) refs.add(component.output)
    for (const node of component.nodes) {
      if (!needed.has(node.id)) continue
      for (const ref of dependenciesOf(node)) if (!byId.has(ref)) refs.add(ref)
    }
  }
  return [...refs].sort()
}

/**
 * The source whose tensor names lay out the result: from the output through each operation's base (for methods that need
 * one) or first input until a source letter. Null when the walk ends nowhere.
 */
export function layoutSource(component: ComponentRecipe): string | null {
  if (component.mode === 'keep') return component.source
  if (component.mode === 'merge') return (MERGE_METHODS[component.method]?.needsBase && component.base ? component.base : component.inputs[0]?.source) ?? null
  if (component.mode !== 'graph') return null
  const byId = nodeMap(component)
  let ref = component.output
  const seen = new Set<string>()
  while (byId.has(ref)) {
    if (seen.has(ref)) return null
    seen.add(ref)
    const node = byId.get(ref)!
    const next = MERGE_METHODS[node.method]?.needsBase && node.base ? node.base : node.inputs[0]?.ref
    if (!next) return null
    ref = next
  }
  return isSourceRef(ref) ? ref : null
}

// ---- editing ---------------------------------------------------------------------------------------------------------------

function patched(node: MergeOpNode, patch: OperationPatch): MergeOpNode {
  const next: MergeOpNode = { ...node, ...patch, id: node.id }
  if (patch.method && patch.method !== node.method) {
    if (!patch.params) next.params = methodDefaults(patch.method)
    if (patch.label === undefined && node.label === methodLabel(node.method)) next.label = methodLabel(patch.method)
  }
  return next
}

/**
 * A new operation (its method's defaults; its α map filled from the architecture's view when there is one, else just the
 * default) at `at` on the canvas. The first operation becomes the output.
 */
export function addOperation(graph: MergeGraph, method: MergeMethodId, view: ArchitectureView | null, at?: GraphPoint): { graph: MergeGraph; id: string } {
  const spec = MERGE_METHODS[method]
  if (!spec) throw new Error(`Unknown method ${method}.`)
  const id = nextNodeId(graph)
  const weights: MergeWeights = view ? emptyWeights(view, spec.alphaDefault) : { default: spec.alphaDefault, matrix: {} }
  const node: MergeOpNode = { id, label: spec.label, method, base: null, inputs: [], params: methodDefaults(method), weights, position: at ? { ...at } : { x: 0, y: 0 } }
  const first = graph.nodes.length === 0 || !nodeMap(graph).has(graph.output)
  return { graph: { ...graph, nodes: [...graph.nodes, node], output: first ? id : graph.output }, id }
}

/**
 * Removes an operation and every connection to it. When it was the output, the output moves to what it read (an operation
 * first, else the last one left, else nothing).
 */
export function removeOperation(graph: MergeGraph, id: string): MergeGraph {
  const removed = graph.nodes.find((node) => node.id === id)
  if (!removed) return graph
  const nodes = graph.nodes
    .filter((node) => node.id !== id)
    .map((node) => ({
      ...node, base: node.base === id ? null : node.base, inputs: node.inputs.filter((input) => input.ref !== id),
    }))
  let output = graph.output
  if (output === id) {
    const left = new Set(nodes.map((node) => node.id))
    output = dependenciesOf(removed).find((ref) => left.has(ref)) ?? nodes[nodes.length - 1]?.id ?? ''
  }
  const positions = graph.positions ? Object.fromEntries(Object.entries(graph.positions).filter(([key]) => key !== id)) : undefined
  return { ...graph, nodes, output, ...(positions ? { positions } : {}) }
}

/**
 * Connects `from` (a source letter or an operation) to input `slot` of `to` (a number: that input is replaced; the current
 * count appends), or to its base. Throws an Error with a plain message for a loop, an unknown operation or a bad slot.
 */
export function connect(graph: MergeGraph, link: GraphLink): MergeGraph {
  const target = graph.nodes.find((node) => node.id === link.to)
  if (!target) throw new Error(`There is no operation ${link.to}.`)
  const origin = graph.nodes.find((node) => node.id === link.from)
  if (!origin && !isSourceRef(link.from)) throw new Error(`${link.from} is neither a model nor an operation.`)
  if (origin && (origin.id === target.id || ancestorsOf(graph, origin.id).has(target.id))) throw new Error('That connection would make the recipe loop back on itself.')
  let next: MergeOpNode
  if (link.slot === 'base') next = { ...target, base: link.from }
  else {
    if (!Number.isInteger(link.slot) || link.slot < 0 || link.slot > target.inputs.length) throw new Error(`${target.label} has no input ${link.slot}.`)
    const inputs: MergeOpInput[] = [...target.inputs]
    if (link.slot === target.inputs.length) inputs.push({ ref: link.from, weight: 1, weights: null })
    else inputs[link.slot] = { ...inputs[link.slot], ref: link.from }
    next = { ...target, inputs }
  }
  return { ...graph, nodes: graph.nodes.map((node) => (node.id === target.id ? next : node)) }
}

/** Removes the connection at an input slot (the input goes) or the base (it becomes none). */
export function disconnect(graph: MergeGraph, link: { node: string; slot: 'base' | number }): MergeGraph {
  const target = graph.nodes.find((node) => node.id === link.node)
  if (!target) return graph
  const next: MergeOpNode = link.slot === 'base' ? { ...target, base: null } : { ...target, inputs: target.inputs.filter((_, at) => at !== link.slot) }
  return { ...graph, nodes: graph.nodes.map((node) => (node.id === target.id ? next : node)) }
}

/** Changes an operation. A new method without new params takes that method's default params (and its label, if it still carried the old method's). */
export function setOperation(graph: MergeGraph, id: string, patch: OperationPatch): MergeGraph {
  if (!graph.nodes.some((node) => node.id === id)) return graph
  return { ...graph, nodes: graph.nodes.map((node) => (node.id === id ? patched(node, patch) : node)) }
}

/** Makes an operation (or a source letter) the result; anything else leaves the graph as it is. */
export function setOutput(graph: MergeGraph, ref: string): MergeGraph {
  if (!graph.nodes.some((node) => node.id === ref) && !isSourceRef(ref)) return graph
  return { ...graph, output: ref }
}

/**
 * Changes one operation of any component: a graph's by id, or a `merge` recipe's (`n1`). A `merge` change that gives an input
 * its own weight map (or reads an operation) cannot stay a `merge`, so the component comes back as a graph then.
 */
export function updateOperation(component: ComponentRecipe, id: string, patch: OperationPatch): ComponentRecipe {
  if (component.mode === 'graph') return setOperation(component, id, patch)
  if (component.mode !== 'merge' || id !== MERGE_NODE_ID) return component
  const node = patched(virtualNode(component), patch)
  if (node.inputs.some((input) => input.weights !== null || !isSourceRef(input.ref)) || (node.base !== null && !isSourceRef(node.base))) {
    return { mode: 'graph', nodes: [node], output: node.id }
  }
  return {
    mode: 'merge', method: node.method, base: node.base, inputs: node.inputs.map((input) => ({ source: input.ref, weight: input.weight })),
    params: node.params, weights: node.weights,
  }
}

// ---- validation -------------------------------------------------------------------------------------------------------------

function weightIssue(weights: MergeWeights): string | null {
  const values = [weights.default, ...Object.values(weights.matrix).flatMap((cells) => Object.values(cells)), ...(weights.rules ?? []).map(([, alpha]) => alpha)]
  if (values.some((value) => !Number.isFinite(value))) return 'a weight is not a number'
  if (values.some((value) => Math.abs(value) > ALPHA_LIMIT)) return `a weight is beyond ±${ALPHA_LIMIT}, which no merge needs`
  for (const [pattern] of weights.rules ?? []) {
    try { new RegExp(pattern) } catch { return `the rule "${pattern}" is not a valid pattern` }
  }
  return null
}

/**
 * What is wrong with a graph, in plain words: errors stop a merge (missing or surplus inputs, a missing base, unknown
 * references, loops, bad parameters or weights, no result), warnings do not (operations nothing uses, a source listed twice).
 * `sources` are the experiment's sources; `nodesMax` is the policy's most operations.
 */
export function validateGraph(graph: MergeGraph, sources: readonly Pick<MergeSource, 'id'>[], options: { nodesMax?: number } = {}): GraphProblem[] {
  const problems: GraphProblem[] = []
  const error = (node: string | null, problem: string) => problems.push({ node, problem, level: 'error' })
  const warning = (node: string | null, problem: string) => problems.push({ node, problem, level: 'warning' })
  const sourceIds = new Set(sources.map((source) => source.id))
  const byId = nodeMap(graph)
  if (byId.size !== graph.nodes.length) error(null, 'Two operations share an id.')
  if (options.nodesMax !== undefined && graph.nodes.length > options.nodesMax) error(null, `A recipe holds at most ${options.nodesMax} operations; this one has ${graph.nodes.length}.`)

  if (!graph.output) error(null, graph.nodes.length ? 'Choose which operation is the result.' : 'The recipe has no operations: add one and connect models to it.')
  else if (!byId.has(graph.output) && !sourceIds.has(graph.output)) error(null, `The result ${graph.output} is neither an operation nor a model of this experiment.`)

  for (const node of graph.nodes) {
    const name = `${node.label || node.id} (${node.id})`
    const method = MERGE_METHODS[node.method]
    if (!method) { error(node.id, `${name}: unknown method ${node.method}.`); continue }
    const refs = node.inputs.map((input) => input.ref)
    for (const ref of [...refs, ...(node.base ? [node.base] : [])]) {
      if (ref === node.id) error(node.id, `${name} reads its own result.`)
      else if (!byId.has(ref) && !sourceIds.has(ref)) error(node.id, `${name}: ${ref} is neither an operation nor a model of this experiment.`)
    }
    if (new Set(refs).size !== refs.length) warning(node.id, `${name}: the same model or operation is connected twice.`)
    if (refs.length < method.inputs.min) {
      error(node.id, `${name}: ${method.label} needs ${method.inputs.min === method.inputs.max ? `${method.inputs.min}` : `at least ${method.inputs.min}`} input${method.inputs.min === 1 ? '' : 's'}${method.needsBase ? ' besides the base' : ''}; it has ${refs.length}.`)
    }
    if (refs.length > method.inputs.max) error(node.id, `${name}: ${method.label} takes at most ${method.inputs.max} inputs; it has ${refs.length}.`)
    if (method.needsBase) {
      if (!node.base) error(node.id, `${name}: ${method.label} needs a base.`)
      else if (refs.includes(node.base)) error(node.id, `${name}: the base is also an input.`)
    }
    if (node.inputs.some((input) => !Number.isFinite(input.weight))) error(node.id, `${name}: an input weight is not a number.`)
    for (const text of paramProblems(node.method, node.params)) error(node.id, `${name}: ${text}`)
    const own = weightIssue(node.weights)
    if (own) error(node.id, `${name}: ${own}.`)
    for (const input of node.inputs) {
      const issue = input.weights ? weightIssue(input.weights) : null
      if (issue) error(node.id, `${name}, input ${input.ref}: ${issue}.`)
    }
  }

  const loop = findCycle(graph)
  if (loop) error(loop[0], `Operations ${[...loop, loop[0]].join(' → ')} loop back on each other.`)
  else if (byId.has(graph.output)) {
    const needed = reachableNodes(graph)
    for (const node of graph.nodes) if (!needed.has(node.id)) warning(node.id, `${node.label || node.id} (${node.id}) is not used by the result.`)
  }
  return problems
}

// ---- summary ---------------------------------------------------------------------------------------------------------------

function paramText(node: MergeOpNode): string {
  const method = MERGE_METHODS[node.method]
  if (!method) return ''
  const parts: string[] = []
  for (const param of method.params) {
    const value = node.params[param.name] ?? param.default
    if (param.kind === 'number') parts.push(`${param.name} ${shortNumber(Number(value))}`)
    else if (value !== param.default) parts.push(value ? param.name : `no ${param.name}`)
  }
  return parts.join(' ')
}

/**
 * The recipe in one line, reading left to right as the result is built: "(A ⊕ B @.5) → +(C − D) → TIES{E} k .2". A blend is
 * "(A ⊕ B @α)", a difference "x → +(B − base)", a consensus method "TIES{inputs} params" (with " on base" when nothing flows
 * into it), an average "avg(…)". An input weight other than 1 shows as "B×.6", an input with its own weight map as "B*".
 */
export function graphSummary(graph: MergeGraph, sources: readonly Pick<MergeSource, 'id'>[]): string {
  const byId = nodeMap(graph)
  const known = new Set(sources.map((source) => source.id))
  const leaf = (input: MergeOpInput) => {
    const base = byId.has(input.ref) ? input.ref : known.has(input.ref) || !known.size ? input.ref : `?${input.ref}`
    return `${base}${input.weight !== 1 ? `×${shortNumber(input.weight)}` : ''}${input.weights ? '*' : ''}`
  }
  const baseText = (node: MergeOpNode) => (node.base ? (byId.has(node.base) ? render(node.base, new Set()) : node.base) : '?')
  const render = (ref: string, guard: Set<string>): string => {
    const node = byId.get(ref)
    if (!node) return ref || 'nothing'
    if (guard.has(ref)) return '…'
    const seen = new Set(guard).add(ref)
    const method = MERGE_METHODS[node.method]
    const lead = node.inputs[0]
    const chained = Boolean(lead && byId.has(lead.ref))
    const head = chained ? `${render(lead.ref, seen)} → ` : ''
    const rest = node.inputs.slice(chained ? 1 : 0).map((input) => (byId.has(input.ref) ? `(${render(input.ref, seen)})` : leaf(input)))
    const alpha = shortNumber(node.weights.default)
    const params = paramText(node)
    const tail = (text: string) => (params ? `${text} ${params}` : text)
    if (!method) return `${head}${node.method}`
    if (method.group === 'difference') {
      const first = chained ? '' : `${rest.shift() ?? '?'} → `
      return `${head}${first}${tail(`${method.id === 'add_difference' ? '+' : `${method.label} `}(${rest.join(' + ') || '?'} − ${baseText(node)})`)}${node.weights.default !== method.alphaDefault ? ` @${alpha}` : ''}`
    }
    if (method.group === 'consensus') {
      const label = method.id === 'task_arithmetic' ? 'TA' : method.id === 'model_stock' ? 'Stock' : method.label
      const lambda = node.weights.default !== method.alphaDefault ? ` λ${alpha}` : ''
      return `${head}${tail(`${label}{${rest.join(', ')}}`)}${lambda}${!chained && node.base ? ` on ${baseText(node)}` : ''}`
    }
    if (method.group === 'average') return `${head}${tail(`${method.id === 'geometric_median' ? 'median' : 'avg'}(${rest.join(', ')})`)}`
    const glyph = method.group === 'structure' ? '⟲' : '⊕'
    const both = chained ? [`(${render(lead.ref, seen)})`, ...rest] : rest
    const label = method.id === 'weighted_sum' ? '' : ` ${method.label}`
    return `(${both.join(` ${glyph} `)} @${alpha}${label}${params ? ` ${params}` : ''})`
  }
  if (!graph.output) return graph.nodes.length ? 'No result chosen' : 'Empty'
  return render(graph.output, new Set())
}
