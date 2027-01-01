import { readdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { findRepositoryPath } from '../workspace-root'

/**
 * The parameterized workflows in infrastructure/configuration/workflows/comfyui are the one
 * definition of each ComfyUI workflow; this module executes them with their
 * parameter rules, placeholder substitution and optional nodes.
 *
 * Optional nodes: a node with `_when: "<parameter>"` is only part of the graph
 * when that parameter has a value (not null, "" or false); such a parameter
 * may be left without a value or default. `_when: "<parameter>=<text>"` also needs the value to be
 * exactly that text (`control_pre=pose` keeps a node for one choice of a string parameter). When the node is dropped, every link
 * to one of its outputs is rewired by `_otherwise` (one entry per output slot):
 * the name of one of the node's own inputs passes that input's link through
 * (a LoRA loader hands on the model it was given), a `[node, slot]` link
 * points at another node (an optional VAE falls back to the checkpoint's).
 * Links to an output without a replacement are removed with the input that
 * holds them (an optional second image).
 *
 * Repeated node: a node with `_each: "<loras parameter>"` is copied once per entry of that parameter's
 * ordered list, ids `${id}_${index}`. Copy 0 keeps the node's own declared inputs (so it still reads from
 * whatever feeds the node); copy i>0 takes, for each `_chain` entry (an input name → the previous copy's
 * output slot it reads), a link to `${id}_${index-1}` at that slot — chaining the LoRA loaders in order.
 * Every copy fills `{{item.name}}`/`{{item.strength}}` from its own entry. Links elsewhere in the graph to
 * the `_each` node's own id point at its last copy instead. An empty list drops the node exactly like a
 * `_when` node whose parameter has no value (via `_otherwise`). `_each`/`_chain` never reach ComfyUI.
 */
export type WorkflowParameterType = 'string' | 'boolean' | 'image' | 'mesh' | 'video' | 'audio' | 'integer' | 'seed' | 'number' | 'loras'
export type WorkflowParameterSpec = {
  type: WorkflowParameterType
  default?: unknown
  required?: boolean
  min?: number
  max?: number
  multiple?: number
}
/** What a dropped optional node's output becomes: one of its own inputs (passed through) or a link to another node. */
export type WorkflowFallback = string | [string, number]
export type WorkflowNode = {
  class_type: string
  inputs: Record<string, unknown>
  _meta?: { title?: string }
  /** Optional node: kept only while this parameter has a value (`name=text`: while it has exactly that text). */
  _when?: string
  /** Per output slot of an optional node: what links to it become when it is dropped. */
  _otherwise?: WorkflowFallback[]
  /** Repeated node: one copy per entry of this `loras`-typed parameter (see the module comment). */
  _each?: string
  /** Per chained input of an `_each` node: the output slot of the previous copy it reads from (copy 0 keeps its own input). */
  _chain?: Record<string, number>
}
export type WorkflowGraph = Record<string, WorkflowNode>
export type WorkflowDefinition = {
  name: string
  description?: string
  parameters: Record<string, WorkflowParameterSpec>
  outputs: Record<string, { node: string | number; kind: string }>
  graph: WorkflowGraph
}
/** An image, video or audio parameter: file bytes plus a display name, uploaded before submission. */
export type WorkflowImage = { name: string; bytes: Uint8Array }
/** One LoRA of a `loras` parameter's ordered list: a loader name and its strength. */
export type WorkflowLora = { name: string; strength: number }
export type WorkflowValue = string | number | boolean | WorkflowImage | WorkflowLora[] | null

const WORKFLOWS = join('infrastructure', 'configuration', 'workflows', 'comfyui')
const NAME = /^[a-z0-9][a-z0-9-]*$/
const PLACEHOLDER = /^\{\{([a-z_][a-z0-9_]*)\}\}$/
const INLINE_PLACEHOLDER = /\{\{([a-z_][a-z0-9_]*)\}\}/g
const ITEM_PLACEHOLDER = /^\{\{item\.(name|strength)\}\}$/
const ITEM_INLINE_PLACEHOLDER = /\{\{item\.(name|strength)\}\}/g
const TYPES = new Set<WorkflowParameterType>(['string', 'boolean', 'image', 'mesh', 'video', 'audio', 'integer', 'seed', 'number', 'loras'])

/** AISTUDIO_COMFY_WORKFLOWS, else the repository's infrastructure/configuration/workflows/comfyui above the working directory. */
export function workflowsDirectory(env: Record<string, string | undefined> = process.env): string {
  const explicit = env.AISTUDIO_COMFY_WORKFLOWS?.trim()
  if (explicit) return explicit
  const found = findRepositoryPath(WORKFLOWS)
  if (!found) throw new Error('Cannot find infrastructure/configuration/workflows/comfyui. Run AIStudio from its repository or set AISTUDIO_COMFY_WORKFLOWS.')
  return found
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

export async function listWorkflows(directory = workflowsDirectory()): Promise<string[]> {
  return (await readdir(directory)).filter((file) => file.endsWith('.json')).map((file) => file.slice(0, -5)).sort()
}

export async function loadWorkflow(name: string, directory = workflowsDirectory()): Promise<WorkflowDefinition> {
  if (!NAME.test(name)) throw new Error(`Workflow names are lowercase words joined by hyphens: ${name}`)
  let raw: string
  try {
    raw = await readFile(join(directory, `${name}.json`), 'utf8')
  } catch {
    throw new Error(`Unknown workflow '${name}'. Available: ${(await listWorkflows(directory).catch(() => [])).join(', ')}`)
  }
  const definition = JSON.parse(raw) as Record<string, unknown>
  for (const key of ['parameters', 'outputs', 'graph']) {
    if (!isRecord(definition[key])) throw new Error(`Workflow '${name}' needs a '${key}' object.`)
  }
  const parameters = definition.parameters as Record<string, unknown>
  for (const [parameter, spec] of Object.entries(parameters)) {
    if (!isRecord(spec) || !TYPES.has(spec.type as WorkflowParameterType)) throw new Error(`Parameter '${parameter}' has an unsupported type.`)
  }
  for (const [id, node] of Object.entries(definition.graph as Record<string, unknown>)) {
    if (!isRecord(node) || typeof node.class_type !== 'string' || !isRecord(node.inputs)) throw new Error(`Workflow '${name}' node ${id} needs a class_type and inputs.`)
    if (node._when !== undefined && (typeof node._when !== 'string' || !(whenOf(node._when).name in parameters))) throw new Error(`Workflow '${name}' node ${id}: _when must name a declared parameter.`)
    if (node._each !== undefined && (typeof node._each !== 'string' || (parameters[node._each] as { type?: string } | undefined)?.type !== 'loras')) {
      throw new Error(`Workflow '${name}' node ${id}: _each must name a declared 'loras' parameter.`)
    }
    if (node._chain !== undefined) {
      const inputs = node.inputs as Record<string, unknown>
      if (node._each === undefined || !isRecord(node._chain) || !Object.entries(node._chain).every(([input, slot]) => input in inputs && Number.isInteger(slot))) {
        throw new Error(`Workflow '${name}' node ${id}: _chain lists, per chained input of an _each node, the previous copy's output slot.`)
      }
    }
    if (node._otherwise !== undefined) {
      const fallbacks = node._otherwise
      if ((node._when === undefined && node._each === undefined) || !Array.isArray(fallbacks) || !fallbacks.every((entry) => isFallback(entry, node.inputs as Record<string, unknown>))) {
        throw new Error(`Workflow '${name}' node ${id}: _otherwise lists, per output of a _when or _each node, one of its inputs or a [node, slot] link.`)
      }
    }
  }
  return { ...(definition as Omit<WorkflowDefinition, 'name'>), name }
}

function isLink(value: unknown): value is [string, number] {
  return Array.isArray(value) && value.length === 2 && typeof value[0] === 'string' && Number.isInteger(value[1])
}

function isFallback(value: unknown, inputs: Record<string, unknown>): boolean {
  return isLink(value) || (typeof value === 'string' && isLink(inputs[value]))
}

/** A parameter value that keeps the nodes conditional on it (`_when`). */
function present(value: unknown): boolean {
  return value !== null && value !== undefined && value !== '' && value !== false
}

/** A `_when` condition: the parameter's name, and the exact text it must have when written `name=text`. */
function whenOf(when: string): { name: string; equals?: string } {
  const at = when.indexOf('=')
  return at < 0 ? { name: when } : { name: when.slice(0, at), equals: when.slice(at + 1) }
}

function kept(when: string, values: Record<string, unknown>): boolean {
  const { name, equals } = whenOf(when)
  return present(values[name]) && (equals === undefined || String(values[name]) === equals)
}

export function randomSeed(): number {
  const words = crypto.getRandomValues(new Uint32Array(2))
  // 53 random bits: every seed is an exact JSON integer.
  return (words[0] & 0x1fffff) * 0x100000000 + words[1]
}

function isImage(value: unknown): value is WorkflowImage {
  return isRecord(value) && typeof value.name === 'string' && value.bytes instanceof Uint8Array
}

function isLoraEntry(value: unknown): value is WorkflowLora {
  return isRecord(value) && typeof value.name === 'string' && value.name.length > 0 && typeof value.strength === 'number' && Number.isFinite(value.strength)
}

function checkValue(name: string, spec: WorkflowParameterSpec, value: unknown) {
  switch (spec.type) {
    case 'string': if (typeof value !== 'string') throw new Error(`Parameter '${name}' must be a string.`); break
    case 'boolean': if (typeof value !== 'boolean') throw new Error(`Parameter '${name}' must be true or false.`); break
    case 'image':
    case 'mesh':
    case 'video':
    case 'audio':
      if (!isImage(value) || value.bytes.byteLength === 0) throw new Error(`Parameter '${name}' must be ${spec.type === 'image' ? 'an image' : `a ${spec.type}`} file.`)
      break
    case 'integer':
    case 'seed':
      if (typeof value !== 'number' || !Number.isSafeInteger(value)) throw new Error(`Parameter '${name}' must be an integer.`)
      if (spec.type === 'seed' && value < 0) throw new Error(`Parameter '${name}' must be an unsigned 64-bit seed.`)
      break
    case 'number': if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`Parameter '${name}' must be a number.`); break
    case 'loras': if (!Array.isArray(value) || !value.every(isLoraEntry)) throw new Error(`Parameter '${name}' must be a list of LoRAs.`); break
  }
  if (spec.type === 'integer' || spec.type === 'number') {
    const number = value as number
    if (spec.min !== undefined && number < spec.min) throw new Error(`Parameter '${name}' must be at least ${spec.min}.`)
    if (spec.max !== undefined && number > spec.max) throw new Error(`Parameter '${name}' must be at most ${spec.max}.`)
    if (spec.multiple !== undefined && number % spec.multiple !== 0) throw new Error(`Parameter '${name}' must be a multiple of ${spec.multiple}.`)
  }
  if (spec.type === 'loras') {
    const list = value as WorkflowLora[]
    if (spec.max !== undefined && list.length > spec.max) throw new Error(`Parameter '${name}' takes at most ${spec.max} LoRAs.`)
    for (const entry of list) {
      if (spec.min !== undefined && entry.strength < spec.min) throw new Error(`Parameter '${name}' strengths must be at least ${spec.min}.`)
      if (spec.max !== undefined && entry.strength > spec.max) throw new Error(`Parameter '${name}' strengths must be at most ${spec.max}.`)
    }
  }
}

/** Validated values for every declared parameter; absent optional values are null. */
export function resolveParameters(
  definition: WorkflowDefinition,
  parameters: Record<string, WorkflowValue | undefined>,
  seed: () => number = randomSeed,
): Record<string, WorkflowValue> {
  for (const name of Object.keys(parameters)) {
    if (!(name in definition.parameters)) throw new Error(`Unknown parameter '${name}'. Declared: ${Object.keys(definition.parameters).join(', ')}`)
  }
  const conditions = new Set(Object.values(definition.graph).map((node) => node._when).filter((when) => when !== undefined).map((when) => whenOf(when).name))
  const values: Record<string, WorkflowValue> = {}
  for (const [name, spec] of Object.entries(definition.parameters)) {
    let value = parameters[name] ?? (spec.default as WorkflowValue | undefined) ?? null
    if (value === null && spec.type === 'seed') value = seed()
    if (value === null) {
      if (spec.required) throw new Error(`Parameter '${name}' is required.`)
      if (!conditions.has(name)) throw new Error(`Parameter '${name}' needs a value or a default.`)
    } else {
      checkValue(name, spec, value)
    }
    values[name] = value
  }
  return values
}

/** `{{item.name}}`/`{{item.strength}}` for one `_each` copy; other placeholders are not expected in these inputs. */
function substituteItem(value: string, item: WorkflowLora): string | number {
  const whole = ITEM_PLACEHOLDER.exec(value)
  if (whole) return whole[1] === 'name' ? item.name : item.strength
  if (value.includes('{{item.')) return value.replace(ITEM_INLINE_PLACEHOLDER, (_, key: string) => String(key === 'name' ? item.name : item.strength))
  return value
}

/**
 * Substitute placeholders. Image parameters must already map to ComfyUI input
 * names. Optional nodes whose parameter has no value are dropped and links to
 * them rewired (see the module comment); `_when`/`_otherwise`/`_each`/`_chain` never reach ComfyUI.
 */
export function resolveGraph(definition: WorkflowDefinition, values: Record<string, string | number | boolean | readonly WorkflowLora[] | null>): WorkflowGraph {
  const source = definition.graph
  const eachLists = new Map<string, readonly WorkflowLora[]>()
  for (const [id, node] of Object.entries(source)) {
    if (node._each === undefined) continue
    const list = values[node._each]
    eachLists.set(id, Array.isArray(list) ? list : [])
  }
  const dropped = new Set(Object.keys(source).filter((id) => {
    const node = source[id]
    if (node._when !== undefined) return !kept(node._when, values)
    if (node._each !== undefined) return eachLists.get(id)!.length === 0
    return false
  }))
  const lastCopy = (id: string) => `${id}_${eachLists.get(id)!.length - 1}`
  /** Where a link ends up once dropped nodes are bypassed and `_each` nodes point at their last copy, or null when the link goes away. */
  const follow = (link: [string, number], seen = new Set<string>()): [string, number] | null => {
    const [id, slot] = link
    if (eachLists.has(id) && !dropped.has(id)) return [lastCopy(id), slot]
    if (!dropped.has(id)) return link
    if (seen.has(id)) throw new Error(`Workflow '${definition.name}': optional node ${id} falls back to itself.`)
    seen.add(id)
    const fallback = source[id]._otherwise?.[slot]
    if (fallback === undefined) return null
    return follow(typeof fallback === 'string' ? source[id].inputs[fallback] as [string, number] : fallback, seen)
  }
  const lookup = (name: string) => {
    if (!(name in values)) throw new Error(`Graph placeholder '${name}' has no declared parameter.`)
    return values[name]
  }
  const fillInput = (value: unknown): unknown => {
    if (isLink(value)) {
      return follow(value)
    }
    if (typeof value === 'string') {
      const whole = PLACEHOLDER.exec(value)
      if (whole) return lookup(whole[1])
      if (value.includes('{{')) return value.replace(INLINE_PLACEHOLDER, (_, name: string) => String(lookup(name)))
    }
    return value
  }
  const graph: WorkflowGraph = {}
  for (const [id, original] of Object.entries(source)) {
    if (dropped.has(id)) continue
    if (original._each !== undefined) {
      const list = eachLists.get(id)!
      const chain = original._chain ?? {}
      list.forEach((item, index) => {
        const node: WorkflowNode = { class_type: original.class_type, inputs: structuredClone(original.inputs), ...(original._meta ? { _meta: { ...original._meta } } : {}) }
        for (const [input, value] of Object.entries(node.inputs)) {
          if (index > 0 && Object.hasOwn(chain, input)) { node.inputs[input] = [`${id}_${index - 1}`, chain[input]]; continue }
          if (isLink(value)) {
            const target = follow(value)
            if (target) node.inputs[input] = target
            else delete node.inputs[input]
          } else if (typeof value === 'string') {
            node.inputs[input] = value.includes('{{item.') ? substituteItem(value, item) : fillInput(value)
          }
        }
        graph[`${id}_${index}`] = node
      })
      continue
    }
    const node: WorkflowNode = { class_type: original.class_type, inputs: structuredClone(original.inputs), ...(original._meta ? { _meta: { ...original._meta } } : {}) }
    for (const [input, value] of Object.entries(node.inputs)) {
      if (isLink(value)) {
        const target = follow(value)
        if (target) node.inputs[input] = target
        else delete node.inputs[input]
      } else if (typeof value === 'string') {
        const whole = PLACEHOLDER.exec(value)
        if (whole) node.inputs[input] = lookup(whole[1])
        else if (value.includes('{{')) node.inputs[input] = value.replace(INLINE_PLACEHOLDER, (_, name: string) => String(lookup(name)))
      }
    }
    graph[id] = node
  }
  return graph
}
