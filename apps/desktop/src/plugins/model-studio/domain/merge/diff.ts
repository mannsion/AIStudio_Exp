import type { ComponentRecipe, MergeLora, MergeOpNode, MergeRecipe, MergeSource, MergeWeights } from '../../contracts/merge'
import type { ArchitectureView } from './architectures'
import { operationsOf } from './graph'
import { bandAverages, cellValue, elementsOf, shortNumber } from './matrix'
import { LORA_MERGE_METHODS, MERGE_METHODS } from './methods'
import { rulesToText } from './rules-text'

/**
 * What differs between two recipes, as a list a person can read: one entry per changed method, parameter, input, weight band,
 * component, LoRA or output setting. `path` is a stable id for the entry (for keys and for jumping to the control), `label`
 * says what changed, `from` and `to` show the two values as text.
 */

export type RecipeChange = { path: string; label: string; from: string; to: string }

const COMPONENTS = [['model', 'Model'], ['textEncoder', 'Text encoder'], ['vae', 'VAE']] as const
const NONE = '—'
const EPSILON = 0.005

const num = (value: number) => shortNumber(value)
const onOff = (value: number | boolean | undefined) => (typeof value === 'boolean' ? (value ? 'on' : 'off') : value === undefined ? NONE : num(value))

function describeComponent(component: ComponentRecipe, sources: readonly Pick<MergeSource, 'id' | 'name'>[]): string {
  if (component.mode === 'engine') return "The engine's own"
  if (component.mode === 'keep') return `${component.source} kept`
  const ops = operationsOf(component)
  const nameOf = (id: string) => sources.find((source) => source.id === id)?.name ?? id
  if (component.mode === 'merge') return `${MERGE_METHODS[component.method]?.label ?? component.method} of ${component.inputs.map((input) => nameOf(input.source)).join(', ')}`
  return `${ops.length} operation${ops.length === 1 ? '' : 's'}, result ${component.output || NONE}`
}

const inputsText = (node: MergeOpNode) =>
  node.inputs.map((input) => `${input.ref}${input.weight !== 1 ? `×${num(input.weight)}` : ''}${input.weights ? '*' : ''}`).join(', ') || NONE

/** Differences of two α matrices: the default, each band's mean, cells inside bands that average the same, and the custom rules. */
function weightChanges(path: string, label: string, a: MergeWeights, b: MergeWeights, view: ArchitectureView | null, out: RecipeChange[]) {
  if (Math.abs(a.default - b.default) > EPSILON) out.push({ path: `${path}.default`, label: `${label} default α`, from: num(a.default), to: num(b.default) })
  if (view) {
    let bandChanged = false
    const before = bandAverages(view, a)
    const after = bandAverages(view, b)
    before.forEach((item, at) => {
      if (Math.abs(item.value - after[at].value) <= EPSILON) return
      bandChanged = true
      out.push({ path: `${path}.band.${item.band}`, label: `${label} · ${item.label}`, from: num(item.value), to: num(after[at].value) })
    })
    if (!bandChanged) {
      let cells = 0
      for (const block of view.blocks) for (const element of elementsOf(view, block.id)) if (Math.abs(cellValue(a, block.id, element) - cellValue(b, block.id, element)) > EPSILON) cells++
      if (cells) out.push({ path: `${path}.cells`, label: `${label} weights`, from: 'as before', to: `${cells} cell${cells === 1 ? '' : 's'} differ` })
    }
  } else if (JSON.stringify(a.matrix) !== JSON.stringify(b.matrix)) {
    out.push({ path: `${path}.matrix`, label: `${label} weights`, from: 'as before', to: 'changed' })
  }
  const rulesA = rulesToText(a.rules ?? [])
  const rulesB = rulesToText(b.rules ?? [])
  if (rulesA !== rulesB) out.push({ path: `${path}.rules`, label: `${label} custom rules`, from: rulesA.replace(/\n/g, '; ') || NONE, to: rulesB.replace(/\n/g, '; ') || NONE })
}

function paramChanges(path: string, label: string, a: Record<string, number | boolean>, b: Record<string, number | boolean>, out: RecipeChange[]) {
  for (const name of [...new Set([...Object.keys(a), ...Object.keys(b)])].sort()) {
    if (a[name] === b[name]) continue
    out.push({ path: `${path}.param.${name}`, label: `${label} · ${name}`, from: onOff(a[name]), to: onOff(b[name]) })
  }
}

function operationChanges(component: string, before: MergeOpNode[], after: MergeOpNode[], view: ArchitectureView | null, prefix: string, out: RecipeChange[]) {
  const ids = [...new Set([...before.map((node) => node.id), ...after.map((node) => node.id)])]
  for (const id of ids) {
    const a = before.find((node) => node.id === id)
    const b = after.find((node) => node.id === id)
    const where = `${component}.${id}`
    const name = (node: MergeOpNode) => (before.length > 1 || after.length > 1 ? `${prefix}${node.label} (${node.id})` : prefix.replace(/ · $/, '') || node.label)
    if (!a && b) { out.push({ path: where, label: `${prefix}Operation added`, from: NONE, to: `${b.label} (${inputsText(b)})` }); continue }
    if (a && !b) { out.push({ path: where, label: `${prefix}Operation removed`, from: `${a.label} (${inputsText(a)})`, to: NONE }); continue }
    if (!a || !b) continue
    const label = name(b)
    if (a.method !== b.method) out.push({ path: `${where}.method`, label: `${label} method`, from: MERGE_METHODS[a.method]?.label ?? a.method, to: MERGE_METHODS[b.method]?.label ?? b.method })
    if (a.base !== b.base) out.push({ path: `${where}.base`, label: `${label} base`, from: a.base ?? NONE, to: b.base ?? NONE })
    if (a.inputs.map((input) => input.ref).join() !== b.inputs.map((input) => input.ref).join()) {
      out.push({ path: `${where}.inputs`, label: `${label} inputs`, from: a.inputs.map((input) => input.ref).join(', ') || NONE, to: b.inputs.map((input) => input.ref).join(', ') || NONE })
    }
    for (const input of b.inputs) {
      const previous = a.inputs.find((item) => item.ref === input.ref)
      if (!previous) continue
      if (Math.abs(previous.weight - input.weight) > 1e-4) out.push({ path: `${where}.input.${input.ref}`, label: `${label} · weight of ${input.ref}`, from: num(previous.weight), to: num(input.weight) })
      if (previous.weights || input.weights) {
        const empty: MergeWeights = { default: 1, matrix: {} }
        weightChanges(`${where}.input.${input.ref}.map`, `${label} · ${input.ref} per block`, previous.weights ?? empty, input.weights ?? empty, view, out)
      }
    }
    paramChanges(where, label, a.params, b.params, out)
    weightChanges(where, label, a.weights, b.weights, view, out)
  }
}

function loraChanges(before: MergeLora[], after: MergeLora[], view: ArchitectureView | null, out: RecipeChange[]) {
  for (const lora of after) {
    const previous = before.find((item) => item.source === lora.source)
    const where = `lora.${lora.source}`
    if (!previous) { out.push({ path: where, label: `LoRA ${lora.source}`, from: NONE, to: `strength ${num(lora.strength)}` }); continue }
    if (previous.strength !== lora.strength) out.push({ path: `${where}.strength`, label: `LoRA ${lora.source} strength`, from: num(previous.strength), to: num(lora.strength) })
    if (previous.clipStrength !== lora.clipStrength) out.push({ path: `${where}.clip`, label: `LoRA ${lora.source} text strength`, from: num(previous.clipStrength), to: num(lora.clipStrength) })
    if (JSON.stringify(previous.weights) !== JSON.stringify(lora.weights)) {
      const empty: MergeWeights = { default: 1, matrix: {} }
      weightChanges(`${where}.weights`, `LoRA ${lora.source}`, previous.weights ?? empty, lora.weights ?? empty, view, out)
    }
  }
  for (const lora of before) if (!after.some((item) => item.source === lora.source)) out.push({ path: `lora.${lora.source}`, label: `LoRA ${lora.source}`, from: `strength ${num(lora.strength)}`, to: NONE })
}

/**
 * The differences between recipe `a` and recipe `b`, `a` being the earlier one. A `merge` component and a graph with the same
 * single operation (`n1`) compare as equal. `view` (the model component's) names the bands; without it matrices are compared whole.
 */
export function diffRecipes(a: MergeRecipe, b: MergeRecipe, view: ArchitectureView | null, sources: readonly Pick<MergeSource, 'id' | 'name'>[]): RecipeChange[] {
  const out: RecipeChange[] = []
  if (a.kind !== b.kind) out.push({ path: 'kind', label: 'Kind', from: a.kind, to: b.kind })
  if (a.architecture !== b.architecture) out.push({ path: 'architecture', label: 'Architecture', from: a.architecture, to: b.architecture })

  for (const [key, title] of COMPONENTS) {
    const before = a[key]
    const after = b[key]
    const opsBefore = operationsOf(before)
    const opsAfter = operationsOf(after)
    const prefix = key === 'model' ? '' : `${title} · `
    const useView = key === 'model' ? view : null
    if (!opsBefore.length || !opsAfter.length) {
      const from = describeComponent(before, sources)
      const to = describeComponent(after, sources)
      if (from !== to) out.push({ path: `${key}.mode`, label: `${title}`, from, to })
      continue
    }
    operationChanges(key, opsBefore, opsAfter, useView, prefix, out)
    if (before.mode === 'graph' && after.mode === 'graph' && before.output !== after.output) out.push({ path: `${key}.output`, label: `${title} result`, from: before.output || NONE, to: after.output || NONE })
  }

  loraChanges(a.loras, b.loras, view, out)

  if (a.lora || b.lora) {
    if (!a.lora || !b.lora) out.push({ path: 'lora-merge', label: 'LoRA merge', from: a.lora ? LORA_MERGE_METHODS[a.lora.method].label : NONE, to: b.lora ? LORA_MERGE_METHODS[b.lora.method].label : NONE })
    else {
      if (a.lora.method !== b.lora.method) out.push({ path: 'lora-merge.method', label: 'LoRA merge method', from: LORA_MERGE_METHODS[a.lora.method].label, to: LORA_MERGE_METHODS[b.lora.method].label })
      if (a.lora.rank !== b.lora.rank) out.push({ path: 'lora-merge.rank', label: 'LoRA merge rank', from: a.lora.rank === null ? 'full' : String(a.lora.rank), to: b.lora.rank === null ? 'full' : String(b.lora.rank) })
      if (a.lora.base !== b.lora.base) out.push({ path: 'lora-merge.base', label: 'LoRA merge base', from: a.lora.base ?? NONE, to: b.lora.base ?? NONE })
      paramChanges('lora-merge', 'LoRA merge', a.lora.params, b.lora.params, out)
      weightChanges('lora-merge', 'LoRA merge', a.lora.weights, b.lora.weights, view, out)
    }
  }

  for (const key of ['dtype', 'preview', 'device', 'seed', 'clamp'] as const) {
    if (a.output[key] !== b.output[key]) out.push({ path: `output.${key}`, label: `Output ${key}`, from: String(a.output[key]), to: String(b.output[key]) })
  }
  return out
}
