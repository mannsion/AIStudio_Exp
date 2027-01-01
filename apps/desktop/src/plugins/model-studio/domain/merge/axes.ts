import type { LoraMergeMethodId, MergeAxis, MergeAxisKind, MergeMethodId, MergeRecipe, MergeWeights } from '../../contracts/merge'
import type { ArchitectureView } from './architectures'
import { MERGE_PRESETS } from './architectures'
import { operationsOf, updateOperation, type OperationPatch } from './graph'
import { applyPreset, scaleWeights, setBand, setBlock, setDefault, setElement, shortNumber } from './matrix'
import { LORA_MERGE_METHODS, MERGE_METHODS, methodDefaults, methodSpec } from './methods'

/**
 * Axes: what an XY plot or the optimizer can vary on a recipe. `axisChoices` lists everything a recipe offers, `applyAxis` makes
 * the recipe for one value, `planPlot` the recipes of a whole grid. An axis names the graph operation it changes (`node`, null
 * for the single operation of a `merge` recipe and for a LoRA merge) and, in `target`, a band, block, element, parameter or
 * input. Pure: recipes and the architecture view come in.
 */

export type AxisChoice = {
  kind: MergeAxisKind
  node: string | null
  target: string | null
  label: string
  /** the span values are taken from (null for presets and methods, which are picked by name) */
  range: [number, number] | null
  /** the names to pick from, for presets and methods */
  options?: string[]
}
export type PlotCell = { x: number; y: number; label: string; recipe: MergeRecipe }

const round = (value: number) => Math.round(value * 1e4) / 1e4

/** The operation an axis acts on, in one shape for model operations and the LoRA merge. */
export type AxisSubject = Subject
type Subject = {
  /** the id the recipe's operation is addressed by (`updateOperation`), null for the LoRA merge */
  id: string | null
  /** the node an axis names for it (null for a `merge` recipe's single operation and the LoRA merge) */
  node: string | null
  label: string
  method: string
  base: string | null
  inputs: { ref: string; weight: number }[]
  params: Record<string, number | boolean>
  weights: MergeWeights
}

function subjectsOf(recipe: MergeRecipe): Subject[] {
  if (recipe.kind === 'lora') {
    const merge = recipe.lora
    if (!merge) return []
    return [{
      id: null, node: null, label: 'LoRA merge', method: merge.method, base: merge.base,
      inputs: recipe.loras.map((lora) => ({ ref: lora.source, weight: lora.strength })), params: merge.params, weights: merge.weights,
    }]
  }
  const graph = recipe.model.mode === 'graph'
  return operationsOf(recipe.model).map((operation) => ({
    id: operation.id, node: graph ? operation.id : null, label: operation.label, method: operation.method, base: operation.base,
    inputs: operation.inputs.map((input) => ({ ref: input.ref, weight: input.weight })), params: operation.params, weights: operation.weights,
  }))
}

/** The operation an axis acts on (see `AxisSubject`): its node, else a graph's output operation, else the only one. */
export function subjectFor(recipe: MergeRecipe, node: string | null): Subject | null {
  const all = subjectsOf(recipe)
  if (node !== null) return all.find((item) => item.node === node || item.id === node) ?? null
  if (recipe.kind === 'model' && recipe.model.mode === 'graph') {
    const output = recipe.model.output
    return all.find((item) => item.id === output) ?? null
  }
  return all[0] ?? null
}

/** Everything a recipe offers to vary: per operation its strength, default α, bands, parameters, input weights, method and preset, then every block and element. */
export function axisChoices(recipe: MergeRecipe, view: ArchitectureView): AxisChoice[] {
  const subjects = subjectsOf(recipe)
  const out: AxisChoice[] = []
  for (const subject of subjects) {
    const spec = methodSpec(subject.method)
    const alpha: [number, number] = spec ? [spec.alphaRange.min, spec.alphaRange.max] : [0, 1]
    const prefix = subjects.length > 1 ? `${subject.label} (${subject.id}) · ` : ''
    const at = (kind: MergeAxisKind, target: string | null, label: string, range: [number, number] | null, options?: string[]) =>
      out.push({ kind, node: subject.node, target, label: `${prefix}${label}`, range, ...(options ? { options } : {}) })
    at('strength', null, 'Strength (every α)', [0, 2])
    at('default', null, spec?.alphaLabel ?? 'α', alpha)
    for (const band of view.bands) at('band', band.id, `${band.label} blocks`, alpha)
    for (const param of spec?.params ?? []) if (param.kind === 'number') at('param', param.name, param.label, [param.min ?? 0, param.max ?? 1])
    for (const input of subject.inputs) at('input-weight', input.ref, `Weight of ${input.ref}`, [0, 2])
    const methods = recipe.kind === 'lora' ? LORA_MERGE_METHODS : MERGE_METHODS
    const fits = Object.values(methods).filter((method) => subject.inputs.length >= method.inputs.min && subject.inputs.length <= method.inputs.max && (!method.needsBase || subject.base !== null))
    if (fits.length > 1) at('method', null, 'Method', null, fits.map((method) => method.id))
    if (view.presets.length) at('preset', null, 'Preset', null, view.presets.map((preset) => preset.id))
    for (const block of view.blocks) at('block', block.id, block.label, alpha)
    for (const element of view.elements) at('element', element.id, `${element.label} (every block)`, alpha)
  }
  return out
}

/** The recipe with one axis value applied (a recipe the axis does not fit comes back unchanged). Numbers are kept inside the parameter's own range. */
export function applyAxis(recipe: MergeRecipe, axis: Pick<MergeAxis, 'kind' | 'node' | 'target'>, value: number | string, view: ArchitectureView): MergeRecipe {
  const subject = subjectFor(recipe, axis.node)
  if (!subject) return recipe
  const number = typeof value === 'number' ? value : Number(value)
  const write = (patch: OperationPatch): MergeRecipe => {
    if (recipe.kind === 'lora') {
      const lora = recipe.lora
      if (!lora) return recipe
      const method = patch.method as string | undefined as LoraMergeMethodId | undefined
      return {
        ...recipe,
        lora: {
          ...lora, ...(patch.weights ? { weights: patch.weights } : {}), ...(patch.params ? { params: patch.params } : {}),
          ...(method ? { method, params: patch.params ?? methodDefaults(method) } : {}),
        },
      }
    }
    return subject.id === null ? recipe : { ...recipe, model: updateOperation(recipe.model, subject.id, patch) }
  }
  switch (axis.kind) {
    case 'strength':
      return Number.isFinite(number) ? write({ weights: scaleWeights(subject.weights, number) }) : recipe
    case 'default':
      return Number.isFinite(number) ? write({ weights: setDefault(subject.weights, number) }) : recipe
    case 'band':
      return axis.target && Number.isFinite(number) ? write({ weights: setBand(view, subject.weights, axis.target, number) }) : recipe
    case 'block':
      return axis.target && Number.isFinite(number) ? write({ weights: setBlock(view, subject.weights, axis.target, number) }) : recipe
    case 'element':
      return axis.target && Number.isFinite(number) ? write({ weights: setElement(view, subject.weights, axis.target, number) }) : recipe
    case 'param': {
      const param = methodSpec(subject.method)?.params.find((item) => item.name === axis.target)
      if (!param || !Number.isFinite(number)) return recipe
      const clamped = Math.min(param.max ?? Infinity, Math.max(param.min ?? -Infinity, number))
      return write({ params: { ...subject.params, [param.name]: param.kind === 'boolean' ? clamped >= 0.5 : round(clamped) } })
    }
    case 'input-weight': {
      if (!axis.target || !Number.isFinite(number)) return recipe
      if (recipe.kind === 'lora') {
        return { ...recipe, loras: recipe.loras.map((lora) => (lora.source === axis.target ? { ...lora, strength: round(number), clipStrength: round(number) } : lora)) }
      }
      const operation = operationsOf(recipe.model).find((item) => item.id === subject.id)
      if (!operation) return recipe
      return write({ inputs: operation.inputs.map((input) => (input.ref === axis.target ? { ...input, weight: round(number) } : input)) })
    }
    case 'preset': {
      if (!MERGE_PRESETS.some((item) => item.id === String(value))) return recipe
      const amount = subject.weights.default === 0 ? (methodSpec(subject.method)?.alphaDefault ?? 1) : subject.weights.default
      return write({ weights: applyPreset(view, subject.weights, String(value), amount) })
    }
    case 'method': {
      const methods = (recipe.kind === 'lora' ? LORA_MERGE_METHODS : MERGE_METHODS) as Record<string, unknown>
      return String(value) in methods && String(value) !== subject.method ? write({ method: String(value) as MergeMethodId }) : recipe
    }
    default:
      return recipe
  }
}

/** A value as the plot's axis shows it: "×1.5", "α .5", a preset's or method's name, a plain number otherwise. */
export function axisValueLabel(axis: Pick<MergeAxis, 'kind'>, value: number | string): string {
  if (axis.kind === 'preset') return MERGE_PRESETS.find((item) => item.id === String(value))?.label ?? String(value)
  if (axis.kind === 'method') return methodSpec(String(value))?.label ?? String(value)
  if (typeof value === 'string') {
    const parsed = Number(value)
    if (!Number.isFinite(parsed)) return value
    value = parsed
  }
  if (axis.kind === 'strength') return `×${shortNumber(value)}`
  if (axis.kind === 'default') return `α ${shortNumber(value)}`
  return shortNumber(value)
}

/**
 * The recipes of an XY plot, row by row (y outer, x inner): the base recipe with x's value applied, then y's. Without a y axis
 * there is one row. Each cell's label reads "Late blocks .8 · Strength ×1.2". The caller bounds the count (`studio.merge.plotCellsMax`).
 */
export function planPlot(recipe: MergeRecipe, x: MergeAxis, y: MergeAxis | null, view: ArchitectureView): PlotCell[] {
  const cells: PlotCell[] = []
  const rows: (number | string | null)[] = y ? y.values : [null]
  rows.forEach((yValue, row) => {
    x.values.forEach((xValue, column) => {
      let next = applyAxis(recipe, x, xValue, view)
      const parts = [`${x.label} ${axisValueLabel(x, xValue)}`]
      if (y && yValue !== null) { next = applyAxis(next, y, yValue, view); parts.push(`${y.label} ${axisValueLabel(y, yValue)}`) }
      cells.push({ x: column, y: row, label: parts.join(' · '), recipe: next })
    })
  })
  return cells
}
