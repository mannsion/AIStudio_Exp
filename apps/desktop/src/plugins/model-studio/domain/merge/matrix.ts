import type { MergeWeights } from '../../contracts/merge'
import { presetFraction, type ArchitectureView, type PresetCell } from './architectures'

/**
 * The weight matrix: α per block × element of one component (`MergeWeights`), edited as a whole, by band, block, element or
 * cell, filled by presets and curves, summed up in words for agents, and compiled into the ordered `[regex, α]` rules the
 * merge node matches keys against (first match wins; no match takes the default).
 */

const round = (value: number) => Math.round(value * 1e4) / 1e4
const EPSILON = 0.0005

/** A number as short as it reads: 0.5 → ".5", 1 → "1", -0.25 → "-.25" (4 decimals at most). */
export const shortNumber = (value: number): string => String(round(value)).replace(/^(-?)0\./, '$1.')

/** Whether a custom rule's pattern is a regular expression (the merge node matches it with `re.match`). */
export function validPattern(pattern: string): boolean {
  try { new RegExp(pattern); return pattern.length > 0 } catch { return false }
}

export const cloneWeights = (weights: MergeWeights): MergeWeights => ({
  default: weights.default,
  matrix: Object.fromEntries(Object.entries(weights.matrix).map(([block, cells]) => [block, { ...cells }])),
  ...(weights.rules ? { rules: weights.rules.map(([pattern, alpha]): [string, number] => [pattern, alpha]) } : {}),
})

/** The default moved to `value`, and every cell that held the old default moved with it. */
export function setDefault(weights: MergeWeights, value: number): MergeWeights {
  const next = cloneWeights(weights)
  for (const cells of Object.values(next.matrix)) for (const element of Object.keys(cells)) if (cells[element] === weights.default) cells[element] = round(value)
  next.default = round(value)
  return next
}

/** The element ids that apply to a block (a block of an unknown id has none). */
export const elementsOf = (view: ArchitectureView, block: string): string[] => view.applicable[block] ?? []

/** α of one cell; a cell the matrix does not hold takes the default. */
export const cellValue = (weights: MergeWeights, block: string, element: string): number => weights.matrix[block]?.[element] ?? weights.default

/** Every applicable cell set to `value`. */
export function emptyWeights(view: ArchitectureView, value: number): MergeWeights {
  const matrix: MergeWeights['matrix'] = {}
  for (const block of view.blocks) matrix[block.id] = Object.fromEntries(elementsOf(view, block.id).map((element) => [element, round(value)]))
  return { default: round(value), matrix }
}

export function setCell(view: ArchitectureView, weights: MergeWeights, block: string, element: string, value: number): MergeWeights {
  if (!elementsOf(view, block).includes(element)) return weights
  const next = cloneWeights(weights)
  next.matrix[block] = { ...(next.matrix[block] ?? {}), [element]: round(value) }
  return next
}

export function setBlock(view: ArchitectureView, weights: MergeWeights, block: string, value: number): MergeWeights {
  const next = cloneWeights(weights)
  next.matrix[block] = Object.fromEntries(elementsOf(view, block).map((element) => [element, round(value)]))
  return next
}

export function setBand(view: ArchitectureView, weights: MergeWeights, band: string, value: number): MergeWeights {
  const blocks = view.bands.find((item) => item.id === band)?.blocks ?? []
  const next = cloneWeights(weights)
  for (const block of blocks) next.matrix[block] = Object.fromEntries(elementsOf(view, block).map((element) => [element, round(value)]))
  return next
}

/** One element (a row) in every block it applies to. */
export function setElement(view: ArchitectureView, weights: MergeWeights, element: string, value: number): MergeWeights {
  const next = cloneWeights(weights)
  for (const block of view.blocks) {
    if (!elementsOf(view, block.id).includes(element)) continue
    next.matrix[block.id] = { ...(next.matrix[block.id] ?? {}), [element]: round(value) }
  }
  return next
}

/** Every α (and the default, and the custom rules' α) times `factor`. */
export function scaleWeights(weights: MergeWeights, factor: number): MergeWeights {
  return {
    default: round(weights.default * factor),
    matrix: Object.fromEntries(Object.entries(weights.matrix).map(([block, cells]) => [block, Object.fromEntries(Object.entries(cells).map(([element, value]) => [element, round(value * factor)]))])),
    ...(weights.rules ? { rules: weights.rules.map(([pattern, alpha]): [string, number] => [pattern, round(alpha * factor)]) } : {}),
  }
}

/** Every cell filled by a preset (`value` is the full α; cells the preset leaves out become 0). The default is kept. */
export function applyPreset(view: ArchitectureView, weights: MergeWeights, presetId: string, value = 1): MergeWeights {
  const next = cloneWeights(weights)
  const elementRole = new Map(view.elements.map((element) => [element.id, element.role]))
  for (const block of view.blocks) {
    const cells: Record<string, number> = {}
    for (const element of elementsOf(view, block.id)) {
      const cell: PresetCell = { role: block.role, element: elementRole.get(element) ?? 'other', kind: block.kind, position: block.position, main: block.main, band: block.band }
      const fraction = presetFraction(presetId, cell)
      if (fraction === null) return weights
      cells[element] = round(fraction * value)
    }
    next.matrix[block.id] = cells
  }
  return next
}

export type CurveShape = 'linear' | 'smooth' | 'bell' | 'step'

/**
 * A gradient from `from` to `to` over the blocks of a band (else over the repeated blocks, in order), on every cell of those
 * blocks. `bell` runs from `from` at both ends up to `to` in the middle.
 */
export function curve(view: ArchitectureView, weights: MergeWeights, options: { band?: string; from: number; to: number; shape: CurveShape }): MergeWeights {
  const { band, from, to, shape } = options
  const ids = band
    ? view.bands.find((item) => item.id === band)?.blocks ?? []
    : (view.blocks.some((block) => block.main) ? view.blocks.filter((block) => block.main) : view.blocks).map((block) => block.id)
  const next = cloneWeights(weights)
  ids.forEach((id, at) => {
    const t = ids.length === 1 ? 0 : at / (ids.length - 1)
    const f = shape === 'linear' ? t : shape === 'smooth' ? t * t * (3 - 2 * t) : shape === 'bell' ? Math.sin(Math.PI * t) : t < 0.5 ? 0 : 1
    const value = round(from + (to - from) * f)
    next.matrix[id] = Object.fromEntries(elementsOf(view, id).map((element) => [element, value]))
  })
  return next
}

/** The mean α of a block's cells. */
export function blockAverage(view: ArchitectureView, weights: MergeWeights, block: string): number {
  const cells = elementsOf(view, block)
  return cells.length ? cells.reduce((sum, element) => sum + cellValue(weights, block, element), 0) / cells.length : weights.default
}

/** The mean α of each band (for a sparkline). */
export function bandAverages(view: ArchitectureView, weights: MergeWeights): { band: string; label: string; value: number }[] {
  return view.bands.map((band) => ({
    band: band.id, label: band.label,
    value: round(band.blocks.reduce((sum, block) => sum + blockAverage(view, weights, block), 0) / Math.max(1, band.blocks.length)),
  }))
}

const show = (value: number) => String(round(value))

/** A compact summary per band, in plain words, for an agent (or a tooltip). */
export function weightsText(view: ArchitectureView, weights: MergeWeights): string {
  const lines = [`default ${show(weights.default)} (keys outside every block)`]
  if (weights.rules?.length) lines.push(`${weights.rules.length} custom rule${weights.rules.length === 1 ? '' : 's'} first: ${weights.rules.map(([pattern, alpha]) => `${pattern} = ${show(alpha)}`).join('; ')}`)
  for (const band of view.bands) {
    const cells: number[] = []
    const perElement = new Map<string, number[]>()
    for (const block of band.blocks) {
      for (const element of elementsOf(view, block)) {
        const value = cellValue(weights, block, element)
        cells.push(value)
        perElement.set(element, [...(perElement.get(element) ?? []), value])
      }
    }
    if (!cells.length) continue
    const low = Math.min(...cells)
    const high = Math.max(...cells)
    const first = band.blocks[0]
    const last = band.blocks[band.blocks.length - 1]
    const where = band.blocks.length === 1 ? first : `${first} … ${last}`
    if (high - low < EPSILON) { lines.push(`${band.label} (${where}): ${show(low)}`); continue }
    const mean = cells.reduce((sum, value) => sum + value, 0) / cells.length
    let line = `${band.label} (${where}): avg ${show(mean)}, ${show(low)} to ${show(high)}`
    const means = [...perElement].map(([element, values]) => [element, values.reduce((sum, value) => sum + value, 0) / values.length] as const)
    const spread = Math.max(...means.map(([, value]) => value)) - Math.min(...means.map(([, value]) => value))
    if (means.length > 1 && spread > 0.05) line += `; ${means.map(([element, value]) => `${element} ${show(value)}`).join(', ')}`
    lines.push(line)
  }
  return lines.join('\n')
}

/**
 * The ordered rules for the merge node. Per block (the most specific pattern first, so a region never swallows the keys of
 * a block inside it): every element whose α differs from the block's baseline gets `^<block>.*?<element>`, then the block
 * itself takes the baseline, which is the catch-all element's value when it has one, else the most common cell. A block whose
 * cells are all equal is just `^<block>`. The user's own rules (`weights.rules`, patterns that are not valid are left out) come
 * before all of these, so they win; the same goes for a per-input multiplier map.
 */
export function compileRules(view: ArchitectureView, weights: MergeWeights): [string, number][] {
  const rules: [string, number][] = (weights.rules ?? [])
    .filter(([pattern, alpha]) => Number.isFinite(alpha) && validPattern(pattern))
    .map(([pattern, alpha]): [string, number] => [pattern, round(alpha)])
  const order = view.blocks.map((block, at) => ({ block, at })).sort((a, b) => b.block.pattern.length - a.block.pattern.length || a.at - b.at)
  for (const { block } of order) {
    const elements = elementsOf(view, block.id)
      .map((id) => view.elements.find((element) => element.id === id))
      .filter((element): element is ArchitectureView['elements'][number] => Boolean(element))
    const values = elements.map((element) => round(cellValue(weights, block.id, element.id)))
    if (!values.length) { rules.push([block.pattern, round(weights.default)]); continue }
    if (values.every((value) => value === values[0])) { rules.push([block.pattern, values[0]]); continue }
    const catchAll = elements.findIndex((element) => element.pattern === '')
    let baseline: number
    if (catchAll >= 0) baseline = values[catchAll]
    else {
      const counts = new Map<number, number>()
      for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1)
      baseline = values[0]
      let best = 0
      for (const [value, count] of counts) if (count > best) { best = count; baseline = value }
    }
    elements.forEach((element, at) => {
      if (element.pattern !== '' && values[at] !== baseline) rules.push([`${block.pattern}.*?${element.pattern}`, values[at]])
    })
    rules.push([block.pattern, baseline])
  }
  return rules
}

/** α of a key under compiled rules, as the merge node reads them (`re.match`, first match wins, else the default). */
export function alphaForKey(rules: readonly (readonly [string, number])[], fallback: number, key: string): number {
  for (const [pattern, value] of rules) if (new RegExp(pattern).test(key)) return value
  return fallback
}
