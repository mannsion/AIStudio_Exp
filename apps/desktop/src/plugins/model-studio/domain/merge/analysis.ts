import type {
  MergeAnalysisResult, MergeCompareResult, MergeContributionResult, MergeDecomposeResult, MergeOverlay, MergeSource,
} from '../../contracts/merge'
import { componentStrip, normalizeKey, type ArchitectureView } from './architectures'
import { autoLayout, MERGE_NODE_ID, type MergeGraph } from './graph'
import { emptyWeights } from './matrix'

/**
 * Analysis results turned into what the page shows. The engine reports numbers per tensor (`keys`); the page wants them per
 * block, band and block × element cell, the same grid as the weight matrix. Every aggregate is a mean weighted by the tensors'
 * element counts, so a big projection counts for more than a norm vector. Pure: results and the architecture view come in.
 */

const round = (value: number) => Math.round(value * 1e4) / 1e4
const ALPHA_LIMIT = 4

/** The numbers of one cell, block or band of a compare analysis (maps keyed by source letter). */
export type CellStats = { numel: number; rel: Record<string, number>; cos: Record<string, number>; tnorm?: Record<string, number>; conflict?: number }
export type CompareAggregate = { cells: Record<string, Record<string, CellStats>>; blocks: Record<string, CellStats>; bands: Record<string, CellStats> }
export type DecomposeStats = { numel: number; coef: Record<string, number>; r2: number }
export type DecomposeAggregate = { cells: Record<string, Record<string, DecomposeStats>>; blocks: Record<string, DecomposeStats>; bands: Record<string, DecomposeStats> }
export type ContributionStats = { numel: number; rel: Record<string, number>; cos: Record<string, number>; closest: string }
export type ContributionAggregate = { cells: Record<string, Record<string, ContributionStats>>; blocks: Record<string, ContributionStats>; bands: Record<string, ContributionStats> }
export type OverlayMetric = NonNullable<MergeOverlay['metric']>
export type AnalysisSuggestion = { id: string; title: string; detail: string; apply: { preset?: string; band?: string; value?: number } | null }

// ---- key → cell ------------------------------------------------------------------------------------------------------------

type Index = { blocks: { id: string; band: string; test: RegExp; elements: { id: string; test: RegExp | null }[] }[] }
const indexes = new WeakMap<ArchitectureView, Index>()

/** Each block's matcher, most specific pattern first (as the compiled rules are ordered), with the matchers of its elements. */
function indexOf(view: ArchitectureView): Index {
  const known = indexes.get(view)
  if (known) return known
  const order = view.blocks.map((block, at) => ({ block, at })).sort((a, b) => b.block.pattern.length - a.block.pattern.length || a.at - b.at)
  const index: Index = {
    blocks: order.map(({ block }) => ({
      id: block.id, band: block.band, test: new RegExp(block.pattern),
      elements: (view.applicable[block.id] ?? []).map((id) => {
        const element = view.elements.find((item) => item.id === id)
        return { id, test: element && element.pattern !== '' ? new RegExp(`${block.pattern}.*?${element.pattern}`) : null }
      }),
    })),
  }
  indexes.set(view, index)
  return index
}

/**
 * Where a tensor key sits on the matrix: its block, band and element (null when it matches no element of the block, which
 * the compiled rules give the block's baseline). Null when the key belongs to no block.
 */
export function keyCell(view: ArchitectureView, key: string): { block: string; band: string; element: string | null } | null {
  const name = normalizeKey(key, componentStrip(view.architecture, view.component))
  for (const block of indexOf(view).blocks) {
    if (!block.test.test(name)) continue
    const own = block.elements.find((element) => element.test?.test(name))
    const element = own ?? block.elements.find((item) => item.test === null) ?? null
    return { block: block.id, band: block.band, element: element?.id ?? null }
  }
  return null
}

// ---- accumulation ----------------------------------------------------------------------------------------------------------

type Acc = { numel: number; series: Map<string, Map<string, { sum: number; w: number }>> }
const newAcc = (): Acc => ({ numel: 0, series: new Map() })

function add(acc: Acc, name: string, values: Record<string, number> | number | undefined, weight: number) {
  if (values === undefined) return
  let map = acc.series.get(name)
  if (!map) acc.series.set(name, (map = new Map()))
  for (const [source, value] of typeof values === 'number' ? [['', values] as const] : Object.entries(values)) {
    if (!Number.isFinite(value)) continue
    const current = map.get(source) ?? { sum: 0, w: 0 }
    current.sum += value * weight
    current.w += weight
    map.set(source, current)
  }
}

const meansOf = (acc: Acc, name: string): Record<string, number> | undefined => {
  const map = acc.series.get(name)
  if (!map || !map.size) return undefined
  return Object.fromEntries([...map].filter(([, item]) => item.w > 0).map(([source, item]) => [source, round(item.sum / item.w)]))
}
const scalarOf = (acc: Acc, name: string): number | undefined => meansOf(acc, name)?.['']

type Row = { key: string; numel: number; fill: (acc: Acc, weight: number) => void }
type Folded = { cells: Record<string, Record<string, Acc>>; blocks: Record<string, Acc>; bands: Record<string, Acc> }

function fold(rows: readonly Row[], view: ArchitectureView): Folded {
  const out: Folded = { cells: {}, blocks: {}, bands: {} }
  const touch = <T>(record: Record<string, T>, key: string, make: () => T): T => (record[key] ??= make())
  for (const row of rows) {
    const cell = keyCell(view, row.key)
    if (!cell) continue
    const weight = row.numel > 0 ? row.numel : 1
    const targets = [touch(out.blocks, cell.block, newAcc), touch(out.bands, cell.band, newAcc)]
    if (cell.element !== null) targets.push(touch(touch(out.cells, cell.block, () => ({})), cell.element, newAcc))
    for (const acc of targets) { acc.numel += row.numel; row.fill(acc, weight) }
  }
  return out
}

function mapFolded<T>(folded: Folded, make: (acc: Acc) => T): { cells: Record<string, Record<string, T>>; blocks: Record<string, T>; bands: Record<string, T> } {
  const each = (record: Record<string, Acc>) => Object.fromEntries(Object.entries(record).map(([key, acc]) => [key, make(acc)]))
  return {
    cells: Object.fromEntries(Object.entries(folded.cells).map(([block, cells]) => [block, each(cells)])),
    blocks: each(folded.blocks),
    bands: each(folded.bands),
  }
}

// ---- aggregates ------------------------------------------------------------------------------------------------------------

/** A compare result per cell, block and band: relative difference and cosine per member, task-vector size and sign conflicts. */
export function aggregateCompare(result: MergeCompareResult, view: ArchitectureView): CompareAggregate {
  const rows = result.keys.map((item): Row => ({
    key: item.key, numel: item.numel,
    fill: (acc, weight) => { add(acc, 'rel', item.rel, weight); add(acc, 'cos', item.cos, weight); add(acc, 'tnorm', item.tnorm, weight); add(acc, 'conflict', item.conflict, weight) },
  }))
  return mapFolded(fold(rows, view), (acc): CellStats => {
    const tnorm = meansOf(acc, 'tnorm')
    const conflict = scalarOf(acc, 'conflict')
    return { numel: acc.numel, rel: meansOf(acc, 'rel') ?? {}, cos: meansOf(acc, 'cos') ?? {}, ...(tnorm ? { tnorm } : {}), ...(conflict !== undefined ? { conflict } : {}) }
  })
}

/** A decompose result per cell, block and band: each parent's coefficient and how much of the target's change they explain (R²). */
export function aggregateDecompose(result: MergeDecomposeResult, view: ArchitectureView): DecomposeAggregate {
  const rows = result.keys.map((item): Row => ({
    key: item.key, numel: item.numel,
    fill: (acc, weight) => { add(acc, 'coef', item.coef, weight); add(acc, 'r2', item.r2, weight) },
  }))
  return mapFolded(fold(rows, view), (acc): DecomposeStats => ({ numel: acc.numel, coef: meansOf(acc, 'coef') ?? {}, r2: scalarOf(acc, 'r2') ?? 0 }))
}

/** The member a candidate is nearest to: the smallest relative difference, the larger cosine breaking a tie. */
function closestOf(rel: Record<string, number>, cos: Record<string, number>): string {
  const ids = Object.keys(rel).length ? Object.keys(rel) : Object.keys(cos)
  let best = ''
  for (const id of ids) {
    if (!best) { best = id; continue }
    const a = rel[id] ?? Number.POSITIVE_INFINITY
    const b = rel[best] ?? Number.POSITIVE_INFINITY
    if (a < b || (a === b && (cos[id] ?? -1) > (cos[best] ?? -1))) best = id
  }
  return best
}

/** A contribution result per cell, block and band: the candidate against each source, and the source it is closest to. */
export function aggregateContribution(result: MergeContributionResult, view: ArchitectureView): ContributionAggregate {
  const rows = result.keys.map((item): Row => ({
    key: item.key, numel: item.numel,
    fill: (acc, weight) => { add(acc, 'rel', item.rel, weight); add(acc, 'cos', item.cos, weight) },
  }))
  return mapFolded(fold(rows, view), (acc): ContributionStats => {
    const rel = meansOf(acc, 'rel') ?? {}
    const cos = meansOf(acc, 'cos') ?? {}
    return { numel: acc.numel, rel, cos, closest: closestOf(rel, cos) }
  })
}

/**
 * One number per block × element cell for the weight matrix to show under α. Metrics that need a source (`rel`, `cos`, `tnorm`,
 * `coef`) take the one given, or the mean over the sources when `source` is null; `conflict` and `r2` need none. Activation
 * metrics come from traces, not analyses: they give nothing here. Cells without data are left out.
 */
export function overlayValues(result: MergeAnalysisResult, view: ArchitectureView, metric: OverlayMetric, source: string | null): Record<string, Record<string, number>> {
  const pick = (values: Record<string, number> | undefined): number | undefined => {
    if (!values) return undefined
    if (source !== null) return values[source]
    const list = Object.values(values)
    return list.length ? list.reduce((sum, value) => sum + value, 0) / list.length : undefined
  }
  const grid = <T>(cells: Record<string, Record<string, T>>, read: (stats: T) => number | undefined) => {
    const out: Record<string, Record<string, number>> = {}
    for (const [block, items] of Object.entries(cells)) {
      for (const [element, stats] of Object.entries(items)) {
        const value = read(stats)
        if (value !== undefined && Number.isFinite(value)) (out[block] ??= {})[element] = value
      }
    }
    return out
  }
  if (result.kind === 'compare') {
    const cells = aggregateCompare(result, view).cells
    if (metric === 'rel') return grid(cells, (stats) => pick(stats.rel))
    if (metric === 'cos') return grid(cells, (stats) => pick(stats.cos))
    if (metric === 'tnorm') return grid(cells, (stats) => pick(stats.tnorm))
    if (metric === 'conflict') return grid(cells, (stats) => stats.conflict)
  } else if (result.kind === 'decompose') {
    const cells = aggregateDecompose(result, view).cells
    if (metric === 'coef') return grid(cells, (stats) => pick(stats.coef))
    if (metric === 'r2') return grid(cells, (stats) => stats.r2)
  } else {
    const cells = aggregateContribution(result, view).cells
    if (metric === 'rel') return grid(cells, (stats) => pick(stats.rel))
    if (metric === 'cos') return grid(cells, (stats) => pick(stats.cos))
  }
  return {}
}

/**
 * The members' whole-model cosines as a square matrix (the diagonal is 1) in the order of `members`, with the anchor first when
 * the members leave it out; `tcos` the same for the task vectors, null without a base. A pair the engine did not report is NaN.
 */
export function similarityMatrix(result: MergeCompareResult): { members: string[]; cos: number[][]; tcos: number[][] | null } {
  const members = result.members.includes(result.anchor) ? [...result.members] : [result.anchor, ...result.members]
  const pair = (a: string, b: string) => result.pairs[`${a}|${b}`] ?? result.pairs[`${b}|${a}`]
  const build = (read: (item: { cos: number; rel: number; tcos?: number }) => number | undefined) =>
    members.map((a) => members.map((b) => (a === b ? 1 : (() => { const item = pair(a, b); const value = item ? read(item) : undefined; return value === undefined ? Number.NaN : value })())))
  const tcos = result.base !== null && Object.values(result.pairs).some((item) => item.tcos !== undefined) ? build((item) => item.tcos) : null
  return { members, cos: build((item) => item.cos), tcos }
}

// ---- suggestions -----------------------------------------------------------------------------------------------------------

const PRESET_FOR_ROLE: Record<string, string> = { early: 'composition', input: 'composition', late: 'style', output: 'style', text: 'text', time: 'lighting' }
const pct = (value: number) => `${Math.round(value * 100)}%`
const num = (value: number) => String(round(value)).replace(/^(-?)0\./, '$1.')

/**
 * What the numbers say to try, only what they support: where a member differs from the anchor most (with the preset that takes
 * those blocks, when the architecture has one), where sign conflicts peak, how alike the changes from the base are, how much of
 * a merge its parents explain, and which source each band of a candidate follows. Nothing is made up when the data is flat.
 */
export function suggestions(result: MergeAnalysisResult, view: ArchitectureView, sources: readonly Pick<MergeSource, 'id' | 'name'>[]): AnalysisSuggestion[] {
  const named = (id: string) => {
    const found = sources.find((source) => source.id === id)
    return found ? `${id} (${found.name})` : id
  }
  const out: AnalysisSuggestion[] = []

  if (result.kind === 'compare') {
    const agg = aggregateCompare(result, view)
    const bands = view.bands.filter((band) => agg.bands[band.id])
    for (const member of result.members.filter((id) => id !== result.anchor)) {
      const values = bands.map((band) => ({ band, rel: agg.bands[band.id].rel[member] })).filter((item) => item.rel !== undefined && Number.isFinite(item.rel))
      if (values.length >= 2) {
        const high = values.reduce((best, item) => (item.rel > best.rel ? item : best))
        const low = values.reduce((best, item) => (item.rel < best.rel ? item : best))
        if (high.rel >= 1.5 * low.rel && high.rel - low.rel >= 0.02) {
          const preset = PRESET_FOR_ROLE[high.band.role]
          const offered = preset !== undefined && view.presets.some((item) => item.id === preset)
          out.push({
            id: `compare-${member}-${high.band.id}`,
            title: `${member} differs most in ${high.band.label}`,
            detail: `${named(member)} differs from ${named(result.anchor)} most in ${high.band.label} blocks (rel ${num(high.rel)} vs ${num(low.rel)} in ${low.band.label}).${offered ? ` The ${view.presets.find((item) => item.id === preset)!.label} preset takes ${member}'s ${high.band.label.toLowerCase()} blocks and leaves the rest.` : ` Try taking only ${member}'s ${high.band.label.toLowerCase()} blocks.`}`,
            apply: offered ? { preset } : { band: high.band.id, value: 0.5 },
          })
        }
      }
      const whole = result.pairs[`${result.anchor}|${member}`] ?? result.pairs[`${member}|${result.anchor}`]
      if (whole && whole.rel < 0.02) {
        out.push({ id: `close-${member}`, title: `${member} is almost ${result.anchor}`, detail: `${named(member)} is within ${num(whole.rel)} of ${named(result.anchor)} over the whole model, so a merge of the two will change very little.`, apply: null })
      } else if (whole && whole.cos < 0.5) {
        out.push({ id: `far-${member}`, title: `${member} is far from ${result.anchor}`, detail: `${named(member)} and ${named(result.anchor)} point in quite different directions (cosine ${num(whole.cos)}): they may not share a base, and a plain blend can break things.`, apply: null })
      }
    }
    if (result.base !== null) {
      let top: { band: (typeof bands)[number]; conflict: number } | null = null
      for (const band of bands) {
        const conflict = agg.bands[band.id].conflict
        if (conflict !== undefined && (top === null || conflict > top.conflict)) top = { band, conflict }
      }
      if (top) {
        if (top.conflict >= 0.25) {
          out.push({
            id: `conflict-${top.band.id}`, title: `Sign conflicts peak in ${top.band.label}`,
            detail: `In ${top.band.label} blocks the members' changes from ${named(result.base)} disagree in sign on ${pct(top.conflict)} of the weights. A plain sum blurs those; TIES or DARE keep what agrees.`,
            apply: null,
          })
        }
      }
      for (const [pair, item] of Object.entries(result.pairs)) {
        if (item.tcos === undefined) continue
        const [a, b] = pair.split('|')
        if (a === result.base || b === result.base) continue
        if (item.tcos >= 0.6) {
          out.push({ id: `same-${pair}`, title: `${a} and ${b} changed the base alike`, detail: `Their changes from ${named(result.base)} are largely the same (cosine ${num(item.tcos)}): stacking both adds that change twice, so weigh each around half.`, apply: null })
        } else if (item.tcos <= -0.1) {
          out.push({ id: `opposed-${pair}`, title: `${a} and ${b} pull against each other`, detail: `Their changes from ${named(result.base)} point opposite ways (cosine ${num(item.tcos)}): expect them to cancel unless a consensus method settles the signs.`, apply: null })
        } else if (Math.abs(item.tcos) < 0.1) {
          out.push({ id: `apart-${pair}`, title: `${a} and ${b} changed different things`, detail: `Their changes from ${named(result.base)} are nearly unrelated (cosine ${num(item.tcos)}): stacking them as task arithmetic adds both skills with little interference.`, apply: null })
        }
      }
    }
  } else if (result.kind === 'decompose') {
    const overall = result.overall
    const ranked = Object.entries(overall.coef).sort(([, a], [, b]) => b - a)
    const total = ranked.reduce((sum, [, value]) => sum + value, 0)
    out.push({
      id: 'decompose-overall', title: `${result.target} is ${pct(Math.max(0, Math.min(1, overall.r2)))} explained by its parents`,
      detail: `${named(result.target)} ≈ ${named(result.base)} + ${ranked.map(([id, value]) => `${num(value)}·(${id} − ${result.base})`).join(' + ')}; together ${num(total)} of the parents' changes. ${overall.r2 < 0.6 ? 'The rest comes from something else (further training, a LoRA, a different method).' : 'Rebuild it as a recipe to keep editing from there.'}`,
      apply: null,
    })
    const agg = aggregateDecompose(result, view)
    const weak = view.bands.filter((band) => agg.bands[band.id] && agg.bands[band.id].r2 < Math.max(0.2, overall.r2 - 0.3))
    if (weak.length) {
      out.push({ id: 'decompose-weak', title: `Poorly explained in ${weak.map((band) => band.label).join(', ')}`, detail: `In ${weak.map((band) => `${band.label} (${pct(Math.max(0, agg.bands[band.id].r2))})`).join(', ')} the parents explain far less than elsewhere: that is where this model went its own way.`, apply: null })
    }
  } else {
    const agg = aggregateContribution(result, view)
    const bands = view.bands.filter((band) => agg.bands[band.id])
    if (bands.length) {
      out.push({
        id: 'contribution-bands', title: 'Which source each band follows',
        detail: bands.map((band) => { const stats = agg.bands[band.id]; return `${band.label} → ${stats.closest} (rel ${num(stats.rel[stats.closest] ?? 0)})` }).join('; '),
        apply: null,
      })
      const overall = new Map<string, number>()
      for (const band of bands) overall.set(agg.bands[band.id].closest, (overall.get(agg.bands[band.id].closest) ?? 0) + 1)
      const unused = result.members.filter((id) => !overall.has(id))
      if (unused.length) out.push({ id: 'contribution-unused', title: `${unused.join(', ')} ${unused.length === 1 ? 'is' : 'are'} nowhere closest`, detail: `No band of the candidate is nearest to ${unused.map(named).join(', ')}: ${unused.length === 1 ? 'its' : 'their'} weight may be too low to show.`, apply: null })
    }
  }
  return out.slice(0, 8)
}

// ---- rebuilding a merge from its parts ---------------------------------------------------------------------------------------

/**
 * "Rebuild a merge from its parts": a one-operation graph, task arithmetic on the base, each parent an input whose weight map
 * holds its coefficient per block and element (the parents' own overall coefficient where a cell has no data). Merging it
 * approximates the target; editing it goes on from there.
 */
export function decomposeToRecipe(result: MergeDecomposeResult, view: ArchitectureView, sources: readonly MergeSource[]): MergeGraph {
  const agg = aggregateDecompose(result, view)
  const clamp = (value: number | undefined) => (value === undefined || !Number.isFinite(value) ? 0 : round(Math.max(-ALPHA_LIMIT, Math.min(ALPHA_LIMIT, value))))
  const parents = result.parents.filter((id) => id !== result.base)
  const inputs = parents.map((parent) => {
    const weights = emptyWeights(view, clamp(result.overall.coef[parent]))
    for (const block of view.blocks) {
      const blockCoef = agg.blocks[block.id]?.coef[parent]
      for (const element of view.applicable[block.id] ?? []) {
        const value = agg.cells[block.id]?.[element]?.coef[parent] ?? blockCoef
        if (value !== undefined) weights.matrix[block.id][element] = clamp(value)
      }
    }
    return { ref: parent, weight: 1, weights }
  })
  return autoLayout({
    mode: 'graph',
    nodes: [{
      id: MERGE_NODE_ID, label: 'Rebuilt from parts', method: 'task_arithmetic', base: result.base, inputs, params: {},
      weights: emptyWeights(view, 1), position: { x: 0, y: 0 },
    }],
    output: MERGE_NODE_ID,
  }, sources)
}
