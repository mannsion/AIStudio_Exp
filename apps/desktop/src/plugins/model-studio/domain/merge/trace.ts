import type { MergeArchitectureId, MergeRegionAttribution, MergeRegionStats, MergeTraceHeader, MergeTraceModule, MergeWeights } from '../../contracts/merge'
import { f16ToF32 } from '../trace'
import { MERGE_ARCHITECTURES, type ArchitectureView } from './architectures'
import { elementsOf, emptyWeights } from './matrix'

/**
 * Activation traces of Merge Exp renders (contracts/merge.ts MergeTraceHeader): which weights work for a picture, and which
 * of them to take into a merge. Pure and browser-safe. A trace records, per traced module (each linear layer of a block and
 * the block itself) and per step bucket, how hard it works on the image tokens (`energy`, `gain`) and, when the tokens could
 * be placed on the picture, a grid × grid map of that work. This file reads those numbers: it maps modules onto the weight
 * matrix's block × element cells, sums them per cell, splits them inside and outside a region (a mask), sets them against
 * another trace (a baseline) and turns what it finds into weights ("take these weights").
 *
 * Raw energies mostly say how the network is built: later blocks carry a larger stream and query/key projections larger
 * outputs, on every picture. So everything ranked here is relative: a cell against the same element's average over the
 * blocks, a cell against the same cell of a baseline trace (the same prompt on another model, or another prompt on this
 * one), and a region against the rest of the picture with every module's map measured against its own average.
 */

// ---- What to trace ------------------------------------------------------------------------------------------------------

/** The spec the tracer node (`AIStudioMergeTrace`) takes: regexes over the diffusion model's module names, the map size and the step buckets. */
export type MergeTraceSpec = { v: 1; modules: string[]; blocks: string[]; grid: number; buckets: number }

/**
 * The trace spec of an architecture: every linear layer inside its repeated main blocks and those blocks themselves. The
 * patterns come from the architecture's block definitions (`^blocks\.{n}\.` becomes the modules `^blocks\.\d+\.` and the block
 * `^blocks\.\d+$`); an architecture with no repeated main blocks (generic) cannot be traced, since there is no block to name.
 */
export function traceSpec(architecture: MergeArchitectureId, options: { grid: number; buckets: number }): MergeTraceSpec {
  const defs = MERGE_ARCHITECTURES[architecture].blocks.filter((def) => def.main)
  if (!defs.length) throw new Error('Tracing needs a known architecture (Krea 2, Qwen-Image 2.1, FLUX.1 or SDXL).')
  const modules = defs.map((def) => def.pattern.replace('{n}', '\\d+'))
  const blocks = modules.map((pattern) => (pattern.endsWith('\\.') ? pattern.slice(0, -2) : pattern) + '$')
  return { v: 1, modules, blocks, grid: Math.max(1, Math.round(options.grid)), buckets: Math.max(1, Math.round(options.buckets)) }
}

// ---- Decoding -----------------------------------------------------------------------------------------------------------

/** A trace's header with every map decoded to f32 (`maps`: module after module that has a map, bucket after bucket, row-major grid × grid). */
export type DecodedTrace = { header: MergeTraceHeader; maps: Float32Array }

/** Decodes the .bin of a trace against its header (a file shorter than the header says throws). */
export function decodeTrace(header: MergeTraceHeader, bin: Uint8Array): DecodedTrace {
  const cell = header.grid * header.grid
  const mapped = header.modules.reduce((most, module) => Math.max(most, module.map + 1), 0)
  const count = mapped * header.buckets * cell
  if (bin.byteLength < count * 2) throw new Error('The trace file is shorter than its header says.')
  const view = new DataView(bin.buffer, bin.byteOffset, bin.byteLength)
  const maps = new Float32Array(count)
  for (let i = 0; i < count; i++) maps[i] = f16ToF32(view.getUint16(i * 2, true))
  return { header, maps }
}

/** The map of the module at position `index` of the header in a step bucket (grid × grid values), or null when it has none. */
export function moduleMap(trace: DecodedTrace, index: number, bucket: number): Float32Array | null {
  const module = trace.header.modules[index]
  if (!module || module.map < 0 || bucket < 0 || bucket >= trace.header.buckets) return null
  const cell = trace.header.grid * trace.header.grid
  const start = (module.map * trace.header.buckets + bucket) * cell
  return trace.maps.subarray(start, start + cell)
}

/**
 * The modules that hold weights of their own: a traced module that contains other traced modules (a block, or a wrapper such as
 * `blocks.3.attn` around `blocks.3.attn.wq`) repeats their work and is left out. Positions in the header.
 */
export function leafModules(header: MergeTraceHeader): number[] {
  const parents = new Set<string>()
  for (const module of header.modules) {
    const parts = module.name.split('.')
    for (let i = 1; i < parts.length; i++) parents.add(parts.slice(0, i).join('.'))
  }
  return header.modules.flatMap((module, index) => module.kind !== 'block' && !parents.has(module.name) ? [index] : [])
}

/**
 * The mean of some modules' maps (positions in the header), each measured against its own average over the picture, for one
 * step bucket or (null) all of them: 1 is "as hard as this module works on average", 2 twice that. A raw sum would be the
 * pattern of the few modules with the largest outputs, which on a DiT is noise; this is where the picked weights work.
 * Null when none of them has a map.
 */
export function relativeMap(trace: DecodedTrace, indices: readonly number[], bucket: number | null): Float32Array | null {
  const { header } = trace
  const size = header.grid * header.grid
  const buckets = bucket === null ? Array.from({ length: header.buckets }, (_, at) => at) : [bucket]
  const out = new Float32Array(size)
  let count = 0
  for (const index of indices) {
    for (const at of buckets) {
      const map = moduleMap(trace, index, at)
      if (!map) continue
      let total = 0
      for (let i = 0; i < size; i++) total += map[i]
      const average = total / size
      if (!(average > 0) || !Number.isFinite(average)) continue
      for (let i = 0; i < size; i++) out[i] += map[i] / average
      count++
    }
  }
  if (!count) return null
  for (let i = 0; i < size; i++) out[i] /= count
  return out
}

// ---- Modules to cells ---------------------------------------------------------------------------------------------------

type Matcher = { block: string; pattern: RegExp; elements: { id: string; pattern: RegExp | null }[]; length: number }
const matchers = new WeakMap<ArchitectureView, Matcher[]>()

/** The view's blocks, the most specific pattern first (as the matrix compiles its rules), each with its elements' patterns. */
function matchersOf(view: ArchitectureView): Matcher[] {
  let found = matchers.get(view)
  if (!found) {
    found = view.blocks
      .map((block, at) => ({ block, at }))
      .sort((a, b) => b.block.pattern.length - a.block.pattern.length || a.at - b.at)
      .map(({ block }) => ({
        block: block.id,
        pattern: new RegExp(block.pattern),
        length: block.pattern.length,
        elements: elementsOf(view, block.id)
          .map((id) => view.elements.find((element) => element.id === id))
          .filter((element): element is ArchitectureView['elements'][number] => Boolean(element))
          .map((element) => ({ id: element.id, pattern: element.pattern === '' ? null : new RegExp(`${block.pattern}.*?${element.pattern}`) })),
      }))
    matchers.set(view, found)
  }
  return found
}

/**
 * The matrix cell a traced module belongs to: its block and the element of that block it falls under (the module `blocks.12.mlp.down`
 * is block `block.12`, element `mlp` on Krea 2). A block module (`kind` 'block') and a module of a block with no elements take
 * element ''. Null when no block of the view contains it.
 */
export function moduleCell(view: ArchitectureView, name: string, kind?: MergeTraceModule['kind']): { block: string; element: string } | null {
  const key = `${name}.weight`
  for (const matcher of matchersOf(view)) {
    if (!matcher.pattern.test(key)) continue
    if (kind === 'block') return { block: matcher.block, element: '' }
    const specific = matcher.elements.find((element) => element.pattern?.test(key))
    if (specific) return { block: matcher.block, element: specific.id }
    const catchAll = matcher.elements.find((element) => element.pattern === null)
    return { block: matcher.block, element: catchAll?.id ?? '' }
  }
  return null
}

/**
 * The modules (positions in the header) whose maps show a selection on the picture: the leaf modules of the whole model, of a
 * block, or of one element of a block; a block with no leaf maps falls back to its own block module.
 */
export function selectionModules(view: ArchitectureView, header: MergeTraceHeader, selection: { block: string | null; element: string | null }): number[] {
  const inSelection = (index: number) => {
    if (!selection.block && !selection.element) return true
    const cell = moduleCell(view, header.modules[index].name, header.modules[index].kind)
    if (!cell || (selection.block && cell.block !== selection.block)) return false
    return !selection.element || cell.element === selection.element
  }
  const leaves = leafModules(header).filter((index) => header.modules[index].map >= 0 && inSelection(index))
  if (leaves.length || selection.element) return leaves
  return header.modules.flatMap((module, index) => module.kind === 'block' && module.map >= 0 && inSelection(index) ? [index] : [])
}

const mean = (values: readonly number[]) => (values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0)
const finite = (value: number | undefined) => (value !== undefined && Number.isFinite(value) ? value : 0)

/** A module's number for a bucket, or its mean over the buckets when `bucket` is null. */
const atBucket = (values: readonly number[], bucket: number | null) => (bucket === null ? mean(values.map(finite)) : finite(values[bucket]))

// ---- Activation per cell ------------------------------------------------------------------------------------------------

/**
 * How hard a group of modules works. `energy` and `gain` are the means over its modules (raw); `relative` is the energy against
 * the same element's mean over the traced blocks (1 = an average block for that element), or, in a contrast, against the same
 * cell of the baseline (2 = twice as hard as the baseline); `relativeGain` the same for gain. `strength` (0..1) is the cell's
 * standing that ranking and "take these weights" read: relative against the largest relative of the trace, or, in a contrast,
 * log2 of the ratio where positive against the largest one.
 */
export type TraceCell = { energy: number; gain: number; modules: number; relative: number; relativeGain: number; strength: number }
export type TraceCells = {
  /** block → element → the leaf modules of that cell */
  cells: Record<string, Record<string, TraceCell>>
  /** block → the block as a whole: its own module when traced (gain = how much it changed the stream), else the mean of its leaves */
  blocks: Record<string, TraceCell>
  /** the largest raw energy and gain over the cells */
  max: { energy: number; gain: number }
  /** traced modules that fit no block of the view (should be none) */
  unmatched: string[]
  /** the render whose trace the numbers are set against (a contrast), or null */
  baseline: string | null
}

type Raw = { energy: number; gain: number; modules: number }

/** Raw means per cell and per block: leaf modules into their cells, a block's own module (or the mean of its leaves) for the block. */
function rawCells(view: ArchitectureView, header: MergeTraceHeader, bucket: number | null) {
  const leaves = new Set(leafModules(header))
  const groups = new Map<string, { block: string; element: string; energy: number[]; gain: number[] }>()
  const blockOwn = new Map<string, { energy: number; gain: number }>()
  const blockLeaves = new Map<string, { energy: number[]; gain: number[] }>()
  const unmatched: string[] = []
  header.modules.forEach((module, index) => {
    const cell = moduleCell(view, module.name, module.kind)
    if (!cell) { unmatched.push(module.name); return }
    const energy = atBucket(module.energy, bucket)
    const gain = atBucket(module.gain, bucket)
    if (module.kind === 'block') { blockOwn.set(cell.block, { energy, gain }); return }
    if (!leaves.has(index)) return
    const all = blockLeaves.get(cell.block) ?? { energy: [], gain: [] }
    all.energy.push(energy)
    all.gain.push(gain)
    blockLeaves.set(cell.block, all)
    if (!cell.element) return
    const key = `${cell.block}\n${cell.element}`
    const group = groups.get(key) ?? { block: cell.block, element: cell.element, energy: [], gain: [] }
    group.energy.push(energy)
    group.gain.push(gain)
    groups.set(key, group)
  })
  const cells: Record<string, Record<string, Raw>> = {}
  for (const group of groups.values()) (cells[group.block] ??= {})[group.element] = { energy: mean(group.energy), gain: mean(group.gain), modules: group.energy.length }
  const blocks: Record<string, Raw> = {}
  for (const block of new Set([...blockOwn.keys(), ...blockLeaves.keys()])) {
    const own = blockOwn.get(block)
    const all = blockLeaves.get(block)
    blocks[block] = { energy: own?.energy ?? mean(all?.energy ?? []), gain: own?.gain ?? mean(all?.gain ?? []), modules: all?.energy.length ?? 0 }
  }
  return { cells, blocks, unmatched }
}

const ratio = (value: number, against: number) => (against > 0 ? value / against : value > 0 ? Infinity : 1)
/** A ratio kept within 1/64..64, so a cell that is silent in one trace does not swamp the rest. */
const bounded = (value: number) => Math.min(64, Math.max(1 / 64, Number.isFinite(value) ? value : 64))

function largestRaw(cells: Record<string, Record<string, Raw>>) {
  const max = { energy: 0, gain: 0 }
  for (const row of Object.values(cells)) for (const cell of Object.values(row)) { max.energy = Math.max(max.energy, cell.energy); max.gain = Math.max(max.gain, cell.gain) }
  return max
}

/**
 * Energy and gain of every block × element cell of the matrix, for one step bucket or (null) the mean over all of them, each
 * measured against the same element's average over the blocks (`relative`), and each block against the average block.
 */
export function traceCells(view: ArchitectureView, header: MergeTraceHeader, bucket: number | null): TraceCells {
  const raw = rawCells(view, header, bucket)
  const byElement = new Map<string, { energy: number[]; gain: number[] }>()
  for (const row of Object.values(raw.cells)) {
    for (const [element, cell] of Object.entries(row)) {
      const all = byElement.get(element) ?? { energy: [], gain: [] }
      all.energy.push(cell.energy)
      all.gain.push(cell.gain)
      byElement.set(element, all)
    }
  }
  const elementMean = new Map([...byElement].map(([element, all]) => [element, { energy: mean(all.energy), gain: mean(all.gain) }]))
  const cells: TraceCells['cells'] = {}
  let top = 0
  for (const [block, row] of Object.entries(raw.cells)) {
    for (const [element, cell] of Object.entries(row)) {
      const average = elementMean.get(element)!
      const relative = bounded(ratio(cell.energy, average.energy))
      top = Math.max(top, relative)
      ;(cells[block] ??= {})[element] = { ...cell, relative, relativeGain: bounded(ratio(cell.gain, average.gain)), strength: 0 }
    }
  }
  for (const row of Object.values(cells)) for (const cell of Object.values(row)) cell.strength = top > 0 ? cell.relative / top : 0
  const blockEnergy = mean(Object.values(raw.blocks).map((block) => block.energy))
  const blockGain = mean(Object.values(raw.blocks).map((block) => block.gain))
  const blocks: TraceCells['blocks'] = {}
  let topBlock = 0
  for (const [block, cell] of Object.entries(raw.blocks)) {
    const relative = bounded(ratio(cell.energy, blockEnergy))
    topBlock = Math.max(topBlock, relative)
    blocks[block] = { ...cell, relative, relativeGain: bounded(ratio(cell.gain, blockGain)), strength: 0 }
  }
  for (const block of Object.values(blocks)) block.strength = topBlock > 0 ? block.relative / topBlock : 0
  return { cells, blocks, max: largestRaw(raw.cells), unmatched: raw.unmatched, baseline: null }
}

/**
 * This trace set against a baseline trace of the same architecture: the same prompt on another model shows where this model
 * works differently on that picture (the weights that make its look), another prompt on the same model what this picture asks
 * of it. `relative` is this cell's energy over the baseline's (bounded to 1/64..64), `strength` log2 of that where positive
 * against the largest such (cells the baseline lacks are left out).
 */
export function traceContrast(view: ArchitectureView, header: MergeTraceHeader, baseline: MergeTraceHeader, bucket: number | null): TraceCells {
  if (header.arch !== baseline.arch) throw new Error('The two traces are of different architectures; compare traces of the same kind of model.')
  if (bucket !== null && bucket >= baseline.buckets) throw new Error(`The baseline trace has step buckets 0 to ${baseline.buckets - 1}.`)
  const mine = rawCells(view, header, bucket)
  const theirs = rawCells(view, baseline, bucket)
  const contrast = (cell: Raw, against: Raw): TraceCell => ({
    ...cell, relative: bounded(ratio(cell.energy, against.energy)), relativeGain: bounded(ratio(cell.gain, against.gain)), strength: 0,
  })
  const cells: TraceCells['cells'] = {}
  let top = 0
  for (const [block, row] of Object.entries(mine.cells)) {
    for (const [element, cell] of Object.entries(row)) {
      const against = theirs.cells[block]?.[element]
      if (!against) continue
      const found = contrast(cell, against)
      top = Math.max(top, Math.log2(found.relative))
      ;(cells[block] ??= {})[element] = found
    }
  }
  for (const row of Object.values(cells)) for (const cell of Object.values(row)) cell.strength = top > 0 ? Math.max(0, Math.log2(cell.relative)) / top : 0
  const blocks: TraceCells['blocks'] = {}
  let topBlock = 0
  for (const [block, cell] of Object.entries(mine.blocks)) {
    const against = theirs.blocks[block]
    if (!against) continue
    const found = contrast(cell, against)
    topBlock = Math.max(topBlock, Math.log2(found.relative))
    blocks[block] = found
  }
  for (const block of Object.values(blocks)) block.strength = topBlock > 0 ? Math.max(0, Math.log2(block.relative)) / topBlock : 0
  return { cells, blocks, max: largestRaw(mine.cells), unmatched: mine.unmatched, baseline: baseline.render }
}

// ---- Regions ------------------------------------------------------------------------------------------------------------

/** A decoded picture (what the server's PNG decoder returns): `channels` 1, 3 or 4 interleaved bytes per pixel. */
export type MaskRaster = { width: number; height: number; channels: number; data: Uint8Array }

/**
 * A mask picture (white = the region) as a grid × grid coverage map, 0..1 per cell (the mean brightness of the pixels the cell
 * covers, the first channel). The trace's maps are pooled from the token grid stretched over the whole picture, so the picture
 * maps onto the grid by stretching too.
 */
export function maskGrid(raster: MaskRaster, grid: number): Float32Array {
  const sums = new Float64Array(grid * grid)
  const counts = new Uint32Array(grid * grid)
  const { width, height, channels, data } = raster
  for (let y = 0; y < height; y++) {
    const row = Math.min(grid - 1, Math.floor((y * grid) / height)) * grid
    for (let x = 0; x < width; x++) {
      const at = row + Math.min(grid - 1, Math.floor((x * grid) / width))
      sums[at] += data[(y * width + x) * channels] / 255
      counts[at]++
    }
  }
  const out = new Float32Array(grid * grid)
  for (let i = 0; i < out.length; i++) out[i] = counts[i] ? sums[i] / counts[i] : 0
  return out
}

const statsOf = (inside: number, outside: number): MergeRegionStats => ({ inside, outside, share: inside + outside > 0 ? inside / (inside + outside) : 0 })

/**
 * How much each block and element works inside a region against outside it. Every module's map is first measured against its
 * own average over the picture (so a projection with large outputs counts no more than a small one); then per module and
 * bucket the map's mean over the cells the mask covers (weighted by coverage) is `inside`, over the rest `outside` (1 = the
 * module's average); a cell or block is the mean of its leaf modules, over the chosen bucket or all of them. `share` is
 * inside / (inside + outside): 0.5 means the region gets no more work than the rest of the picture, near 1 means the work is
 * spent inside it. A block's own module (what it changed in the stream) stands for the block when traced. Modules without a
 * map are skipped; a mask that covers nothing throws.
 */
export function regionAttribution(view: ArchitectureView, trace: DecodedTrace, mask: Float32Array, options: { mask: string; bucket: number | null }): MergeRegionAttribution {
  const { header } = trace
  if (mask.length !== header.grid * header.grid) throw new Error('The mask does not match the trace grid.')
  let covered = 0
  for (const value of mask) covered += value
  if (covered <= 1e-6) throw new Error('The region is empty: nothing in the mask covers the picture.')
  const rest = mask.length - covered
  const buckets = options.bucket === null ? Array.from({ length: header.buckets }, (_, bucket) => bucket) : [options.bucket]
  const own = new Map<string, { inside: number; outside: number }>()
  const linears = new Map<string, { inside: number[]; outside: number[] }>()
  const groups = new Map<string, { block: string; element: string; inside: number[]; outside: number[] }>()
  const leaves = new Set(leafModules(header))
  header.modules.forEach((module, index) => {
    if (module.map < 0 || (module.kind !== 'block' && !leaves.has(index))) return
    const cell = moduleCell(view, module.name, module.kind)
    if (!cell) return
    const inside: number[] = []
    const outside: number[] = []
    for (const bucket of buckets) {
      const map = moduleMap(trace, index, bucket)
      if (!map) continue
      let inSum = 0
      let outSum = 0
      let total = 0
      for (let i = 0; i < map.length; i++) { inSum += map[i] * mask[i]; outSum += map[i] * (1 - mask[i]); total += map[i] }
      const average = total / map.length
      if (!(average > 0)) continue
      inside.push(inSum / covered / average)
      outside.push(rest > 1e-6 ? outSum / rest / average : 0)
    }
    if (!inside.length) return
    const [meanInside, meanOutside] = [mean(inside), mean(outside)]
    if (module.kind === 'block') { own.set(cell.block, { inside: meanInside, outside: meanOutside }); return }
    const all = linears.get(cell.block) ?? { inside: [], outside: [] }
    all.inside.push(meanInside)
    all.outside.push(meanOutside)
    linears.set(cell.block, all)
    if (!cell.element) return
    const key = `${cell.block}\n${cell.element}`
    const group = groups.get(key) ?? { block: cell.block, element: cell.element, inside: [], outside: [] }
    group.inside.push(meanInside)
    group.outside.push(meanOutside)
    groups.set(key, group)
  })
  const cells: MergeRegionAttribution['cells'] = {}
  for (const group of groups.values()) (cells[group.block] ??= {})[group.element] = statsOf(mean(group.inside), mean(group.outside))
  const blocks: MergeRegionAttribution['blocks'] = {}
  for (const block of new Set([...own.keys(), ...linears.keys()])) {
    const one = own.get(block)
    const all = linears.get(block)
    blocks[block] = one ? statsOf(one.inside, one.outside) : statsOf(mean(all!.inside), mean(all!.outside))
  }
  return { render: header.render, mask: options.mask, bucket: options.bucket, blocks, cells }
}

// ---- Take these weights -------------------------------------------------------------------------------------------------

const isAttribution = (source: TraceCells | MergeRegionAttribution): source is MergeRegionAttribution => 'render' in source && 'mask' in source
export type ActivationCell = { block: string; element: string; score: number }

/** How much more a region gets than the rest of the picture, 0 (no more) to 1 (all of it): (inside − outside) / (inside + outside). */
export const regionExcess = (stats: MergeRegionStats) => (stats.inside + stats.outside > 0 ? Math.max(0, stats.inside - stats.outside) / (stats.inside + stats.outside) : 0)

/**
 * The cells of the matrix ranked by how much they matter for what the source shows, highest first (cells the view does not
 * have are left out). For a trace the score is the cell's `strength` (0..1: against the element's average, or in a contrast
 * against the baseline); for a region it is the work the region gets beyond the rest of the picture (`regionExcess`), against
 * the largest such excess (0..1): what this region needs that the rest of the picture does not.
 */
export function rankedCells(view: ArchitectureView, source: TraceCells | MergeRegionAttribution): ActivationCell[] {
  const found: ActivationCell[] = []
  if (isAttribution(source)) {
    let largest = 0
    for (const row of Object.values(source.cells)) for (const stats of Object.values(row)) largest = Math.max(largest, regionExcess(stats))
    for (const [block, row] of Object.entries(source.cells)) {
      for (const [element, stats] of Object.entries(row)) {
        if (!elementsOf(view, block).includes(element)) continue
        found.push({ block, element, score: largest > 0 ? regionExcess(stats) / largest : 0 })
      }
    }
  } else {
    for (const [block, row] of Object.entries(source.cells)) {
      for (const [element, cell] of Object.entries(row)) if (elementsOf(view, block).includes(element)) found.push({ block, element, score: cell.strength })
    }
  }
  return found.sort((a, b) => b.score - a.score || a.block.localeCompare(b.block) || a.element.localeCompare(b.element))
}

/** Which cells to take: the `top` highest, those scoring at least `threshold` of the best (0..1), or both; with neither, half the best. */
export type TakeOptions = {
  top: number | null
  threshold: number | null
  /** α of a taken cell, and of every other cell (`rest`) */
  value: number
  rest: number
  /** taken cells get α between `rest` and `value` in proportion to their score instead of `value` flat */
  soft?: boolean
}

/**
 * "Take these weights": a weight matrix that gives the cells that work for the picture (or the region) one α and every other
 * cell another. Put it on the input the render came from, in a `weighted_sum` against the others, to transplant just those
 * weights; `value` 1 and `rest` 0 is "this model's weights where they matter, nothing elsewhere".
 */
export function weightsFromActivation(view: ArchitectureView, source: TraceCells | MergeRegionAttribution, options: TakeOptions): MergeWeights {
  const ranked = rankedCells(view, source).filter((cell) => cell.score > 0)
  const best = ranked[0]?.score ?? 0
  const threshold = options.top === null && options.threshold === null ? 0.5 : options.threshold
  let chosen = threshold === null ? ranked : ranked.filter((cell) => cell.score >= threshold * best)
  if (options.top !== null) chosen = chosen.slice(0, Math.max(0, Math.floor(options.top)))
  const weights = emptyWeights(view, options.rest)
  for (const cell of chosen) {
    const value = options.soft ? options.rest + (options.value - options.rest) * (best > 0 ? cell.score / best : 1) : options.value
    weights.matrix[cell.block][cell.element] = Math.round(value * 1e4) / 1e4
  }
  return weights
}
