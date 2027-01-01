import type { MergeOptimization, MergeOptimizeDimension, MergeRecipe } from '../../contracts/merge'
import type { ArchitectureView } from './architectures'
import { applyAxis, subjectFor } from './axes'
import { blockAverage, cellValue, elementsOf } from './matrix'
import { methodSpec } from './methods'

/**
 * The auto-merge optimizer's pure half: which recipes to try next. The loop that merges, renders and judges them is the
 * server's. The search is an evolution strategy on the dimensions the user opened up (bands, blocks, elements, parameters,
 * input weights): round 0 tries the starting point and its neighbors, every later round draws a population around the weighted
 * mean of the best few trials with a step that shrinks each round. Everything is seeded, so the same run proposes the same
 * recipes, and no point is tried twice (within 0.01 on every dimension).
 */

export type MergeTrial = MergeOptimization['trials'][number]
type Run = Pick<MergeOptimization, 'dimensions' | 'population' | 'budget' | 'seed' | 'trials'>

/** The first step as a share of each dimension's span, and how much each round multiplies it by. */
const STEP = 0.2
const SHRINK = 0.7
/** Two points closer than this on every dimension count as the same point. */
const SAME = 0.01
const ATTEMPTS = 40

const round3 = (value: number) => Math.round(value * 1e3) / 1e3

/** A small seeded random generator (mulberry32): the same seed always gives the same sequence in [0, 1). */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const clampTo = (dimension: MergeOptimizeDimension, value: number) => round3(Math.min(dimension.max, Math.max(dimension.min, value)))

/** Where the recipe stands on each dimension now (an α mean for a band, block or element; the value for a parameter or input weight), kept inside its range. */
export function startValues(recipe: MergeRecipe, dimensions: readonly MergeOptimizeDimension[], view: ArchitectureView): number[] {
  return dimensions.map((dimension) => {
    const subject = subjectFor(recipe, dimension.node)
    let value = (dimension.min + dimension.max) / 2
    if (subject) {
      const weights = subject.weights
      if (dimension.kind === 'band') {
        const blocks = view.bands.find((band) => band.id === dimension.target)?.blocks ?? []
        if (blocks.length) value = blocks.reduce((sum, block) => sum + blockAverage(view, weights, block), 0) / blocks.length
      } else if (dimension.kind === 'block') {
        value = blockAverage(view, weights, dimension.target)
      } else if (dimension.kind === 'element') {
        const cells = view.blocks.filter((block) => elementsOf(view, block.id).includes(dimension.target)).map((block) => cellValue(weights, block.id, dimension.target))
        if (cells.length) value = cells.reduce((sum, item) => sum + item, 0) / cells.length
      } else if (dimension.kind === 'param') {
        const param = methodSpec(subject.method)?.params.find((item) => item.name === dimension.target)
        const current = subject.params[dimension.target] ?? param?.default
        if (typeof current === 'number') value = current
      } else if (dimension.kind === 'input-weight') {
        value = subject.inputs.find((input) => input.ref === dimension.target)?.weight ?? value
      }
    }
    return clampTo(dimension, value)
  })
}

/** The recipe with every dimension set to its value. */
export function applyDimensions(recipe: MergeRecipe, dimensions: readonly MergeOptimizeDimension[], values: readonly number[], view: ArchitectureView): MergeRecipe {
  let next = recipe
  dimensions.forEach((dimension, at) => {
    if (values[at] === undefined) return
    next = applyAxis(next, { kind: dimension.kind, node: dimension.node, target: dimension.target }, values[at], view)
  })
  return next
}

/** How many rounds the budget makes at the run's population. */
export function rounds(opt: Pick<MergeOptimization, 'budget' | 'population'>): number {
  return opt.population < 1 ? 0 : Math.ceil(Math.max(0, opt.budget) / opt.population)
}

/** The best trial that finished and has a score (the earlier one on a tie), or null. */
export function bestTrial(trials: readonly MergeTrial[]): MergeTrial | null {
  let best: MergeTrial | null = null
  for (const trial of trials) {
    if (trial.status !== 'done' || trial.score === null || !Number.isFinite(trial.score)) continue
    if (best === null || trial.score > (best.score as number)) best = trial
  }
  return best
}

/**
 * The points to try in `round` (each one value per dimension, in the order of `opt.dimensions`). Round 0: `start` itself, then
 * neighbors of it. Later rounds: draws around the weighted mean of the best μ = ⌈population / 2⌉ scored trials, a step of 20 %
 * of each span shrinking 30 % per round. Values are clamped to min/max and rounded to 3 decimals; a point already tried, or
 * already proposed, is not proposed again. The count is the population, or what the budget has left. The same run state gives
 * the same points.
 */
export function proposeTrials(opt: Run, round: number, start: number[]): number[][] {
  const dimensions = opt.dimensions
  if (!dimensions.length) return []
  const spent = opt.trials.filter((trial) => trial.round < round).length
  const wanted = Math.min(Math.max(0, opt.population), Math.max(0, opt.budget - spent))
  if (wanted === 0) return []

  const random = mulberry32((opt.seed >>> 0) ^ Math.imul(round + 1, 0x9e3779b1))
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
  const seen: number[][] = opt.trials.map((trial) => trial.values)
  const fresh = (point: number[]) => seen.every((other) => point.some((value, at) => Math.abs(value - (other[at] ?? Number.NaN)) > SAME || other[at] === undefined))

  let center = dimensions.map((dimension, at) => clampTo(dimension, start[at] ?? (dimension.min + dimension.max) / 2))
  const parents = opt.trials.filter((trial) => trial.status === 'done' && trial.score !== null && Number.isFinite(trial.score) && trial.values.length === dimensions.length)
    .sort((a, b) => (b.score as number) - (a.score as number)).slice(0, Math.max(1, Math.ceil(opt.population / 2)))
  if (round > 0 && parents.length) {
    const weights = parents.map((_, at) => Math.log(parents.length + 0.5) - Math.log(at + 1))
    const total = weights.reduce((sum, weight) => sum + weight, 0) || 1
    center = dimensions.map((dimension, index) => clampTo(dimension, parents.reduce((sum, parent, at) => sum + (weights[at] / total) * parent.values[index], 0)))
  }
  const sigma = STEP * SHRINK ** round

  const out: number[][] = []
  const accept = (point: number[]) => { out.push(point); seen.push(point) }
  if (round === 0 && fresh(center)) accept(center)
  while (out.length < wanted) {
    let found: number[] | null = null
    for (let attempt = 0; attempt < ATTEMPTS && !found; attempt++) {
      const widen = 1 + attempt * 0.15
      const point = dimensions.map((dimension, at) => clampTo(dimension, center[at] + normal() * sigma * widen * (dimension.max - dimension.min)))
      if (fresh(point)) found = point
    }
    for (let attempt = 0; attempt < ATTEMPTS && !found; attempt++) {
      const point = dimensions.map((dimension) => clampTo(dimension, dimension.min + random() * (dimension.max - dimension.min)))
      if (fresh(point)) found = point
    }
    if (!found) break
    accept(found)
  }
  return out
}
