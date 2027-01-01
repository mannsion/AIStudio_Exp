import type { ComponentRef, Signature } from '../contracts/types'
import { parseComponentKey } from './trace'

/** Trait hunts: how each component's push covaries with a trait score across renders. Deterministic given the seed. */

export type Rng = () => number

/** mulberry32: a small seeded generator in [0, 1). */
export function seededRng(seed: number): Rng {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Ranks from 1, ties sharing their mean rank. */
function ranksOf(values: readonly number[]): number[] {
  const order = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value)
  const ranks = new Array<number>(values.length)
  for (let i = 0; i < order.length;) {
    let j = i
    while (j + 1 < order.length && order[j + 1].value === order[i].value) j++
    const rank = (i + j) / 2 + 1
    for (let at = i; at <= j; at++) ranks[order[at].index] = rank
    i = j + 1
  }
  return ranks
}

function pearson(xs: readonly number[], ys: readonly number[]): number {
  const n = xs.length
  if (n < 2) return 0
  const mx = xs.reduce((s, x) => s + x, 0) / n
  const my = ys.reduce((s, y) => s + y, 0) / n
  let sxy = 0
  let sxx = 0
  let syy = 0
  for (let i = 0; i < n; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my)
    sxx += (xs[i] - mx) ** 2
    syy += (ys[i] - my) ** 2
  }
  return sxx === 0 || syy === 0 ? 0 : sxy / Math.sqrt(sxx * syy)
}

/** Spearman rank correlation; 0 when either side is constant. */
export function spearman(xs: readonly number[], ys: readonly number[]): number {
  return pearson(ranksOf(xs), ranksOf(ys))
}

/** Two-sided permutation p-value of the rank correlation: (hits + 1) / (n + 1). */
export function permutationP(xs: readonly number[], ys: readonly number[], n: number, rng: Rng): number {
  const observed = Math.abs(spearman(xs, ys))
  const shuffled = [...ys]
  let hits = 0
  for (let round = 0; round < n; round++) {
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1))
      ;[shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]
    }
    if (Math.abs(spearman(xs, shuffled)) >= observed - 1e-12) hits++
  }
  return (hits + 1) / (n + 1)
}

/** Cohen's d of the push (xs) between the renders with the top third and the bottom third of scores (ys). */
export function effectSize(xs: readonly number[], ys: readonly number[]): number {
  const n = xs.length
  const third = Math.floor(n / 3)
  if (third < 1) return 0
  const order = ys.map((y, index) => ({ y, index })).sort((a, b) => a.y - b.y)
  const low = order.slice(0, third).map((item) => xs[item.index])
  const high = order.slice(n - third).map((item) => xs[item.index])
  const mean = (list: number[]) => list.reduce((s, x) => s + x, 0) / list.length
  const variance = (list: number[]) => {
    const m = mean(list)
    return list.length > 1 ? list.reduce((s, x) => s + (x - m) ** 2, 0) / (list.length - 1) : 0
  }
  const pooled = Math.sqrt((variance(low) + variance(high)) / 2)
  const diff = mean(high) - mean(low)
  return pooled === 0 ? (diff === 0 ? 0 : Math.sign(diff) * Infinity) : diff / pooled
}

export type HuntSample = { score: number; energies: Map<string, number> }
export type HuntComponent = { ref: ComponentRef; key: string; rho: number; p: number; effect: number }

/** Components whose push tracks the trait: positive (ρ ≥ min) and negative (ρ ≤ −min), strongest first. */
export function huntComponents(samples: readonly HuntSample[], options: { minCorrelation: number; permutations: number; seed: number }): { positive: HuntComponent[]; negative: HuntComponent[] } {
  const rng = seededRng(options.seed)
  const scores = samples.map((sample) => sample.score)
  const keys = [...new Set(samples.flatMap((sample) => [...sample.energies.keys()]))].sort()
  const positive: HuntComponent[] = []
  const negative: HuntComponent[] = []
  for (const key of keys) {
    const xs = samples.map((sample) => sample.energies.get(key) ?? 0)
    const rho = spearman(xs, scores)
    if (Math.abs(rho) < options.minCorrelation) continue
    const item: HuntComponent = { ref: parseComponentKey(key), key, rho, p: permutationP(xs, scores, options.permutations, rng), effect: effectSize(xs, scores) }
    ;(rho > 0 ? positive : negative).push(item)
  }
  positive.sort((a, b) => b.rho - a.rho)
  negative.sort((a, b) => a.rho - b.rho)
  return { positive, negative }
}

/** The signature-versus-none trait difference over paired seeds, with its spread (sample standard deviation). */
export function causalDelta(pairs: readonly { with: number; without: number }[]): NonNullable<Signature['causal']> {
  const diffs = pairs.map((pair) => pair.with - pair.without)
  const n = diffs.length
  if (!n) return { delta: 0, spread: 0, prompts: 0 }
  const delta = diffs.reduce((s, d) => s + d, 0) / n
  const spread = n > 1 ? Math.sqrt(diffs.reduce((s, d) => s + (d - delta) ** 2, 0) / (n - 1)) : 0
  return { delta, spread, prompts: n }
}
