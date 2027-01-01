import { test } from 'bun:test'
import { causalDelta, effectSize, huntComponents, permutationP, seededRng, spearman } from '../../src/plugins/model-studio/domain/hunt.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('spearman handles monotone, inverse and ties', () => {
  assert(Math.abs(spearman([1, 2, 3, 4], [10, 20, 30, 400]) - 1) < 1e-9)
  assert(Math.abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9)
  assert(spearman([1, 1, 1], [1, 2, 3]) === 0)
})

test('seeded rng is deterministic', () => {
  const a = seededRng(7)
  const b = seededRng(7)
  assert(a() === b() && a() === b())
})

test('permutation p is small for strong and large for random relations', () => {
  const xs = Array.from({ length: 30 }, (_, i) => i)
  assert(permutationP(xs, xs, 200, seededRng(1)) < 0.05)
  assert(permutationP(xs, xs.map((x) => x % 2), 200, seededRng(1)) > 0.05)
  assert(permutationP(xs, xs, 50, seededRng(1)) === permutationP(xs, xs, 50, seededRng(1)))
})

test('effect size separates top and bottom thirds', () => {
  const ys = Array.from({ length: 9 }, (_, i) => i)
  assert(effectSize(ys, ys) > 2 && effectSize(ys, ys.map((y) => -y)) < -2)
  assert(effectSize([1, 2], [1, 2]) === 0)
})

test('hunt finds positive and negative components', () => {
  const rng = seededRng(11)
  const samples = Array.from({ length: 30 }, (_, i) => ({
    score: i,
    energies: new Map([
      ['aa:3.attn.to_q:0', i + rng()],
      ['aa:3.attn.to_q:1', 30 - i + rng()],
      ['aa:global.proj_out:2', rng() * 30],
    ]),
  }))
  const found = huntComponents(samples, { minCorrelation: 0.5, permutations: 100, seed: 5 })
  assert(found.positive.length === 1 && found.positive[0].ref.k === 0 && found.positive[0].ref.block === 3)
  assert(found.negative.length === 1 && found.negative[0].ref.k === 1)
  assert(found.positive[0].p < 0.05 && found.positive[0].effect > 1)
})

test('causalDelta averages paired differences', () => {
  const result = causalDelta([{ with: 8, without: 5 }, { with: 7, without: 5 }, { with: 9, without: 5 }])
  assert(result.delta === 3 && result.prompts === 3 && Math.abs(result.spread - 1) < 1e-9)
  assert(causalDelta([]).prompts === 0)
})
