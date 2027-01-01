import { test } from 'bun:test'
import { nextExploreTrial } from '../../src/plugins/model-studio/domain/explore.ts'
import type { ExploreTrial } from '../../src/plugins/model-studio/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const policy = { budget: 24, finalists: 2, strengths: [0.5, 0.8, 1.1] }

/** Plays a whole explore, scoring a rack by its sum of strengths of 'good'. */
function play(budget: number) {
  const trials: ExploreTrial[] = []
  for (;;) {
    const next = nextExploreTrial({ trials, budget }, ['good', 'bad'], policy)
    if (!next) break
    next.score = next.rack.reduce((sum, item) => sum + (item.sha256 === 'good' ? item.strength : -item.strength), 0)
    trials.push(next)
  }
  return trials
}

test('explore tries no LoRAs, each alone, then sweeps, without repeats', () => {
  const trials = play(24)
  assert(trials[0].rack.length === 0)
  assert(trials[1].rack[0].sha256 === 'good' && trials[1].rack[0].strength === 0.5 && trials[2].rack[0].sha256 === 'bad')
  assert(new Set(trials.map((trial) => trial.key)).size === trials.length)
  assert(trials.some((trial) => trial.rack.length === 1 && trial.rack[0].strength === 1.1))
})

test('explore stops at the budget and when nothing is left', () => {
  assert(play(4).length === 4)
  assert(play(1000).length <= policy.budget)
  assert(nextExploreTrial({ trials: [], budget: 0 }, ['a'], policy) === null)
})
