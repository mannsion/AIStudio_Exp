import { test } from 'bun:test'
import { assert, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import { HttpError } from '../../http/mod.ts'
import { DEFAULT_LIMITS, examplesDigest, inputBudgetChars, isTransientFailure, loadAssistantLimits, pageDigest, runTool } from '../mod.ts'
import { fixturePage, fixtureRecord } from './test-fixtures.ts'

function bigPage() {
  const long = 'Use Euler a, 30 steps, CFG 7. '.repeat(400)
  return fixturePage({
    raw: {
      model: {
        name: 'Big Checkpoint', type: 'Checkpoint', description: `<p>${long}</p>`, tags: ['anime'], baseModels: ['Illustrious'],
        modelVersions: Array.from({ length: 20 }, (_, i) => ({ id: i + 1, name: `v${i + 1}`, baseModel: 'Illustrious', trainedWords: [`trigger${i}`], description: `<p>${long}</p>` })),
      },
      version: { id: 1, name: 'v1', baseModel: 'Illustrious', trainedWords: ['trigger0'], description: 'Sampler: Euler a, steps 30, CFG 7.' },
    },
    gallery: Array.from({ length: 65 }, (_, i) => ({
      url: `https://img/${i}`, width: 832, height: 1216, nsfwLevel: 1, kind: 'image' as const,
      meta: { prompt: `1girl, scene ${i % 40} ${'detail, '.repeat(200)}`, sampler: 'Euler a', steps: 30, cfgScale: 7, comfy: { workflow: 'x'.repeat(50_000) } },
    })),
  })
}

test('pageDigest: stays inside the budget however large the page is, and keeps the facts that matter', () => {
  const out = pageDigest(bigPage(), null, 20_000)
  assert(out.length <= 20_000, `digest is ${out.length} characters`)
  assert(out.includes('Big Checkpoint') && out.includes('Illustrious') && out.includes('trigger0') && out.includes('Euler a, steps 30, CFG 7'))
})

test('examplesDigest: bounded, deduplicated, tallies the settings and leaves embedded workflows out', () => {
  const out = examplesDigest(bigPage(), 8_000)
  assert(out.length <= 8_000 + 200, `digest is ${out.length} characters`)
  assert(out.includes('Euler a') && out.includes('x65'))
  assert(!out.includes('workflow'))
  const dup = fixturePage({ gallery: [1, 2, 3].map(() => ({ url: 'u', nsfwLevel: 1, kind: 'image' as const, meta: { prompt: 'same', steps: 20 } })) })
  assertEquals(examplesDigest(dup, 5_000).split('\n').filter((line) => line.startsWith('{')).length, 1)
})

test('runTool: the reading budget is shared across tools and runs out cleanly', async () => {
  const budget = { total: 12_000, used: 0 }
  const context = { record: fixtureRecord(), page: bigPage(), card: null, fetch: fetch, budget }
  await runTool('read_page', {}, context)
  await runTool('read_examples', {}, context)
  assert(budget.used <= budget.total, `used ${budget.used}`)
  budget.used = budget.total
  assert((await runTool('read_page', {}, context)).startsWith('error: the reading budget'))
})

test('inputBudgetChars: follows the context window, never exceeds inputChars, and leaves room for the answer', () => {
  const small = inputBudgetChars({ ...DEFAULT_LIMITS, contextTokens: 8_192, answerTokens: 2_048, inputChars: 1_000_000 })
  assert(small <= (8_192 - 2_048) * 3, `${small}`)
  assertEquals(inputBudgetChars({ ...DEFAULT_LIMITS, contextTokens: 262_144, inputChars: 50_000 }), 50_000)
  assert(inputBudgetChars({ ...DEFAULT_LIMITS, contextTokens: 262_144, answerTokens: 8_192, inputChars: 10_000_000 }) < 262_144 * 3)
})

test('loadAssistantLimits: defaults, overrides and a refusal of bad values', () => {
  assertEquals(loadAssistantLimits({}), DEFAULT_LIMITS)
  const set = loadAssistantLimits({ contextTokens: 262_144, timeoutSeconds: 900, attempts: 5, backoffSeconds: [1, 2], concurrency: 2 })
  assertEquals([set.contextTokens, set.timeoutMs, set.attempts, set.backoffMs, set.concurrency], [262_144, 900_000, 5, [1_000, 2_000], 2])
  assertThrows(() => loadAssistantLimits({ attempts: 0 }), Error, 'attempts')
  assertThrows(() => loadAssistantLimits({ contextTokens: 4096, answerTokens: 4096 }), Error, 'answerTokens')
  assertThrows(() => loadAssistantLimits({ backoffSeconds: [-1] }), Error, 'backoffSeconds')
})

test('isTransientFailure: timeouts, network errors and 5xx retry; a 400 or a missing profile does not', () => {
  assert(isTransientFailure(new DOMException('The operation was aborted due to timeout', 'TimeoutError')))
  assert(isTransientFailure(new TypeError('fetch failed')))
  assert(isTransientFailure(new HttpError(503, 'http://x/chat/completions', '')))
  assert(isTransientFailure(new HttpError(429, 'http://x/chat/completions', '')))
  assert(!isTransientFailure(new HttpError(400, 'http://x/chat/completions', 'request exceeds the context window')))
  assert(!isTransientFailure(new HttpError(401, 'http://x/chat/completions', '')))
  assert(!isTransientFailure(new Error('something else')))
})
