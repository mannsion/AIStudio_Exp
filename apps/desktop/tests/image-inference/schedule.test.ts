import { test } from 'bun:test'
import { sigmasFor } from '../../src/lib/image-inference/schedule.ts'
import type { StepSchedule } from '../../../../../infrastructure/weightroom/packages/core/src/sampling.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function close(a: number, b: number, epsilon = 1e-3) {
  assert(Math.abs(a - b) < epsilon, `Expected ${a} to be close to ${b}`)
}

// The official Qwen-Image-2.1 dynamic shift: mu = 0.5 + (0.9-0.5) * (tokens-256) / (8192-256), tokens = (W/16)*(H/16).
const qwenShift = { kind: 'dynamic' as const, baseShift: 0.5, maxShift: 0.9, baseSeq: 256, maxSeq: 8192, tokenDivisor: 16 }
const qwenSchedule: StepSchedule = { kind: 'flow', shift: qwenShift, terminal: 0.02 }

test('sigmasFor: Qwen-Image-2.1 mu is 0.6935 at 1024x1024 and 1.3129 at 2048x2048', () => {
  // linspace(1, 1/2, 2) = [1, 0.5]; at t=0.5, x = 1/t-1 = 1, so s = em/(em+1) => em = s/(1-s). Read mu back from it.
  const em = (s: number) => s / (1 - s)
  // terminal: null reads the raw shifted value before any stretch.
  const raw: StepSchedule = { kind: 'flow', shift: qwenShift, terminal: null }
  const at1024 = sigmasFor(raw, 2, 1024, 1024)
  const at2048 = sigmasFor(raw, 2, 2048, 2048)
  close(Math.log(em(at1024[1])), 0.6935, 1e-3)
  close(Math.log(em(at2048[1])), 1.3129, 1e-3)
})

test('sigmasFor: terminal stretch makes the last nonzero sigma exactly the terminal value', () => {
  const sigmas = sigmasFor(qwenSchedule, 20, 1024, 1024)
  assert(sigmas.length === 21, 'one sigma per step plus the appended 0')
  assert(sigmas[sigmas.length - 1] === 0, 'the schedule ends with 0')
  close(sigmas[sigmas.length - 2], 0.02, 1e-6)
})

// Viggle turbo's raw step pattern and its high-noise-end add/remove rule (plan facts).
const viggleShift = { kind: 'dynamic' as const, baseShift: 0.5, maxShift: 0.9, baseSeq: 256, maxSeq: 8192, tokenDivisor: 16 }
const viggleKeep = [0.875, 0.75, 0.5, 0.25]
const viggleSchedule = (nodes?: number[]): StepSchedule => ({ kind: 'flow', nodes, keep: viggleKeep, shift: viggleShift, terminal: null })

function unshiftedNodes(schedule: StepSchedule, steps: number): number[] {
  // Read back the pre-shift t pattern by using mu=0 (e^0=1 makes the shift the identity: s = 1/(1+(1/t-1)) = t).
  const identity: StepSchedule = { ...(schedule as Extract<StepSchedule, { kind: 'flow' }>), shift: { kind: 'constant', mu: 0 } }
  const sigmas = sigmasFor(identity, steps, 1024, 1024)
  return sigmas.slice(0, -1)
}

test('sigmasFor: Viggle turbo node patterns for 5, 6 and 7 steps match the hand-computed lists', () => {
  const sixNodes = [1, 0.9375, 0.875, 0.75, 0.5, 0.25]
  close(unshiftedNodes(viggleSchedule(sixNodes), 6).reduce((a, b, i) => a + Math.abs(b - sixNodes[i]), 0), 0, 1e-6)

  const five = unshiftedNodes(viggleSchedule(sixNodes), 5)
  const expectedFive = [1, 0.875, 0.75, 0.5, 0.25]
  five.forEach((value, i) => close(value, expectedFive[i], 1e-6))

  const seven = unshiftedNodes(viggleSchedule(sixNodes), 7)
  const expectedSeven = [1, 0.9583333, 0.9166667, 0.875, 0.75, 0.5, 0.25]
  seven.forEach((value, i) => close(value, expectedSeven[i], 1e-5))
})

test('sigmasFor: a scheduler-kind schedule is not computed here', () => {
  let threw = false
  try { sigmasFor({ kind: 'scheduler', scheduler: 'simple' }, 20, 1024, 1024) } catch { threw = true }
  assert(threw, 'scheduler schedules must be rejected')
})
