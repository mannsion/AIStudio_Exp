import type { FlowShift, StepSchedule } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'

/**
 * Exact step schedules (sigmas) for engines that need a computed noise pattern instead of a named
 * ComfyUI scheduler (Qwen-Image-2.1's own schedule, its turbo LoRA's raw step pattern, …). Pure and
 * deterministic so it can be unit-tested against the model's own math; the result is sent to ComfyUI's
 * `ManualSigmas` node as-is (see infrastructure/configuration/workflows/comfyui/qwen-image-*.json).
 */

/** N points evenly spaced from `from` to `to` inclusive. */
function linspace(from: number, to: number, count: number): number[] {
  if (count === 1) return [from]
  const step = (to - from) / (count - 1)
  return Array.from({ length: count }, (_, i) => from + step * i)
}

/** The base `t` pattern before any shift: the schedule's raw `nodes`, stretched/trimmed by its `keep` tail for `steps`, else a plain linspace(1, 1/steps, steps). */
function baseNodes(schedule: Extract<StepSchedule, { kind: 'flow' }>, steps: number): number[] {
  const { nodes, keep } = schedule
  if (nodes && steps === nodes.length) return [...nodes]
  if (keep && keep.length) {
    const highCount = steps - keep.length
    if (highCount < 0) throw new Error(`Step schedule needs at least ${keep.length} steps.`)
    const high = highCount > 0 ? linspace(1, keep[0], highCount + 1).slice(0, highCount) : []
    return [...high, ...keep]
  }
  return linspace(1, 1 / steps, steps)
}

/** mu for a dynamic (token-count dependent) or constant flow shift. */
function muFor(shift: FlowShift, width: number, height: number): number {
  if (shift.kind === 'constant') return shift.mu
  const tokens = (width / shift.tokenDivisor) * (height / shift.tokenDivisor)
  return shift.baseShift + (shift.maxShift - shift.baseShift) * (tokens - shift.baseSeq) / (shift.maxSeq - shift.baseSeq)
}

/** Exponential time shift: `s = e^mu / (e^mu + (1/t - 1))`, applied to each `t`. */
function applyShift(t: readonly number[], mu: number): number[] {
  const em = Math.exp(mu)
  return t.map((value) => em / (em + (1 / value - 1)))
}

/** Stretches `s` so its last value equals `terminal` (Qwen 2.1 base: 0.02): `z = 1-s`, scaled so `z[last]` becomes `1-terminal`. */
function stretchTerminal(s: readonly number[], terminal: number): number[] {
  const z = s.map((value) => 1 - value)
  const scale = z[z.length - 1] / (1 - terminal)
  return z.map((value) => 1 - value / scale)
}

/**
 * The exact sigmas for a `flow` step schedule at this step count and size: the model's own sigma domain
 * (`t`, already equal to its sigmas) run through its shift and optional terminal stretch, with 0 appended.
 * `scheduler` schedules keep today's named-scheduler path and never reach this function.
 */
export function sigmasFor(schedule: StepSchedule, steps: number, width: number, height: number): number[] {
  if (schedule.kind !== 'flow') throw new Error(`sigmasFor only computes 'flow' schedules; '${schedule.kind}' keeps ComfyUI's own scheduler.`)
  if (steps < 1) throw new Error('Step schedules need at least one step.')
  const t = baseNodes(schedule, steps)
  const mu = muFor(schedule.shift, width, height)
  const shifted = applyShift(t, mu)
  const final = schedule.terminal != null ? stretchTerminal(shifted, schedule.terminal) : shifted
  return [...final, 0]
}
