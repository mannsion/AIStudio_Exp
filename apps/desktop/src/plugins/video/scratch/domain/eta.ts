import type { H3Task } from '~/lib/video/types'
import type { ScratchTake } from '../contracts/types'

/** What a take is about to be, for matching it with finished ones. */
export type TakePlan = { mode: string; task: H3Task; width: number; height: number; frames: number; steps?: number | null }

/** How long a finished take ran, in seconds, or null when it has no usable timings. */
function ranSeconds(take: ScratchTake): number | null {
  const { startedAt, finishedAt } = take.timings
  return take.state === 'ready' && startedAt !== null && finishedAt !== null && finishedAt > startedAt ? (finishedAt - startedAt) / 1000 : null
}

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2
}

/**
 * How long a take of this plan should run, in seconds, from this session's finished takes with the same mode, task, size and
 * frames; null when none ran. With takes at two or more different step counts the time is a line (seconds per step × steps
 * plus a fixed overhead for loading and decoding); otherwise it is the typical time, scaled by the steps when the plan names
 * them.
 */
export function estimateTake(takes: readonly ScratchTake[], plan: TakePlan): number | null {
  const samples: { steps: number; seconds: number }[] = []
  for (const take of takes) {
    const seconds = ranSeconds(take)
    if (seconds === null || take.tuning.mode !== plan.mode || take.clip.task !== plan.task || take.clip.width !== plan.width || take.clip.height !== plan.height || take.frames !== plan.frames) continue
    const steps = take.recipe?.steps
    if (!steps) continue
    samples.push({ steps, seconds })
  }
  if (!samples.length) return null
  const wanted = plan.steps ?? null
  const distinct = new Set(samples.map((sample) => sample.steps))
  if (wanted && distinct.size >= 2) {
    // least squares over the samples: seconds = perStep × steps + overhead, the overhead never negative
    const n = samples.length
    const meanX = samples.reduce((sum, sample) => sum + sample.steps, 0) / n
    const meanY = samples.reduce((sum, sample) => sum + sample.seconds, 0) / n
    const varX = samples.reduce((sum, sample) => sum + (sample.steps - meanX) ** 2, 0)
    const perStep = Math.max(0, samples.reduce((sum, sample) => sum + (sample.steps - meanX) * (sample.seconds - meanY), 0) / varX)
    const overhead = Math.max(0, meanY - perStep * meanX)
    return Math.round(perStep * wanted + overhead)
  }
  if (wanted) return Math.round(median(samples.map((sample) => sample.seconds * wanted / sample.steps)))
  return Math.round(median(samples.map((sample) => sample.seconds)))
}
