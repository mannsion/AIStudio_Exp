import { flattenLoras, type LoraStep } from '~/lib/image-inference/loras'
import { nextTrial, treeKey, type SearchTrial } from '~/lib/image-inference/lora-search'
import type { ExploreTrial, ForgeTask } from '../contracts/types'

/**
 * The forge's explore planner: the scratchpad's one shared trial logic (src/lib/image-inference/lora-search.ts) over the
 * pool's sha256s. A group of the shared search becomes two rack entries whose strengths split the group's.
 */

export type ExplorePolicy = { budget: number; finalists: number; strengths: number[] }
type Explore = Extract<ForgeTask, { kind: 'explore' }>

/** The next rack to try, or null when nothing is left or the budget is spent. */
export function nextExploreTrial(task: Pick<Explore, 'trials' | 'budget'>, pool: readonly string[], policy: ExplorePolicy): ExploreTrial | null {
  if (task.trials.length >= Math.min(task.budget, policy.budget)) return null
  const trials: SearchTrial[] = task.trials.map((trial) => ({
    key: trial.key, label: trial.key, images: trial.renders, scores: trial.score === null ? [] : [trial.score], mean: trial.score,
    loras: trial.rack.map((item): LoraStep => ({ kind: 'base', name: item.sha256, strength: item.strength })),
  }))
  const [first, ...sweep] = policy.strengths
  const tree = nextTrial({ candidates: [...pool], trials }, {
    candidates: pool.length, seeds: 1, strength: first ?? 0.8, sweep: sweep.length ? sweep : [first ?? 0.8], finalists: policy.finalists,
    pairStrength: 0.8, shares: [0.5, 0.7, 0.3],
  })
  if (!tree) return null
  return { key: treeKey(tree), rack: flattenLoras(tree).map((item) => ({ sha256: item.name, strength: item.strength })), renders: [], score: null }
}

/** The explored racks best first (scored ones only). */
export function exploreLeaders(trials: readonly ExploreTrial[], size = 3): ExploreTrial[] {
  return trials.filter((trial) => trial.score !== null).sort((a, b) => b.score! - a.score!).slice(0, size)
}

export type ExplorePhase = 'solo' | 'strengths' | 'pairs' | 'climb'

/** Which part of the search a trial belongs to, from its shape: no LoRAs or one at the first strength, one at another, two, or more/off the sweep. */
export function phaseOf(trial: Pick<ExploreTrial, 'rack'>, strengths: readonly number[]): ExplorePhase {
  if (!trial.rack.length) return 'solo'
  if (trial.rack.length === 1) {
    const at = trial.rack[0].strength
    if (at === strengths[0]) return 'solo'
    return strengths.includes(at) ? 'strengths' : 'climb'
  }
  return trial.rack.length === 2 ? 'pairs' : 'climb'
}

type Best = NonNullable<Explore['best']>

/** The best render so far after a trial: the trial's top render when it beats (strictly) the kept one, else the kept one. */
export function keepBest(best: Best | null | undefined, candidate: Best | null): { best: Best | null; isNew: boolean } {
  if (candidate && (!best || candidate.score > best.score)) return { best: candidate, isNew: true }
  return { best: best ?? null, isNew: false }
}

/** Whether the user's request asks to stop the work ("stop after ten", "that's enough"), not negated where it is said
 * ("don't stop"). A mining run is ended early only when they do. */
const STOP_WORDS = /\b(stop|halt|cancel|abort|enough|end (?:it|the (?:search|run|mining)))\b/gi
const NOT_BEFORE = /\b(?:don'?t|do not|never|no|without)\W+(?:\w+\W+)?$/i
export function asksToStop(text: string): boolean {
  for (const match of text.matchAll(STOP_WORDS)) if (!NOT_BEFORE.test(text.slice(Math.max(0, match.index - 24), match.index))) return true
  return false
}
