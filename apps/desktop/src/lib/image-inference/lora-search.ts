import type { AppPolicies } from '~/lib/policies/schema'
import { loraNames, type LoraStep } from './loras'

/**
 * The pure trial logic of a LoRA search, shared by Image Scratchpad's `try_loras` and Model Studio's explore: which
 * combination to try next, the ranking and the leaderboard. Behavior lives here once; callers keep their own storage.
 */

type Search = AppPolicies['images']['loraSearch']

/** A tried combination (the scratchpad's LoraTrial, structurally). */
export type SearchTrial = { key: string; label: string; loras: LoraStep[]; images: string[]; scores: number[]; mean: number | null; inert?: boolean; skipped?: string }
type LoraTask = { candidates: string[]; trials: SearchTrial[] }

const round2 = (value: number) => Math.round(value * 100) / 100
const strengthOf = (value: number) => Math.min(2, Math.max(0.1, round2(value)))

/** A combination's identity: its steps with strengths to two places, a group's members in name order. */
export function treeKey(tree: readonly LoraStep[]): string {
  return JSON.stringify(tree.map((step) => step.kind === 'base'
    ? ['base', step.name, step.strength === null ? null : round2(step.strength)]
    : ['group', step.strength === null ? null : round2(step.strength), [...step.members].sort((a, b) => a.name.localeCompare(b.name)).map((member) => [member.name, round2(member.share)])]))
}

/** The scored combinations, best mean first; those that did nothing or were passed over are left out. */
export function ranked(trials: readonly SearchTrial[]): SearchTrial[] {
  return trials.filter((trial) => trial.mean !== null && !trial.inert && !trial.skipped).sort((a, b) => b.mean! - a.mean!)
}

/** The best strength of every LoRA tried alone, by its mean there. */
function singlesOf(trials: readonly SearchTrial[]): Map<string, { strength: number; mean: number }> {
  const singles = new Map<string, { strength: number; mean: number }>()
  for (const trial of ranked(trials)) {
    const [step] = trial.loras
    if (trial.loras.length !== 1 || step.kind !== 'base') continue
    const known = singles.get(step.name)
    if (!known || trial.mean! > known.mean) singles.set(step.name, { strength: step.strength ?? 1, mean: trial.mean! })
  }
  return singles
}

/** Around a leading combination: each step a little stronger and weaker, a pair's other shares, and the next best LoRA added on top. */
function variants(tree: readonly LoraStep[], finalists: readonly string[], singles: ReadonlyMap<string, { strength: number }>, search: Search): LoraStep[][] {
  if (!tree.length) return []
  const out: LoraStep[][] = []
  tree.forEach((current, index) => {
    for (const factor of [1.15, 0.85]) out.push(tree.map((step, at) => at === index ? { ...step, strength: strengthOf((step.strength ?? search.strength) * factor) } : step))
    if (current.kind === 'group' && current.members.length === 2) {
      for (const share of search.shares) out.push(tree.map((step, at) => at === index && step.kind === 'group'
        ? { ...step, members: [{ name: step.members[0].name, share: round2(share) }, { name: step.members[1].name, share: round2(1 - share) }] }
        : step))
    }
  })
  const used = new Set(loraNames(tree))
  const added = finalists.find((name) => !used.has(name))
  if (added) out.push([...tree, { kind: 'base', name: added, strength: strengthOf((singles.get(added)?.strength ?? search.strength) * 0.6) }])
  return out
}

/**
 * The next combination to try, or null when nothing is left: no LoRAs first, each candidate alone at the first strength,
 * the best `finalists` alone at the sweep's other strengths, merged pairs of them at the first share (their strength
 * `pairStrength` times their members' best), then refinements around the best `finalists` combinations (a hill climb: a
 * variant that does worse ends its branch). A LoRA that did nothing or was passed over is never tried again.
 */
export function nextTrial(task: Pick<LoraTask, 'candidates' | 'trials'>, search: Search): LoraStep[] | null {
  const tried = new Set(task.trials.map((trial) => trial.key))
  const fresh = (tree: LoraStep[]) => !tried.has(treeKey(tree))
  if (fresh([])) return []
  const out = new Set(task.trials.filter((trial) => trial.inert || trial.skipped).flatMap((trial) => loraNames(trial.loras)))
  const base = (name: string, strength: number): LoraStep[] => [{ kind: 'base', name, strength: strengthOf(strength) }]
  for (const name of task.candidates) if (!out.has(name) && fresh(base(name, search.strength))) return base(name, search.strength)
  const singles = singlesOf(task.trials)
  const finalists = [...singles.entries()].filter(([name]) => !out.has(name)).sort((a, b) => b[1].mean - a[1].mean).slice(0, search.finalists).map(([name]) => name)
  for (const name of finalists) for (const strength of search.sweep) if (fresh(base(name, strength))) return base(name, strength)
  for (let i = 0; i < finalists.length; i++) {
    for (let j = i + 1; j < finalists.length; j++) {
      const [a, b] = [finalists[i], finalists[j]]
      const strength = strengthOf(search.pairStrength * Math.max(singles.get(a)!.strength, singles.get(b)!.strength))
      const pair: LoraStep[] = [{ kind: 'group', strength, members: [{ name: a, share: round2(search.shares[0]) }, { name: b, share: round2(1 - search.shares[0]) }] }]
      if (fresh(pair)) return pair
    }
  }
  // a hill climb around the leaders: only the best `finalists` combinations are refined, so a worse variant ends its branch
  for (const leader of ranked(task.trials).slice(0, search.finalists)) {
    for (const tree of variants(leader.loras, finalists, singles, search)) if (!loraNames(tree).some((name) => out.has(name)) && fresh(tree)) return tree
  }
  return null
}

/** The leaderboard as the agent and the user read it: the best combinations, and those left out with why. */
export function leaderboard(task: Pick<LoraTask, 'trials'>, size = 8): string[] {
  const lines = ranked(task.trials).slice(0, size).map((trial, index) => `${index + 1}. ${trial.label}: ${trial.mean}/10 (${trial.scores.join(', ')})`)
  const out = task.trials.filter((trial) => trial.inert || trial.skipped).map((trial) => `${trial.label}: ${trial.inert ? 'does nothing on this engine (its pictures are exactly the ones without it)' : trial.skipped}`)
  return out.length ? [...lines, `Left out: ${out.join('; ')}`] : lines
}

