import type { ComponentEvidence, ComponentRef, Signature } from '../contracts/types'
import { bucketSteps, inside, outside, push, type Trace } from './trace'

/**
 * Attribution: for feature f and component c, `inside` is push per masked token, `outside` push per unmasked token,
 * `specificity = inside / (outside + ε)` and `score = inside × log(1 + specificity)`, summed over the picked step buckets.
 */

export const EPSILON = 1e-6

export type RankedComponent = ComponentEvidence & { ref: ComponentRef; stepsActive: number }
export type Attribution = {
  ranked: RankedComponent[]
  loras: { sha256: string; name: string; inside: number; score: number }[]
  blocks: { block: number | 'global'; inside: number; score: number }[]
  /** the share of all inside push that components below the cut carry */
  unexplained: number
  total: number
}

export function attribute(trace: Trace, feature: number, options: { buckets?: number[]; top: number }): Attribution {
  const { header } = trace
  const buckets = options.buckets ?? header.buckets.map((_, index) => index)
  const all: RankedComponent[] = []
  header.loras.forEach((lora, l) => {
    lora.modules.forEach((module, m) => {
      let stepsActive = 0
      for (const bucket of buckets) {
        const [from, to] = bucketSteps(header, bucket)
        for (let step = from; step < to; step++) if (push(trace, l, m, step) > 0) stepsActive++
      }
      for (let k = 0; k < module.rank; k++) {
        let ins = 0
        let out = 0
        let score = 0
        for (const bucket of buckets) {
          const i = inside(trace, l, m, k, bucket, feature)
          const o = outside(trace, l, m, k, bucket)
          ins += i
          out += o
          score += i * Math.log(1 + i / (o + EPSILON))
        }
        if (ins === 0 && out === 0) continue
        all.push({ ref: { sha256: lora.sha256, block: module.block, module: module.name, k }, inside: ins, outside: out, specificity: ins / (out + EPSILON), score, stepsActive })
      }
    })
  })
  all.sort((a, b) => b.score - a.score)
  const ranked = all.slice(0, options.top)
  const total = all.reduce((sum, item) => sum + item.inside, 0)
  const kept = ranked.reduce((sum, item) => sum + item.inside, 0)
  const byLora = new Map<string, { sha256: string; name: string; inside: number; score: number }>()
  for (const lora of header.loras) byLora.set(lora.sha256, { sha256: lora.sha256, name: lora.name, inside: 0, score: 0 })
  const byBlock = new Map<number | 'global', { block: number | 'global'; inside: number; score: number }>()
  for (const item of all) {
    const lora = byLora.get(item.ref.sha256)!
    lora.inside += item.inside
    lora.score += item.score
    const block = byBlock.get(item.ref.block) ?? { block: item.ref.block, inside: 0, score: 0 }
    block.inside += item.inside
    block.score += item.score
    byBlock.set(item.ref.block, block)
  }
  return {
    ranked,
    loras: [...byLora.values()].sort((a, b) => b.score - a.score),
    blocks: [...byBlock.values()].sort((a, b) => (a.block === 'global' ? 1 : b.block === 'global' ? -1 : a.block - b.block)),
    unexplained: total > 0 ? Math.max(0, (total - kept) / total) : 0,
    total,
  }
}

/** The top components as a signature's components, each at scale 1 with its evidence. */
export function signatureFrom(ranked: readonly RankedComponent[], top: number): Signature['components'] {
  return ranked.slice(0, top).map(({ ref, inside: ins, outside: out, specificity, score }) => ({ ref, scale: 1, evidence: { inside: ins, outside: out, specificity, score } }))
}

export type WholeComponent = { ref: ComponentRef; push: number; share: number }

/**
 * Every component of a trace's LoRAs ranked by its push over the whole image: per component the sum, over the step buckets,
 * of its push outside every mask and inside each feature's mask (a trace of a render with no dissected features has one
 * feature with an empty mask, so everything is outside). `share` is its part of the total push; a component that did not
 * push is left out.
 */
export function rankWhole(trace: Trace): WholeComponent[] {
  const { header } = trace
  const features = trace.inside ? trace.inside.shape[4] : 0
  const all: { ref: ComponentRef; push: number }[] = []
  header.loras.forEach((lora, l) => lora.modules.forEach((module, m) => {
    for (let k = 0; k < module.rank; k++) {
      let sum = 0
      for (let bucket = 0; bucket < header.buckets.length; bucket++) {
        if (trace.outside) sum += outside(trace, l, m, k, bucket)
        for (let feature = 0; feature < features; feature++) sum += inside(trace, l, m, k, bucket, feature)
      }
      if (sum > 0 && Number.isFinite(sum)) all.push({ ref: { sha256: lora.sha256, block: module.block, module: module.name, k }, push: sum })
    }
  }))
  const total = all.reduce((sum, item) => sum + item.push, 0)
  return all.sort((a, b) => b.push - a.push).map((item) => ({ ...item, share: total > 0 ? item.push / total : 0 }))
}

/** The top of a ranking until their shares add up to `coverage` (0…1), at most `max` of them (at least one when any pushed). */
export function pickCoverage(ranked: readonly WholeComponent[], coverage: number, max: number): WholeComponent[] {
  const picked: WholeComponent[] = []
  let covered = 0
  for (const item of ranked) {
    if (picked.length >= max || (picked.length && covered >= coverage - 1e-9)) break
    picked.push(item)
    covered += item.share
  }
  return picked
}
