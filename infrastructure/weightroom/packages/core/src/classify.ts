/**
 * Classification: turns a bag of claims into one answer per attribute
 * (docs/compatibility.md §4). Per attribute, the highest-weighted claim wins — except for
 * `family`, where claims that agree through lineage (one claimed value is an ancestor or
 * descendant of another) are not a conflict: the more specific family wins regardless of which
 * claim carried more weight (a tensor signature can only tell "this is SDXL"; Civitai's
 * `baseModel` or the library path can tell "this is Illustrious"). Claimed family values that are
 * *not* lineage-consistent are a real conflict, recorded as a readable string, and the
 * classification's confidence drops.
 */

import type { Claim, Classification, Format, Kind, LoraVariant, Precision } from './types.ts'
import { familyOverrideClaim, getFamily, isWithin } from './families.ts'

type ByValue = Map<string, { weight: number; froms: string[] }>

function groupByValue(claims: Claim[]): ByValue {
  const byValue: ByValue = new Map()
  for (const c of claims) {
    const cur = byValue.get(c.value)
    if (!cur) byValue.set(c.value, { weight: c.weight, froms: [c.from] })
    else {
      cur.froms.push(c.from)
      if (c.weight > cur.weight) cur.weight = c.weight
    }
  }
  return byValue
}

function topValue(byValue: ByValue): string | null {
  let winner: string | null = null
  let winnerWeight = -Infinity
  for (const [v, info] of byValue) {
    if (info.weight > winnerWeight) {
      winner = v
      winnerWeight = info.weight
    }
  }
  return winner
}

/** Resolve an attribute with no lineage concept (kind, format, variant): highest weight wins. */
function resolveFlat(
  claims: Claim[],
  attrLabel: string,
): { value: string | null; weight: number; agreeing: number; conflicts: string[] } {
  if (claims.length === 0) return { value: null, weight: 0, agreeing: 0, conflicts: [] }
  const byValue = groupByValue(claims)
  const winner = topValue(byValue)!
  const winnerInfo = byValue.get(winner)!
  const conflicts: string[] = []
  for (const [v, info] of byValue) {
    if (v === winner) continue
    conflicts.push(`${info.froms[0]} says ${attrLabel} is ${v}; ${winnerInfo.froms[0]} says ${winner}`)
  }
  return { value: winner, weight: winnerInfo.weight, agreeing: winnerInfo.froms.length, conflicts }
}

/** Resolve `family`: lineage-consistent claims pick the more specific value; real divergence is a conflict. */
function resolveFamily(claims: Claim[]): { value: string | null; weight: number; agreeing: number; conflicts: string[] } {
  if (claims.length === 0) return { value: null, weight: 0, agreeing: 0, conflicts: [] }
  const byValue = groupByValue(claims)
  const values = [...byValue.keys()]

  if (values.length === 1) {
    const only = values[0]
    return { value: only, weight: byValue.get(only)!.weight, agreeing: byValue.get(only)!.froms.length, conflicts: [] }
  }

  const conflicts: string[] = []
  let consistent = true
  for (let i = 0; i < values.length; i++) {
    for (let j = i + 1; j < values.length; j++) {
      const a = values[i], b = values[j]
      if (!isWithin(a, b) && !isWithin(b, a)) {
        consistent = false
        conflicts.push(
          `${byValue.get(a)!.froms[0]} says family is ${a}; ${byValue.get(b)!.froms[0]} says family is ${b}`,
        )
      }
    }
  }

  if (consistent) {
    // the value within every other value in the set is the most specific (deepest) one
    const winner = values.reduce((best, v) => (isWithin(v, best) ? v : best), values[0])
    const info = byValue.get(winner)!
    return { value: winner, weight: info.weight, agreeing: info.froms.length, conflicts: [] }
  }

  // real conflict: still need one answer — the highest-weighted claimed value, refined to the most specific claimed
  // descendant of it (a card's unrelated family loses on weight but must not keep a header's family from its own,
  // more specific path or source claim: Qwen3 → Qwen3-VL → Qwen3-VL 32B)
  const top = topValue(byValue)!
  const winner = values.reduce((best, v) => (isWithin(v, top) && isWithin(v, best) ? v : best), top)
  const info = byValue.get(top)!
  return { value: winner, weight: info.weight, agreeing: info.froms.length, conflicts }
}

export function classify(
  inputClaims: Claim[],
  options?: {
    overrides?: { kind?: Kind; family?: string; variant?: LoraVariant }
    precision?: Precision | null
    format?: Format
    /** the source model the artifact came from (`civitai:<modelId>`): a curated family for it (families.ts MODEL_FAMILY_OVERRIDES) joins the claims */
    source?: string
  },
): Classification {
  const overrides = options?.overrides ?? {}
  // a stored record already carries its curated claim (the claims it returned), so a re-classification adds it once
  const curated = options?.source ? familyOverrideClaim(options.source) : null
  const claims = curated && !inputClaims.some((claim) => claim.from === curated.from) ? [...inputClaims, curated] : inputClaims
  const conflicts: string[] = []
  const confidences: number[] = []

  // --- kind ---
  let kind: Kind
  let kindConfidence: number
  if (overrides.kind) {
    kind = overrides.kind
    kindConfidence = 1
  } else {
    const resolved = resolveFlat(claims.filter((c) => c.attr === 'kind'), 'kind')
    conflicts.push(...resolved.conflicts)
    if (resolved.value) {
      kind = resolved.value as Kind
      kindConfidence = Math.min(1, resolved.weight + Math.min(0.1, (resolved.agreeing - 1) * 0.03))
    } else {
      kind = 'other'
      kindConfidence = 0
    }
  }
  confidences.push(kindConfidence)

  // --- family ---
  let family: string | null
  let familyConfidence: number
  if (overrides.family) {
    family = overrides.family
    familyConfidence = 1
  } else {
    const resolved = resolveFamily(claims.filter((c) => c.attr === 'family'))
    conflicts.push(...resolved.conflicts)
    family = resolved.value
    familyConfidence = family == null ? 0 : Math.min(1, resolved.weight + Math.min(0.1, (resolved.agreeing - 1) * 0.03))
  }
  if (family != null) confidences.push(familyConfidence)

  // --- format ---
  let format: Format
  let formatConfidence: number
  if (options?.format) {
    format = options.format
    formatConfidence = 1
  } else {
    const resolved = resolveFlat(claims.filter((c) => c.attr === 'format'), 'format')
    conflicts.push(...resolved.conflicts)
    if (resolved.value) {
      format = resolved.value as Format
      formatConfidence = Math.min(1, resolved.weight + Math.min(0.1, (resolved.agreeing - 1) * 0.03))
    } else {
      format = 'other'
      formatConfidence = 0.2 // defaulted, not claimed — low but not zero (most files are safetensors/gguf by extension anyway)
    }
  }
  confidences.push(formatConfidence)

  // --- variant (only meaningful for lora) ---
  let variant: LoraVariant | undefined
  if (kind === 'lora') {
    if (overrides.variant) {
      variant = overrides.variant
    } else {
      const resolved = resolveFlat(claims.filter((c) => c.attr === 'variant'), 'variant')
      conflicts.push(...resolved.conflicts)
      variant = (resolved.value as LoraVariant | null) ?? 'unknown'
    }
  }

  const modality = family ? getFamily(family)?.modality : undefined

  const conflictPenalty = Math.min(0.6, conflicts.length * 0.15)
  const base = confidences.reduce((a, b) => a + b, 0) / confidences.length
  const confidence = Math.max(0.05, Math.min(1, base - conflictPenalty))

  return {
    kind,
    ...(variant ? { variant } : {}),
    family,
    format,
    ...(modality ? { modality } : {}),
    precision: options?.precision ?? null,
    confidence,
    claims,
    conflicts,
  }
}
