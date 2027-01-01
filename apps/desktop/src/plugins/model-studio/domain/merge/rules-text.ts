import type { MergeWeights } from '../../contracts/merge'
import { normalizeKey, type ArchitectureView } from './architectures'
import { bandAverages, emptyWeights, setBand, setBlock, shortNumber, validPattern } from './matrix'

/**
 * Weights as text: the custom regex rules (`pattern = α`, one per line, `#` comments), the band string ("Input .5, Time .5,
 * Late .8"), and strings other tools write (SuperMerger's block weights). Pure parsing and printing; nothing here touches a recipe.
 */

const ALPHA_LIMIT = 4
const round = (value: number) => Math.round(value * 1e4) / 1e4

export type RuleProblem = { line: number; problem: string }
export type ParsedRules = { rules: [string, number][]; problems: RuleProblem[] }

/** Rules as text, one `pattern = α` per line. */
export const rulesToText = (rules: readonly (readonly [string, number])[]): string => rules.map(([pattern, alpha]) => `${pattern} = ${round(alpha)}`).join('\n')

const RULE_LINE = /^(.*\S)\s*=\s*(-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(?:#.*)?$/i

/**
 * Rules from text. A line is `pattern = α` (the last `=` splits it, so a pattern may hold `(?=…)`); blank lines and lines
 * starting with `#` are skipped, and a ` # note` after the number is ignored. A line that is not a rule, whose pattern is not a
 * valid regular expression or whose α is out of reach is reported (1-based line) and left out; the rest are kept in order.
 */
export function parseRulesText(text: string): ParsedRules {
  const rules: [string, number][] = []
  const problems: RuleProblem[] = []
  text.split(/\r?\n/).forEach((raw, at) => {
    const line = raw.trim()
    if (!line || line.startsWith('#')) return
    const found = RULE_LINE.exec(line)
    if (!found) { problems.push({ line: at + 1, problem: 'Write a rule as "pattern = number", for example "^blocks\\.1[0-9]\\. = 0.8".' }); return }
    const pattern = found[1].trim()
    const alpha = Number(found[2])
    if (!validPattern(pattern)) { problems.push({ line: at + 1, problem: `"${pattern}" is not a valid regular expression.` }); return }
    if (!Number.isFinite(alpha) || Math.abs(alpha) > ALPHA_LIMIT) { problems.push({ line: at + 1, problem: `${found[2]} is beyond ±${ALPHA_LIMIT}, which no merge needs.` }); return }
    rules.push([pattern, round(alpha)])
  })
  return { rules, problems }
}

/**
 * How the rules meet a model's tensors, as the merge node would see them (`re.match` on the key without its prefix, first match
 * wins): per rule the number of keys it decides (`counts`) and the number it also matches but an earlier rule decided
 * (`shadowed`), and the keys no rule matches (`unmatched`: they take the matrix, then the default).
 */
export function matchCounts(rules: readonly (readonly [string, number])[], names: readonly string[], strip: readonly string[]): { counts: number[]; shadowed: number[]; unmatched: number; total: number } {
  const tests = rules.map(([pattern]) => { try { return new RegExp(`^(?:${pattern})`) } catch { return null } })
  const counts = rules.map(() => 0)
  const shadowed = rules.map(() => 0)
  let unmatched = 0
  for (const name of names) {
    const key = normalizeKey(name, strip)
    let decided = false
    tests.forEach((test, at) => {
      if (!test || !test.test(key)) return
      if (decided) shadowed[at]++
      else { counts[at]++; decided = true }
    })
    if (!decided) unmatched++
  }
  return { counts, shadowed, unmatched, total: names.length }
}

// ---- bands -----------------------------------------------------------------------------------------------------------------

/** The mean α of each band as one line: "Input .5, Time .5, Text .2, Early .3, Middle .5, Late .8, Output 1". */
export function bandsString(view: ArchitectureView, weights: MergeWeights): string {
  return bandAverages(view, weights).map((item) => `${item.label} ${shortNumber(item.value)}`).join(', ')
}

/**
 * Band values from text: entries separated by commas, semicolons or lines, each a band's label or id and a number
 * ("Late .8", "late: 0.8", "Late=.8"). A band the architecture does not have, or an entry that is not a number, is reported.
 */
export function parseBandsString(view: ArchitectureView, text: string): { bands: Record<string, number>; problems: string[] } {
  const bands: Record<string, number> = {}
  const problems: string[] = []
  for (const raw of text.split(/[,;\n]+/)) {
    const entry = raw.trim()
    if (!entry) continue
    const found = /^(.*?)\s*[:=]?\s*(-?(?:\d+\.?\d*|\.\d+))$/.exec(entry)
    if (!found || !found[1]) { problems.push(`"${entry}" is not a band and a number, like "Late .8".`); continue }
    const name = found[1].trim().toLowerCase()
    const band = view.bands.find((item) => item.label.toLowerCase() === name || item.id.toLowerCase() === name)
    if (!band) { problems.push(`This architecture has no band called "${found[1].trim()}" (it has ${view.bands.map((item) => item.label).join(', ')}).`); continue }
    const value = Number(found[2])
    if (Math.abs(value) > ALPHA_LIMIT) { problems.push(`${band.label}: ${found[2]} is beyond ±${ALPHA_LIMIT}.`); continue }
    bands[band.id] = round(value)
  }
  return { bands, problems }
}

/** Every cell of each band set to the band's value. */
export function applyBands(view: ArchitectureView, weights: MergeWeights, bands: Record<string, number>): MergeWeights {
  let next = weights
  for (const [band, value] of Object.entries(bands)) next = setBand(view, next, band, value)
  return next
}

// ---- other tools' strings ----------------------------------------------------------------------------------------------------

export type ImportedWeights = { weights: MergeWeights; problems: string[]; format: 'mbw-sdxl' | 'mbw-sd1' | 'blocks' | 'bands' | null }

/** SuperMerger's block-weight slots: BASE, IN00…, M00, OUT00… (SDXL: 9 in and 9 out blocks, 20 values; SD 1.x: 12 and 12, 26 values). */
function mbwSlots(count: 20 | 26): { name: string; probe: string | null }[] {
  const ends = count === 20 ? 9 : 12
  const pad = (n: number) => String(n).padStart(2, '0')
  return [
    { name: 'BASE', probe: null },
    ...Array.from({ length: ends }, (_, n) => ({ name: `IN${pad(n)}`, probe: `input_blocks.${n}.0.weight` })),
    { name: 'M00', probe: 'middle_block.0.weight' },
    ...Array.from({ length: ends }, (_, n) => ({ name: `OUT${pad(n)}`, probe: `output_blocks.${n}.0.weight` })),
  ]
}

/**
 * Weights from a string another tool wrote. A SuperMerger block-weight string (20 numbers for SDXL: BASE, IN00–IN08, M00,
 * OUT00–OUT08; 26 for SD 1.x: BASE, IN00–IN11, M00, OUT00–OUT11) is laid onto the blocks that hold those layers, BASE going to
 * the default and to every block outside them (time embedding, output layers). Otherwise a plain list with one number per block
 * (in the architecture's block order) or per band, or a band string ("Input .5, Late .8"). Separators: commas, spaces, lines,
 * semicolons; brackets are ignored. What cannot be placed is reported in `problems`.
 */
export function importMBW(view: ArchitectureView, text: string): ImportedWeights {
  const cleaned = text.replace(/[[\]()]/g, ' ').trim()
  const nothing = (problem: string): ImportedWeights => ({ weights: emptyWeights(view, 0.5), problems: [problem], format: null })
  if (!cleaned) return nothing('Nothing to import: paste a list of numbers or a band string.')

  if (/[a-df-z]|[a-z]{2}/i.test(cleaned)) {
    const parsed = parseBandsString(view, cleaned)
    if (!Object.keys(parsed.bands).length) return { weights: emptyWeights(view, 0.5), problems: parsed.problems.length ? parsed.problems : ['No band values found.'], format: null }
    const values = Object.values(parsed.bands)
    return { weights: applyBands(view, emptyWeights(view, round(values.reduce((sum, value) => sum + value, 0) / values.length)), parsed.bands), problems: parsed.problems, format: 'bands' }
  }

  const tokens = cleaned.split(/[\s,;]+/).filter(Boolean)
  const values = tokens.map(Number)
  const bad = tokens.filter((_, at) => !Number.isFinite(values[at]))
  if (bad.length) return nothing(`"${bad[0]}" is not a number.`)
  const problems: string[] = []
  if (values.some((value) => Math.abs(value) > ALPHA_LIMIT)) problems.push(`Some values are beyond ±${ALPHA_LIMIT}; they were limited to it.`)
  const limited = values.map((value) => round(Math.max(-ALPHA_LIMIT, Math.min(ALPHA_LIMIT, value))))

  if (limited.length === 20 || limited.length === 26) {
    const slots = mbwSlots(limited.length as 20 | 26)
    const order = view.blocks.map((block, at) => ({ block, at })).sort((a, b) => b.block.pattern.length - a.block.pattern.length || a.at - b.at)
    let weights = emptyWeights(view, limited[0])
    const placed = new Set<string>()
    const missed: string[] = []
    slots.forEach((slot, at) => {
      if (slot.probe === null) return
      const target = order.find(({ block }) => new RegExp(block.pattern).test(slot.probe!))
      if (!target) { missed.push(slot.name); return }
      weights = setBlock(view, weights, target.block.id, limited[at])
      placed.add(slot.name)
    })
    if (placed.size > 0) {
      if (missed.length) problems.push(`${missed.length} of the ${slots.length - 1} block values had no block to go to here (${missed.slice(0, 4).join(', ')}${missed.length > 4 ? '…' : ''}).`)
      return { weights, problems, format: limited.length === 20 ? 'mbw-sdxl' : 'mbw-sd1' }
    }
    if (limited.length !== view.blocks.length) {
      return { weights: emptyWeights(view, limited[0]), problems: [...problems, 'This looks like a SuperMerger block-weight string, but this architecture has no input, middle and output blocks to put it on.'], format: null }
    }
  }
  if (limited.length === view.blocks.length) {
    let weights = emptyWeights(view, round(limited.reduce((sum, value) => sum + value, 0) / limited.length))
    view.blocks.forEach((block, at) => { weights = setBlock(view, weights, block.id, limited[at]) })
    return { weights, problems, format: 'blocks' }
  }
  if (limited.length === view.bands.length) {
    const bands = Object.fromEntries(view.bands.map((band, at) => [band.id, limited[at]]))
    return { weights: applyBands(view, emptyWeights(view, round(limited.reduce((sum, value) => sum + value, 0) / limited.length)), bands), problems, format: 'bands' }
  }
  return {
    weights: emptyWeights(view, 0.5),
    problems: [...problems, `Got ${limited.length} numbers, but this architecture takes ${view.blocks.length} (one per block), ${view.bands.length} (one per band), or a SuperMerger string of 20 or 26.`],
    format: null,
  }
}
