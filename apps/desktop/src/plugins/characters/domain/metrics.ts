import type { Gate, Metric } from '../contracts/types'

/**
 * A grow op's `*.metrics.json` (infrastructure/anatomy/docs/grow.md): `{ metrics: [{id, label, value, unit, group}], gates: [{id,
 * label, ok, value, limit, unit, comparison, hint}] }`. Read structurally: a row that is not one is left out and said in `problems`.
 * A gate's `ok` is checked against its own numbers, so a gate that says it passed while its value breaks its limit is failed here.
 */

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)
const text = (value: unknown, fallback = '') => typeof value === 'string' ? value : fallback
const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null

export type ParsedMetrics = { metrics: Metric[]; gates: Gate[]; problems: string[] }

export function parseMetrics(value: unknown, source = 'metrics'): ParsedMetrics {
  const out: ParsedMetrics = { metrics: [], gates: [], problems: [] }
  if (!isRecord(value)) {
    out.problems.push(`${source} is not an object.`)
    return out
  }
  const metrics = Array.isArray(value.metrics) ? value.metrics : []
  const gates = Array.isArray(value.gates) ? value.gates : []
  metrics.forEach((row, index) => {
    const number = isRecord(row) ? finite(row.value) : null
    if (!isRecord(row) || typeof row.id !== 'string' || !row.id || number === null) {
      out.problems.push(`${source}: measurement ${index + 1} is not one.`)
      return
    }
    out.metrics.push({ id: row.id, label: text(row.label, row.id), value: number, unit: text(row.unit), group: text(row.group) })
  })
  gates.forEach((row, index) => {
    const number = isRecord(row) ? finite(row.value) : null
    const limit = isRecord(row) ? finite(row.limit) : null
    if (!isRecord(row) || typeof row.id !== 'string' || !row.id || number === null || limit === null || typeof row.ok !== 'boolean') {
      out.problems.push(`${source}: check ${index + 1} is not one.`)
      return
    }
    const comparison = row.comparison === '>=' ? '>=' : '<='
    const holds = comparison === '<=' ? number <= limit : number >= limit
    out.gates.push({
      id: row.id, label: text(row.label, row.id), ok: row.ok && holds, value: number, limit, unit: text(row.unit), comparison, hint: text(row.hint),
    })
  })
  return out
}

/** How many of the checks missed their limits: a measurement shown with the run, never a reason to fail it. */
export const missedChecks = (gates: readonly Gate[]): number => gates.filter((gate) => !gate.ok).length

/** "3 checks missed", or null when none did. */
export const missedWords = (gates: readonly Gate[]): string | null => {
  const missed = missedChecks(gates)
  return missed ? `${missed} check${missed === 1 ? '' : 's'} missed` : null
}

