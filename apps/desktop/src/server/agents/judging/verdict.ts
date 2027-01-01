import type { AppPolicies } from '~/lib/policies/schema'

/**
 * Judging by the turn's own model, shared by every plugin that scores pictures (Image Scratchpad's rater, Model Studio's
 * concept and feature ratings): a judge answers with one JSON verdict, which this turns into numbers and clipped texts.
 */

/** A judge's verdict: a score 0-10, one sentence, what is good, what is wrong (most serious first) and the fixes. */
export type Verdict = { score: number; verdict: string; strengths: string[]; problems: string[]; fixes: string[] }

/** The goal as compared between verdicts: case, spacing and trailing punctuation do not make another goal. */
export const goalKey = (goal: string) => goal.toLowerCase().replace(/\s+/g, ' ').replace(/[.!\s]+$/, '').trim()

/** A trailing comma before a closing bracket, which JSON refuses and models write. */
const TRAILING_COMMA = /,(\s*[}\]])/g

/**
 * Every JSON object in a model's answer that parses on its own, inner ones first (each in the order it closes): every `{…}`
 * balanced outside strings, a trailing comma forgiven. An answer cut short, or with one broken entry, still yields the
 * objects it wrote whole.
 */
export function jsonObjects(answer: string): Record<string, unknown>[] {
  const found: Record<string, unknown>[] = []
  const opens: number[] = []
  let quoted = false
  let escaped = false
  for (let at = 0; at < answer.length; at++) {
    const char = answer[at]
    if (quoted) {
      if (escaped) escaped = false
      else if (char === '\\') escaped = true
      else if (char === '"') quoted = false
      continue
    }
    if (char === '"') quoted = true
    else if (char === '{') opens.push(at)
    else if (char === '}' && opens.length) {
      const from = opens.pop()!
      try {
        const value = JSON.parse(answer.slice(from, at + 1).replace(TRAILING_COMMA, '$1')) as unknown
        if (value && typeof value === 'object' && !Array.isArray(value)) found.push(value as Record<string, unknown>)
      } catch { /* a broken object is skipped; the ones around or inside it may still parse */ }
    }
  }
  return found
}

/** Whether a parsed object carries a score a verdict can take. */
const scored = (value: Record<string, unknown>) => Number.isFinite(typeof value.score === 'number' ? value.score : Number(value.score ?? NaN))

/**
 * The judge's answer as a verdict: the JSON object in it (a fenced block or bare), its texts clipped to policy; an answer with
 * a stray comma or cut short is read from the outermost whole object that has a score. Throws when there is none.
 */
export function parseVerdict(answer: string, limits: AppPolicies['images']['judge']): Verdict {
  const start = answer.indexOf('{')
  const end = answer.lastIndexOf('}')
  if (start < 0 || end <= start) throw new Error('The judge did not answer with a verdict.')
  let value: Record<string, unknown> | undefined
  try { value = JSON.parse(answer.slice(start, end + 1).replace(TRAILING_COMMA, '$1')) as Record<string, unknown> } catch {
    value = jsonObjects(answer).filter(scored).at(-1)
    if (!value) throw new Error('The judge\'s verdict was not valid JSON.')
  }
  const clip = (text: string) => text.length > limits.textChars ? `${text.slice(0, limits.textChars - 1)}…` : text
  const texts = (field: unknown) => (Array.isArray(field) ? field : typeof field === 'string' && field.trim() ? [field] : [])
    .filter((item): item is string => typeof item === 'string' && Boolean(item.trim())).map((item) => clip(item.trim()))
  const score = typeof value.score === 'number' ? value.score : Number(value.score)
  if (!Number.isFinite(score)) throw new Error('The judge\'s verdict has no score.')
  return {
    score: Math.round(Math.max(0, Math.min(10, score)) * 10) / 10,
    verdict: clip(typeof value.verdict === 'string' ? value.verdict.trim() : ''),
    strengths: texts(value.strengths), problems: texts(value.problems), fixes: texts(value.fixes),
  }
}

/** A verdict in one paragraph for the agent: what the rater said, its problems (most serious first) and the fixes it suggests. */
export function verdictText(verdict: Pick<Verdict, 'verdict' | 'problems' | 'fixes'>): string {
  return [
    verdict.verdict,
    verdict.problems.length ? `Problems: ${verdict.problems.join('; ')}.` : '',
    verdict.fixes.length ? `Fixes: ${verdict.fixes.join('; ')}.` : '',
  ].filter(Boolean).join(' ')
}
