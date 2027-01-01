import type { JudgeRecord } from '../../lib/pictures/types'

/**
 * The picture judge's answer read into a `JudgeRecord` (doc agents/judges/picture asks for one JSON object). Models wrap
 * the object in words, fences or thinking, so the last JSON object that has the judge's keys is taken, and a field that is
 * a little off is repaired (a score clamped to 0–10, tags lowercased and capped) rather than failing the whole picture.
 */
export const JUDGE_LIMITS = { tags: 12, subjects: 8, problems: 16, caption: 2000, tag: 60, subject: 160, style: 160, problem: 200, text: 2000 } as const

/** Every top-level `{…}` span of `text`, in order (braces inside strings do not count). */
function objectSpans(text: string): string[] {
  const spans: string[] = []
  let depth = 0, start = -1, inString = false, escaped = false
  for (let at = 0; at < text.length; at++) {
    const char = text[at]
    if (inString) {
      if (escaped) escaped = false
      else if (char === '\\') escaped = true
      else if (char === '"') inString = false
    } else if (char === '"' && depth > 0) inString = true
    else if (char === '{') { if (depth++ === 0) start = at }
    else if (char === '}' && depth > 0 && --depth === 0) spans.push(text.slice(start, at + 1))
  }
  return spans
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

/** The last JSON object in `text` that looks like a judgement (has a caption or a quality), or null. */
export function lastJudgeObject(text: string): Record<string, unknown> | null {
  for (const span of objectSpans(text).reverse()) {
    try {
      const value = JSON.parse(span)
      if (isRecord(value) && ('caption' in value || 'quality' in value)) return value
    } catch { /* not JSON: an earlier span may be */ }
  }
  return null
}

const words = (value: unknown, max: number, each: number, lower = false): string[] => {
  if (!Array.isArray(value)) return []
  const seen = new Set<string>()
  for (const item of value) {
    if (typeof item !== 'string') continue
    const clean = (lower ? item.toLowerCase() : item).replace(/\s+/g, ' ').trim().slice(0, each)
    if (clean) seen.add(clean)
    if (seen.size >= max) break
  }
  return [...seen]
}

const flag = (value: unknown) => value === true || (typeof value === 'string' && /^(true|yes)$/i.test(value.trim()))

/** The record for the judge's answer: `ready`, or `failed` with a sentence when no judgement can be read from it. */
export function parseJudgeAnswer(answer: string, model: string, at: number): JudgeRecord {
  const found = lastJudgeObject(answer)
  if (!found) return { state: 'failed', at, error: 'The judge did not answer with a JSON object.' }
  const caption = typeof found.caption === 'string' ? found.caption.replace(/\s+/g, ' ').trim().slice(0, JUDGE_LIMITS.caption) : ''
  if (!caption) return { state: 'failed', at, error: 'The judge\'s answer has no caption.' }
  const quality = isRecord(found.quality) ? found.quality : {}
  const score = typeof quality.score === 'number' ? quality.score : typeof quality.score === 'string' ? Number.parseFloat(quality.score) : Number.NaN
  if (!Number.isFinite(score)) return { state: 'failed', at, error: 'The judge\'s answer has no quality score.' }
  const text = typeof found.text === 'string' ? found.text.trim().slice(0, JUDGE_LIMITS.text) : ''
  return {
    state: 'ready', at, model, caption,
    tags: words(found.tags, JUDGE_LIMITS.tags, JUDGE_LIMITS.tag, true),
    subjects: words(found.subjects, JUDGE_LIMITS.subjects, JUDGE_LIMITS.subject),
    style: typeof found.style === 'string' ? found.style.replace(/\s+/g, ' ').trim().slice(0, JUDGE_LIMITS.style) : '',
    quality: { score: Math.round(Math.min(10, Math.max(0, score)) * 10) / 10, problems: words(quality.problems, JUDGE_LIMITS.problems, JUDGE_LIMITS.problem) },
    text: text && !/^(none|null|n\/a)$/i.test(text) ? text : null,
    nsfw: flag(found.nsfw),
  }
}
