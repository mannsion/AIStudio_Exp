import { plainText } from '../../core/mod.ts'
import type { RemoteImage, SourcePage } from '../../core/mod.ts'

/**
 * Bounded text for the assistant to read: a structured digest of a stored page, never the raw JSON. Everything is cut to a
 * character budget by dropping the least useful parts (repeated examples, long notes) rather than slicing mid-structure, and
 * what remains is verbatim page text, so quotes from it still ground.
 */

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const text = (value: unknown): string => typeof value === 'string' ? value.trim() : typeof value === 'number' ? String(value) : ''
const list = (value: unknown): string[] => Array.isArray(value) ? value.map(text).filter(Boolean) : []

/** The text cut to `limit` characters (`…` when cut). */
export function clip(value: string, limit: number): string {
  return value.length <= limit ? value : `${value.slice(0, Math.max(0, limit - 1))}…`
}

/** What one run may still read; tools take their share from it. */
export type ToolBudget = { total: number; used: number }

/** The characters a tool may return now: its `share` of the whole, but no more than is left. */
export function allowance(budget: ToolBudget, share: number): number {
  return Math.max(0, Math.min(budget.total - budget.used, Math.floor(budget.total * share)))
}

/** Counts `output` against the budget and returns it. */
export function spend(budget: ToolBudget, output: string): string {
  budget.used += output.length
  return output
}

/** The page's own fields worth reading, in order of importance, from Civitai's `{ model, version }` or a Hugging Face repo JSON. */
function pageFacts(page: SourcePage, limit: number): string {
  const raw = isRecord(page.raw) ? page.raw : {}
  const lines: string[] = [`source: ${page.source}`, `url: ${page.url}`, `fetched: ${page.fetchedAt}`]
  const model = isRecord(raw.model) ? raw.model : null
  if (model) {
    lines.push(`name: ${text(model.name)}`, `type: ${text(model.type)}`)
    const creator = isRecord(model.creator) ? text(model.creator.username) : ''
    if (creator) lines.push(`creator: ${creator}`)
    if (list(model.tags).length) lines.push(`tags: ${list(model.tags).join(', ')}`)
    if (list(model.baseModels).length) lines.push(`base models: ${list(model.baseModels).join(', ')}`)
  } else {
    if (text(raw.id)) lines.push(`repo: ${text(raw.id)}`)
    if (text(raw.library_name)) lines.push(`library: ${text(raw.library_name)}`)
    if (list(raw.tags).length) lines.push(`tags: ${list(raw.tags).join(', ')}`)
    if (isRecord(raw.cardData)) lines.push(`card data: ${JSON.stringify(raw.cardData)}`)
  }
  return clip(lines.join('\n'), limit)
}

function versionBlock(version: Record<string, unknown>, notesLimit: number): string {
  const head = [text(version.name) || 'unnamed', text(version.baseModel), text(version.publishedAt ?? version.createdAt).slice(0, 10)].filter(Boolean).join(' · ')
  const words = list(version.trainedWords)
  const notes = plainText(text(version.description))
  return [`## Version ${head}`, words.length ? `trigger words: ${words.join(', ')}` : '', notes ? `notes: ${clip(notes, notesLimit)}` : ''].filter(Boolean).join('\n')
}

/**
 * The page as text within `limit` characters: the facts, the model card and README, the description, then every version's
 * base model, trigger words and notes (the newest first, each with its share of what is left).
 */
export function pageDigest(page: SourcePage | null, card: string | null, limit: number): string {
  if (!page && !card) return 'no source page is stored for this model'
  const parts: string[] = []
  let left = limit
  const add = (part: string) => {
    if (!part || left <= 0) return
    const cut = clip(part, left)
    parts.push(cut)
    left -= cut.length + 2
  }
  if (page) add(pageFacts(page, Math.floor(limit * 0.15)))
  if (card) add(`# Model card\n\n${clip(plainText(card), Math.floor(limit * 0.4))}`)
  if (page?.readme) add(`# README\n\n${clip(plainText(page.readme), Math.floor(Math.max(0, left) * 0.5))}`)
  const raw = page && isRecord(page.raw) ? page.raw : {}
  const model = isRecord(raw.model) ? raw.model : null
  const description = model ? plainText(text(model.description)) : ''
  if (description) add(`# Description\n\n${clip(description, Math.floor(Math.max(0, left) * 0.5))}`)
  const newest = isRecord(raw.version) ? raw.version : null
  const others = (model && Array.isArray(model.modelVersions) ? model.modelVersions : []).filter(isRecord).filter((item) => !newest || item.id !== newest.id)
  const versions = [...(newest ? [newest] : []), ...others]
  const each = Math.max(300, Math.floor(Math.max(0, left) / Math.max(1, versions.length)) - 200)
  for (const version of versions) add(versionBlock(version, each))
  return parts.join('\n\n')
}

/** Generation settings worth showing, copied as the source wrote them. */
const SETTINGS = ['sampler', 'scheduler', 'steps', 'cfgScale', 'cfg', 'clipSkip', 'Size', 'Model', 'Schedule type', 'Hires upscale', 'Hires upscaler', 'Hires steps', 'Denoising strength', 'denoise']

/** One example reduced to its prompt, negative prompt and settings; `null` when it carries none of them. */
function exampleOf(image: RemoteImage): Record<string, unknown> | null {
  const meta = isRecord(image.meta) ? image.meta : null
  if (!meta) return null
  const out: Record<string, unknown> = {}
  if (text(meta.prompt)) out.prompt = clip(text(meta.prompt), 600)
  if (text(meta.negativePrompt)) out.negativePrompt = clip(text(meta.negativePrompt), 300)
  for (const key of SETTINGS) if (meta[key] !== undefined && meta[key] !== null && meta[key] !== '') out[key] = meta[key]
  if (out.Size === undefined && image.width && image.height) out.Size = `${image.width}x${image.height}`
  const resources = Array.isArray(meta.resources) ? meta.resources.filter(isRecord).map((item) => [text(item.type), text(item.name), text(item.weight)].filter(Boolean).join(' ')).filter(Boolean).slice(0, 8) : []
  if (resources.length) out.resources = resources
  return Object.keys(out).length ? out : null
}

/**
 * The examples' generation settings within `limit` characters: a tally of the settings combinations (so a majority is
 * visible), then the distinct examples (same prompt and settings once), as many as fit. Embedded workflows are left out.
 */
export function examplesDigest(page: SourcePage | null, limit: number): string {
  const images = page?.gallery ?? []
  if (images.length === 0) return 'no example images are stored for this model'
  const seen = new Set<string>()
  const examples: Record<string, unknown>[] = []
  const tally = new Map<string, number>()
  for (const image of images) {
    const example = exampleOf(image)
    if (!example) continue
    const combo = SETTINGS.slice(0, 4).map((key) => `${key} ${example[key] ?? '-'}`).join(' | ')
    tally.set(combo, (tally.get(combo) ?? 0) + 1)
    const key = JSON.stringify(example)
    if (seen.has(key)) continue
    seen.add(key)
    examples.push(example)
  }
  if (examples.length === 0) return 'no example image carries generation settings'
  const head = `${images.length} example images, ${examples.length} distinct with settings.\nSettings used (sampler | scheduler | steps | cfgScale):\n${
    [...tally].sort(([, a], [, b]) => b - a).slice(0, 12).map(([combo, count]) => `- ${combo} (x${count})`).join('\n')
  }\n\nExamples:`
  const lines: string[] = [head]
  let used = head.length
  for (const example of examples) {
    const line = JSON.stringify(example)
    if (used + line.length + 1 > limit) break
    lines.push(line)
    used += line.length + 1
  }
  return lines.join('\n')
}
