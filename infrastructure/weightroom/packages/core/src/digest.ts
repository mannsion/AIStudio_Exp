import { examplesRecipe, type SamplingRecipe } from './sampling.ts'
import type { CacheInfo, Kind, ModelDetail, RemoteImage, SourceId } from './types.ts'

/**
 * A model page at a glance, for comparing many models (an agent's research, a compare view): who made it and how it is
 * received, its versions and newest version, a plain-text excerpt of its description, and what its examples show — the
 * terms their prompts use most, the settings their authors agree on (`examplesRecipe`), the LoRAs they use and how many
 * of them are adult. Pure: built from a `ModelDetail` the server already has (through its source cache).
 */
export type ModelDigest = {
  source: SourceId
  id: string
  name: string
  kind: Kind | null
  family: string | null
  url: string
  creator: string | null
  downloads: number | null
  rating: number | null
  ratingCount: number | null
  likes: number | null
  tags: string[]
  nsfw: boolean
  /** base models across its versions, newest first */
  baseModels: string[]
  versions: number
  newest: {
    id: string; name: string; publishedAt: string | null; baseModel: string | null; family: string | null; triggerWords: string[]
    earlyAccess: boolean; sizeBytes: number | null
  } | null
  /** the description in plain text, cut to the asked length (`…` when cut) */
  description: string
  examples: {
    /** distinct example prompts on the newest version and in the gallery */
    prompts: number
    /** images the source rates R or above (nsfwLevel ≥ 4) of all example images */
    adult: number
    images: number
    /** the terms most example prompts use (each counted once per prompt), quality boilerplate left out */
    themes: { term: string; count: number }[]
    /** the settings at least 2 examples carry and 60% agree on, or null */
    recipe: SamplingRecipe | null
    /** LoRAs the examples use, most used first */
    loras: { name: string; count: number }[]
  }
  cache?: CacheInfo
}

export type DigestOptions = {
  /** how many example themes to keep */
  terms: number
  /** how many description characters to keep */
  descriptionChars: number
  /** extra terms that say nothing about the model (a host's own quality tags) */
  exclude?: readonly string[]
}

/**
 * Quality, score and source boilerplate many example prompts carry: it says how an author asks for quality, not what
 * the model is for, so it never counts as a theme. Matched as whole terms, lower case.
 */
export const PROMPT_BOILERPLATE: readonly string[] = [
  'masterpiece', 'best quality', 'high quality', 'highest quality', 'amazing quality', 'very aesthetic', 'aesthetic', 'absurdres', 'highres',
  'newest', 'ultra detailed', 'extremely detailed', 'highly detailed', 'detailed', 'intricate details', 'ultra high res', '8k', '4k', 'uhd', 'hd', 'hdr',
  'raw photo', 'score_9', 'score_9_up', 'score_8_up', 'score_7_up', 'score_6_up', 'score_5_up', 'score_4_up', 'source_anime', 'source_cartoon',
  'source_pony', 'source_furry', 'safe', 'general', 'sensitive', 'questionable', 'explicit', 'rating_safe', 'rating_questionable', 'rating_explicit',
]

const STOPWORDS = new Set(['a', 'an', 'and', 'are', 'as', 'at', 'be', 'but', 'by', 'for', 'from', 'has', 'have', 'her', 'his', 'in', 'into', 'is', 'it', 'its',
  'of', 'on', 'or', 'that', 'the', 'their', 'them', 'there', 'they', 'this', 'to', 'was', 'were', 'which', 'while', 'with', 'very', 'image', 'picture'])

/**
 * Plain text of a page's markdown or HTML: images dropped, links kept as their words, markup and URLs removed, one line
 * per paragraph. Underscores stay (trigger words and tags like `score_9` are written with them).
 */
export function plainText(text: string): string {
  return text
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/<\/(p|div|li|h[1-6])>|<br\s*\/?>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/https?:\/\/\S+/g, ' ')
    .replace(/^\s{0,3}#{1,6}\s*/gm, '')
    .replace(/^\s{0,3}>+\s?/gm, '')
    .replace(/[*`~|]+/g, ' ')
    .split('\n').map((line) => line.replace(/\s+/g, ' ').trim()).filter(Boolean).join('\n')
}

/**
 * The terms of one example prompt, once each: tags and short phrases (up to four words between commas) as they are, and
 * the content words of longer prose. Weights (`(term:1.2)`), emphasis brackets and `<lora:…>` calls are taken off.
 */
export function promptTerms(prompt: string): string[] {
  const cleaned = prompt
    .replace(/<lora:[^>]+>/gi, ' ')
    .replace(/\(([^():]+):\s*-?[\d.]+\)/g, '$1')
    .replace(/[()[\]{}]/g, ' ')
    .replace(/\\/g, '')
  const terms = new Set<string>()
  for (const raw of cleaned.split(/[,\n.;|]+/)) {
    const piece = raw.trim().toLowerCase().replace(/\s+/g, ' ')
    if (!piece) continue
    const words = piece.split(' ')
    if (words.length <= 4) terms.add(piece)
    else for (const word of words) {
      const bare = word.replace(/[^\p{L}\p{N}_'-]/gu, '')
      if (bare.length >= 4 && !STOPWORDS.has(bare)) terms.add(bare)
    }
  }
  return [...terms].filter((term) => term && !STOPWORDS.has(term))
}

/** The terms most prompts use (each counted once per prompt), most used first, then alphabetical; boilerplate and `exclude` left out. */
export function promptThemes(prompts: readonly string[], limit: number, exclude: readonly string[] = []): { term: string; count: number }[] {
  const skip = new Set([...PROMPT_BOILERPLATE, ...exclude.map((term) => term.trim().toLowerCase())])
  const counts = new Map<string, number>()
  for (const prompt of prompts) for (const term of promptTerms(prompt)) if (!skip.has(term)) counts.set(term, (counts.get(term) ?? 0) + 1)
  return [...counts].sort(([a, x], [b, y]) => y - x || a.localeCompare(b)).slice(0, Math.max(0, limit)).map(([term, count]) => ({ term, count }))
}

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const LORA_CALL = /<lora:([^:>]+)(?::[-\d.]+)?>/gi

/** The LoRAs one example used: its listed resources of type LoRA, else its `<lora:name:weight>` prompt calls. */
export function exampleLoras(meta: Record<string, unknown>): string[] {
  const found = new Set<string>()
  for (const key of ['resources', 'civitaiResources']) {
    const list = meta[key]
    if (!Array.isArray(list)) continue
    for (const entry of list) {
      if (!isRecord(entry) || String(entry.type ?? '').toLowerCase() !== 'lora') continue
      const name = typeof entry.name === 'string' ? entry.name : typeof entry.modelName === 'string' ? entry.modelName : null
      if (name?.trim()) found.add(name.trim())
    }
  }
  if (typeof meta.prompt === 'string') for (const [, name] of meta.prompt.matchAll(LORA_CALL)) if (name.trim()) found.add(name.trim())
  return [...found]
}

/** A model's digest from its page; `options` say how many themes and description characters to keep. */
export function modelDigest(detail: ModelDetail, options: DigestOptions): ModelDigest {
  const newest = detail.versions[0] ?? null
  const images: RemoteImage[] = [...(newest?.images ?? []), ...(detail.gallery ?? [])]
  const metas = images.flatMap((image) => isRecord(image.meta) ? [image.meta] : [])
  const prompts = [...new Set(metas.flatMap((meta) => typeof meta.prompt === 'string' && meta.prompt.trim() ? [meta.prompt.trim()] : []))]
  const loraCounts = new Map<string, number>()
  for (const meta of metas) for (const name of exampleLoras(meta)) loraCounts.set(name, (loraCounts.get(name) ?? 0) + 1)
  const description = plainText(detail.card ?? detail.description ?? '')
  const largest = newest?.files.reduce((size, file) => Math.max(size, file.size ?? 0), 0) ?? 0
  return {
    source: detail.source, id: detail.id, name: detail.name, kind: detail.kind, family: detail.family, url: detail.url,
    creator: detail.creator?.name ?? null, downloads: detail.stats?.downloads ?? null, rating: detail.stats?.rating ?? null,
    ratingCount: detail.stats?.ratingCount ?? null, likes: detail.stats?.likes ?? null, tags: detail.tags, nsfw: detail.nsfw,
    baseModels: [...new Set(detail.versions.flatMap((version) => version.baseModel ? [version.baseModel] : []))],
    versions: detail.versions.length,
    newest: newest ? {
      id: newest.id, name: newest.name, publishedAt: newest.publishedAt ?? null, baseModel: newest.baseModel ?? null, family: newest.family,
      triggerWords: newest.triggerWords, earlyAccess: Boolean(newest.earlyAccess), sizeBytes: largest || null,
    } : null,
    description: description.length > options.descriptionChars ? `${description.slice(0, Math.max(0, options.descriptionChars - 1))}…` : description,
    examples: {
      prompts: prompts.length,
      adult: images.filter((image) => image.nsfwLevel >= 4).length,
      images: images.length,
      themes: promptThemes(prompts, options.terms, options.exclude),
      recipe: examplesRecipe(images.map((image) => ({ url: image.url, meta: image.meta ?? null })))?.recipe ?? null,
      loras: [...loraCounts].sort(([a, x], [b, y]) => y - x || a.localeCompare(b)).map(([name, count]) => ({ name, count })),
    },
    ...(detail.cache ? { cache: detail.cache } : {}),
  }
}
