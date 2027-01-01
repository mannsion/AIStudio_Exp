import type { ModelDocs } from '../../lib/image-inference/config'
import type { ModelProfile } from '../../../../../infrastructure/weightroom/packages/core/src/profile'
import type { ModelSampling } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { ModelSizes, ModelView, SourcePage, WeightroomClient } from '../weightroom/client'
import type { AppPolicies } from '../../lib/policies/schema'
import type { ImageModelOption } from '../../lib/image-inference/catalog'
import { installedNamed } from '../../lib/image-inference/catalog'
import { modelPolicy } from '~/server/models-policy/policy'

/** The highest Civitai `nsfwLevel` a workspace that hides NSFW reads examples at: PG (1) and PG-13 (2), Weightroom's safe rating. */
const SAFE_LEVEL = 2

/**
 * A model's page as agents read it (a checkpoint, diffusion model or LoRA), one shape wherever it comes from: an installed
 * model's record and card in Weightroom (the whole source page Weightroom kept: the model's description, every version's
 * notes, the details block, the creator's and the gallery's example images with their generation data), or a store model's
 * live detail (the model scout). Prompting guidance sits in different places per model (the description, a version's
 * notes, the trained words, only the examples), so nothing is clipped or filtered: the page's whole text, its trigger
 * words, base model and tags, and its distinct example prompts with their settings and the LoRAs they used.
 */

/** Markdown (with the HTML Civitai descriptions carry) as plain text: no images, links reduced to their text, no markup. */
export function cardText(markdown: string): string {
  return markdown
    .replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/<\/(p|div|li|h[1-6])>|<br\s*\/?>/gi, '\n')
    .replace(/<[^>]+>/g, '')
    .replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/https?:\/\/\S+/g, '')
    .replace(/^\s{0,3}#{1,6}\s*/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '- ')
    .replace(/\*\*|__/g, '')
    .replace(/\\([\\`*_{}[\]()#+\-.!|])/g, '$1')
    .split('\n').map((line) => line.replace(/[ \t]+/g, ' ').trim()).join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/** One example prompt from the page's images: its negative prompt, settings and the LoRAs it used. */
export type PageExample = ModelDocs['examples'][number]

/** The settings an example image was made with, from its generation metadata: "steps 20 · cfg 5 · Euler a · 768×1344". */
export function exampleSettings(meta: Record<string, unknown> | undefined): string | null {
  if (!meta) return null
  const value = (...keys: string[]) => keys.map((key) => meta[key]).find((item) => (typeof item === 'number' && Number.isFinite(item)) || (typeof item === 'string' && item.trim()))
  const parts: string[] = []
  const steps = value('steps')
  const cfg = value('cfgScale', 'cfg')
  const sampler = value('sampler')
  const scheduler = value('scheduler', 'Schedule type')
  const clipSkip = value('clipSkip', 'Clip skip')
  // Only the example's own stated size counts as its settings; the run's own width/height are not a fallback.
  const size = typeof meta.Size === 'string' ? meta.Size : null
  if (steps !== undefined) parts.push(`steps ${steps}`)
  if (cfg !== undefined) parts.push(`cfg ${cfg}`)
  if (sampler !== undefined) parts.push(String(sampler))
  if (scheduler !== undefined) parts.push(String(scheduler))
  if (clipSkip !== undefined) parts.push(`clip skip ${clipSkip}`)
  if (size) parts.push(String(size).replace('x', '×'))
  return parts.length ? parts.join(' · ') : null
}

/** The LoRAs one image's generation data names (resources, `Lora hashes`, `<lora:name:weight>`), as "name@weight". */
function examplesLoras(meta: Record<string, unknown>): string[] {
  const found = new Map<string, number | null>()
  for (const key of ['resources', 'civitaiResources']) {
    const list = meta[key]
    if (!Array.isArray(list)) continue
    for (const entry of list) {
      if (!isRecord(entry) || String(entry.type ?? '').toLowerCase() !== 'lora') continue
      const name = typeof entry.name === 'string' ? entry.name : typeof entry.modelName === 'string' ? entry.modelName : null
      if (name && !found.has(name)) found.set(name, typeof entry.weight === 'number' ? entry.weight : null)
    }
  }
  const prompt = typeof meta.prompt === 'string' ? meta.prompt : ''
  for (const [, name, weight] of prompt.matchAll(LORA_TAG)) if (!found.has(name)) found.set(name, Number(weight))
  return [...found].map(([name, weight]) => weight === null ? name : `${name}@${weight}`)
}

/** Every distinct example prompt the page's images were made with, in the page's order, with negative, settings and LoRAs. */
export function pageExamples(images: readonly { meta?: Record<string, unknown> | null; width?: number; height?: number }[]): PageExample[] {
  const examples: PageExample[] = []
  const seen = new Set<string>()
  for (const image of images) {
    const meta = isRecord(image.meta) ? image.meta : null
    const prompt = typeof meta?.prompt === 'string' ? meta.prompt.trim() : ''
    if (!meta || !prompt || seen.has(prompt)) continue
    seen.add(prompt)
    const negative = typeof meta.negativePrompt === 'string' ? meta.negativePrompt.trim() : ''
    const loras = examplesLoras(meta)
    examples.push({ prompt, negative: negative || null, settings: exampleSettings(meta), ...(loras.length ? { loras } : {}) })
  }
  return examples
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

/** A list's strict median (even count: the average of the two middle values). */
function median(values: readonly number[]): number | null {
  if (!values.length) return null
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

const LORA_TAG = /<lora:([^:>]+):([\d.]+)>/gi

/** LoRAs a model's example images name (civitai `resources`/`civitaiResources` of type lora, `Lora hashes`, `<lora:name:weight>` in the prompt), most used first, with their median weight. */
function companionsOf(media: readonly { meta?: Record<string, unknown> | null }[]): ModelDocs['loras'] {
  const weights = new Map<string, number[]>()
  const counts = new Map<string, number>()
  const versions = new Map<string, number>()
  const record = (name: string, weight: number | null, versionId?: unknown) => {
    if (!name) return
    counts.set(name, (counts.get(name) ?? 0) + 1)
    if (typeof versionId === 'number' && Number.isSafeInteger(versionId)) versions.set(name, versionId)
    if (weight !== null && Number.isFinite(weight)) weights.set(name, [...(weights.get(name) ?? []), weight])
  }
  for (const item of media) {
    const meta = item.meta
    if (!isRecord(meta)) continue
    // one image names a LoRA in several places (its resources and a <lora:> tag): it counts once, with the first weight found
    const seen = new Set<string>()
    const note = (name: string, weight: number | null, versionId?: unknown) => {
      if (seen.has(name)) return
      seen.add(name)
      record(name, weight, versionId)
    }
    for (const key of ['resources', 'civitaiResources']) {
      const list = meta[key]
      if (!Array.isArray(list)) continue
      for (const entry of list) {
        if (!isRecord(entry) || String(entry.type ?? '').toLowerCase() !== 'lora') continue
        const name = typeof entry.name === 'string' ? entry.name : typeof entry.modelName === 'string' ? entry.modelName : null
        if (name) note(name, typeof entry.weight === 'number' ? entry.weight : null, entry.modelVersionId)
      }
    }
    const hashes = meta['Lora hashes']
    if (typeof hashes === 'string') for (const part of hashes.split(',')) { const name = part.split(':')[0]?.trim(); if (name) note(name, null) }
    const prompt = typeof meta.prompt === 'string' ? meta.prompt : ''
    for (const [, name, weight] of prompt.matchAll(LORA_TAG)) note(name, Number(weight))
  }
  return [...counts.entries()].map(([name, count]) => ({ name, count, weight: median(weights.get(name) ?? []), ...(versions.has(name) ? { versionId: versions.get(name)! } : {}) })).sort((a, b) => b.count - a.count)
}

type Lineage = NonNullable<ModelDocs['lineage']>

/** The parents a record says it was made from (a merge's or a forged LoRA's origin), loosely read: the origin union may be ahead of or behind this app's copy of the types. */
function originParents(record: Pick<ModelView['record'], 'origin'>): { via: Lineage['via']; origin: Record<string, unknown>; parents: Record<string, unknown>[] } | null {
  const origin = record.origin as unknown as Record<string, unknown> | undefined
  if (!origin || (origin.via !== 'merge' && origin.via !== 'forge') || !Array.isArray(origin.parents)) return null
  return { via: origin.via, origin, parents: origin.parents.filter(isRecord) }
}

/** The merge method in plain words, from the recipe AIStudio saved with the merge (its summary, else the model component's or the LoRA merge's method). */
function methodOf(recipe: unknown): string | null {
  if (!isRecord(recipe)) return null
  const text = (value: unknown) => typeof value === 'string' && value.trim() ? value.trim() : null
  const components = isRecord(recipe.components) ? recipe.components : null
  const model = components && isRecord(components.model) ? components.model : null
  const lora = isRecord(recipe.lora) ? recipe.lora : isRecord(recipe.lora_merge) ? recipe.lora_merge : null
  return text(recipe.summary) ?? text(recipe.method) ?? text(model?.method) ?? text(lora?.method)
}

/** Where a model made in AIStudio came from, for agents: its parents (with the trigger words their own pages carry) and the method. */
function lineageOf(record: Pick<ModelView['record'], 'origin'>, parentWords: ReadonlyMap<string, string[]>): Lineage | null {
  const found = originParents(record)
  if (!found) return null
  const parents = found.parents.flatMap((parent) => {
    const name = typeof parent.name === 'string' ? parent.name : null
    if (!name) return []
    const id = typeof parent.record === 'string' ? parent.record : null
    const version = typeof parent.version === 'string' && parent.version ? ` · ${parent.version}` : ''
    return [{ name: `${name}${version}`, role: typeof parent.role === 'string' ? parent.role : 'lora', record: id, triggerWords: (id ? parentWords.get(id) : null) ?? [] }]
  })
  return { via: found.via, method: found.via === 'merge' ? methodOf(found.origin.recipe) : null, parents }
}

/**
 * An installed model's page from its Weightroom record, card (the readable page Weightroom composed) and stored source page
 * (its gallery: every example Weightroom kept, beyond the images it downloaded for display).
 */
/** The assistant's profile as the agent reads it: its plain summary, prompting style, trigger words and warnings (each evidence-checked by Weightroom). */
export function learnedOf(profile: ModelProfile | null | undefined): NonNullable<ModelDocs['learned']> | null {
  if (!profile) return null
  const promptStyle = typeof profile.promptStyle?.value === 'string' ? profile.promptStyle.value : null
  const triggerWords = Array.isArray(profile.triggerWords?.value) ? profile.triggerWords.value.filter((word): word is string => typeof word === 'string') : []
  const warnings = (profile.warnings ?? []).map((warning) => warning.value).filter((text): text is string => typeof text === 'string')
  const summary = profile.summary?.trim() || null
  return summary || promptStyle || triggerWords.length || warnings.length ? { summary, promptStyle, triggerWords, warnings } : null
}

export function modelDocs(view: Pick<ModelView, 'record' | 'media' | 'profile'>, card: string | null, page: Pick<SourcePage, 'gallery'> | null = null, parentWords: ReadonlyMap<string, string[]> = new Map(), options: { sfw?: boolean; notes?: ModelDocs['notes'] } = {}): ModelDocs {
  const record = view.record
  // the gallery repeats the images Weightroom downloaded (their `sourceUrl`): each example counts once
  const downloaded = new Set(record.media.map((item) => item.sourceUrl).filter(Boolean))
  const every = [...view.media, ...(page?.gallery ?? []).filter((image) => !downloaded.has(image.url))]
  // a workspace that hides NSFW reads only the examples rated PG or PG-13 (Civitai's levels; 0, unknown, is kept): their
  // prompts and the LoRAs they used, as Weightroom's own safe rating shows them
  const images = options.sfw ? every.filter((image) => (image.nsfwLevel ?? 0) <= SAFE_LEVEL) : every
  return {
    title: [record.name, record.version].filter(Boolean).join(' · '), url: record.url ?? null, creator: record.creator?.name ?? null,
    baseModel: record.baseModel ?? null, family: record.overrides.family ?? record.classification.family ?? null,
    triggerWords: record.triggerWords, tags: record.tags,
    text: cardText(card || record.description || ''),
    examples: pageExamples(images),
    loras: companionsOf(images), loraSample: images.filter((image) => isRecord(image.meta)).length,
    lineage: lineageOf(record, parentWords), notes: options.notes ?? [],
    ...(learnedOf(view.profile) ? { learned: learnedOf(view.profile) } : {}),
  }
}

/** The model's companion LoRAs matched against what is installed for the engine, for the model scout and /config hints. */
export function companionLoras(docs: ModelDocs, installed: readonly ImageModelOption[]): { name: string; weight: number | null; count: number; of: number; installed: string | null; versionId?: number }[] {
  return docs.loras.map((entry) => ({ ...entry, of: docs.loraSample, installed: installedNamed(installed, entry.name) }))
}

/**
 * The LoRA a model's own examples say it is always used with: the most used one, when it is in at least `companionShare`
 * of at least `companionExamples` examples read. The image agent keeps it first in its stack (or fetches it), others after it.
 */
export function strongCompanion(docs: ModelDocs | undefined, installed: readonly ImageModelOption[], policy: { companionShare: number; companionExamples: number }) {
  const top = docs?.loras[0]
  if (!docs || !top || docs.loraSample < policy.companionExamples || top.count / docs.loraSample < policy.companionShare) return null
  return { ...top, of: docs.loraSample, installed: installedNamed(installed, top.name) }
}

/** A model's page, the sizes and the sampling recipe Weightroom has for it, and the assistant's profile, read together (one `model()` call backs all). */
export type ModelDocsWithSizes = { docs: ModelDocs; sizes: ModelSizes | null; sampling?: ModelSampling | null; profile?: ModelProfile | null }

/** How many non-empty lines of a page's text a short card keeps (its description's start). */
const SHORT_CARD_LINES = 4

/**
 * A page in its short form, as an agent reads it when its card is `short` (ImageAgentUse): the facts (base model, trigger
 * words, tags, creator and lineage) and the first lines of the text, with no example prompts and no LoRA list.
 */
export function shortModelDocs(docs: ModelDocs): ModelDocs {
  const lines = docs.text.split('\n').filter((line) => line.trim()).slice(0, SHORT_CARD_LINES)
  return { ...docs, text: lines.join('\n'), examples: [], loras: [], loraSample: 0 }
}

/** Options of `modelDocsFor`: `page: false` reads the record alone (sizes, sampling and profile), not the card, gallery page or merge parents. */
export type ModelDocsOptions = { page?: boolean }

const caches = new WeakMap<WeightroomClient, Map<string, { at: number; entry: Promise<ModelDocsWithSizes | null> }>>()

/** An installed model's page and sizes, or null when Weightroom cannot be read (the agent then has its name and a LoRA's trigger words). Cached briefly so turns do not refetch it. */
export async function modelDocsFor(client: WeightroomClient, id: string, policies: AppPolicies['models'], now = Date.now(), options: ModelDocsOptions = {}): Promise<ModelDocsWithSizes | null> {
  // the open workspace's NSFW setting decides which examples are read (unknown: the safe ones), so each setting has its own entry
  const sfw = !(await modelPolicy().then((policy) => policy.nsfwAllowed).catch(() => false))
  const withPage = options.page !== false
  const key = `${sfw ? 'sfw' : 'all'}:${withPage ? 'page' : 'record'}:${id}`
  let cache = caches.get(client)
  if (!cache) { cache = new Map(); caches.set(client, cache) }
  const hit = cache.get(key)
  if (hit && now - hit.at < policies.docsCacheMs) return hit.entry
  const entry = (async () => {
    const view = await client.model(id)
    if (!withPage) return { docs: modelDocs(view, null, null, new Map(), { sfw }), sizes: view.sizes ?? null, sampling: view.sampling ?? null, profile: view.profile ?? null }
    // a merge's parents lend their trigger words to what agents read; a parent that is gone or unreadable lends none
    const parentIds = [...new Set((originParents(view.record)?.parents ?? []).flatMap((parent) => typeof parent.record === 'string' ? [parent.record] : []))]
    const [card, page, parents, notes] = await Promise.all([
      view.cardUrl ? client.card(id) : null, view.record.page ? client.page(id) : null,
      Promise.all(parentIds.map((parent) => client.model(parent).then((found) => [parent, found.record.triggerWords] as const).catch(() => null))),
      // what the model assistant learned about it; unreadable notes are none
      client.research(view.record).then((found) => found.map(({ topic, verdict, text, prompting, strength, author }) => ({ topic, verdict, text, prompting, strength, author }))).catch(() => []),
    ])
    const parentWords = new Map(parents.flatMap((entry) => entry ? [entry] : []))
    return { docs: modelDocs(view, card, page, parentWords, { sfw, notes }), sizes: view.sizes ?? null, sampling: view.sampling ?? null, profile: view.profile ?? null }
  })().catch(async (error) => {
    // the page read before stands until Weightroom answers again (it is asked again once the stale entry expires)
    const stale = hit ? await hit.entry.catch(() => null) : null
    if (hit && stale) cache.set(key, hit)
    else cache.delete(key)
    console.error(`[model docs] ${id} could not be read${stale ? ' (using the page read before)' : ''}:`, error instanceof Error ? error.message : error)
    return stale
  })
  cache.set(key, { at: now, entry })
  return entry
}

/** The model's sizes alone (session runs and `/config` need this without the rest of the page). */
export async function modelSizesFor(client: WeightroomClient, id: string, policies: AppPolicies['models'], now = Date.now()): Promise<ModelSizes | null> {
  return (await modelDocsFor(client, id, policies, now))?.sizes ?? null
}
