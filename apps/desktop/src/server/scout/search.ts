import { NOTE_LIMITS } from '../../../../../infrastructure/weightroom/packages/core/src/research'
import type { SamplingRecipe } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { CivitaiSort, Family, Kind, ModelDetail, NotesSummary, RemoteFile, ResearchNote, ResearchVerdict, SourceId } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { sourceNsfw } from '~/lib/models-policy/policy'
import type { H3Task } from '~/lib/video/types'
import { pageExamples, cardText, type PageExample } from '~/server/image-inference/model-docs'
import { installedKeys, installedKey, searchStore, storePage, type StoreSearch } from '~/server/image-inference/model-store'
import { searchHubForVideo } from '~/server/model-scout/video'
import type { ScoutEnv } from './env'
import { checkpointTask, pageNotes, weightFormat } from './h3'
import { installedModels, roleOfFolder, type InstalledModel } from './library'
import { mapLimit } from './pool'
import {
  allScoutSets, contentShows, coverage, parseModelRef, placeOf, refText, ScoutProblem, scoutContent, setTakesFamily, type ScoutContent, type ScoutPlace, type ScoutSet,
} from './rules'

/**
 * The model scout over Weightroom's API (src/server/scout/): searches of Civitai and the Hugging Face Hub narrowed to a family set,
 * many pages at a glance, whole pages, the notes every session shares. Weightroom answers searches and pages from its source cache
 * while they are fresh and queues every call to a store at its request gate, so nothing is kept here. What it finds must run on the
 * set (a role of the engine, a family it takes) and respect the open workspace's NSFW setting: with it off no adult model is listed,
 * surveyed, read or installed (a store page's examples only at the safe ratings).
 */

/** How many entries a search answers, how many Hub repos it opens for their files, and how many files of one repo it lists. */
const SHOWN = 8
const HUB_REPOS = 4
const HUB_FILES = 6

/** Who the scout's notes are by in Weightroom, where every session, app and person reads them. */
export const SCOUT_AUTHOR = 'AIStudio model scout'

const base = (path: string) => path.split('/').pop() ?? path
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error)

// ---- a store page at a glance ---------------------------------------------------------------------

/** One weights file of a Hub repo (its safetensors files; a repo's folders are ComfyUI's loader folders). */
export type HubFile = { path: string; name: string; folder: string | null; bytes: number | null; quantization: string | null; recommended: boolean }

/** What the scout reads of a store page: who made it, how it is received, its newest version (what a download gets) and, for a Hub repo, its files. */
export type PageFacts = {
  source: SourceId
  id: string
  name: string
  kind: Kind | null
  family: string | null
  nsfw: boolean
  creator: string | null
  url: string
  tags: string[]
  downloads: number | null
  rating: number | null
  versions: number
  newest: { id: string; name: string; kind: Kind | null; family: string | null; base: string | null; triggers: string[]; file: string | null; bytes: number | null; earlyAccess: boolean; published: string | null } | null
  files: HubFile[]
  /** the page's words: name, version, tags, text (what a note about the file's purpose is read from) */
  words: string
}

/** A store page's facts, for the version asked (the newest otherwise). */
export function pageFacts(detail: ModelDetail, version?: string | null): PageFacts {
  const chosen = (version ? detail.versions.find((item) => item.id === version) : undefined) ?? detail.versions[0] ?? null
  const main = (files: readonly RemoteFile[]) => files.find((file) => file.primary) ?? [...files].sort((a, b) => (b.size ?? 0) - (a.size ?? 0))[0] ?? null
  // single safetensors files only: the others (sharded, split, GGUF parts, diffusers folders) are not one file to name
  const files: HubFile[] = detail.source === 'hf'
    ? (chosen?.variants ?? []).filter((variant) => variant.role === 'weights' && variant.layout === 'single' && variant.format === 'safetensors' && variant.files.length === 1).map((variant) => ({
      path: variant.files[0], name: base(variant.files[0]), folder: variant.files[0].includes('/') ? variant.files[0].split('/')[0] : null,
      bytes: variant.size, quantization: variant.quantization ?? null, recommended: Boolean(variant.recommended),
    }))
    : []
  const file = chosen && detail.source === 'civitai' ? main(chosen.files) : null
  return {
    source: detail.source, id: detail.id, name: detail.name, kind: detail.kind, family: detail.family, nsfw: detail.nsfw, creator: detail.creator?.name ?? null, url: detail.url,
    tags: detail.tags, downloads: detail.stats?.downloads ?? null, rating: detail.stats?.rating ?? null, versions: detail.versions.length,
    newest: chosen ? {
      id: chosen.id, name: chosen.name, kind: chosen.kind, family: chosen.family, base: chosen.baseModel ?? null, triggers: chosen.triggerWords,
      file: file?.name ?? (files.length === 1 ? files[0].name : null), bytes: file ? file.size : files.length === 1 ? files[0].bytes : null,
      earlyAccess: Boolean(chosen.earlyAccess), published: chosen.publishedAt ?? null,
    } : null,
    files,
    words: `${detail.name}\n${chosen?.name ?? ''}\n${detail.tags.join(' ')}\n${detail.card ?? detail.description ?? ''}`,
  }
}

/** How a model is received: downloads, rating (with how many rated), the ones the source has. */
const reception = (stats: { downloads?: number | null; rating?: number | null; ratingCount?: number | null } | null | undefined) => ({
  downloads: stats?.downloads || null, rating: stats?.rating ? Math.round(stats.rating * 10) / 10 : null, rated: stats?.ratingCount || null,
})

/** "2 recommended, 1 rejected": what the research notes say of a model, in short. */
const notesWords = (summary: NotesSummary | undefined) => summary ? (['recommended', 'promising', 'rejected'] as const).filter((verdict) => summary[verdict]).map((verdict) => `${summary[verdict]} ${verdict}`).join(', ') || null : null

// ---- searching -------------------------------------------------------------------------------------

/** One file or model the scout found: where to get it (`ref`), what it is on the engine, how big, whether it is adult or installed already. */
export type ScoutEntry = {
  ref: string
  title: string
  /** what it is on the engine: `model`, `lora`, `text-encoder`, `vae`, `audio-vae`… */
  role: string
  engine: string
  kind: string | null
  family: string | null
  familyLabel: string | null
  fit: 'native' | 'compatible' | null
  bytes: number | null
  nsfw: boolean
  installed: boolean
  creator: string | null
  base: string | null
  downloads: number | null
  rating: number | null
  rated: number | null
  updated: string | null
  triggers: string[]
  /** what research notes say of it, in short */
  notes: string | null
  /** the file's weight format from its name (`int8_convrot`, `bf16`…) */
  format: string | null
  /** MiniMax H3's checkpoints and LoRAs: the task its name or page says it was made for */
  task: H3Task | null
  warnings: string[]
  /** the Weightroom Browse route of its store page */
  page: string
}

export type SearchInput = {
  set: ScoutSet
  roles: readonly string[]
  query: string
  source: SourceId
  /** how many entries to answer (8 when unset) */
  shown?: number
  sort?: CivitaiSort
}

export type SearchResult = {
  set: ScoutSet
  roles: string[]
  source: SourceId
  content: ScoutContent
  /** the words searched (the engine's name when the caller gave none and its families have no store tags) */
  query: string
  entries: ScoutEntry[]
  /** how many hits of the store were left out: another family, kind or role, or outside the content the workspace allows */
  leftOut: number
  /** how many hits the store gave */
  found: number
  /** the Weightroom Browse route of the same search, for showing what was looked at */
  link: string
}

const familyLabelOf = (families: readonly Pick<Family, 'id' | 'label'>[], id: string | null) => id ? families.find((family) => family.id === id)?.label ?? id : null

/** The role of one file of a Hub repo: the role whose loader folder it sits in, else the repo's own kind. */
function roleOfFile(set: ScoutSet, file: HubFile, repo: ScoutPlace): string | null {
  return roleOfFolder(set, file.folder, file.name) ?? (repo.usable ? repo.role : null)
}

/**
 * Searches a store for these roles of a set. Civitai answers models (narrowed to the set's base models and kinds, each read for its
 * newest version's size and family: the newest version is what a download gets); the Hub answers repos, opened for their files, since
 * a repo holds several (H3's repack holds its checkpoint, text encoder and VAEs): each file is an entry, named by its path.
 */
export async function searchModels(env: ScoutEnv, input: SearchInput): Promise<SearchResult> {
  const { set, source } = input
  const roles = [...input.roles]
  const policies = await env.policies()
  const scout = policies.images.scout
  const client = await env.client({ timeoutMs: scout.researchMs })
  const [taxonomy, nsfw] = await Promise.all([client.taxonomy({ all: true }, env.signal), env.nsfw()])
  const families = taxonomy.families
  const content: ScoutContent = scoutContent('any', nsfw) ?? 'sfw'
  const cover = coverage(set, roles, families, source)
  // families no store tags (the text encoder, the audio VAE) are found through the engine's name, as repos that hold them are named
  const query = input.query.trim() || (cover.searchable ? '' : set.label.replace(/\s+/g, '-'))
  const shown = input.shown ?? SHOWN
  const search: StoreSearch = {
    source, query, families: source === 'hf' ? cover.hub : cover.families, baseModels: source === 'civitai' ? cover.baseModels : [], kinds: cover.kinds,
    ...(input.sort ? { sort: input.sort } : {}), limit: scout.searchLimit, nsfw: content !== 'sfw',
  }
  const link = (() => {
    const params = new URLSearchParams()
    for (const family of search.families) params.append('family', family)
    for (const kind of search.kinds) params.append('kind', kind)
    if (query) params.set('q', query)
    return `${source}?${params.toString().replaceAll('%2F', '/')}`
  })()
  const [page, keys, library] = await Promise.all([
    source === 'hf' && set.video ? searchHubForVideo(client, search, env.signal) : searchStore(client, search, env.signal),
    installedKeys(client, env.signal),
    // the Hub's files are not installed by repo: the library's file names tell
    source === 'hf' ? installedModels(client, set, Object.keys(set.roles), () => true).catch((): InstalledModel[] => []) : Promise.resolve<InstalledModel[]>([]),
  ])
  const entries: ScoutEntry[] = []
  let leftOut = 0

  if (source === 'civitai') {
    const placed = page.hits.map((hit) => ({ hit, place: placeOf(set, families, { kind: hit.kind, family: hit.family, source }) }))
    const kept = placed.filter(({ hit, place }) => place.usable && place.role !== null && roles.includes(place.role) && contentShows(content, sourceNsfw(hit)))
    leftOut += placed.length - kept.length
    // a few spare: a model whose newest version is another family's drops out after its page is read
    const top = kept.slice(0, shown + 2)
    const details = await mapLimit(top, 4, ({ hit }) => client.sourceModel('civitai', hit.id, env.signal).catch(() => null))
    for (let index = 0; index < top.length && entries.length < shown; index++) {
      const { hit, place } = top[index]
      const facts = details[index] ? pageFacts(details[index]!) : null
      const newest = facts?.newest ?? null
      const now = newest ? placeOf(set, families, { kind: newest.kind ?? hit.kind, family: newest.family ?? hit.family, source }) : place
      const nsfwFlag = sourceNsfw({ ...hit, ...(newest ? { version: newest.name } : {}) })
      if (!now.usable || now.role === null || !roles.includes(now.role) || !contentShows(content, nsfwFlag)) { leftOut++; continue }
      const family = newest?.family ?? hit.family
      const words = facts ? facts.words : `${hit.name}\n${hit.tags.join(' ')}`
      const video = set.video && (now.role === 'model' || now.role === 'lora')
      entries.push({
        ref: refText({ source, id: hit.id, version: null, path: null }), title: newest ? `${hit.name} · ${newest.name}` : hit.name, role: now.role, engine: set.engine,
        kind: newest?.kind ?? hit.kind, family, familyLabel: familyLabelOf(families, family), fit: now.fit, bytes: newest?.bytes ?? null, nsfw: nsfwFlag,
        installed: keys.has(installedKey(source, hit.id)), creator: hit.creator?.name ?? null, base: newest?.base ?? hit.baseModel ?? null, ...reception(hit.stats),
        updated: hit.updatedAt?.slice(0, 10) ?? null, triggers: newest?.triggers ?? [], notes: notesWords(hit.notes),
        format: newest?.file ? weightFormat(newest.file) : null,
        task: video ? checkpointTask(`${hit.name} ${newest?.name ?? ''} ${hit.tags.join(' ')}`) ?? checkpointTask(words) : null,
        warnings: video ? pageNotes(now.role, words, Boolean(family), set.label) : [], page: storePage(source, hit.id),
      })
    }
  } else {
    const repos = page.hits.filter((hit) => setTakesFamily(set, families, hit.family) && contentShows(content, sourceNsfw(hit)))
    leftOut += page.hits.length - repos.length
    const top = repos.slice(0, HUB_REPOS)
    const details = await mapLimit(top, 3, (hit) => client.sourceModel('hf', hit.id, env.signal).catch(() => null))
    const have = new Set(library.map((model) => base(model.name).toLowerCase()))
    top.forEach((hit, index) => {
      const facts = details[index] ? pageFacts(details[index]!) : null
      const repo = placeOf(set, families, { kind: hit.kind, family: hit.family, source })
      let listed = 0
      for (const file of facts?.files ?? []) {
        const role = roleOfFile(set, file, repo)
        if (!role || !roles.includes(role) || listed >= HUB_FILES || entries.length >= shown) continue
        listed++
        const video = set.video && (role === 'model' || role === 'lora')
        entries.push({
          ref: refText({ source, id: hit.id, version: null, path: file.path }), title: `${hit.name} · ${file.name}`, role, engine: set.engine, kind: hit.kind, family: hit.family,
          familyLabel: familyLabelOf(families, hit.family), fit: null, bytes: file.bytes, nsfw: sourceNsfw(hit), installed: have.has(file.name.toLowerCase()),
          creator: hit.creator?.name ?? null, base: hit.baseModel ?? null, ...reception(hit.stats), updated: hit.updatedAt?.slice(0, 10) ?? null, triggers: [],
          notes: notesWords(hit.notes), format: weightFormat(file.name) ?? file.quantization, task: video ? checkpointTask(`${file.name} ${hit.name}`) : null,
          warnings: video ? pageNotes(role, `${hit.name}\n${file.name}`, true, set.label) : [], page: storePage(source, hit.id),
        })
      }
    })
  }
  return { set, roles, source, content, query, entries, leftOut, found: page.hits.length, link }
}

// ---- surveying many pages ---------------------------------------------------------------------------

/** "steps 28 · cfg 5 · euler_ancestral · karras": the settings a model's examples agree on. */
function recipeWords(recipe: SamplingRecipe | null): string | null {
  if (!recipe) return null
  const schedule = recipe.schedule?.kind === 'scheduler' ? recipe.schedule.scheduler : recipe.schedule ? 'flow schedule' : ''
  const parts = [recipe.steps ? `steps ${recipe.steps}` : '', recipe.cfg !== null ? `cfg ${recipe.cfg}` : '', recipe.sampler ?? '', schedule].filter(Boolean)
  return parts.length ? parts.join(' · ') : null
}

export type SurveyItem =
  | { ref: string; error: string }
  | { ref: string; name: string; leftOut: string }
  | {
    ref: string; name: string; role: string; fit: 'native' | 'compatible' | null; nsfw: boolean; installed: boolean; creator: string | null
    downloads: number | null; rating: number | null; rated: number | null; likes: number | null; base: string; versions: number
    newest: { id: string; name: string; published: string | null; triggers: string[]; earlyAccess: boolean; bytes: number | null } | null
    about: string; examples: string; themes: string; settings: string | null; lorasUsed: string; notes: ResearchNote[]
  }

/**
 * Many store pages at a glance (Weightroom's digests, read through its source cache): reception, base models, the newest version
 * (trigger words, size, early access), the description, what the example prompts are about, the settings they agree on, the LoRAs
 * they use, how many are adult, and the research notes. A model that is not the set's, or outside the content the workspace allows,
 * is left out with the reason.
 */
export async function surveyModels(env: ScoutEnv, set: ScoutSet, refs: readonly string[]): Promise<SurveyItem[]> {
  const policies = await env.policies()
  const scout = policies.images.scout
  const wanted = [...new Map(refs.map((text) => parseModelRef(text)).map((ref) => [`${ref.source}:${ref.id}`, ref])).values()]
  if (!wanted.length) throw new ScoutProblem('Name the models to survey: their refs, comma-separated.')
  if (wanted.length > scout.surveyMax) throw new ScoutProblem(`At most ${scout.surveyMax} models per survey: survey the rest in another call.`)
  const client = await env.client({ timeoutMs: scout.researchMs })
  const [taxonomy, nsfw, results, keys] = await Promise.all([
    client.taxonomy({ all: true }, env.signal), env.nsfw(),
    client.digests({ models: wanted.map(({ source, id }) => ({ source, id })), terms: scout.exampleTerms, descriptionChars: scout.descriptionChars }, undefined, env.signal),
    installedKeys(client, env.signal),
  ])
  const content: ScoutContent = scoutContent('any', nsfw) ?? 'sfw'
  return results.items.map((item): SurveyItem => {
    const ref = refText({ source: item.source, id: item.id, version: null, path: null })
    if ('error' in item) return { ref, error: item.error }
    const { digest, notes } = item.research
    // the newest version is what a download gets
    const place = placeOf(set, taxonomy.families, { kind: digest.kind, family: digest.newest?.family ?? digest.family, source: digest.source })
    if (!place.usable || place.role === null) return { ref, name: digest.name, leftOut: `not a file ${set.label} loads` }
    if (!contentShows(content, sourceNsfw(digest))) return { ref, name: digest.name, leftOut: `${sourceNsfw(digest) ? 'adult' : 'not adult'} content, outside the content this workspace allows` }
    const newest = digest.newest
    return {
      ref, name: digest.name, role: place.role, fit: place.fit, nsfw: sourceNsfw(digest), installed: keys.has(installedKey(digest.source, digest.id)), creator: digest.creator,
      downloads: digest.downloads, rating: digest.rating, rated: digest.ratingCount, likes: digest.likes, base: digest.baseModels.join(', '), versions: digest.versions,
      newest: newest ? { id: newest.id, name: newest.name, published: newest.publishedAt?.slice(0, 10) ?? null, triggers: newest.triggerWords, earlyAccess: newest.earlyAccess, bytes: newest.sizeBytes } : null,
      about: digest.description, examples: `${digest.examples.images} images, ${digest.examples.prompts} prompts, ${digest.examples.adult} adult`,
      themes: digest.examples.themes.map((theme) => `${theme.term} ×${theme.count}`).join(', '), settings: recipeWords(digest.examples.recipe),
      lorasUsed: digest.examples.loras.slice(0, 6).map((lora) => `${lora.name} ×${lora.count}`).join(', '), notes,
    }
  })
}

// ---- reading a page ----------------------------------------------------------------------------------

export type ModelPageRead = {
  ref: string
  name: string
  kind: string | null
  family: string | null
  creator: string | null
  url: string
  tags: string[]
  nsfw: boolean
  downloads: number | null
  rating: number | null
  /** the Weightroom Browse route of the page */
  page: string
  /** the whole page's words: the description, every version's notes, the details */
  text: string
  versions: { id: string; name: string; base: string | null; family: string | null; kind: string | null; triggers: string[]; published: string | null; earlyAccess: boolean }[]
  examples: PageExample[]
  moreExamples: number
  /** a Hub repo's weights files */
  files: HubFile[]
  /** for the version read: which engines' targets its files fit, and whether the library has it */
  version: { id: string; ref: string; fits: { target: string; engine: string | null; level: string; reason: string }[]; installed: boolean; error?: string } | null
  notes: ResearchNote[]
}

/** The highest Civitai `nsfwLevel` a workspace that hides NSFW reads examples at: PG (1) and PG-13 (2). */
const SAFE_LEVEL = 2

/**
 * One store page whole: its text, versions, every distinct example prompt with its settings and LoRAs (only the safe ratings while
 * the workspace hides NSFW), the engines the version's files fit, and the research notes. An adult page is refused while the
 * workspace hides adult content.
 */
export async function readModelPage(env: ScoutEnv, text: string, version?: string | null): Promise<ModelPageRead> {
  const ref = parseModelRef(text)
  const [policies, registry, nsfw] = await Promise.all([env.policies(), env.registry(), env.nsfw()])
  const scout = policies.images.scout
  const client = await env.client({ timeoutMs: scout.researchMs })
  const detail = await client.sourceModel(ref.source, ref.id, env.signal).catch((error) => { throw new ScoutProblem(`The page could not be read: ${errorText(error)}`) })
  const facts = pageFacts(detail, version ?? ref.version)
  if (sourceNsfw({ ...detail, ...(facts.newest ? { version: facts.newest.name } : {}) }) && !nsfw) throw new ScoutProblem(`${detail.name} is adult content and this workspace's NSFW setting hides it.`)
  const chosen = detail.versions.find((item) => item.id === facts.newest?.id)
  const images = [...(chosen?.images ?? []), ...(detail.gallery ?? [])].filter((image) => nsfw || (image.nsfwLevel ?? 0) <= SAFE_LEVEL)
  const all = pageExamples(images)
  const examples = all.slice(0, policies.models.pageExamples)
  const targets = new Map(allScoutSets(registry).map((set) => [set.target, set.label]))
  let fits: ModelPageRead['version'] = null
  if (chosen) {
    const pinned = `${ref.source}:${ref.id}@${chosen.id}${ref.path ? `:${ref.path}` : ''}`
    const preview = await client.resolve({ ref: pinned }, env.signal).catch((error: unknown) => error instanceof Error ? error : new Error(String(error)))
    fits = preview instanceof Error
      ? { id: chosen.id, ref: pinned, fits: [], installed: false, error: `Its files could not be resolved: ${preview.message}` }
      : { id: chosen.id, ref: pinned, fits: preview.fits.map((fit) => ({ target: fit.target, engine: targets.get(fit.target) ?? null, level: fit.level, reason: fit.reason })), installed: Object.keys(preview.installed).length > 0 }
  }
  const notes = await client.notes({ source: ref.source, model: ref.id, limit: scout.notesLimit }, env.signal)
  return {
    ref: refText({ source: ref.source, id: ref.id, version: null, path: null }), name: detail.name, kind: detail.kind, family: detail.family, creator: facts.creator, url: detail.url,
    tags: detail.tags, nsfw: detail.nsfw, downloads: facts.downloads, rating: facts.rating, page: storePage(ref.source, ref.id), text: cardText(detail.card ?? detail.description ?? ''),
    versions: detail.versions.map((item) => ({ id: item.id, name: item.name, base: item.baseModel ?? null, family: item.family, kind: item.kind, triggers: item.triggerWords, published: item.publishedAt?.slice(0, 10) ?? null, earlyAccess: Boolean(item.earlyAccess) })),
    examples, moreExamples: Math.max(0, all.length - examples.length), files: facts.files, version: fits, notes: notes.items,
  }
}

// ---- research notes ----------------------------------------------------------------------------------

/**
 * The research notes about a model (its ref) or the ones whose topic, reasons or prompting mention some words, newest first; adult
 * models' notes only where the workspace allows adult content.
 */
export async function modelNotes(env: ScoutEnv, input: { ref?: string | null; query?: string | null; verdict?: ResearchVerdict | null }): Promise<{ total: number; notes: (ResearchNote & { ref: string })[] }> {
  const query = input.query?.trim()
  if (!input.ref && !query) throw new ScoutProblem('Name a model (its ref) or some words to find notes by.')
  const policies = await env.policies()
  const scout = policies.images.scout
  const client = await env.client({ timeoutMs: scout.researchMs })
  const one = input.ref ? parseModelRef(input.ref) : null
  const [page, nsfw] = await Promise.all([
    client.notes({ ...(query ? { q: query } : {}), ...(one ? { source: one.source, model: one.id } : {}), ...(input.verdict ? { verdict: [input.verdict] } : {}), limit: scout.notesLimit }, env.signal),
    env.nsfw(),
  ])
  const content: ScoutContent = scoutContent('any', nsfw) ?? 'sfw'
  const notes = page.items
    .filter((note) => contentShows(content, note.model ? sourceNsfw(note.model.hit) : sourceNsfw({ nsfw: note.nsfw, name: note.modelName })))
    .map(({ model: _model, ...note }) => ({ ...note, ref: refText({ source: note.source, id: note.modelId, version: null, path: null }) }))
  return { total: page.total, notes }
}

/** Keeps a conclusion about one model in Weightroom's research notes (the same topic again replaces it): who wrote it, what it was judged for, and how to prompt it. */
export async function noteModel(env: ScoutEnv, input: { ref: string; version?: string | null; verdict: ResearchVerdict; topic: string; why: string; prompting?: string | null; strength?: number | null }): Promise<ResearchNote> {
  const ref = parseModelRef(input.ref)
  if (input.topic.length > NOTE_LIMITS.topic || input.why.length > NOTE_LIMITS.text) throw new ScoutProblem(`A note's topic is at most ${NOTE_LIMITS.topic} characters and its reasons ${NOTE_LIMITS.text}.`)
  const policies = await env.policies()
  const client = await env.client({ timeoutMs: policies.images.scout.researchMs })
  return await client.saveNote({
    source: ref.source, modelId: ref.id, ...(input.version ? { versionId: input.version } : {}), author: SCOUT_AUTHOR, topic: input.topic, verdict: input.verdict, text: input.why,
    ...(input.prompting ? { prompting: input.prompting } : {}), ...(input.strength != null ? { strength: input.strength } : {}),
  }, undefined, env.signal)
}
