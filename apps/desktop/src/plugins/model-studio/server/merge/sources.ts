import { processSingleton } from '~/server/process-singleton'
import { modelPolicy } from '~/server/models-policy/policy'
import type { ModelPage, ModelTensors, Taxonomy, VariantRecipeInfo, WeightroomClient } from '~/server/weightroom/client'
import type { MergeArchitectureId, MergeComponent, MergeExperiment, MergeSource } from '../../contracts/merge'
import { architectureForFamily } from '../../domain/merge/architectures'
import { compareSources, logicalTensors, quantizedLayout } from '../../domain/merge/compat'
import { layoutSource } from '../../domain/merge/graph'

/**
 * Where an experiment's sources come from: Weightroom's ComfyUI view. Lists the models that can feed a component of the
 * experiment's architecture (converted copies hidden: the source is chosen and the copy is Weightroom's business), reads
 * their tensor headers (cached per file hash) to find blocks, quantized layouts and shape problems, and finds the layers
 * of Weightroom's fast INT8 copy for the family. It also lists a component's tensors for the Tensors tab, reads what a file's
 * own metadata says about how it was merged, and finds the library's model for a source an imported recipe names.
 */

/** One model as Weightroom lists it. */
type ModelSummary = ModelPage['items'][number]

export type SourceFeeds = MergeSource['feeds']
export type SourceOption = MergeSource & { compatible: boolean; problem: string | null }
/** A source before it gets its letter. */
export type SourceDraft = Omit<MergeSource, 'id'>

/** The Weightroom kinds a component is fed by, and the ComfyUI folders its loader reads, best first. */
const KINDS: Record<SourceFeeds, MergeSource['kind'][]> = {
  model: ['diffusion-model', 'checkpoint'], text_encoder: ['text-encoder'], vae: ['vae'], lora: ['lora'],
}
const FOLDERS: Record<MergeSource['kind'], string[]> = {
  'diffusion-model': ['diffusion_models', 'unet'], checkpoint: ['checkpoints'], 'text-encoder': ['text_encoders', 'clip'], vae: ['vae'], lora: ['loras'],
}
/** Key prefixes removed before comparing keys (the recipe's `strip`), per component. */
export const STRIP: Record<MergeComponent, string[]> = { model: ['model.diffusion_model.', 'diffusion_model.'], text_encoder: [], vae: [] }

export const componentOf = (feeds: SourceFeeds): MergeComponent | null => feeds === 'lora' ? null : feeds

const cache = processSingleton('model-studio.merge.tensors', () => new Map<string, Promise<ModelTensors>>())

/** A model's tensor headers, kept per record and file hash until the process ends; a failed read is not kept. */
export function tensorsOf(client: Pick<WeightroomClient, 'tensors'>, record: string, sha256: string | null): Promise<ModelTensors> {
  const key = `${record}:${sha256 ?? ''}`
  let found = cache.get(key)
  if (!found) {
    found = client.tensors(record)
    cache.set(key, found)
    found.catch(() => { if (cache.get(key) === found) cache.delete(key) })
  }
  return found
}

const parentsOf = (taxonomy: Pick<Taxonomy, 'families'>) => {
  const parents = new Map(taxonomy.families.map((family) => [family.id, family.parent ?? null]))
  return (family: string) => parents.get(family) ?? null
}

/** The family and its ancestors, most specific first. */
export function lineageOf(taxonomy: Pick<Taxonomy, 'families'>, family: string | null): string[] {
  const parent = parentsOf(taxonomy)
  const chain: string[] = []
  for (let current = family; current && !chain.includes(current); current = parent(current)) chain.push(current)
  return chain
}

export const architectureOfFamily = (taxonomy: Pick<Taxonomy, 'families'>, family: string | null): MergeArchitectureId => architectureForFamily(family, parentsOf(taxonomy))

/** The link ComfyUI loads a model by, in the folder its kind is read from. */
function linkOf(item: Pick<ModelSummary, 'links'>, kind: MergeSource['kind']) {
  const links = item.links.filter((link) => link.view === 'comfyui')
  return links.find((link) => FOLDERS[kind].includes(link.folder)) ?? links[0] ?? null
}

const kindOf = (summary: Pick<ModelSummary, 'kind'>, feeds: SourceFeeds): MergeSource['kind'] | null => KINDS[feeds].find((kind) => kind === (summary.kind as string)) ?? null

function draftOf(item: ModelSummary, feeds: SourceFeeds, sha256: string | null): SourceDraft | null {
  const kind = kindOf(item, feeds)
  const link = kind ? linkOf(item, kind) : null
  if (!kind || !link) return null
  return {
    record: item.id, sha256, name: item.name, version: item.version ?? null, family: item.family, kind, feeds, folder: link.folder, file: link.name,
    precision: item.precision, quantized: null, size: item.size, triggerWords: item.triggerWords ?? [], mergedFrom: item.mergedFrom?.parents.map((parent) => parent.name) ?? null,
  }
}

/**
 * The Weightroom records a component can be fed by in the library (converted copies hidden), newest names first as Weightroom
 * sorts them. Models the open workspace's NSFW setting hides are left out: Weightroom's own filter is shared by every open
 * workspace, so it cannot narrow this one's.
 */
async function listModels(client: WeightroomClient, feeds: SourceFeeds, limit: number): Promise<ModelSummary[]> {
  const [pages, policy] = await Promise.all([Promise.all(KINDS[feeds].map((kind) => client.models({ view: 'comfyui', kind, sort: 'name', limit }))), modelPolicy()])
  return pages.flatMap((page) => page.items).filter((item) => !item.derivedFrom && policy.allowed(item))
}

/** Everything the picker shows for a component: compatible with the experiment first, with the problem when not. */
export async function sourceOptions(client: WeightroomClient, experiment: MergeExperiment, feeds: SourceFeeds, query: string | undefined, limit: number, checkLimit = 24): Promise<SourceOption[]> {
  const [items, taxonomy] = await Promise.all([listModels(client, feeds, limit), client.taxonomy()])
  const words = (query ?? '').toLowerCase().split(/\s+/).filter(Boolean)
  const used = new Set(experiment.sources.map((source) => source.record))
  const wanted = items.filter((item) => !used.has(item.id) && words.every((word) => `${item.name} ${item.version ?? ''} ${item.family ?? ''}`.toLowerCase().includes(word)))
  const options: SourceOption[] = []
  for (const item of wanted) {
    const draft = draftOf(item, feeds, null)
    if (!draft) continue
    let problem: string | null = null
    if (experiment.architecture && architectureOfFamily(taxonomy, item.family) !== experiment.architecture) problem = `It is a ${item.family ?? 'different'} model, not ${experiment.architecture}.`
    options.push({ ...draft, id: '', compatible: problem === null, problem })
  }
  // the shapes of the first few are compared with the base source's (more would read too many headers for one list)
  const base = experiment.sources.find((source) => source.feeds === feeds && feeds !== 'lora')
  const component = componentOf(feeds)
  if (base && component) {
    const reference = await analysis(client, base).catch(() => null)
    if (reference) {
      const toCheck = options.filter((option) => option.compatible).slice(0, checkLimit)
      for (let at = 0; at < toCheck.length; at += 4) {
        await Promise.all(toCheck.slice(at, at + 4).map(async (option) => {
          const other = await analysis(client, option).catch(() => null)
          if (!other) return
          option.quantized = other.quantized
          const compared = compareSources(reference.logical, other.logical)
          if (!compared.ok) { option.compatible = false; option.problem = describeProblem(compared) }
        }))
      }
    }
  }
  return options.sort((a, b) => Number(b.compatible) - Number(a.compatible))
}

export function describeProblem(compared: { missing: number; extra: number; mismatched: number; examples: string[] }): string {
  const parts = [compared.missing && `${compared.missing} tensors missing`, compared.mismatched && `${compared.mismatched} shapes differ`, compared.extra && `${compared.extra} extra tensors`].filter(Boolean)
  return `${parts.join(', ') || 'The layout differs'}${compared.examples.length ? ` (${compared.examples.slice(0, 3).join(', ')})` : ''}.`
}

/** A library record as a source (no letter yet): its loader name, file hash and, from its headers, its quantized layout. */
export async function buildSource(client: WeightroomClient, record: string, feeds: SourceFeeds): Promise<SourceDraft> {
  const view = await client.model(record)
  if (!(await modelPolicy()).allowed(view.nsfw)) throw new Error(`"${view.record.name}" is hidden by this workspace's NSFW setting.`)
  const model = view.record.files.find((file) => file.role === 'model') ?? view.record.files[0]
  const link = view.record.links.find((candidate) => candidate.view === 'comfyui' && KINDS[feeds].some((kind) => FOLDERS[kind].includes(candidate.folder)))
  if (!link) throw new Error(`"${view.record.name}" is not in the ComfyUI view of the model library, so ComfyUI cannot read it.`)
  const kind = KINDS[feeds].find((candidate) => FOLDERS[candidate].includes(link.folder))!
  const draft: SourceDraft = {
    record, sha256: model?.sha256 ?? null, name: view.record.name, version: view.record.version ?? null, family: view.record.overrides.family ?? view.record.classification.family, kind, feeds,
    folder: link.folder, file: link.name, precision: view.record.classification.precision?.dominant ?? null, quantized: null, size: model?.size ?? 0,
    triggerWords: view.record.triggerWords, mergedFrom: view.record.origin.via === 'merge' ? view.record.origin.parents.map((parent) => parent.name) : null,
  }
  const read = feeds === 'lora' ? null : await analysis(client, draft).catch(() => null)
  return { ...draft, quantized: read?.quantized ?? null }
}

/** A source's logical tensors (quantization side tensors folded into their layer) and its quantized layout. */
export async function analysis(client: Pick<WeightroomClient, 'tensors'>, source: Pick<MergeSource, 'record' | 'sha256' | 'feeds'>) {
  const tensors = await tensorsOf(client, source.record, source.sha256)
  const file = [...tensors.files].sort((a, b) => b.tensors.length - a.tensors.length)[0]
  if (!file) throw new Error('The model has no safetensors file to read.')
  const strip = STRIP[componentOf(source.feeds) ?? 'model']
  return { logical: logicalTensors(file.tensors, strip), quantized: quantizedLayout(file.tensors), precision: file.precision, names: file.tensors.map((tensor) => tensor.name) }
}

/** Why a source cannot be merged with the experiment's base for its component, or null when it can. */
export async function sourceProblem(client: WeightroomClient, experiment: MergeExperiment, source: SourceDraft): Promise<string | null> {
  const taxonomy = await client.taxonomy()
  if (experiment.architecture && architectureOfFamily(taxonomy, source.family) !== experiment.architecture) return `"${source.name}" is a ${source.family ?? 'different'} model, not ${experiment.architecture}.`
  const base = experiment.sources.find((item) => item.feeds === source.feeds && source.feeds !== 'lora')
  if (!base) return null
  const [reference, other] = await Promise.all([analysis(client, base), analysis(client, source)])
  const compared = compareSources(reference.logical, other.logical)
  return compared.ok ? null : `"${source.name}" does not match "${base.name}": ${describeProblem(compared)}`
}

/**
 * The layers of Weightroom's fast INT8 copy for a family (the recipe `int8-convrot`, its family or an ancestor's entry), as
 * the node's `preview.layers` regexes; null when Weightroom has no such recipe for the family (the preview stays full).
 */
export async function previewLayers(client: Pick<WeightroomClient, 'variants' | 'taxonomy'>, family: string | null): Promise<string[] | null> {
  const [recipes, taxonomy] = await Promise.all([client.variants().catch(() => [] as VariantRecipeInfo[]), client.taxonomy().catch(() => null)])
  const recipe = recipes.find((item) => item.id === 'int8-convrot') ?? recipes.find((item) => /int8/i.test(item.id))
  if (!recipe) return null
  for (const candidate of taxonomy ? lineageOf(taxonomy, family) : family ? [family] : []) {
    const entry = recipe.families[candidate]
    if (entry?.layers.length) return entry.layers
  }
  return null
}

export const FAST_COPY_RECIPE = 'int8-convrot'

// ---- Tensors, merge info and library lookups (Merge Exp v2) -----------------------------------

/** One logical tensor of a component's layout source, as the Tensors tab lists it. */
export type TensorEntry = { key: string; shape: number[] | null; quantized: string | null }

const listings = processSingleton('model-studio.merge.listings', () => new Map<string, Promise<TensorEntry[]>>())

/** A source's logical tensors as a list, kept per record and file hash until the process ends; a failed read is not kept. */
function listingOf(client: Pick<WeightroomClient, 'tensors'>, source: Pick<MergeSource, 'record' | 'sha256' | 'feeds'>): Promise<TensorEntry[]> {
  const key = `${source.record}:${source.sha256 ?? ''}:${source.feeds}`
  let found = listings.get(key)
  if (!found) {
    found = analysis(client, source).then((read) => [...read.logical].map(([name, entry]) => ({ key: name, shape: entry.shape, quantized: entry.quantized })))
    listings.set(key, found)
    found.catch(() => { if (listings.get(key) === found) listings.delete(key) })
  }
  return found
}

const RECIPE_PART = { model: 'model', text_encoder: 'textEncoder', vae: 'vae' } as const

/**
 * The logical tensors of each component's layout source (the source whose key layout the merge follows; before the recipe
 * says, the first source that feeds the component). A component whose headers cannot be read is left out.
 */
export async function tensorListings(client: Pick<WeightroomClient, 'tensors'>, experiment: MergeExperiment): Promise<Partial<Record<MergeComponent, TensorEntry[]>>> {
  const listed: Partial<Record<MergeComponent, TensorEntry[]>> = {}
  await Promise.all((Object.keys(RECIPE_PART) as MergeComponent[]).map(async (component) => {
    const part = experiment.recipe?.[RECIPE_PART[component]]
    const letter = part && part.mode !== 'engine' ? layoutSource(part) : null
    const source = experiment.sources.find((item) => item.id === letter) ?? experiment.sources.find((item) => item.feeds === component)
    if (!source) return
    const entries = await listingOf(client, source).catch(() => null)
    if (entries) listed[component] = entries
  }))
  return listed
}

/** What a file's own safetensors metadata says about how it was merged (AIStudio's `aistudio.merge`, or `merge_method` and `source_*` keys of other tools), else null. */
export function mergeInfoOf(metadata: Record<string, string> | undefined): string | null {
  if (!metadata) return null
  const own = metadata['aistudio.merge']
  if (own) {
    try {
      const found = JSON.parse(own) as { summary?: unknown; parents?: { name?: unknown }[] }
      const summary = typeof found.summary === 'string' ? found.summary : null
      const parents = (found.parents ?? []).map((parent) => parent.name).filter((name): name is string => typeof name === 'string')
      const text = [summary, parents.length ? `from ${parents.join(', ')}` : null].filter(Boolean).join(' · ')
      if (text) return text
    } catch {
      return own.slice(0, 400)
    }
  }
  const method = metadata.merge_method ?? metadata['merge.method'] ?? metadata.merge_type
  const parents = Object.entries(metadata).filter(([key]) => /^(source|merge_source|parent)[_.\-]?/i.test(key)).map(([, value]) => value).filter(Boolean)
  if (!method && !parents.length) return null
  return [method ? `Merged with ${method}` : 'Merged', parents.length ? `from ${parents.join(', ')}` : null].filter(Boolean).join(' ')
}

/** Each source's merge info (by letter) from its file's metadata; null where the file says nothing or cannot be read. */
export async function mergeInfoBySource(client: Pick<WeightroomClient, 'tensors'>, sources: readonly MergeSource[]): Promise<Record<string, string | null>> {
  const found = await Promise.all(sources.map(async (source) => {
    const tensors = await tensorsOf(client, source.record, source.sha256).catch(() => null)
    const file = tensors ? [...tensors.files].sort((a, b) => b.tensors.length - a.tensors.length)[0] : null
    return [source.id, mergeInfoOf(file?.metadata)] as const
  }))
  return Object.fromEntries(found)
}

/** The comfyui-view models a source can come from, each with the component it feeds (converted copies hidden). */
export async function libraryIndex(client: WeightroomClient, limit: number): Promise<{ item: ModelSummary; feeds: SourceFeeds }[]> {
  const feeds = ['model', 'text_encoder', 'vae', 'lora'] as const
  const lists = await Promise.all(feeds.map(async (kind) => (await listModels(client, kind, limit)).map((item) => ({ item, feeds: kind as SourceFeeds }))))
  return lists.flat()
}

const fileHash = async (client: Pick<WeightroomClient, 'model'>, record: string) => {
  const view = await client.model(record).catch(() => null)
  return (view?.record.files.find((file) => file.role === 'model') ?? view?.record.files[0])?.sha256 ?? null
}

export type LibraryMatch = { record: string; feeds: SourceFeeds; /** the very file (same hash), not just a model of the same name */ exact: boolean }

/**
 * The library's model for a source a recipe names: the record it names when its file is the one (hash), else a model whose
 * file has the hash (among those of the same name), else a model of the same name (not exact). Null when Weightroom has none.
 */
export async function findLibrarySource(
  client: Pick<WeightroomClient, 'model'>, index: readonly { item: ModelSummary; feeds: SourceFeeds }[], wanted: { name: string; record: string | null; sha256: string | null },
): Promise<LibraryMatch | null> {
  const named = index.filter((entry) => entry.item.name.trim().toLowerCase() === wanted.name.trim().toLowerCase())
  const own = wanted.record ? index.find((entry) => entry.item.id === wanted.record) : undefined
  const known = own ? [own, ...named.filter((entry) => entry !== own)] : named
  if (own && !wanted.sha256) return { record: own.item.id, feeds: own.feeds, exact: true }
  if (wanted.sha256) {
    for (const entry of known.slice(0, 12)) {
      if (await fileHash(client, entry.item.id) === wanted.sha256) return { record: entry.item.id, feeds: entry.feeds, exact: true }
    }
  }
  const first = known[0]
  return first ? { record: first.item.id, feeds: first.feeds, exact: false } : null
}
