import { familyFromHf, HF_NSFW_TAGS, HF_RELATIONS, kindFromHfTask } from '../../core/mod.ts'
import type {
  Claim, Creator, Format, HfModelInfo, HfRelation, HfSearchHit, Kind, License, ModelDetail, ModelVersion, RemoteFile, RemoteImage, Resolution,
  Stats,
} from '../../core/mod.ts'
import { normalizeSafetensorsDtype } from '../../formats/mod.ts'
import type { ParsedCard } from './card.ts'
import { extractCardImageUrls } from './card.ts'
import { compareQuantizations, ggufQuantization, isProjector } from './quantization.ts'
import { selectHfFiles } from './selection.ts'
import { hfVariants } from './variants.ts'
import type { HfModel, HfSibling, HfTreeEntry } from './wire.ts'

/** The real Hub — the default so direct/unit-level calls (no source configured) still produce
 *  real, human-followable URLs; `client.ts` always passes its own configured origin explicitly
 *  (which matters for tests: a fake server's URLs must point back at itself, not huggingface.co). */
const DEFAULT_HF_ORIGIN = 'https://huggingface.co'

function formatFromPath(path: string): Format {
  const lower = path.toLowerCase()
  if (lower.endsWith('.safetensors')) return 'safetensors'
  if (lower.endsWith('.gguf')) return 'gguf'
  if (lower.endsWith('.onnx')) return 'onnx'
  if (lower.endsWith('.bin') || lower.endsWith('.pt') || lower.endsWith('.ckpt') || lower.endsWith('.pth')) return 'pickle'
  return 'other'
}

function nameOf(path: string): string {
  const slash = path.lastIndexOf('/')
  return slash === -1 ? path : path.slice(slash + 1)
}

function resolveUrl(origin: string, repo: string, commit: string, path: string): string {
  return `${origin}/${repo}/resolve/${commit}/${path}`
}

export function toRemoteFileFromTree(entry: HfTreeEntry, repo: string, commit: string, origin = DEFAULT_HF_ORIGIN): RemoteFile {
  return {
    path: entry.path,
    name: nameOf(entry.path),
    size: entry.size ?? entry.lfs?.size ?? null,
    sha256: entry.lfs?.oid ?? null,
    // the git blob SHA-1 only identifies real content for a file git tracks directly — an LFS
    // file's blob is its *pointer* text, not the bytes we'd actually download, so it's omitted.
    gitOid: entry.lfs ? undefined : entry.oid,
    xetHash: entry.xetHash,
    format: formatFromPath(entry.path),
    url: resolveUrl(origin, repo, commit, entry.path),
  }
}

/** `GET /api/models/{repo}?blobs=true` siblings: name, size and (LFS files) sha256; without `blobs` only the name. */
export function toRemoteFileFromSibling(sibling: HfSibling, repo: string, commit: string, origin = DEFAULT_HF_ORIGIN): RemoteFile {
  return {
    path: sibling.rfilename,
    name: nameOf(sibling.rfilename),
    size: sibling.size ?? sibling.lfs?.size ?? null,
    sha256: sibling.lfs?.sha256 ?? null,
    format: formatFromPath(sibling.rfilename),
    url: resolveUrl(origin, repo, commit, sibling.rfilename),
  }
}

function baseModelOf(model: Pick<HfModel, 'cardData'>): string | undefined {
  const base = model.cardData?.base_model
  return Array.isArray(base) ? base[0] : base
}

function familyAndClaimsFor(model: Pick<HfModel, 'id' | 'cardData' | 'tags' | 'pipeline_tag' | 'library_name'>): { family: string | null; claims: Claim[] } {
  return familyFromHf({
    repo: model.id,
    baseModel: model.cardData?.base_model,
    tags: model.tags,
    pipelineTag: model.pipeline_tag,
    libraryName: model.library_name,
  })
}

/**
 * A light, repo-structure kind guess (compatibility.md §4: "HF repo structure" evidence, weight
 * 0.8) from artifact detection plus an explicit `lora` Hub tag (weight 0.6, a tag-only hint) — not
 * full classification (that's `core.classify`), just what this source itself can claim.
 */
function kindFromRepoStructure(
  model: Pick<HfModel, 'tags' | 'library_name' | 'pipeline_tag'>, selection: Pick<ReturnType<typeof selectHfFiles>, 'kind' | 'selected'>,
): { kind: Kind | null; claims: Claim[] } {
  const selectionKind = selection.kind
  const lowerTags = (model.tags ?? []).map((t) => t.toLowerCase())
  const folderClaim: Claim[] = selectionKind === 'folder' ? [{ attr: 'format', value: 'folder', from: 'hf.repoStructure:folder', weight: 0.85 }] : []
  // a diffusers network split in shards is a whole model, never a LoRA, whatever the Hub tags say
  if (selectionKind === 'sharded-safetensors' && selection.selected.some((path) => /(^|\/)diffusion_pytorch_model-\d+-of-\d+\.safetensors$/.test(path))) {
    return { kind: 'diffusion-model', claims: [{ attr: 'kind', value: 'diffusion-model', from: 'hf.repoStructure:diffusers-shards', weight: 0.8 }] }
  }
  if (selectionKind === 'gguf') {
    // GGUF holds LLMs (llama.cpp) and quantized diffusion models (ComfyUI-GGUF): the Hub task tells which
    const kind = kindFromHfTask(model.pipeline_tag) ?? 'llm'
    return { kind, claims: [{ attr: 'kind', value: kind, from: 'hf.repoStructure:gguf', weight: 0.8 }] }
  }
  if (selectionKind === 'diffusers') {
    return { kind: 'checkpoint', claims: [{ attr: 'kind', value: 'checkpoint', from: 'hf.repoStructure:model_index.json', weight: 0.8 }] }
  }
  if (lowerTags.includes('qwen3_tts_tokenizer_12hz')) {
    return { kind: 'audio-encoder', claims: [...folderClaim, { attr: 'kind', value: 'audio-encoder', from: 'hf.tags:qwen3_tts_tokenizer_12hz', weight: 0.85 }] }
  }
  if (model.library_name === 'qwen-tts' || lowerTags.includes('qwen3_tts') || kindFromHfTask(model.pipeline_tag) === 'tts') {
    return { kind: 'tts', claims: [...folderClaim, { attr: 'kind', value: 'tts', from: model.pipeline_tag ? `hf.task:${model.pipeline_tag}` : 'hf.tags:qwen3_tts', weight: 0.8 }] }
  }
  if (kindFromHfTask(model.pipeline_tag) === 'audio-encoder') {
    return { kind: 'audio-encoder', claims: [...folderClaim, { attr: 'kind', value: 'audio-encoder', from: `hf.task:${model.pipeline_tag}`, weight: 0.75 }] }
  }
  // `library_name: transformers` safetensors models are language models (kind `llm` covers
  // "GGUF / safetensors language models" per compatibility.md §1) — independent of file layout,
  // so this also fires for a bare search hit with no tree to run artifact detection against —
  // unless the Hub task says it is something else (a classifier, an embedder).
  if (model.library_name === 'transformers' && (!model.pipeline_tag || kindFromHfTask(model.pipeline_tag) === 'llm')) {
    return { kind: 'llm', claims: [{ attr: 'kind', value: 'llm', from: 'hf.library_name:transformers', weight: 0.8 }] }
  }
  if (lowerTags.includes('lora')) {
    return { kind: 'lora', claims: [{ attr: 'kind', value: 'lora', from: 'hf.tags:lora', weight: 0.6 }] }
  }
  return { kind: null, claims: folderClaim }
}

function toLicense(model: Pick<HfModel, 'cardData'>): License | undefined {
  return model.cardData?.license ? { id: model.cardData.license } : undefined
}

function toCreator(model: Pick<HfModel, 'author'>): Creator | undefined {
  return model.author ? { name: model.author } : undefined
}

function toStats(model: Pick<HfModel, 'downloads' | 'likes'>, at = new Date().toISOString()): Stats {
  return { downloads: model.downloads, likes: model.likes, at }
}

const RELATIONS = new Set<string>(HF_RELATIONS.map((relation) => relation.id))

/**
 * What a repo derives from, with how: the Hub's computed `base_model:<relation>:<repo>` tags (and
 * plain `base_model:<repo>`), else the card's `base_model`/`base_model_relation`.
 */
export function hfBaseModels(model: Pick<HfModel, 'tags' | 'cardData'>): HfModelInfo['baseModels'] {
  const found = new Map<string, HfRelation | undefined>()
  for (const tag of model.tags ?? []) {
    if (!tag.startsWith('base_model:')) continue
    const rest = tag.slice('base_model:'.length)
    const colon = rest.indexOf(':')
    const relation = colon > 0 ? rest.slice(0, colon) : ''
    if (colon > 0 && RELATIONS.has(relation)) found.set(rest.slice(colon + 1), relation as HfRelation)
    else if (!found.has(rest)) found.set(rest, undefined)
  }
  if (found.size === 0) {
    const card = model.cardData
    const bases = card?.base_model == null ? [] : Array.isArray(card.base_model) ? card.base_model : [card.base_model]
    const relation = card?.base_model_relation && RELATIONS.has(card.base_model_relation) ? card.base_model_relation as HfRelation : undefined
    for (const repo of bases) found.set(repo, relation)
  }
  return [...found].map(([repo, relation]) => (relation ? { repo, relation } : { repo }))
}

/** Dtypes holding at least 1% of the parameters, most first, normalized ('bf16', 'fp8-e4m3fn'). */
function weightDtypes(parameters: Record<string, number> | undefined): string[] {
  const entries = Object.entries(parameters ?? {})
  const total = entries.reduce((sum, [, count]) => sum + count, 0)
  return entries.filter(([, count]) => total > 0 && count / total >= 0.01).sort((a, b) => b[1] - a[1]).map(([dtype]) => normalizeSafetensorsDtype(dtype))
}

/** The Hub's facts about a repo: task, library, size, the GGUF quants and dtypes it offers, relations. */
export function hfModelInfo(model: HfModel): HfModelInfo {
  const ggufFiles = (model.siblings ?? []).map((sibling) => sibling.rfilename).filter((path) => path.toLowerCase().endsWith('.gguf') && !isProjector(path))
  const quantizations = [...new Set(ggufFiles.map(ggufQuantization).filter((label): label is string => label !== null))].sort(compareQuantizations)
  const license = model.cardData?.license ?? model.tags?.find((tag) => tag.startsWith('license:'))?.slice('license:'.length)
  const task = model.pipeline_tag ?? model.cardData?.pipeline_tag
  const library = model.library_name ?? model.cardData?.library_name
  const parameters = model.safetensors?.total ?? model.gguf?.total
  return {
    ...(task ? { task } : {}),
    ...(library ? { library } : {}),
    ...(parameters ? { parameters } : {}),
    quantizations,
    dtypes: weightDtypes(model.safetensors?.parameters),
    ...(model.trendingScore != null ? { trending: model.trendingScore } : {}),
    gated: model.gated === true || model.gated === 'auto' || model.gated === 'manual',
    ...(model.createdAt ? { createdAt: model.createdAt } : {}),
    ...(license ? { license } : {}),
    baseModels: hfBaseModels(model),
    ...(model.gguf?.architecture ? { architecture: model.gguf.architecture } : {}),
  }
}

const IMAGE_URL = /\.(png|jpe?g|webp|gif)(\?.*)?$/i

/** The card's first example output image (its `widget`), resolved against the repo — the only picture a listing has. */
function widgetImage(model: HfModel, origin: string): RemoteImage | undefined {
  for (const example of model.cardData?.widget ?? []) {
    const url = example?.output?.url
    if (typeof url !== 'string' || !IMAGE_URL.test(url)) continue
    let absolute: string
    try {
      absolute = new URL(url).toString()
    } catch {
      absolute = `${origin}/${model.id}/resolve/${model.sha ?? 'main'}/${url.replace(/^\.?\//, '')}`
    }
    return { url: absolute, nsfwLevel: 0, kind: 'image' }
  }
  return undefined
}

/** The Hub marks some repos not-for-all-audiences; nothing finer. */
function isNsfw(model: Pick<HfModel, 'tags'>): boolean {
  return (model.tags ?? []).some((tag) => HF_NSFW_TAGS.includes(tag.toLowerCase()))
}

export function toSearchHit(model: HfModel, origin = DEFAULT_HF_ORIGIN): HfSearchHit {
  const { family } = familyAndClaimsFor(model)
  // the listing names the repo's files (`expand[]=siblings`), enough for the repo-structure kind
  const selection = selectHfFiles((model.siblings ?? []).map((sibling) => ({ path: sibling.rfilename, size: sibling.size ?? null })))
  const { kind } = kindFromRepoStructure(model, selection)
  return {
    source: 'hf',
    hf: hfModelInfo(model),
    id: model.id,
    name: model.id,
    kind,
    family,
    baseModel: baseModelOf(model),
    creator: toCreator(model),
    tags: model.tags ?? [],
    stats: toStats(model),
    thumbnail: widgetImage(model, origin),
    nsfw: isNsfw(model),
    updatedAt: model.lastModified,
    latest: model.sha,
  }
}

function triggerWordsFrom(model: Pick<HfModel, 'cardData'>): string[] {
  const prompt = model.cardData?.instance_prompt
  return typeof prompt === 'string' && prompt.length > 0 ? [prompt] : []
}

export function toModelVersion(model: HfModel, origin = DEFAULT_HF_ORIGIN): ModelVersion {
  const { family } = familyAndClaimsFor(model)
  const commit = model.sha ?? 'main'
  const files = (model.siblings ?? []).map((s) => toRemoteFileFromSibling(s, model.id, commit, origin))
  const entries = files.map((f) => ({ path: f.path, size: f.size }))
  const selection = selectHfFiles(entries)
  const { kind } = kindFromRepoStructure(model, selection)
  return {
    id: commit,
    name: commit === 'main' ? 'main' : commit.slice(0, 7),
    baseModel: baseModelOf(model),
    family,
    kind,
    publishedAt: model.lastModified,
    triggerWords: triggerWordsFrom(model),
    files,
    variants: hfVariants(entries),
    images: [],
    description: undefined,
    earlyAccess: model.gated === true || model.gated === 'auto' || model.gated === 'manual',
  }
}

/** The images a model card shows (sample outputs, comparisons), as the version's gallery and the record's media. */
function cardImages(markdown: string, repo: string, commit: string): RemoteImage[] {
  return extractCardImageUrls(markdown, repo, commit).map((url) => ({ url, nsfwLevel: 0, kind: 'image' }))
}

export function toModelDetail(model: HfModel, cardMarkdown?: string, origin = DEFAULT_HF_ORIGIN): ModelDetail {
  const { family } = familyAndClaimsFor(model)
  const commit = model.sha ?? 'main'
  const files = (model.siblings ?? []).map((s) => toRemoteFileFromSibling(s, model.id, commit, origin))
  const selection = selectHfFiles(files.map((f) => ({ path: f.path, size: f.size })))
  const { kind } = kindFromRepoStructure(model, selection)
  const version = toModelVersion(model, origin)
  if (cardMarkdown) version.images = cardImages(cardMarkdown, model.id, commit)
  return {
    source: 'hf',
    id: model.id,
    name: model.id,
    kind,
    family,
    creator: toCreator(model),
    tags: model.tags ?? [],
    description: undefined,
    license: toLicense(model),
    nsfw: isNsfw(model),
    stats: toStats(model),
    versions: [version],
    card: cardMarkdown,
    url: `${origin}/${model.id}`,
    hf: hfModelInfo(model),
  }
}

export type HfResolutionInput = {
  repo: string
  commit: string
  model: HfModel
  /** the repo tree at `commit`, already filtered to `type: 'file'` entries */
  tree: HfTreeEntry[]
  card: ParsedCard
  /** a user-chosen single file, overriding the default artifact-detection selection */
  requestedPath?: string
  /** the Hub origin file URLs are built against — defaults to the real Hub; a source pointed at a
   *  test/mirror baseUrl passes its own so `RemoteFile.url` is actually fetchable from there. */
  origin?: string
}

export function toResolution(input: HfResolutionInput): Resolution {
  const { repo, commit, model, tree, card, requestedPath, origin = DEFAULT_HF_ORIGIN } = input
  const files = tree.map((entry) => toRemoteFileFromTree(entry, repo, commit, origin))
  const { family, claims: familyClaims } = familyAndClaimsFor(model)
  const selection = selectHfFiles(tree.map((e) => ({ path: e.path, size: e.size ?? e.lfs?.size ?? null })))
  const { kind, claims: kindClaims } = kindFromRepoStructure(model, selection)

  const selected = requestedPath
    ? (files.some((f) => f.path === requestedPath) ? [requestedPath] : [])
    : selection.selected

  const images = cardImages(card.markdown, repo, commit)

  return {
    source: { type: 'hf', repo, commit, paths: selected },
    name: repo,
    version: commit.slice(0, 7), // for display, like git; the full commit is in source.commit
    kind,
    family,
    files,
    selected,
    meta: {
      card: card.markdown,
      triggerWords: triggerWordsFrom(model),
      tags: model.tags ?? [],
      baseModel: baseModelOf(model),
      license: toLicense(model),
      creator: toCreator(model),
      stats: toStats(model),
      nsfw: isNsfw(model),
      images,
      url: `${origin}/${repo}`,
    },
    claims: [...familyClaims, ...kindClaims],
  }
}
