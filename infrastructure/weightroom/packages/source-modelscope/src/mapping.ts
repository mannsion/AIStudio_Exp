import { familyFromModelScope, kindFromHfTask } from '../../core/mod.ts'
import type {
  Claim, Creator, Format, Kind, License, ModelDetail, ModelScopeModelInfo, ModelScopeSearchHit, ModelVersion, RemoteFile,
  RemoteImage, Resolution, Stats,
} from '../../core/mod.ts'
import {
  compareQuantizations, ggufQuantization, hfVariants, namePrecision, parseHfCard, selectHfFiles,
} from '../../source-huggingface/mod.ts'
import type { ModelScopeModel, ModelScopeRepoFile } from './wire.ts'

const DEFAULT_MS_ORIGIN = 'https://modelscope.cn'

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

function repoOf(model: Pick<ModelScopeModel, 'Path' | 'Name'>): string {
  return `${model.Path}/${model.Name}`
}

function resolveUrl(origin: string, repo: string, commit: string, path: string): string {
  return `${origin}/models/${repo}/resolve/${commit}/${path}`
}

export function toRemoteFile(entry: ModelScopeRepoFile, repo: string, commit: string, origin = DEFAULT_MS_ORIGIN): RemoteFile {
  return {
    path: entry.Path,
    name: nameOf(entry.Path),
    size: entry.Size ?? null,
    sha256: entry.Sha256 || null,
    format: formatFromPath(entry.Path),
    precisionHint: namePrecision(entry.Path) ?? undefined,
    url: resolveUrl(origin, repo, commit, entry.Path),
  }
}

function baseModelsOf(model: Pick<ModelScopeModel, 'BaseModel'>): string[] {
  if (!model.BaseModel) return []
  return (Array.isArray(model.BaseModel) ? model.BaseModel : [model.BaseModel]).filter((b): b is string => Boolean(b?.trim()))
}

function primaryTaskOf(model: Pick<ModelScopeModel, 'Tasks' | 'Tags'>): string | undefined {
  const first = model.Tasks?.find((task) => Boolean(task?.Name))?.Name
  if (first) return first
  for (const tag of model.Tags ?? []) {
    if (kindFromHfTask(tag)) return tag
  }
  return undefined
}

/** Normalize ModelScope's task names (`text-to-image-synthesis`) into Weightroom kind hints. */
function kindFromModelScopeTask(task: string | undefined): Kind | null {
  if (!task) return null
  const lower = task.toLowerCase()
  if (lower === 'text-to-image-synthesis' || lower === 'image-editing' || lower === 'image-to-image') return 'checkpoint'
  if (lower === 'text-to-video-synthesis' || lower === 'image-to-video') return 'checkpoint'
  if (lower === 'text-to-speech' || lower === 'text-to-audio') return 'tts'
  return kindFromHfTask(lower)
}

function familyAndClaimsFor(model: Pick<ModelScopeModel, 'Path' | 'Name' | 'BaseModel' | 'Tags' | 'Libraries' | 'Tasks'>): {
  family: string | null
  claims: Claim[]
} {
  return familyFromModelScope({
    repo: repoOf(model),
    baseModel: baseModelsOf(model),
    tags: model.Tags ?? [],
    libraries: model.Libraries ?? [],
    task: primaryTaskOf(model),
  })
}

function kindFromRepoStructure(
  model: Pick<ModelScopeModel, 'Tags' | 'Libraries' | 'Tasks'>,
  selection: Pick<ReturnType<typeof selectHfFiles>, 'kind' | 'selected'>,
): { kind: Kind | null; claims: Claim[] } {
  const selectionKind = selection.kind
  const lowerTags = (model.Tags ?? []).map((tag) => tag.toLowerCase())
  const libs = (model.Libraries ?? []).map((lib) => lib.toLowerCase())
  const task = primaryTaskOf(model)
  const folderClaim: Claim[] = selectionKind === 'folder' ? [{ attr: 'format', value: 'folder', from: 'modelscope.repoStructure:folder', weight: 0.85 }] : []

  if (selectionKind === 'sharded-safetensors' && selection.selected.some((p) => /(^|\/)diffusion_pytorch_model-\d+-of-\d+\.safetensors$/.test(p))) {
    return { kind: 'diffusion-model', claims: [{ attr: 'kind', value: 'diffusion-model', from: 'modelscope.repoStructure:diffusers-shards', weight: 0.8 }] }
  }
  if (selectionKind === 'gguf') {
    const kind = kindFromModelScopeTask(task) ?? 'llm'
    return { kind, claims: [{ attr: 'kind', value: kind, from: 'modelscope.repoStructure:gguf', weight: 0.8 }] }
  }
  if (selectionKind === 'diffusers') {
    return { kind: 'checkpoint', claims: [{ attr: 'kind', value: 'checkpoint', from: 'modelscope.repoStructure:model_index.json', weight: 0.8 }] }
  }
  if (lowerTags.includes('lora')) {
    return { kind: 'lora', claims: [{ attr: 'kind', value: 'lora', from: 'modelscope.tags:lora', weight: 0.7 }] }
  }
  if (libs.includes('transformers') && (!task || kindFromModelScopeTask(task) === 'llm')) {
    return { kind: 'llm', claims: [{ attr: 'kind', value: 'llm', from: 'modelscope.libraries:transformers', weight: 0.8 }] }
  }
  const fromTask = kindFromModelScopeTask(task)
  if (fromTask) {
    return { kind: fromTask, claims: [...folderClaim, { attr: 'kind', value: fromTask, from: `modelscope.task:${task}`, weight: 0.75 }] }
  }
  return { kind: null, claims: folderClaim }
}

function isoFromEpoch(seconds: number | undefined): string | undefined {
  if (!seconds || !Number.isFinite(seconds)) return undefined
  return new Date(seconds * 1000).toISOString()
}

function toLicense(model: Pick<ModelScopeModel, 'License'>): License | undefined {
  return model.License ? { id: model.License } : undefined
}

function toCreator(model: Pick<ModelScopeModel, 'Path' | 'CreatedBy' | 'Avatar'>): Creator | undefined {
  const name = model.Path || model.CreatedBy
  return name ? { name, ...(model.Avatar ? { avatar: model.Avatar } : {}) } : undefined
}

function toStats(model: Pick<ModelScopeModel, 'Downloads' | 'Stars'>, at = new Date().toISOString()): Stats {
  return { downloads: model.Downloads, likes: model.Stars, at }
}

export function msModelInfo(model: ModelScopeModel, files: readonly ModelScopeRepoFile[] = []): ModelScopeModelInfo {
  const ggufFiles = files.map((file) => file.Path).filter((path) => path.toLowerCase().endsWith('.gguf'))
  const quantizations = [...new Set(ggufFiles.map(ggufQuantization).filter((label): label is string => label !== null))].sort(compareQuantizations)
  const task = primaryTaskOf(model)
  const createdAt = isoFromEpoch(model.CreatedTime)
  const baseModel = baseModelsOf(model)[0]
  return {
    ...(task ? { task } : {}),
    libraries: model.Libraries ?? [],
    ...(model.License ? { license: model.License } : {}),
    ...(baseModel ? { baseModel } : {}),
    quantizations,
    dtypes: [],
    gated: model.IsAccessible === 0,
    ...(createdAt ? { createdAt } : {}),
  }
}

export function toSearchHit(model: ModelScopeModel, _origin = DEFAULT_MS_ORIGIN): ModelScopeSearchHit {
  const repo = repoOf(model)
  const { family } = familyAndClaimsFor(model)
  const task = primaryTaskOf(model)
  const lowerTags = (model.Tags ?? []).map((t) => t.toLowerCase())
  const libs = (model.Libraries ?? []).map((l) => l.toLowerCase())
  const kind: Kind | null = lowerTags.includes('lora')
    ? 'lora'
    : kindFromModelScopeTask(task) ?? (libs.includes('transformers') ? 'llm' : null)
  const coverUrl = model.CoverImages?.[0]?.url
  return {
    source: 'modelscope',
    modelscope: msModelInfo(model),
    id: repo,
    name: repo,
    kind,
    family,
    baseModel: baseModelsOf(model)[0],
    creator: toCreator(model),
    tags: model.Tags ?? [],
    stats: toStats(model),
    thumbnail: coverUrl ? { url: coverUrl, nsfwLevel: 0, kind: 'image' } : undefined,
    nsfw: false,
    updatedAt: isoFromEpoch(model.LastUpdatedTime),
    latest: model.Revision ?? 'master',
  }
}

function cardImageUrls(markdown: string, repo: string, commit: string, origin: string): RemoteImage[] {
  const urls: string[] = []
  const mdImg = /!\[[^\]]*\]\(([^)\s]+)(?:\s+["'][^"']*["'])?\)/g
  let match: RegExpExecArray | null
  while ((match = mdImg.exec(markdown)) !== null) {
    const raw = match[1]
    if (!raw || raw.startsWith('data:')) continue
    try {
      urls.push(new URL(raw).toString())
    } catch {
      urls.push(`${origin}/models/${repo}/resolve/${commit}/${raw.replace(/^\.?\//, '')}`)
    }
  }
  return [...new Set(urls)].map((url) => ({ url, nsfwLevel: 0, kind: 'image' as const }))
}

export function latestCommitOf(model: Pick<ModelScopeModel, 'Revision'>, files: readonly ModelScopeRepoFile[]): string {
  let latest: ModelScopeRepoFile | undefined
  for (const file of files) {
    if (file.Revision && (file.CommittedDate ?? 0) >= (latest?.CommittedDate ?? -1)) latest = file
  }
  if (latest?.Revision) return latest.Revision
  return model.Revision || 'master'
}

export function toModelVersion(
  model: ModelScopeModel,
  blobs: readonly ModelScopeRepoFile[],
  origin = DEFAULT_MS_ORIGIN,
): ModelVersion {
  const repo = repoOf(model)
  const commit = latestCommitOf(model, blobs)
  const { family } = familyAndClaimsFor(model)
  const files = blobs.map((entry) => toRemoteFile(entry, repo, commit, origin))
  const entries = files.map((file) => ({ path: file.path, size: file.size }))
  const selection = selectHfFiles(entries)
  const { kind } = kindFromRepoStructure(model, selection)
  return {
    id: commit,
    name: commit === 'master' ? 'master' : commit.slice(0, 7),
    baseModel: baseModelsOf(model)[0],
    family,
    kind,
    publishedAt: isoFromEpoch(model.LastUpdatedTime),
    triggerWords: model.TriggerWords ?? [],
    files,
    variants: hfVariants(entries),
    images: [],
    earlyAccess: model.IsAccessible === 0,
  }
}

export function toModelDetail(
  model: ModelScopeModel,
  blobs: readonly ModelScopeRepoFile[],
  origin = DEFAULT_MS_ORIGIN,
): ModelDetail {
  const repo = repoOf(model)
  const commit = latestCommitOf(model, blobs)
  const version = toModelVersion(model, blobs, origin)
  const card = model.ReadMeContent?.trim() ? model.ReadMeContent : undefined
  if (card) version.images = cardImageUrls(card, repo, commit, origin)
  return {
    source: 'modelscope',
    id: repo,
    name: repo,
    kind: version.kind,
    family: version.family,
    creator: toCreator(model),
    tags: model.Tags ?? [],
    description: model.Description?.trim() || undefined,
    license: toLicense(model),
    nsfw: false,
    stats: toStats(model),
    versions: [version],
    card,
    url: `${origin}/models/${repo}`,
    modelscope: msModelInfo(model, blobs),
  }
}

export type ModelScopeResolutionInput = {
  repo: string
  commit: string
  model: ModelScopeModel
  blobs: readonly ModelScopeRepoFile[]
  requestedPath?: string
  origin?: string
}

export function toResolution(input: ModelScopeResolutionInput): Resolution {
  const { repo, commit, model, blobs, requestedPath, origin = DEFAULT_MS_ORIGIN } = input
  const files = blobs.map((entry) => toRemoteFile(entry, repo, commit, origin))
  const { family, claims: familyClaims } = familyAndClaimsFor(model)
  const selection = selectHfFiles(files.map((file) => ({ path: file.path, size: file.size })))
  const { kind, claims: kindClaims } = kindFromRepoStructure(model, selection)
  const selected = requestedPath
    ? (files.some((file) => file.path === requestedPath) ? [requestedPath] : [])
    : selection.selected
  const cardText = model.ReadMeContent ?? ''
  const parsed = parseHfCard(cardText)
  const images = cardImageUrls(parsed.markdown, repo, commit, origin)
  return {
    source: { type: 'modelscope', repo, commit, paths: selected },
    name: repo,
    version: commit === 'master' ? 'master' : commit.slice(0, 7),
    kind,
    family,
    files,
    selected,
    meta: {
      card: parsed.markdown || undefined,
      description: model.Description?.trim() || undefined,
      triggerWords: model.TriggerWords ?? [],
      tags: model.Tags ?? [],
      baseModel: baseModelsOf(model)[0],
      license: toLicense(model),
      creator: toCreator(model),
      stats: toStats(model),
      nsfw: false,
      images,
      url: `${origin}/models/${repo}`,
    },
    claims: [...familyClaims, ...kindClaims],
  }
}
