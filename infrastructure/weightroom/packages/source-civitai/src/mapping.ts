/// <reference path="./turndown.d.ts" />
import TurndownService from 'turndown'
import {
  airFor, familyFromCivitaiBaseModel, kindFromCivitaiType,
} from '../../core/mod.ts'
import type {
  CivitaiModelInfo, CivitaiSearchHit, Claim, Creator, Format, License, ModelDetail, ModelVersion, Resolution, Stats,
} from '../../core/mod.ts'
import { selectCivitaiFiles } from './selection.ts'
import type {
  CivitaiFile, CivitaiGalleryImage, CivitaiImage, CivitaiModel, CivitaiModelVersionDetail, CivitaiModelVersionSummary,
} from './wire.ts'
import type { RemoteFile, RemoteImage } from '../../core/mod.ts'

const turndown = new TurndownService({ headingStyle: 'atx', codeBlockStyle: 'fenced' })

/** Civitai description/version-description HTML → markdown, used as the card (design.md §6). */
export function civitaiHtmlToMarkdown(html: string): string {
  return turndown.turndown(html).trim()
}

function formatFromCivitaiFile(file: CivitaiFile): Format {
  const metaFormat = file.metadata?.format?.toLowerCase()
  if (metaFormat === 'safetensor') return 'safetensors'
  if (metaFormat === 'pickletensor') return 'pickle'
  const name = file.name.toLowerCase()
  if (name.endsWith('.safetensors')) return 'safetensors'
  if (name.endsWith('.gguf')) return 'gguf'
  if (name.endsWith('.onnx')) return 'onnx'
  if (name.endsWith('.ckpt') || name.endsWith('.pt') || name.endsWith('.pth') || name.endsWith('.bin')) return 'pickle'
  return 'other'
}

export function toRemoteFile(file: CivitaiFile): RemoteFile {
  return {
    path: file.name,
    name: file.name,
    size: file.sizeKB != null ? Math.round(file.sizeKB * 1024) : null,
    sha256: file.hashes?.SHA256 ? file.hashes.SHA256.toLowerCase() : null,
    format: formatFromCivitaiFile(file),
    precisionHint: file.metadata?.fp,
    sizeTag: file.metadata?.size,
    primary: file.primary,
    pickleScan: file.pickleScanResult,
    virusScan: file.virusScanResult,
    fileId: file.id,
    url: file.downloadUrl,
  }
}

export function toRemoteImage(image: CivitaiImage): RemoteImage {
  return {
    url: image.url,
    width: image.width,
    height: image.height,
    nsfwLevel: image.nsfwLevel ?? 0,
    kind: image.type === 'video' ? 'video' : 'image',
    meta: image.meta ?? undefined,
  }
}

/** A gallery image (`GET /api/v1/images`) as a RemoteImage: its numeric level is `browsingLevel`. */
export function toGalleryImage(image: CivitaiGalleryImage): RemoteImage {
  const nsfwLevel = typeof image.nsfwLevel === 'number' ? image.nsfwLevel : image.browsingLevel
  return toRemoteImage({ ...image, nsfwLevel })
}

/** A Civitai image URL at `width` pixels instead of the original (`…/<key>/<uuid>/original=true/<file>` → `…/width=450/<file>`); a video becomes a still JPEG of its first frame. Other URLs stay as they are. */
export function civitaiImageWidth(url: string, width: number): string {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return url
  }
  const segments = parsed.pathname.split('/')
  if (parsed.hostname !== 'image.civitai.com' || segments.length !== 5) return url
  segments[3] = /\.(mp4|webm|mov)$/i.test(segments[4]) ? `anim=false,transcode=true,width=${width}` : `width=${width}`
  parsed.pathname = segments.join('/')
  return parsed.toString()
}

/** A rendition for showing in a page: resized, and videos as a still (so `kind` is image). */
function displayImage(image: CivitaiImage, width: number): RemoteImage {
  return { ...toRemoteImage(image), url: civitaiImageWidth(image.url, width), kind: 'image' }
}

function toLicense(model: Pick<CivitaiModel, 'allowCommercialUse' | 'allowDerivatives' | 'allowNoCredit' | 'allowDifferentLicense'>): License | undefined {
  const { allowCommercialUse, allowDerivatives, allowNoCredit, allowDifferentLicense } = model
  if (allowCommercialUse == null && allowDerivatives == null && allowNoCredit == null && allowDifferentLicense == null) return undefined
  return {
    commercialUse: allowCommercialUse,
    derivatives: allowDerivatives,
    credit: allowNoCredit == null ? undefined : !allowNoCredit,
    differentLicense: allowDifferentLicense,
  }
}

function toCreator(creator: CivitaiModel['creator']): Creator | undefined {
  if (!creator?.username) return undefined
  return { name: creator.username, avatar: creator.image ?? undefined }
}

function toStats(stats: CivitaiModel['stats'] | undefined, at = new Date().toISOString()): Stats | undefined {
  if (!stats) return undefined
  return {
    downloads: stats.downloadCount,
    likes: stats.thumbsUpCount,
    rating: stats.rating,
    ratingCount: stats.ratingCount,
    at,
  }
}

/** Early Access (until a date) or paid-only — Civitai's `paidAccess`, or the older `availability: 'EarlyAccess'`. */
function accessOf(version: CivitaiModelVersionSummary | undefined): CivitaiModelInfo['access'] {
  if (!version) return undefined
  if (version.paidAccess) {
    return version.paidAccess.permanent
      ? { kind: 'paid' }
      : { kind: 'early', ...(version.paidAccess.endsAt ? { endsAt: version.paidAccess.endsAt } : {}) }
  }
  return version.availability === 'EarlyAccess' ? { kind: 'early' } : undefined
}

/** What Civitai itself says about a model: its type, base models (latest version's first) and whether the latest version is gated. */
export function civitaiModelInfo(model: CivitaiModel): CivitaiModelInfo {
  const latest = model.modelVersions[0] as CivitaiModelVersionSummary | undefined
  const baseModels = [...new Set([latest?.baseModel, ...(model.baseModels ?? []), ...model.modelVersions.map((version) => version.baseModel)])]
    .filter((label): label is string => Boolean(label))
  const access = accessOf(latest)
  return {
    type: model.type,
    baseModels,
    ...(access ? { access } : {}),
    ...(latest ? { version: latest.name, publishedAt: latest.publishedAt } : {}),
  }
}

export function toSearchHit(model: CivitaiModel): CivitaiSearchHit {
  const latest = model.modelVersions[0] as CivitaiModelVersionSummary | undefined
  const kindMatch = kindFromCivitaiType(model.type)
  const family = latest?.baseModel ? familyFromCivitaiBaseModel(latest.baseModel) : null
  const image = latest?.images?.[0]
  return {
    source: 'civitai',
    civitai: civitaiModelInfo(model),
    id: String(model.id),
    name: model.name,
    kind: kindMatch?.kind ?? null,
    family,
    baseModel: latest?.baseModel,
    creator: toCreator(model.creator),
    tags: model.tags ?? [],
    stats: toStats(model.stats),
    thumbnail: image ? displayImage(image, 450) : undefined,
    nsfw: model.nsfw ?? false,
    updatedAt: undefined, // Civitai's model list/detail carries no model-level updatedAt
    latest: latest ? String(latest.id) : undefined,
  }
}

function toModelVersionFromSummary(model: CivitaiModel, version: CivitaiModelVersionSummary): ModelVersion {
  const kindMatch = kindFromCivitaiType(model.type)
  const family = version.baseModel ? familyFromCivitaiBaseModel(version.baseModel) : null
  return {
    id: String(version.id),
    name: version.name,
    baseModel: version.baseModel,
    family,
    kind: kindMatch?.kind ?? null,
    publishedAt: version.publishedAt,
    // Present on `GET /models?...` search results, absent on `GET /models/{id}` detail —
    // see the CivitaiModelVersionSummary doc comment. Use it when the endpoint gave it to us.
    triggerWords: version.trainedWords ?? [],
    files: (version.files ?? []).map(toRemoteFile),
    // for display: a 1024px rendition (installs keep the originals, see toResolution)
    images: (version.images ?? []).map((image) => displayImage(image, 1024)),
    description: version.description ? civitaiHtmlToMarkdown(version.description) : undefined,
    earlyAccess: accessOf(version) !== undefined,
  }
}

export function toModelDetail(model: CivitaiModel): ModelDetail {
  const kindMatch = kindFromCivitaiType(model.type)
  const latest = model.modelVersions[0] as CivitaiModelVersionSummary | undefined
  const family = latest?.baseModel ? familyFromCivitaiBaseModel(latest.baseModel) : null
  return {
    source: 'civitai',
    id: String(model.id),
    name: model.name,
    kind: kindMatch?.kind ?? null,
    family,
    creator: toCreator(model.creator),
    tags: model.tags ?? [],
    description: undefined,
    license: toLicense(model),
    nsfw: model.nsfw ?? false,
    stats: toStats(model.stats),
    versions: model.modelVersions.map((version) => toModelVersionFromSummary(model, version)),
    card: civitaiFullCard(model, latest?.id, '(latest)'),
    url: `https://civitai.com/models/${model.id}`,
    civitai: civitaiModelInfo(model),
  }
}

/**
 * Builds a `Resolution` from the richer `model-versions/{id}` (or by-hash) shape, backfilled with
 * the model-level fields it doesn't carry (license, creator, full tag list) from `GET /models/{id}`.
 */
export function toResolution(version: CivitaiModelVersionDetail, model: CivitaiModel, requestedFileId?: number): Resolution {
  const kindMatch = kindFromCivitaiType(model.type)
  const family = version.baseModel ? familyFromCivitaiBaseModel(version.baseModel) : null
  const files = (version.files ?? []).map(toRemoteFile)

  const claims: Claim[] = []
  if (kindMatch) {
    claims.push({ attr: 'kind', value: kindMatch.kind, from: 'civitai.type', weight: 0.9 })
    if (kindMatch.variant) claims.push({ attr: 'variant', value: kindMatch.variant, from: 'civitai.type', weight: 0.9 })
  }
  if (family) claims.push({ attr: 'family', value: family, from: 'civitai.baseModel', weight: 0.8 })

  let selected: string[]
  if (requestedFileId != null) {
    const match = files.find((f) => f.fileId === requestedFileId)
    selected = match ? [match.path] : []
  } else {
    selected = selectCivitaiFiles(files)
  }
  const selectedFileIds = files
    .filter((f) => selected.includes(f.path))
    .map((f) => f.fileId)
    .filter((id): id is number => id != null)

  const air = version.air || (kindMatch ? airFor(kindMatch.kind, family, version.modelId, version.id) : undefined)

  return {
    source: {
      type: 'civitai',
      modelId: version.modelId,
      versionId: version.id,
      fileIds: selectedFileIds.length ? selectedFileIds : undefined,
      air,
    },
    name: model.name,
    version: version.name,
    kind: kindMatch?.kind ?? null,
    family,
    files,
    selected,
    meta: {
      // The model's own description, then every version's notes (this one marked installed) and a Details block.
      card: civitaiFullCard(model, version.id, '(installed)', { [version.id]: version.description }),
      description: firstParagraph(model.description ? civitaiHtmlToMarkdown(model.description) : undefined),
      triggerWords: version.trainedWords ?? [],
      tags: model.tags ?? [],
      baseModel: version.baseModel,
      license: toLicense(model),
      creator: toCreator(model.creator),
      stats: toStats(version.stats ?? model.stats),
      nsfw: model.nsfw ?? false,
      images: (version.images ?? []).map(toRemoteImage),
      url: `https://civitai.com/models/${version.modelId}?modelVersionId=${version.id}`,
    },
    claims,
  }
}

/**
 * The whole readable page: the model description, then EVERY version's notes under `## <name>`
 * (`highlightVersionId` moved first and marked with `highlightLabel`, e.g. "(installed)" or
 * "(latest)"), then a `## Details` block (base model, trigger words, clip skip/settings per
 * version). Used for both an installed record's card and a live `ModelDetail.card` (mapping.ts
 * doc comment / docs/design.md §6) — one composition either way.
 *
 * `model.modelVersions` (from `GET /models/{id}`) carries every version but, per Civitai's own
 * inconsistency (see `CivitaiModelVersionSummary`'s doc comment), no per-version `description` —
 * only the richer `GET /model-versions/{id}` does. `extraDescriptions` backfills the one version
 * whose richer shape the caller already fetched (`toResolution`'s own `version` argument); other
 * versions show only their heading when Civitai's model-level endpoint has nothing more to say.
 */
export function civitaiFullCard(
  model: CivitaiModel,
  highlightVersionId: number | undefined,
  highlightLabel: string,
  extraDescriptions: Record<number, string | null | undefined> = {},
): string | undefined {
  const modelMd = model.description ? civitaiHtmlToMarkdown(model.description).trim() : ''
  const versions = [...model.modelVersions]
  if (highlightVersionId != null) {
    const index = versions.findIndex((version) => version.id === highlightVersionId)
    if (index > 0) versions.unshift(...versions.splice(index, 1))
  }
  const versionSections = versions.map((version) => {
    const heading = `## ${version.name}${version.id === highlightVersionId ? ` ${highlightLabel}` : ''}`
    const html = version.id in extraDescriptions ? extraDescriptions[version.id] : version.description
    const notes = html ? civitaiHtmlToMarkdown(html).trim() : ''
    return notes ? `${heading}\n\n${notes}` : heading
  })
  const details = civitaiDetailsBlock(versions)
  const parts = [modelMd, ...versionSections, details].filter(Boolean)
  return parts.length ? parts.join('\n\n') : undefined
}

/** `## Details`: base model(s) across the versions, then each version's trigger words and any usage settings Civitai publishes for it (clipSkip, settings), read as-is. */
function civitaiDetailsBlock(versions: CivitaiModelVersionSummary[]): string {
  const lines: string[] = ['## Details']
  const baseModels = [...new Set(versions.map((version) => version.baseModel).filter((base): base is string => Boolean(base)))]
  if (baseModels.length) lines.push(`- Base model: ${baseModels.join(', ')}`)
  for (const version of versions) {
    const bits: string[] = []
    if (version.trainedWords?.length) bits.push(`trigger words: ${version.trainedWords.join(', ')}`)
    if (version.clipSkip != null) bits.push(`clip skip: ${version.clipSkip}`)
    for (const [key, value] of Object.entries(version.settings ?? {})) {
      if (value == null) continue
      bits.push(`${key}: ${String(value)}`)
    }
    if (bits.length) lines.push(`- ${version.name}: ${bits.join('; ')}`)
  }
  return lines.length > 1 ? lines.join('\n') : ''
}

/** A short plain description: the first prose paragraph of the card, without markdown decoration. */
function firstParagraph(markdown: string | undefined): string | undefined {
  const paragraph = markdown?.split(/\n\s*\n/).map((part) => part.trim()).find((part) => part && !part.startsWith('#') && !part.startsWith('!['))
  if (!paragraph) return undefined
  const plain = paragraph.replace(/!\[[^\]]*\]\([^)]*\)/g, '').replace(/\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/[*_`>#]/g, '').replace(/\s+/g, ' ').trim()
  return plain.length > 400 ? `${plain.slice(0, 399)}…` : plain || undefined
}
