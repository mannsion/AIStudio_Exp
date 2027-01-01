import { copyFile, link as fsLink, mkdir, rename, rm, stat as fsStat, writeFile } from 'node:fs/promises'
import { ulid } from 'ulid'
import { basename, dirname, join } from 'node:path'
import { claimsFromPath, classify, defaultViewLink, parseReference, sourceModelKey } from '../../core/mod.ts'
import { referenceOf } from '../../core/src/references.ts'
import type { Claim, Inspection, MediaItem, MediaFetcher, ModelRecord, RecordFile, RemoteFile, RemoteImage, Resolution, Sources, ProgressSink, ViewLink } from '../../core/mod.ts'
import { inspect } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { downloadFile, hashFile } from '../../transfer/mod.ts'
import type { LibraryContext } from './library.ts'
import { writeJsonAtomic, writeTextAtomic } from './atomic.ts'
import { diskSpace } from './storage.ts'
import { cardPath, LAYOUT, mediaDir, pagePath, resolvePath, storeDir, transfersDir } from './paths.ts'
import { readRecord, writeRecord } from './records.ts'
import { predictionFieldsOf } from './summary.ts'
import { validateViewLink } from './views.ts'

/** Gallery + the version's own images, deduped by URL (the same example can be in both). */
export function dedupeImages(images: RemoteImage[]): RemoteImage[] {
  const seen = new Set<string>()
  const out: RemoteImage[] = []
  for (const image of images) {
    if (seen.has(image.url)) continue
    seen.add(image.url)
    out.push(image)
  }
  return out
}

/**
 * Fetches and writes a resolution's whole source page (`pages/<id>.json`). Throws when the source
 * cannot give it: resync must fail loudly rather than report success with no page; install treats
 * the page as an addition and keeps going (resync fills it later).
 */
export async function fetchPage(
  ctx: LibraryContext, id: string, resolution: Resolution, sources: Sources, signal: AbortSignal,
): Promise<{ relPath: string; gallery: RemoteImage[] }> {
  const sourceId = resolution.source.type
  if (sourceId !== 'civitai' && sourceId !== 'hf' && sourceId !== 'modelscope') throw new Error('Only Civitai, Hugging Face, and ModelScope models have a source page.')
  const source = sources[sourceId]
  if (!source?.page) throw new Error(`The '${sourceId}' source cannot fetch a whole page.`)
  const ref = parseReference(referenceOf(resolution.source))
  const page = await source.page(ref, { signal, galleryLimit: ctx.config.page?.galleryImages ?? 100 })
  await writeJsonAtomic(pagePath(ctx.home, id), page)
  return { relPath: `pages/${id}.json`, gallery: page.gallery }
}

function slugify(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-+|-+$)/g, '') || 'model'
}

/** The primary file always gets 'model'; other weight-bearing shards (sharded safetensors, GGUF splits) do too, so every shard lands in the view, not just the largest. */
function roleFor(file: { name: string; format: RemoteFile['format'] }, isPrimary: boolean): RecordFile['role'] {
  if (isPrimary) return 'model'
  if (file.format === 'safetensors' || file.format === 'gguf') return 'model'
  const lower = file.name.toLowerCase()
  if (lower.includes('tokenizer')) return 'tokenizer'
  if (lower.endsWith('.json') || lower.endsWith('.yaml') || lower.endsWith('.yml')) return 'config'
  return 'other'
}

/**
 * `options.link` is a placement a caller (the ensure manifest, the CLI, the API) hands us
 * explicitly: the exact name a ComfyUI/Strata workflow loads it by. That's the contract with
 * workflows, so a bad one (absolute, escaping, backslashed) fails the install loudly instead of
 * landing somewhere odd. `validateViewLink` (views.ts, also used by `addLink`) owns the core
 * rules; a segment that is empty or `.` would also resolve somewhere ambiguous, so it's rejected
 * here too.
 */
export function assertSafeLink(link: ViewLink): void {
  validateViewLink(link)
  for (const [field, value] of [['folder', link.folder], ['name', link.name]] as const) {
    if (value.split('/').some((seg) => seg === '' || seg === '.')) {
      throw new Error(`invalid view link: ${field} must not contain empty or '.' segments (${value})`)
    }
  }
}

async function freeSpaceBytes(dir: string): Promise<number | null> {
  try {
    await mkdir(dir, { recursive: true })
  } catch {
    return null
  }
  return (await diskSpace(dir))?.free ?? null
}

/**
 * The longest run of leading path segments every given path shares, counting only full
 * directory segments (never a file's own last segment) — e.g. `['a/b/x.json', 'a/b/c/y.json']`
 * → `'a/b'`. Empty when nothing is shared (including a single flat, non-nested path).
 */
function commonLeadingDir(paths: string[]): string {
  if (paths.length === 0) return ''
  const segLists = paths.map((p) => p.split('/'))
  const minDirs = Math.min(...segLists.map((segs) => segs.length - 1))
  let commonLen = 0
  while (commonLen < minDirs && segLists.every((segs) => segs[commonLen] === segLists[0][commonLen])) commonLen++
  return commonLen > 0 ? segLists[0].slice(0, commonLen).join('/') : ''
}

function stripPrefix(path: string, prefix: string): string {
  return prefix ? path.slice(prefix.length + 1) : path
}

/**
 * A complete record already holding exactly these files from the same pinned source (and the
 * requested placement, when one is given): installing them again returns it instead of a second
 * record for the same bytes — a repeated download, or two jobs racing for the same files.
 */
async function installedTwin(ctx: LibraryContext, resolution: Resolution, chosen: RemoteFile[], link: ViewLink | undefined): Promise<ModelRecord | null> {
  const hashed = chosen.find((file) => file.sha256 && /^[a-f0-9]{64}$/i.test(file.sha256))
  const candidate = hashed ? ctx.indexDb.findBySha256(hashed.sha256!) : null
  if (!candidate) return null
  const record = await readRecord(ctx.home, candidate)
  if (!record || referenceOf(record.source) !== referenceOf(resolution.source)) return null
  const paths = (files: { remotePath?: string; path: string }[]) => files.map((file) => file.remotePath ?? file.path).sort().join('\n')
  if (paths(record.files) !== paths(chosen)) return null
  if (link && !record.links.some((own) => own.view === link.view && own.folder === link.folder && own.name === link.name)) return null
  return (await isComplete(ctx.home, record)) ? record : null
}

async function isComplete(home: string, record: ModelRecord): Promise<boolean> {
  for (const file of record.files) {
    try {
      const stat = await fsStat(resolvePath(home, file.path))
      if (file.format !== 'diffusers' && file.format !== 'folder' && stat.size !== file.size) return false
    } catch {
      return false
    }
  }
  return record.files.length > 0
}

/** A local copy of a remote file: same relative path or same name in `dir`, with the published size. */
async function localCopy(dir: string, file: RemoteFile): Promise<string | null> {
  for (const candidate of [join(dir, file.path), join(dir, basename(file.path))]) {
    try {
      const stat = await fsStat(candidate)
      if (stat.isFile() && (file.size === null || stat.size === file.size)) return candidate
    } catch {
      // not here
    }
  }
  return null
}

/** Move (rename, or copy then delete across disks) or copy a verified local file into the store. */
async function placeLocal(from: string, to: string, move: boolean): Promise<void> {
  if (move) {
    try {
      await rename(from, to)
      return
    } catch (error) {
      if ((error as { code?: string }).code !== 'EXDEV') throw error
    }
  }
  const partial = `${to}.part`
  await copyFile(from, partial)
  await rename(partial, to)
  if (move) await rm(from, { force: true })
}

/** Stored media types and their file extensions; anything else (SVG badges, HTML error pages) is skipped. */
const MEDIA_EXTENSIONS: Record<string, string> = {
  'image/webp': 'webp', 'image/png': 'png', 'image/jpeg': 'jpg', 'image/gif': 'gif', 'image/avif': 'avif', 'video/mp4': 'mp4', 'video/webm': 'webm',
}

const MAX_MEDIA = 13

/**
 * Fetch a model's images into `media/<id>/`: the first one that arrives is the preview, the rest
 * the gallery. Each failure (host not allowlisted, too large, not an image) just skips that image —
 * media never fails an install.
 */
export async function fetchMedia(home: string, id: string, images: RemoteImage[], fetcher: MediaFetcher, signal: AbortSignal): Promise<MediaItem[]> {
  const media: MediaItem[] = []
  // a card can list dozens of images (badges, logos on other hosts): try a bounded number
  for (const [i, img] of images.slice(0, MAX_MEDIA * 2).entries()) {
    if (media.length >= MAX_MEDIA) break
    signal.throwIfAborted()
    try {
      const fetched = await fetcher(img.url, signal)
      const ext = MEDIA_EXTENSIONS[fetched.contentType.split(';')[0].trim().toLowerCase()]
      if (!ext || fetched.bytes.length === 0) continue
      const relPath = `media/${id}/${i}.${ext}`
      await mkdir(mediaDir(home, id), { recursive: true })
      await writeFile(resolvePath(home, relPath), fetched.bytes)
      media.push({
        path: relPath,
        role: media.length === 0 ? 'preview' : 'gallery',
        kind: img.kind,
        width: img.width,
        height: img.height,
        nsfwLevel: img.nsfwLevel,
        meta: img.meta,
        sourceUrl: img.url,
      })
    } catch (error) {
      if (signal.aborted) throw error
      // media failures never fail the install
    }
  }
  return media
}

/**
 * What the library calls a download. A Civitai model has its own name. A Hugging Face repo often
 * bundles several models (Comfy-Org/Qwen-Image-2.1: DiT, text encoder, VAE), so a file is named
 * after itself (shards without their -00001-of-00002 suffix) and a folder model after its folder;
 * the repo moves into the version line ("Comfy-Org/Qwen-Image-2.1 · cb504a4").
 */
export function displayName(resolution: Pick<Resolution, 'name' | 'version' | 'source'>, primaryPath: string, folderLink?: ViewLink): { name: string; version?: string } {
  if (resolution.source.type !== 'hf' && resolution.source.type !== 'modelscope') return { name: resolution.name, version: resolution.version }
  const name = folderLink
    ? basename(folderLink.name)
    : basename(primaryPath).replace(/-\d{5}-of-\d{5}(?=\.[^.]+$)/, '').replace(/\.[^.]+$/, '')
  return { name: name || resolution.name, version: resolution.version ? `${resolution.name} · ${resolution.version}` : resolution.name }
}

export async function install(
  ctx: LibraryContext,
  resolution: Resolution,
  options: {
    files?: string[]
    sources: Sources
    media: MediaFetcher
    progress: ProgressSink
    signal: AbortSignal
    id?: string
    /** where the model appears in its view, overriding the kind/family default */
    link?: ViewLink
    /** keep the selected files together as one folder model (format 'folder', linked as a directory) */
    asFolder?: boolean
    /** take matching files from a local folder instead of downloading them */
    from?: { dir: string; move: boolean }
  },
): Promise<ModelRecord> {
  if (options.link) assertSafeLink(options.link)

  if (options.id) {
    const existing = await readRecord(ctx.home, options.id)
    if (existing && (await isComplete(ctx.home, existing))) return existing
  }

  const id = options.id ?? ulid()
  const explicit = options.files !== undefined
  const selectedPaths = options.files ?? resolution.selected
  const chosen: RemoteFile[] = resolution.files.filter((f) => selectedPaths.includes(f.path))
  if (chosen.length === 0) throw new Error('install: no files selected')

  for (const f of chosen) {
    if (f.format === 'pickle' && !explicit) {
      throw new Error(`install: refusing pickle file '${f.path}' (pass it explicitly in options.files to allow)`)
    }
  }

  // A diffusers bundle (model_index.json present) or an explicit asFolder install collapses to
  // one directory record; when every selected file sits under a shared repo subfolder (e.g. an HF
  // repo that wraps its pipeline in `<name>/…`), that subfolder is stripped so the folder's own
  // root holds `model_index.json`/`config.json` directly, matching where a loader expects them.
  const hasModelIndex = chosen.some((f) => basename(f.path) === 'model_index.json')
  const hasBundledFolder = !hasModelIndex && chosen.length > 1
    && chosen.some((f) => basename(f.path) === 'config.json')
    && chosen.some((f) => f.format === 'safetensors')
    && (chosen.some((f) => /(^|\/)(speech_tokenizer|audio_tokenizer)\//.test(f.path))
      || resolution.claims.some((c) => c.attr === 'format' && c.value === 'folder'))
  const foldered = options.asFolder === true || hasModelIndex || hasBundledFolder
  const commonPrefix = foldered ? commonLeadingDir(chosen.map((f) => f.path)) : ''

  const twin = await installedTwin(ctx, resolution, chosen, options.link)
  if (twin) return twin

  const sourceId = resolution.source.type
  if (sourceId === 'local') throw new Error(`install: no source configured to fetch bytes for '${sourceId}'`)
  const source = options.sources[sourceId]
  if (!source) throw new Error(`install: options.sources['${sourceId}'] is required to download this resolution`)

  const baseDir = storeDir(ctx.home, id)
  const partialDir = transfersDir(ctx.home)
  const bytesTotal = chosen.reduce((sum, f) => sum + (f.size ?? 0), 0)

  const toDownload = chosen.filter((f) => !(f.sha256 && ctx.indexDb.findBySha256(f.sha256)))
  const downloadBytes = toDownload.reduce((sum, f) => sum + (f.size ?? 0), 0)
  const free = await freeSpaceBytes(baseDir)
  if (free !== null && downloadBytes > 0 && free < downloadBytes + 512 * 1024 * 1024) {
    throw new Error(`install: not enough free space (${free} bytes available, need ~${downloadBytes})`)
  }

  let bytesDone = 0
  const downloaded: { file: RemoteFile; absPath: string }[] = []
  for (const file of chosen) {
    options.signal.throwIfAborted()
    const dest = join(baseDir, foldered ? stripPrefix(file.path, commonPrefix) : file.path)
    const dupeOf = file.sha256 ? ctx.indexDb.findBySha256(file.sha256) : null
    if (dupeOf && dupeOf !== id) {
      const dupeRecord = await readRecord(ctx.home, dupeOf)
      const dupeFile = dupeRecord?.files.find((rf) => rf.sha256 === file.sha256)
      if (dupeFile) {
        await mkdir(dirname(dest), { recursive: true })
        await fsLink(resolvePath(ctx.home, dupeFile.path), dest)
        bytesDone += file.size ?? 0
        options.progress({ stage: 'linking', current: file.name, bytesDone, bytesTotal })
        downloaded.push({ file, absPath: dest })
        continue
      }
    }

    if (options.from) {
      const local = await localCopy(options.from.dir, file)
      if (local) {
        // adopt the local file only when it is byte-for-byte the published one; the metadata still comes from the source
        if (!file.sha256) throw new Error(`install: cannot verify ${local}: the source publishes no sha256 for ${file.name}`)
        const before = bytesDone
        options.progress({ stage: 'hashing', current: file.name, bytesDone, bytesTotal })
        const got = await hashFile(local, {
          signal: options.signal,
          onProgress: (done) => options.progress({ stage: 'hashing', current: file.name, bytesDone: before + done, bytesTotal }),
        })
        if (got !== file.sha256) throw new Error(`install: ${local} is not ${file.name} (sha256 ${got}, published ${file.sha256})`)
        await mkdir(dirname(dest), { recursive: true })
        options.progress({ stage: 'linking', current: file.name, bytesDone, bytesTotal })
        await placeLocal(local, dest, options.from.move)
        bytesDone = before + (file.size ?? 0)
        downloaded.push({ file, absPath: dest })
        continue
      }
    }

    const byteSource = source.bytes(file)
    options.progress({ stage: 'downloading', current: file.name, bytesDone, bytesTotal })
    const before = bytesDone
    await downloadFile(
      {
        source: byteSource,
        dest,
        partialDir,
        onProgress: (p) => {
          options.progress({
            stage: p.stage === 'verifying' ? 'verifying' : 'downloading',
            current: file.name,
            bytesDone: before + p.bytesDone,
            bytesTotal,
          })
        },
        // why nothing arrives (a rate limit and its Retry-After, a timeout): on the job and in the log, until data flows again
        onWait: (wait) => {
          if (wait) {
            const seconds = wait.untilMs === null ? null : Math.max(1, Math.round((wait.untilMs - Date.now()) / 1000))
            console.log(`[weightroom] ${file.name}: waiting${seconds === null ? '' : ` ${seconds} s`}: ${wait.reason}`)
          }
          options.progress({ wait: wait ? { reason: wait.reason, until: wait.untilMs === null ? null : new Date(wait.untilMs).toISOString() } : null })
        },
      },
      options.signal,
    )
    options.progress({ wait: null })
    bytesDone = before + (file.size ?? 0)
    downloaded.push({ file, absPath: dest })
  }

  // --- classify -------------------------------------------------------------------------------
  // The primary (main weights) file: an explicitly flagged one, else the largest. Its own
  // inspection — not just the claims pool — decides the record's precision and (outside a
  // diffusers bundle) its format, since Inspection.precision/format are direct header facts, not
  // claims that go through classify()'s weighting.
  const primary = downloaded.find((d) => d.file.primary) ??
    downloaded.reduce((a, b) => ((b.file.size ?? 0) > (a.file.size ?? 0) ? b : a))

  const inspectionClaims: Claim[] = []
  const inspections = new Map<RemoteFile, Inspection>()
  for (const { file, absPath } of downloaded) {
    if (file.format !== 'safetensors' && file.format !== 'gguf') continue
    let reader: Awaited<ReturnType<typeof fileReader>> | undefined
    try {
      reader = await fileReader(absPath)
      const inspection = await inspect(reader)
      inspectionClaims.push(...inspection.claims)
      inspections.set(file, inspection)
    } catch {
      // best-effort preflight; a bad header just means fewer claims
    } finally {
      reader?.close()
    }
  }
  const sourceClaims: Claim[] = []
  if (resolution.kind) sourceClaims.push({ attr: 'kind', value: resolution.kind, from: 'source.kind', weight: 0.7 })
  if (resolution.family) sourceClaims.push({ attr: 'family', value: resolution.family, from: 'source.family', weight: 0.7 })

  // names are evidence too: the file it came from (qwen_image_2.1_bf16 — not the repo, which bundles other models' files),
  // and an explicit placement (the ComfyUI folder a workflow loads it from says what kind it is)
  const nameClaims = claimsFromPath(primary.file.path)
  const placementClaims = options.link?.view === 'comfyui'
    ? claimsFromPath(`${options.link.folder}/${options.link.name}`).map((c) => (c.attr === 'kind' ? { ...c, from: `link:${options.link!.folder}`, weight: 0.9 } : c))
    : []

  const primaryInspection = inspections.get(primary.file)
  // a Civitai model may have a curated family (core's MODEL_FAMILY_OVERRIDES, keyed by its model id)
  const curatedSource = resolution.source.type === 'civitai' ? { source: sourceModelKey('civitai', String(resolution.source.modelId)) } : {}
  const classification = classify(
    [...resolution.claims, ...sourceClaims, ...nameClaims, ...placementClaims, ...inspectionClaims],
    hasModelIndex
      ? { format: 'diffusers', ...curatedSource }
      : (options.asFolder === true || hasBundledFolder)
      ? { precision: primaryInspection?.precision ?? null, format: 'folder', ...curatedSource }
      : { precision: primaryInspection?.precision ?? null, format: primaryInspection?.format ?? primary.file.format, ...curatedSource },
  )

  // --- record files + view link ---------------------------------------------------------------
  // `options.asFolder` always wins format 'folder' over an auto-detected diffusers bundle; either
  // way the files already landed stripped of their shared subfolder (see `foldered` above), so
  // store/<id>/ is itself the loadable root.
  let files: RecordFile[]
  const isFolder = options.asFolder === true || hasBundledFolder
  const isDiffusers = !isFolder && classification.format === 'diffusers'
  if (isFolder || isDiffusers) {
    const size = downloaded.reduce((sum, d) => sum + (d.file.size ?? 0), 0)
    files = [{
      path: join(LAYOUT.store, id),
      name: slugify(resolution.name),
      size,
      sha256: null,
      role: 'model',
      format: isFolder ? 'folder' : 'diffusers',
    }]
  } else {
    files = downloaded.map((d) => ({
      path: join(LAYOUT.store, id, d.file.path),
      name: basename(d.file.path),
      size: d.file.size ?? 0,
      sha256: d.file.sha256,
      role: roleFor(d.file, d === primary),
      format: d.file.format,
      remotePath: d.file.path,
    }))
  }

  const fileNameForLink = (isFolder || isDiffusers) ? slugify(resolution.name) : basename(primary.file.path)
  const link = options.link ?? defaultViewLink({
    kind: classification.kind,
    family: classification.family,
    fileName: fileNameForLink,
    familyDirs: ctx.config.familyDirs,
  })
  assertSafeLink(link)

  // another job may have installed the same files while these downloaded: keep that record, drop this copy
  const raced = await installedTwin(ctx, resolution, chosen, options.link)
  if (raced) {
    await rm(baseDir, { recursive: true, force: true }).catch(() => {})
    options.progress({ stage: 'done', bytesDone: bytesTotal, bytesTotal })
    return raced
  }

  // --- page + card + media -----------------------------------------------------------------------
  // the page is an addition at install: its failure never fails the download (resync fills it later)
  const { relPath: page, gallery } = await fetchPage(ctx, id, resolution, options.sources, options.signal)
    .catch((error) => {
      if (options.signal.aborted) throw error
      return { relPath: undefined, gallery: [] as RemoteImage[] }
    })

  let card: string | undefined
  if (resolution.meta.card) {
    card = `cards/${id}.md`
    await writeTextAtomic(cardPath(ctx.home, id), resolution.meta.card)
  }

  const media = await fetchMedia(ctx.home, id, dedupeImages([...resolution.meta.images, ...gallery]), options.media, options.signal)

  const now = new Date().toISOString()
  const record: ModelRecord = {
    schema: 1,
    id,
    ...displayName(resolution, primary.file.path, isFolder ? (options.link ?? link) : undefined),
    source: resolution.source,
    files,
    classification,
    // the primary file's header decides the prediction type (absent when that header was not read: GGUF, diffusers)
    ...predictionFieldsOf(classification.kind, primaryInspection?.prediction),
    overrides: {},
    triggerWords: resolution.meta.triggerWords,
    tags: resolution.meta.tags,
    description: resolution.meta.description,
    card,
    page,
    baseModel: resolution.meta.baseModel,
    media,
    license: resolution.meta.license,
    creator: resolution.meta.creator,
    stats: resolution.meta.stats,
    nsfw: resolution.meta.nsfw,
    links: [link],
    url: resolution.meta.url,
    origin: { via: 'download', at: now },
    createdAt: now,
    updatedAt: now,
  }

  await writeRecord(ctx.home, record)
  options.progress({ stage: 'done', bytesDone: bytesTotal, bytesTotal })
  return record
}
