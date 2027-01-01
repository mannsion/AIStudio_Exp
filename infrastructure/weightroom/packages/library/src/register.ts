import { copyFile, mkdir, readFile, realpath, rename, rm, stat } from 'node:fs/promises'
import { ulid } from 'ulid'
import { basename, extname, isAbsolute, join, resolve, sep } from 'node:path'
import { classify, defaultViewLink, getFamily, intersectLicenses, lineageSection, mergeLineageSection, parentCardsSection, referenceOf } from '../../core/mod.ts'
import type { Claim, ForgeParent, Kind, MediaItem, MergeParent, ModelRecord, ProgressSink, RecordFile, RegisterInput } from '../../core/mod.ts'
import { inspect } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { hashFile } from '../../transfer/mod.ts'
import type { LibraryContext } from './library.ts'
import { predictionFieldsOf, recordNsfw } from './summary.ts'
import { removeQuiet, writeTextAtomic } from './atomic.ts'
import { cardPath, inboxDir, LAYOUT, mediaDir, storeDir } from './paths.ts'
import { readAllRecords, readRecord, writeRecord } from './records.ts'

/**
 * Registering a LoRA forged in AIStudio: the weights wait in `<home>/inbox/` (the forge writes `inbox/forge/`), are hashed,
 * moved into `store/<id>/`, and become a record of their own (`source: { type: 'local', by: 'aistudio-forge' }`,
 * `origin.via: 'forge'`) with a card whose "Lineage" section names the parents. Nothing else enters the library this way:
 * a path outside the inbox, a kind other than `lora` and a sha256 already in the library are refused, and a failure leaves
 * the file where it was.
 *
 * A model merged in AIStudio (`via: 'merge'`, `registerMerge`) enters the same way from `inbox/merge/`: any of the kinds a merge
 * makes, the weights' own kind must agree with it, and the record (`source: { type: 'local', by: 'aistudio-merge' }`,
 * `origin.via: 'merge'`) inherits what its parents say (trigger words, tags, base model, sizes and sampling of the base parent,
 * the most restrictive license, nsfw) and carries their cards in its own.
 */

const MEDIA_EXTENSIONS: Record<string, { kind: MediaItem['kind'] }> = {
  '.webp': { kind: 'image' }, '.png': { kind: 'image' }, '.jpg': { kind: 'image' }, '.jpeg': { kind: 'image' }, '.gif': { kind: 'image' },
  '.avif': { kind: 'image' }, '.mp4': { kind: 'video' }, '.webm': { kind: 'video' },
}

const MAX_MEDIA = 13

/** What a merge can make; the weights' own kind must agree. */
const MERGE_KINDS: Kind[] = ['checkpoint', 'diffusion-model', 'text-encoder', 'vae', 'lora']
const MERGE_ROLES: MergeParent['role'][] = ['base', 'model', 'lora', 'text-encoder', 'vae']
const MAX_MERGE_TAGS = 40

/** The distinct strings of several lists, in order (case-insensitive). */
function unionOf(lists: (string[] | undefined)[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const item of lists.flatMap((list) => list ?? [])) {
    const key = item.trim().toLowerCase()
    if (!key || seen.has(key)) continue
    seen.add(key)
    out.push(item.trim())
  }
  return out
}

/** The absolute path of a file under the inbox; anything that leaves it (absolute, `..`, a symlink out) is refused. */
async function inboxFile(home: string, relative: string, what: string): Promise<string> {
  if (typeof relative !== 'string' || !relative.trim()) throw new Error(`register: ${what} is missing.`)
  if (relative.includes('\0') || isAbsolute(relative)) throw new Error(`register: ${what} must be a path relative to the inbox (${relative}).`)
  const root = resolve(inboxDir(home))
  const full = resolve(root, relative)
  if (!full.startsWith(root + sep)) throw new Error(`register: ${what} is outside the inbox (${relative}).`)
  let real: string
  try {
    real = await realpath(full)
    const realRoot = await realpath(root)
    if (!real.startsWith(realRoot + sep)) throw new Error(`register: ${what} is outside the inbox (${relative}).`)
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') throw new Error(`register: ${what} is not in the inbox (${relative}).`)
    throw error
  }
  if (!(await stat(real)).isFile()) throw new Error(`register: ${what} is not a file (${relative}).`)
  return full
}

/** A name that is safe as a file name in the store and the views. */
function safeFileName(name: string): string {
  const cleaned = name.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+/, '')
  return cleaned || 'lora.safetensors'
}

async function moveFile(from: string, to: string): Promise<void> {
  try {
    await rename(from, to)
  } catch (error) {
    // another filesystem (the inbox can be its own mount): copy, then remove the original
    if (!(error instanceof Error && /cross-device|EXDEV|different (disk|drive)/i.test(error.message))) throw error
    await copyFile(from, to)
    await rm(from, { force: true })
  }
}

/** Registers a model merged in AIStudio and returns its record (written, not yet indexed). The weights are moved into the store like a forged LoRA's. */
async function registerMerge(ctx: LibraryContext, input: RegisterInput, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord> {
  const { signal } = options
  const kind = input.kind
  if (!kind || !MERGE_KINDS.includes(kind)) throw new Error(`register: a merge makes ${MERGE_KINDS.join(', ')}, not ${kind ?? 'nothing'}.`)
  const name = input.name?.trim()
  if (!name) throw new Error('register: a name is required.')
  if (!input.family || !getFamily(input.family)) throw new Error(`register: unknown family "${input.family}".`)
  if (!Array.isArray(input.parents) || input.parents.length === 0) throw new Error('register: a merge needs its parents.')
  for (const parent of input.parents as MergeParent[]) {
    if (typeof parent?.sha256 !== 'string' || !parent.sha256 || typeof parent.name !== 'string' || !MERGE_ROLES.includes(parent.role)) {
      throw new Error(`register: every parent needs a sha256, a name and a role (${MERGE_ROLES.join(', ')}).`)
    }
  }
  if ((input.media?.length ?? 0) > MAX_MEDIA) throw new Error(`register: at most ${MAX_MEDIA} example files.`)

  const source = await inboxFile(ctx.home, input.file, 'the file')
  if (!source.toLowerCase().endsWith('.safetensors')) throw new Error('register: a merge is a .safetensors file.')
  const mediaSources: { path: string; ext: string; item: NonNullable<RegisterInput['media']>[number] }[] = []
  for (const item of input.media ?? []) {
    const ext = extname(item.path ?? '').toLowerCase()
    if (!MEDIA_EXTENSIONS[ext]) throw new Error(`register: ${item.path} is not an image or video the library keeps.`)
    mediaSources.push({ path: await inboxFile(ctx.home, item.path, 'an example'), ext, item })
  }

  // the weights must look like what the merge says it made (when their header says anything at all)
  const reader = await fileReader(source)
  let inspection: Awaited<ReturnType<typeof inspect>>
  try {
    inspection = await inspect(reader)
  } finally {
    reader.close()
  }
  if (inspection.format !== 'safetensors') throw new Error('register: the file is not a safetensors file.')
  if (inspection.kind && inspection.kind !== kind) throw new Error(`register: the weights look like ${inspection.kind}, not ${kind}.`)

  const size = (await stat(source)).size
  options.progress({ stage: 'hashing', current: basename(source), bytesDone: 0, bytesTotal: size })
  const sha256 = await hashFile(source, {
    signal,
    onProgress: (done) => options.progress({ stage: 'hashing', current: basename(source), bytesDone: done, bytesTotal: size }),
  })
  const twin = ctx.indexDb.findBySha256(sha256)
  if (twin) {
    const existing = await readRecord(ctx.home, twin)
    throw new Error(`register: these weights are already in the library${existing ? ` as ${existing.name}` : ''}.`)
  }

  // the parents that are still in the library, in role order (base, models, LoRAs, then the swapped components)
  const records = await readAllRecords(ctx.home)
  const given = input.parents as MergeParent[]
  const known = given.map((parent) =>
    records.find((record) => record.id === parent.record) ?? records.find((record) => record.files.some((file) => file.sha256 === parent.sha256))
  )
  const parents: MergeParent[] = given.map((parent, index) => {
    const record = known[index]
    return { ...parent, ...(record && !parent.record ? { record: record.id } : {}), ...(record && !parent.ref ? { ref: referenceOf(record.source) } : {}) }
  })
  const ordered = parents.map((parent, index) => ({ parent, record: known[index] }))
    .sort((a, b) => MERGE_ROLES.indexOf(a.parent.role) - MERGE_ROLES.indexOf(b.parent.role))
  const base = ordered.find((item) => item.parent.role === 'base' && item.record) ?? ordered.find((item) => item.parent.role === 'model' && item.record)

  // what the parents say that the merge inherits unless it says its own
  const license = intersectLicenses([input.license, ...known.map((record) => record?.license)])
  const nsfw = Boolean(input.nsfw) || known.some((record) => record && recordNsfw(record))
  const triggerWords = input.triggerWords?.length ? input.triggerWords : unionOf(ordered.map((item) => item.record?.triggerWords))
  const tags = input.tags?.length ? input.tags : unionOf(ordered.map((item) => item.record?.tags)).slice(0, MAX_MERGE_TAGS)
  const baseModel = input.baseModel || base?.record?.baseModel
  const sizes = input.inherited?.sizes ?? base?.record?.overrides.sizes
  const sampling = input.inherited?.sampling ?? base?.record?.overrides.sampling
  const parentCards: { name: string; version?: string; triggerWords: string[]; card?: string }[] = []
  for (const item of ordered) {
    if (!item.record) continue
    const card = item.record.card ? await readFile(join(ctx.home, item.record.card), 'utf8').catch(() => undefined) : undefined
    parentCards.push({ name: item.parent.name, version: item.parent.version, triggerWords: item.record.triggerWords, card })
  }

  const id = ulid()
  const fileName = safeFileName(basename(source))
  const dest = join(storeDir(ctx.home, id), fileName)
  const media = mediaDir(ctx.home, id)
  const card = cardPath(ctx.home, id)
  let moved = false
  try {
    signal.throwIfAborted()
    options.progress({ stage: 'linking', current: fileName })
    await mkdir(storeDir(ctx.home, id), { recursive: true })
    await moveFile(source, dest)
    moved = true

    const items: MediaItem[] = []
    for (const [index, example] of mediaSources.entries()) {
      await mkdir(media, { recursive: true })
      const relPath = `${LAYOUT.media}/${id}/${index}${example.ext}`
      await copyFile(example.path, join(ctx.home, relPath))
      items.push({
        path: relPath,
        role: index === 0 ? 'preview' : 'gallery',
        kind: MEDIA_EXTENSIONS[example.ext].kind,
        nsfwLevel: example.item.nsfwLevel ?? 0,
        ...(example.item.meta ? { meta: example.item.meta } : {}),
      })
    }

    const claims: Claim[] = [
      ...inspection.claims,
      { attr: 'kind', value: kind, from: 'register', weight: 1 },
      { attr: 'family', value: input.family, from: 'register', weight: 1 },
    ]
    const classification = classify(claims, { precision: inspection.precision, format: 'safetensors' })
    if (classification.kind !== kind) throw new Error(`register: the weights look like ${classification.kind}, not ${kind}.`)

    // a name another record already loads by gets the id in front, so no view link is overwritten
    let link = defaultViewLink({ kind, family: input.family, fileName, familyDirs: ctx.config.familyDirs })
    if (records.some((record) => record.links.some((other) => other.view === link.view && other.folder === link.folder && other.name === link.name))) {
      link = defaultViewLink({ kind, family: input.family, fileName: `${id}-${fileName}`, familyDirs: ctx.config.familyDirs })
    }

    const body = [input.card?.trim() || input.description?.trim() || `# ${name}`, mergeLineageSection(parents, input.recipe), parentCardsSection(parentCards)]
      .filter(Boolean).join('\n\n')
    await writeTextAtomic(card, `${body}\n`)

    const now = new Date().toISOString()
    const file: RecordFile = { path: join(LAYOUT.store, id, fileName), name: fileName, size, sha256, role: 'model', format: 'safetensors' }
    const record: ModelRecord = {
      schema: 1, id,
      name,
      ...(input.version ? { version: input.version } : {}),
      source: { type: 'local', by: 'aistudio-merge', id },
      ...predictionFieldsOf(classification.kind, inspection.prediction),
      files: [file],
      classification,
      overrides: { ...(sizes ? { sizes } : {}), ...(sampling ? { sampling } : {}) },
      triggerWords,
      tags,
      ...(input.description ? { description: input.description } : {}),
      card: `${LAYOUT.cards}/${id}.md`,
      ...(baseModel ? { baseModel } : {}),
      media: items,
      ...(license ? { license } : {}),
      nsfw,
      links: [link],
      origin: { via: 'merge', at: now, parents, recipe: input.recipe ?? {} },
      createdAt: now,
      updatedAt: now,
    }
    await writeRecord(ctx.home, record)
    options.progress({ stage: 'done', bytesDone: size, bytesTotal: size })
    return record
  } catch (error) {
    if (moved) await moveFile(dest, source).catch(() => {})
    await removeQuiet(storeDir(ctx.home, id), { recursive: true })
    await removeQuiet(media, { recursive: true })
    await removeQuiet(card)
    throw error
  }
}

/** Registers a forged LoRA (or, with `via: 'merge'`, a merged model) and returns its record (written, not yet indexed: the library indexes it and links its views). */
export async function register(ctx: LibraryContext, input: RegisterInput, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord> {
  if (input.via === 'merge') return await registerMerge(ctx, input, options)
  if (input.via !== undefined && input.via !== 'forge') throw new Error(`register: unknown way "${String(input.via)}".`)
  const { signal } = options
  if (input.kind && input.kind !== 'lora') throw new Error(`register: only LoRAs can be registered, not ${input.kind}.`)
  const name = input.name?.trim()
  if (!name) throw new Error('register: a name is required.')
  if (!input.family || !getFamily(input.family)) throw new Error(`register: unknown family "${input.family}".`)
  if (!Array.isArray(input.parents)) throw new Error('register: parents must be a list.')
  if ((input.media?.length ?? 0) > MAX_MEDIA) throw new Error(`register: at most ${MAX_MEDIA} example files.`)

  const source = await inboxFile(ctx.home, input.file, 'the file')
  if (!source.toLowerCase().endsWith('.safetensors')) throw new Error('register: a LoRA is a .safetensors file.')
  const mediaSources: { path: string; ext: string; item: NonNullable<RegisterInput['media']>[number] }[] = []
  for (const item of input.media ?? []) {
    const ext = extname(item.path ?? '').toLowerCase()
    if (!MEDIA_EXTENSIONS[ext]) throw new Error(`register: ${item.path} is not an image or video the library keeps.`)
    mediaSources.push({ path: await inboxFile(ctx.home, item.path, 'an example'), ext, item })
  }

  // the weights must say they are a LoRA (when their header says anything at all)
  const reader = await fileReader(source)
  let inspection: Awaited<ReturnType<typeof inspect>>
  try {
    inspection = await inspect(reader)
  } finally {
    reader.close()
  }
  if (inspection.format !== 'safetensors') throw new Error('register: the file is not a safetensors file.')
  if (inspection.kind && inspection.kind !== 'lora') throw new Error(`register: only LoRAs can be registered; the weights look like ${inspection.kind}.`)

  const size = (await stat(source)).size
  options.progress({ stage: 'hashing', current: basename(source), bytesDone: 0, bytesTotal: size })
  const sha256 = await hashFile(source, {
    signal,
    onProgress: (done) => options.progress({ stage: 'hashing', current: basename(source), bytesDone: done, bytesTotal: size }),
  })
  const twin = ctx.indexDb.findBySha256(sha256)
  if (twin) {
    const existing = await readRecord(ctx.home, twin)
    throw new Error(`register: these weights are already in the library${existing ? ` as ${existing.name}` : ''}.`)
  }

  // what the parents say that the new model inherits: their licenses (the most restrictive wins) and their nsfw flag
  const records = await readAllRecords(ctx.home)
  const known = (input.parents as ForgeParent[]).map((parent) =>
    records.find((record) => record.id === parent.record) ?? records.find((record) => record.files.some((file) => file.sha256 === parent.sha256))
  )
  const parents: ForgeParent[] = (input.parents as ForgeParent[]).map((parent, index) => {
    const record = known[index]
    return { ...parent, ...(record && !parent.record ? { record: record.id } : {}), ...(record && !parent.ref ? { ref: referenceOf(record.source) } : {}) }
  })
  const license = intersectLicenses([input.license, ...known.map((record) => record?.license)])
  const nsfw = Boolean(input.nsfw) || known.some((record) => record && recordNsfw(record))

  const id = ulid()
  const fileName = safeFileName(basename(source))
  const dest = join(storeDir(ctx.home, id), fileName)
  const media = mediaDir(ctx.home, id)
  const card = cardPath(ctx.home, id)
  let moved = false
  try {
    signal.throwIfAborted()
    options.progress({ stage: 'linking', current: fileName })
    await mkdir(storeDir(ctx.home, id), { recursive: true })
    await moveFile(source, dest)
    moved = true

    const items: MediaItem[] = []
    for (const [index, example] of mediaSources.entries()) {
      await mkdir(media, { recursive: true })
      const relPath = `${LAYOUT.media}/${id}/${index}${example.ext}`
      await copyFile(example.path, join(ctx.home, relPath))
      items.push({
        path: relPath,
        role: index === 0 ? 'preview' : 'gallery',
        kind: MEDIA_EXTENSIONS[example.ext].kind,
        nsfwLevel: example.item.nsfwLevel ?? 0,
        ...(example.item.meta ? { meta: example.item.meta } : {}),
      })
    }

    const claims: Claim[] = [
      ...inspection.claims,
      { attr: 'kind', value: 'lora', from: 'register', weight: 1 },
      { attr: 'family', value: input.family, from: 'register', weight: 1 },
    ]
    const classification = classify(claims, { precision: inspection.precision, format: 'safetensors' })
    if (classification.kind !== 'lora') throw new Error(`register: only LoRAs can be registered; the weights look like ${classification.kind}.`)

    // a name another record already loads by gets the id in front, so no view link is overwritten
    let link = defaultViewLink({ kind: 'lora', family: input.family, fileName, familyDirs: ctx.config.familyDirs })
    if (records.some((record) => record.links.some((other) => other.view === link.view && other.folder === link.folder && other.name === link.name))) {
      link = defaultViewLink({ kind: 'lora', family: input.family, fileName: `${id}-${fileName}`, familyDirs: ctx.config.familyDirs })
    }

    const body = [input.card?.trim() || input.description?.trim() || `# ${name}`, lineageSection(parents, input.recipe)].join('\n\n')
    await writeTextAtomic(card, `${body}\n`)

    const now = new Date().toISOString()
    const file: RecordFile = { path: join(LAYOUT.store, id, fileName), name: fileName, size, sha256, role: 'model', format: 'safetensors' }
    const record: ModelRecord = {
      schema: 1, id,
      name,
      ...(input.version ? { version: input.version } : {}),
      source: { type: 'local', by: 'aistudio-forge', id },
      ...predictionFieldsOf(classification.kind, inspection.prediction),
      files: [file],
      classification,
      overrides: {},
      triggerWords: input.triggerWords ?? [],
      tags: input.tags ?? [],
      ...(input.description ? { description: input.description } : {}),
      card: `${LAYOUT.cards}/${id}.md`,
      ...(input.baseModel ? { baseModel: input.baseModel } : {}),
      media: items,
      ...(license ? { license } : {}),
      nsfw,
      links: [link],
      origin: { via: 'forge', at: now, parents, recipe: input.recipe ?? {} },
      createdAt: now,
      updatedAt: now,
    }
    await writeRecord(ctx.home, record)
    options.progress({ stage: 'done', bytesDone: size, bytesTotal: size })
    return record
  } catch (error) {
    if (moved) await moveFile(dest, source).catch(() => {})
    await removeQuiet(storeDir(ctx.home, id), { recursive: true })
    await removeQuiet(media, { recursive: true })
    await removeQuiet(card)
    throw error
  }
}
