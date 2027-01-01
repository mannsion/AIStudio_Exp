import { mkdir, open, rename, stat, type FileHandle } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { ulid } from 'ulid'
import { defaultViewLink, quantizesTensor, variantFileName, variantPlan, variantRecipe, type VariantRecipe } from '../../core/mod.ts'
import type { ModelRecord, ProgressSink, RecordFile } from '../../core/mod.ts'
import { FLOAT_DTYPES, floatsOf, FP8_DTYPES, inspect, readSafetensorsHeader, safetensorsHeader, type SafetensorsEntry, type SourceDtype } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { hashFile } from '../../transfer/mod.ts'
import type { ConvertDone, ConvertTask } from './convert-worker.ts'
import type { LibraryContext } from './library.ts'
import { removeQuiet } from './atomic.ts'
import { LAYOUT, resolvePath, storeDir, transfersDir } from './paths.ts'
import { writeRecord } from './records.ts'

/**
 * Converted copies (`core/src/variants.ts`): one installed model's main safetensors file rewritten by a recipe, kept as a
 * record of its own beside the source (same view folder, the recipe's suffix in the name; `origin.via: 'convert'`), so an
 * engine loads the format it runs best without any setup. The layers the recipe names are rotated and quantized
 * (`formats/src/convrot.ts`, on a few worker threads), each carrying the recipe's `comfy_quant` description; every other
 * tensor is copied unchanged, in the source's order. An fp8 source (a recipe that lists fp8 among its `fromDtypes`) is read
 * back to full precision first: scaled fp8 multiplied out by each weight's scale (ComfyUI's `weight_scale` with a float8
 * `comfy_quant`, or the older `scale_weight`), plain fp8 as it is; its other fp8 tensors are written as BF16 and its scales,
 * input scales and float8 descriptions are dropped. A file already in INT8 runs as it is. The copy is written under
 * `transfers/`, hashed, then moved into `store/<id>/`: a failed or stopped conversion leaves nothing behind. It is a cache of
 * its source: removing the source removes it (library.ts).
 */

/** A record a recipe cannot convert, and why, in words for the person or agent who asked. */
export class ConvertUnsupported extends Error {}

/**
 * Source metadata that describes how the source's own weights are stored, and so is false of a converted copy. ComfyUI reads
 * `_quantization_metadata` over each layer's own `comfy_quant`: an fp8 source's copy that kept it loaded its INT8 layers as fp8
 * and failed in UNETLoader ("'NoneType' object has no attribute 'clone'").
 */
const SOURCE_STORAGE_METADATA = ['_quantization_metadata', 'quantized_tensor_count', 'storage', 'target_format']

/** A converted copy's metadata: the source's, less what describes the source's storage, with the variant and its source named. */
export function variantMetadata(source: Record<string, string>, recipeId: string, sourceSha256: string | null): Record<string, string> {
  const kept = Object.fromEntries(Object.entries(source).filter(([key]) => !SOURCE_STORAGE_METADATA.includes(key)))
  return { ...kept, format: source.format ?? 'pt', 'weightroom.variant': recipeId, 'weightroom.source.sha256': sourceSha256 ?? '' }
}

/** The most tensors converted at once, each on its own thread (a weight is read, converted and written whole). */
const MAX_THREADS = 4

type Plan = { recipe: VariantRecipe; recipeId: string; source: RecordFile; groupSize: number; layers: { kinds: string[]; layers: string[] } }

/** What a recipe would convert in this record, or why it cannot (a family it has no layers for, no safetensors file). */
function planFor(record: ModelRecord, recipeId: string): Plan {
  const recipe = variantRecipe(recipeId)
  if (!recipe) throw new ConvertUnsupported(`There is no conversion "${recipeId}".`)
  if (record.origin.via === 'convert') throw new ConvertUnsupported(`${record.name} is itself a converted copy.`)
  const kind = record.overrides.kind ?? record.classification.kind
  const family = record.overrides.family ?? record.classification.family
  const layers = variantPlan(recipe, kind, family)
  if (!layers) throw new ConvertUnsupported(`${recipe.label} has no layer map for ${kind ?? 'this kind'}${family ? ` of ${family}` : ''}.`)
  const files = record.files.filter((file) => file.role === 'model' && file.format === 'safetensors')
  if (files.length !== 1) throw new ConvertUnsupported(`${record.name} is not one safetensors file (${record.files.length} files, ${files.length} safetensors weights).`)
  return { recipe, recipeId, source: files[0], groupSize: recipe.groupSize, layers }
}

type Header = Awaited<ReturnType<typeof readSafetensorsHeader>>
type Reader = Awaited<ReturnType<typeof fileReader>>
/** How one output tensor is made: read from `from`, then quantized (`rows` × `cols`) or cast to BF16, multiplied by `scales` first. */
type Conversion = { dtype: SourceDtype; rows: number; cols: number; scales: Float32Array | null; cast: boolean }
type Entry = SafetensorsEntry & { from: string; convert?: Conversion }

const isFp8 = (dtype: string) => (FP8_DTYPES as readonly string[]).includes(dtype)
/** The names an fp8 weight's scale may have beside it (ComfyUI's quantized layers, then the older scaled-fp8 files). */
const SCALE_NAMES = ['weight_scale', 'scale_weight'] as const
/** Tensors an fp8 file carries for its own loading, which a converted copy no longer has. */
const FP8_ONLY = /(^|\.)(input_scale|scale_input|scaled_fp8)$/

/**
 * What an fp8 source holds beside its weights, read before anything is written: each fp8 weight's scale (one value, or
 * one per row) and the tensors to leave out of the copy. A file with an INT8 layer (or another quantized format than
 * float8) runs as it is.
 */
async function fp8Parts(header: Header, reader: Reader, signal?: AbortSignal): Promise<{ scales: Map<string, Float32Array>; dropped: Set<string> }> {
  const scales = new Map<string, Float32Array>()
  const dropped = new Set<string>()
  const dataStart = 8 + header.headerSize
  const read = async (name: string) => { const [start, end] = header.offsets[name]; return await reader.read(dataStart + start, end - start, signal) }
  const byName = new Map(header.tensors.map((tensor) => [tensor.name, tensor]))
  for (const tensor of header.tensors) {
    if (tensor.dtype === 'I8') throw new ConvertUnsupported('This file is already quantized to INT8; it runs as it is.')
    if (tensor.name.endsWith('.comfy_quant')) {
      const text = new TextDecoder().decode(await read(tensor.name))
      const described = (() => { try { return String((JSON.parse(text) as Record<string, unknown>).format ?? '') } catch { return '' } })()
      if (!described.startsWith('float8')) throw new ConvertUnsupported(`This file is already quantized (${described || 'an unknown format'}); it runs as it is.`)
      dropped.add(tensor.name)
      continue
    }
    if (FP8_ONLY.test(tensor.name)) { dropped.add(tensor.name); continue }
    if (!isFp8(tensor.dtype) || !tensor.name.endsWith('.weight')) continue
    const layer = tensor.name.slice(0, -'.weight'.length)
    for (const suffix of SCALE_NAMES) {
      const scale = byName.get(`${layer}.${suffix}`)
      if (!scale) continue
      if (!(FLOAT_DTYPES as readonly string[]).includes(scale.dtype)) throw new ConvertUnsupported(`${scale.name} is not a float scale (${scale.dtype}).`)
      const values = floatsOf(await read(scale.name), scale.dtype as SourceDtype)
      const rows = tensor.shape[0] ?? 1
      if (values.length !== 1 && values.length !== rows) throw new ConvertUnsupported(`${scale.name} has ${values.length} values for ${rows} rows: not a scale this conversion reads.`)
      scales.set(tensor.name, values)
      dropped.add(scale.name)
      break
    }
  }
  return { scales, dropped }
}

/**
 * The output tensors in order: each converted weight followed by its scale and description; an fp8 tensor the recipe does
 * not convert as BF16; every other tensor as it is.
 */
async function layout(plan: Plan, header: Header, reader: Reader, signal?: AbortSignal) {
  const description = new TextEncoder().encode(plan.recipe.comfyQuant)
  const fp8 = header.tensors.some((tensor) => isFp8(tensor.dtype))
  if (fp8 && !plan.recipe.fromDtypes.some(isFp8)) throw new ConvertUnsupported('This file is already quantized; it runs as it is.')
  const { scales, dropped } = fp8 || header.tensors.some((tensor) => tensor.name.endsWith('.comfy_quant') || tensor.dtype === 'I8') ? await fp8Parts(header, reader, signal) : { scales: new Map<string, Float32Array>(), dropped: new Set<string>() }
  const quantized = new Set<string>()
  const entries: Entry[] = []
  for (const tensor of header.tensors) {
    const range = header.offsets[tensor.name]
    if (!range) throw new ConvertUnsupported(`${tensor.name} has no data range in the file.`)
    if (dropped.has(tensor.name)) continue
    const readable = (plan.recipe.fromDtypes as readonly string[]).includes(tensor.dtype)
    const convert = quantizesTensor(plan.recipe, plan.layers, tensor.name) && tensor.shape.length === 2 && readable && tensor.shape[1] % plan.groupSize === 0
    if (!convert) {
      if (isFp8(tensor.dtype)) {
        // an fp8 tensor the recipe leaves alone is read back to BF16 (with its scale), as the official copies keep it
        const count = tensor.shape.reduce((product, size) => product * size, 1)
        entries.push({ name: tensor.name, dtype: 'BF16', shape: tensor.shape, byteLength: count * 2, from: tensor.name, convert: { dtype: tensor.dtype as SourceDtype, rows: tensor.shape[0] ?? 1, cols: 0, scales: scales.get(tensor.name) ?? null, cast: true } })
      } else entries.push({ name: tensor.name, dtype: tensor.dtype, shape: tensor.shape, byteLength: range[1] - range[0], from: tensor.name })
      continue
    }
    const [rows, cols] = tensor.shape
    const layer = tensor.name.slice(0, -'.weight'.length)
    quantized.add(layer)
    entries.push(
      { name: tensor.name, dtype: 'I8', shape: [rows, cols], byteLength: rows * cols, from: tensor.name, convert: { dtype: tensor.dtype as SourceDtype, rows, cols, scales: scales.get(tensor.name) ?? null, cast: false } },
      { name: `${layer}.weight_scale`, dtype: 'F32', shape: [rows, 1], byteLength: rows * 4, from: tensor.name },
      { name: `${layer}.comfy_quant`, dtype: 'U8', shape: [description.length], byteLength: description.length, from: tensor.name },
    )
  }
  if (!quantized.size) throw new ConvertUnsupported(`None of its tensors are layers ${plan.recipe.label} converts; it may be another architecture than its family says.`)
  return { entries, description, quantized }
}

/** Why a recipe cannot convert this record (read from the record and its file's header), or null when it can. */
export async function conversionProblem(ctx: LibraryContext, record: ModelRecord, recipeId: string, signal?: AbortSignal): Promise<string | null> {
  try {
    const plan = planFor(record, recipeId)
    const reader = await fileReader(resolvePath(ctx.home, plan.source.path))
    try {
      await layout(plan, await readSafetensorsHeader(reader, signal), reader, signal)
    } finally {
      reader.close()
    }
    return null
  } catch (error) {
    if (error instanceof ConvertUnsupported) return error.message
    throw error
  }
}

/** A few converter threads; `run` hands one weight to the next free one. */
function createPool(size: number) {
  const workers = Array.from({ length: size }, () => new Worker(new URL('./convert-worker.ts', import.meta.url).href, { type: 'module' }))
  const idle = [...workers]
  const waiting: (() => void)[] = []
  let next = 0
  /** The bytes that replace one tensor: its INT8 rows and scales, or its BF16 values (a cast). */
  async function run(bytes: Uint8Array, convert: Conversion, groupSize: number): Promise<Uint8Array[]> {
    while (!idle.length) await new Promise<void>((resolve) => waiting.push(resolve))
    const worker = idle.pop()!
    const id = next++
    try {
      return await new Promise((resolve, reject) => {
        worker.onmessage = (event: MessageEvent<ConvertDone>) => {
          if (event.data.id !== id) return
          if ('error' in event.data) reject(new Error(event.data.error))
          else resolve(event.data.parts.map((part) => new Uint8Array(part)))
        }
        worker.onerror = (event) => { event.preventDefault(); reject(new Error(event.message || 'The converter thread failed.')) }
        // handed over, not copied, when the read filled its own buffer
        const buffer = (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer) as ArrayBuffer
        const scales = convert.scales ? convert.scales.slice().buffer as ArrayBuffer : null
        const task: ConvertTask = { id, bytes: buffer, dtype: convert.dtype, cols: convert.cols, groupSize, scales, cast: convert.cast }
        worker.postMessage(task, scales ? [buffer, scales] : [buffer])
      })
    } finally {
      idle.push(worker)
      waiting.shift()?.()
    }
  }
  return { size, run, close: () => { for (const worker of workers) worker.terminate() } }
}

async function writeAll(file: FileHandle, bytes: Uint8Array): Promise<void> {
  let written = 0
  while (written < bytes.length) {
    const { bytesWritten } = await file.write(bytes, written, bytes.length - written)
    written += bytesWritten
  }
}

/**
 * Converts a record's main file by a recipe and returns the new record (written, not yet indexed: the library indexes it
 * and links it into its view). Progress reports source bytes converted (stage `converting`), then the copy's hash.
 */
export async function convert(ctx: LibraryContext, record: ModelRecord, recipeId: string, options: { progress: ProgressSink; signal: AbortSignal; threads?: number }): Promise<ModelRecord> {
  const plan = planFor(record, recipeId)
  const sourcePath = resolvePath(ctx.home, plan.source.path)
  const reader = await fileReader(sourcePath)
  const id = ulid()
  const fileName = variantFileName(basename(plan.source.path), plan.recipe)
  const partial = join(transfersDir(ctx.home), `${id}.${fileName}.partial`)
  let output: FileHandle | null = null
  const pool = createPool(Math.max(1, Math.min(options.threads ?? MAX_THREADS, navigator.hardwareConcurrency - 1 || 1, MAX_THREADS)))
  try {
    const header = await readSafetensorsHeader(reader, options.signal)
    const { entries, description } = await layout(plan, header, reader, options.signal)
    const dataStart = 8 + header.headerSize
    const bytesTotal = entries.reduce((sum, entry) => entry.from === entry.name ? sum + (header.offsets[entry.from][1] - header.offsets[entry.from][0]) : sum, 0)
    const metadata = variantMetadata(header.metadata, plan.recipeId, plan.source.sha256 ?? null)
    await mkdir(transfersDir(ctx.home), { recursive: true })
    output = await open(partial, 'w')
    await writeAll(output, safetensorsHeader(entries, metadata))

    // weights are read and converted a few at a time and written in the header's order
    let bytesDone = 0
    const report = () => options.progress({ stage: 'converting', current: record.name, bytesDone, bytesTotal })
    report()
    const pending: Promise<Uint8Array[]>[] = []
    const flush = async () => {
      for (const part of await pending.shift()!) await writeAll(output!, part)
    }
    for (const entry of entries) {
      options.signal.throwIfAborted()
      if (entry.from !== entry.name) continue // a scale or description: written with its weight
      const [start, end] = header.offsets[entry.from]
      const bytes = await reader.read(dataStart + start, end - start, options.signal)
      if (bytes.length !== end - start) throw new Error(`${basename(plan.source.path)} ends inside ${entry.name}.`)
      const size = bytes.length
      const convert = entry.convert
      pending.push(convert
        ? pool.run(bytes, convert, plan.groupSize).then((parts) => { bytesDone += size; report(); return convert.cast ? parts : [...parts, description] })
        : Promise.resolve().then(() => { bytesDone += size; report(); return [bytes] }))
      while (pending.length >= pool.size) await flush()
    }
    while (pending.length) await flush()
    await output.close()
    output = null

    const size = (await stat(partial)).size
    const sha256 = await hashFile(partial, {
      signal: options.signal,
      onProgress: (done) => options.progress({ stage: 'hashing', current: fileName, bytesDone: done, bytesTotal: size }),
    })
    const dest = join(storeDir(ctx.home, id), fileName)
    await mkdir(storeDir(ctx.home, id), { recursive: true })
    await rename(partial, dest)

    let precision = record.classification.precision
    const check = await fileReader(dest)
    try {
      precision = (await inspect(check)).precision ?? precision
    } catch {
      // the header was written above; an inspection failure only leaves the source's precision on the copy
    } finally {
      check.close()
    }
    const sourceLink = record.links.find((link) => link.view === 'comfyui')
    const link = sourceLink
      ? { ...sourceLink, name: variantFileName(sourceLink.name, plan.recipe) }
      : defaultViewLink({ kind: record.overrides.kind ?? record.classification.kind, family: record.overrides.family ?? record.classification.family, fileName, familyDirs: ctx.config.familyDirs })
    const now = new Date().toISOString()
    const converted: ModelRecord = {
      schema: 1, id,
      name: record.name,
      version: [record.version, plan.recipe.label].filter(Boolean).join(' · '),
      source: record.source,
      files: [{ path: join(LAYOUT.store, id, fileName), name: fileName, size, sha256, role: 'model', format: 'safetensors' }],
      classification: { ...structuredClone(record.classification), precision },
      overrides: structuredClone(record.overrides),
      triggerWords: [...record.triggerWords],
      tags: [...record.tags],
      ...(record.description ? { description: record.description } : {}),
      ...(record.baseModel ? { baseModel: record.baseModel } : {}),
      media: [],
      ...(record.license ? { license: record.license } : {}),
      ...(record.creator ? { creator: record.creator } : {}),
      nsfw: record.nsfw,
      links: [link],
      ...(record.url ? { url: record.url } : {}),
      origin: { via: 'convert', at: now, from: record.id, recipe: plan.recipeId },
      createdAt: now,
      updatedAt: now,
    }
    await writeRecord(ctx.home, converted)
    options.progress({ stage: 'done', bytesDone: bytesTotal, bytesTotal })
    return converted
  } catch (error) {
    await output?.close().catch(() => {})
    await removeQuiet(partial)
    await removeQuiet(storeDir(ctx.home, id), { recursive: true })
    throw error
  } finally {
    pool.close()
    reader.close()
  }
}
