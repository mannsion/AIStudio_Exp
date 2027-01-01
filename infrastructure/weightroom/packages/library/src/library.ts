import { mkdir } from 'node:fs/promises'
import { classify } from '../../core/mod.ts'
import type {
  LearnDeps,
  LibraryApi,
  LibraryPage,
  LibraryQuery,
  MediaFetcher,
  ModelRecord,
  OverridesPatch,
  ProgressSink,
  RecordPatch,
  RegisterInput,
  Resolution,
  Sources,
  ViewLink,
  ViewSyncResult,
  WeightroomConfig,
  WeightroomConfiguration,
} from '../../core/mod.ts'
import { pathExists, removeQuiet } from './atomic.ts'
import { loadOrCreateConfig, saveConfig } from './config.ts'
import { install as installImpl } from './install.ts'
import { conversionProblem as conversionProblemImpl, convert as convertImpl } from './convert.ts'
import { register as registerImpl } from './register.ts'
import { resync as resyncImpl } from './resync.ts'
import { learn as learnImpl, needsLearning as needsLearningImpl } from './learn.ts'
import { verify as verifyImpl } from './verify.ts'
import { IndexDb, openOrRebuildIndex } from './index-db.ts'
import { cardPath, mediaDir, pagePath, resolvePath as resolvePathIn, storeDir } from './paths.ts'
import { listRecordIds, readAllRecords, readRecord, removeRecord, writeRecord } from './records.ts'
import { listSummaries } from './query.ts'
import { addLinkToRecord, syncViews as syncViewsImpl } from './views.ts'

/** Merges an overrides patch into a record's current overrides: a key present as `null` clears it, a key left out of the patch keeps its current value. */
function mergeOverrides(current: ModelRecord['overrides'], patch: OverridesPatch): ModelRecord['overrides'] {
  const merged: ModelRecord['overrides'] = { ...current }
  for (const key of Object.keys(patch) as (keyof OverridesPatch)[]) {
    const value = patch[key]
    if (value == null) delete merged[key]
    else (merged as Record<string, unknown>)[key] = value
  }
  return merged
}

/** Everything the library's sub-modules (install/verify) need from the open library. */
export type LibraryContext = {
  home: string
  config: WeightroomConfig
  indexDb: IndexDb
}

export class Library implements LibraryApi {
  readonly home: string
  config: WeightroomConfig
  private indexDb: IndexDb

  constructor(home: string, config: WeightroomConfig, indexDb: IndexDb) {
    this.home = home
    this.config = config
    this.indexDb = indexDb
  }

  private get ctx(): LibraryContext {
    return { home: this.home, config: this.config, indexDb: this.indexDb }
  }

  resolvePath(relative: string): string {
    return resolvePathIn(this.home, relative)
  }

  async list(query: LibraryQuery): Promise<LibraryPage> {
    return listSummaries(this.indexDb, query)
  }

  async get(id: string): Promise<ModelRecord | null> {
    return await readRecord(this.home, id)
  }

  async update(id: string, patch: RecordPatch): Promise<ModelRecord> {
    const record = await readRecord(this.home, id)
    if (!record) throw new Error(`no such record: ${id}`)
    const overrides = patch.overrides ? mergeOverrides(record.overrides, patch.overrides) : record.overrides
    const classification = patch.overrides
      ? classify(record.classification.claims, {
        overrides, precision: record.classification.precision, format: record.classification.format,
      })
      : record.classification
    const updated: ModelRecord = {
      ...record,
      name: patch.name ?? record.name,
      tags: patch.tags ?? record.tags,
      triggerWords: patch.triggerWords ?? record.triggerWords,
      notes: patch.notes ?? record.notes,
      overrides,
      classification,
      updatedAt: new Date().toISOString(),
    }
    await writeRecord(this.home, updated)
    this.indexDb.upsertRecord(updated)
    return updated
  }

  async remove(id: string, options: { files: boolean }): Promise<void> {
    const record = await readRecord(this.home, id)
    if (!record) return
    await this.removeRecords([record], options.files, {})
  }

  async allRecords(): Promise<ModelRecord[]> {
    return await readAllRecords(this.home)
  }

  viewEntries(): { view: ViewLink['view']; entryPath: string; recordId: string }[] {
    return (['comfyui', 'llm'] as const).flatMap((view) => this.indexDb.listViewEntries(view).map((entry) => ({ view, ...entry })))
  }

  async removeAll(ids: string[], options: { each?: (record: ModelRecord) => void; signal?: AbortSignal }): Promise<void> {
    const records: ModelRecord[] = []
    for (const id of ids) {
      const record = await readRecord(this.home, id)
      if (record) records.push(record)
    }
    await this.removeRecords(records, true, options)
  }

  /** The one removal: a record with its converted copies (caches of it, files and all), then the views follow once. */
  private async removeRecords(records: ModelRecord[], files: boolean, options: { each?: (record: ModelRecord) => void; signal?: AbortSignal }): Promise<void> {
    try {
      for (const record of records) {
        options.signal?.throwIfAborted()
        const copies = (await readAllRecords(this.home)).filter((item) => item.origin.via === 'convert' && item.origin.from === record.id)
        options.each?.(record)
        for (const item of [record, ...copies]) {
          if (files || item !== record) await removeQuiet(storeDir(this.home, item.id), { recursive: true })
          await removeQuiet(cardPath(this.home, item.id))
          await removeQuiet(pagePath(this.home, item.id))
          await removeQuiet(mediaDir(this.home, item.id), { recursive: true })
          await removeRecord(this.home, item.id)
          this.indexDb.deleteRecord(item.id)
        }
      }
    } finally {
      const remaining = await readAllRecords(this.home)
      assertLinked(await syncViewsImpl(this.home, this.config, this.indexDb, remaining))
    }
  }

  /** The converted copy of a record by a variants.json recipe, when one was made. */
  async variantOf(id: string, recipe: string): Promise<ModelRecord | null> {
    return (await readAllRecords(this.home)).find((item) => item.origin.via === 'convert' && item.origin.from === id && item.origin.recipe === recipe) ?? null
  }

  /** Why a recipe cannot convert a record (in words), or null when it can. */
  async conversionProblem(id: string, recipe: string, signal?: AbortSignal): Promise<string | null> {
    const record = await readRecord(this.home, id)
    if (!record) return 'That model is not in the library.'
    return await conversionProblemImpl(this.ctx, record, recipe, signal)
  }

  /** Converts a record by a variants.json recipe (or returns the copy already made), indexes the copy and links it beside its source. */
  async convert(id: string, recipe: string, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord> {
    const existing = await this.variantOf(id, recipe)
    if (existing) return existing
    const record = await readRecord(this.home, id)
    if (!record) throw new Error('That model is not in the library.')
    const converted = await convertImpl(this.ctx, record, recipe, options)
    await this.linkThenIndex(converted, `Converted ${record.name}, but`)
    return converted
  }

  /** Registers a LoRA forged in AIStudio from the inbox (library/src/register.ts), indexes it and links it into the views. */
  async register(input: RegisterInput, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord> {
    const record = await registerImpl(this.ctx, input, options)
    await this.linkThenIndex(record, `Registered ${record.name}, but`)
    return record
  }

  async findBySha256(sha256: string): Promise<ModelRecord | null> {
    const id = this.indexDb.findBySha256(sha256)
    return id ? await readRecord(this.home, id) : null
  }

  async install(
    resolution: Resolution,
    options: {
      files?: string[]
      sources: Sources
      media: MediaFetcher
      progress: ProgressSink
      signal: AbortSignal
      /** reuse this record id (a paused/restarted download job keeps the same store/<id>/ destination) */
      id?: string
      link?: ViewLink
      asFolder?: boolean
      from?: { dir: string; move: boolean }
    },
  ): Promise<ModelRecord> {
    const record = await installImpl(this.ctx, resolution, options)
    await this.linkThenIndex(record, `Installed ${record.name}, but`)
    return record
  }

  /**
   * A new record's files go into the views before the index lists it: `ensure` answers `present` from the index, and a
   * workflow told so loads the file from a view at once (ComfyUI refused a song's model 34 ms before its link existed).
   * The record is indexed even when linking fails, as before, so the failure names a model the library shows.
   */
  private async linkThenIndex(record: ModelRecord, failure: string): Promise<void> {
    try {
      assertLinked(await syncViewsImpl(this.home, this.config, this.indexDb, await readAllRecords(this.home)), failure)
    } finally {
      this.indexDb.upsertRecord(record)
    }
  }

  async resync(id: string, options: { sources: Sources; media: MediaFetcher; signal: AbortSignal }): Promise<ModelRecord> {
    await this.refuseCopy(id, 'resync')
    const record = await resyncImpl(this.ctx, id, options)
    this.indexDb.upsertRecord(record)
    return record
  }

  async learn(id: string, options: { assistant: LearnDeps; force?: boolean; signal: AbortSignal }): Promise<ModelRecord> {
    await this.refuseCopy(id, 'learn')
    return await learnImpl(this.ctx, id, options)
  }

  async needsLearning(options?: { skipPermanent?: boolean; all?: boolean }): Promise<string[]> {
    const ids = await needsLearningImpl(this.ctx, options)
    const copies = new Set((await readAllRecords(this.home)).filter((item) => item.origin.via === 'convert').map((item) => item.id))
    return ids.filter((id) => !copies.has(id))
  }

  /** A converted copy has no page of its own: it is resynced and learned through its source. */
  private async refuseCopy(id: string, action: 'resync' | 'learn'): Promise<void> {
    const record = await readRecord(this.home, id)
    if (record?.origin.via !== 'convert') return
    const source = await readRecord(this.home, record.origin.from)
    throw new Error(`${record.name} (${record.version ?? 'converted'}) is a converted copy: ${action} ${source ? source.name : 'its source'} instead.`)
  }

  async verify(
    ids: string[] | 'all',
    options: { progress: ProgressSink; signal: AbortSignal },
  ): Promise<{ ok: string[]; failed: { id: string; error: string }[] }> {
    const result = await verifyImpl(this.ctx, ids, options)
    // a record whose files now read as another kind moved its default link: the views follow it
    if (result.relinked.length) assertLinked(await syncViewsImpl(this.home, this.config, this.indexDb, await readAllRecords(this.home)), 'Verified, but')
    return { ok: result.ok, failed: result.failed }
  }

  async syncViews(): Promise<ViewSyncResult[]> {
    const all = await readAllRecords(this.home)
    return await syncViewsImpl(this.home, this.config, this.indexDb, all)
  }

  async addLink(id: string, link: ViewLink): Promise<ModelRecord> {
    const record = await addLinkToRecord(this.home, this.indexDb, id, link)
    const all = await readAllRecords(this.home)
    assertLinked(await syncViewsImpl(this.home, this.config, this.indexDb, all), `Linked ${record.name}, but`)
    return record
  }

  async setViewModes(modes: Partial<Record<ViewLink['view'], 'symlink' | 'hardlink'>>): Promise<ViewSyncResult[]> {
    const views = { ...this.config.views }
    for (const [view, mode] of Object.entries(modes) as [ViewLink['view'], 'symlink' | 'hardlink'][]) {
      views[view] = { mode }
    }
    this.config = { ...this.config, views }
    await saveConfig(this.home, this.config)
    const all = await readAllRecords(this.home)
    const results = await syncViewsImpl(this.home, this.config, this.indexDb, all)
    assertLinked(results, 'View modes changed, but')
    return results
  }

  async setHostConfiguration(configuration: WeightroomConfiguration): Promise<void> {
    this.config = { ...this.config, hostConfiguration: configuration }
    await saveConfig(this.home, this.config)
  }
}

/** View links are how ComfyUI and llama.cpp servers see the library, so a failed link fails the operation instead of passing silently. */
function assertLinked(results: ViewSyncResult[], prefix = 'The library changed, but') {
  const errors = results.flatMap((result) => result.errors.map((error) => `${result.view}/${error.path}: ${error.error}`))
  if (errors.length) throw new Error(`${prefix} ${errors.length} view link(s) failed: ${errors.slice(0, 3).join('; ')}`)
}

export async function openLibrary(home: string, options?: { create?: boolean }): Promise<Library> {
  const create = options?.create ?? false
  const homeExists = await pathExists(home)
  if (!homeExists) {
    if (!create) throw new Error(`weightroom home not found: ${home}`)
    await mkdir(home, { recursive: true })
  }
  const config = await loadOrCreateConfig(home, create)
  const indexDb = await openOrRebuildIndex(home)
  return new Library(home, config, indexDb)
}

export async function saveLibraryConfig(library: Library): Promise<void> {
  await saveConfig(library.home, library.config)
}

export async function listAllIds(home: string): Promise<string[]> {
  return await listRecordIds(home)
}
