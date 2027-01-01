/**
 * An in-memory `WeightroomClient` backed by realistic fixtures (`mock-data.ts`), for
 * developing `apps/web` (or any host) with no server running. Enabled there via
 * `VITE_WEIGHTROOM_MOCK=1`. The running download job's progress ticks forward on an
 * interval and is pushed to `events()` subscribers, so `useJobs`/`useJob` exercise the
 * same live-update path they use against the real server.
 */
import type { WeightroomClient } from './client.ts'
import type {
  AiKindInfo, AiModels, AiProvider, AiProviderInput, AiProviderPatch, AiSettings, AiTestResult, AssistantSettingsInput,
  CatalogPage, CatalogQuery, ClearedJobs, ComfyEntry, DigestParams, DownloadRequest, EnsureRequest, EnsureResponse, Health, InstalledSources, JobsQuery, ModelPage,
  ModelResearch, ModelView, ModelsQuery, NotesPage, NotesQuery, NotesSummary, RecordPatch, ResearchNote, ResearchNoteInput, ResearchRequest, ResearchResults,
  RemovalPlan, RemovalRequest, ResolvePreview, ResolveRequest, SearchParams, StorageRecord, StorageReport, ServerEvent, SearchPage, SourceVocabulary, Taxonomy, VariantResponse, ViewStatus, ViewSync,
} from '../../server/src/contract.ts'
import type { Job, JobState, ModelDetail, SearchHit, SourceId, SourcePage, Target, TargetPlan, ViewLink } from '../../core/src/types.ts'
import { nsfwVerdict } from '../../core/src/nsfw.ts'
import { modelDigest } from '../../core/src/digest.ts'
import { familiesWithin } from '../../core/src/families.ts'
import { checkedNote, checkedResearchRequest, digestOptionsOf, NOTES_PAGE } from '../../core/src/research.ts'
import type { WeightroomConfiguration } from '../../core/src/configuration.ts'
import { installedFor, installedSourcesOf } from '../../core/src/status.ts'
import { keysOfRef } from '../../core/src/references.ts'
import { fallbackVocabulary } from '../../core/src/search.ts'
import {
  comfyEntries, fakeHash, health as healthFixture, initialJobs, modelDetailCivitai, modelDetailHf, modelPage,
  modelSummaries, modelViewFor, recordFor, searchHitsCivitai, searchHitsHf, searchPage, storageFixtures, targetPlans, targets as targetFixtures,
  taxonomy as taxonomyFixture, viewStatuses as viewStatusFixtures,
} from './mock-data.ts'

const DOWNLOAD_TICK_MS = 1000
const DOWNLOAD_TICK_BYTES = 24_000_000

function clone<T>(value: T): T {
  return structuredClone(value)
}

function matchesQuery(name: string, q?: string): boolean {
  if (!q) return true
  return name.toLowerCase().includes(q.toLowerCase())
}

const MOCK_AI_KINDS: AiKindInfo[] = [
  { kind: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', account: true, keyRequired: true },
  { kind: 'xai', label: 'xAI Grok', baseUrl: 'https://api.x.ai/v1', account: true, keyRequired: true },
  { kind: 'meta', label: 'Meta Llama', baseUrl: 'https://api.llama.com/compat/v1', account: false, keyRequired: true },
  { kind: 'deepseek', label: 'DeepSeek', baseUrl: 'https://api.deepseek.com', account: false, keyRequired: true },
  { kind: 'custom', label: 'Custom (OpenAI-compatible)', baseUrl: null, account: false, keyRequired: false },
]

export function createMockClient(): WeightroomClient {
  const jobs = new Map(initialJobs.map((job) => [job.id, clone(job)]))
  const patches = new Map<string, RecordPatch>()
  const removedModels = new Set<string>()
  const removedLeftovers = new Set<string>()
  const listeners = new Set<(event: ServerEvent) => void>()
  const derive = (provider: AiProvider): AiProvider => {
    const account = Boolean(provider.account?.signedIn)
    const using = provider.auth === 'account' && account ? 'account' : provider.keySet || provider.kind === 'custom' ? 'key' : account ? 'account' : null
    return { ...provider, using, configured: using !== null }
  }
  let aiProviders: AiProvider[] = MOCK_AI_KINDS.filter((info) => info.kind !== 'custom').map((info) => derive({
    id: info.kind, kind: info.kind, label: info.label, enabled: true, baseUrl: info.baseUrl!, auth: info.account ? 'account' : 'key', builtin: true,
    configured: false, using: null, keySet: false, account: info.account ? { signedIn: false, email: null, expiresAt: null, login: null } : null,
  }))
  let assistant: Pick<AiSettings['assistant'], 'enabled' | 'providerId' | 'model' | 'bounds'> = { enabled: false, providerId: null, model: '', bounds: {} }
  const aiSettings = (): AiSettings => ({
    assistant: { ...assistant, ready: assistant.enabled && Boolean(assistant.providerId && assistant.model), problem: null },
    providers: clone(aiProviders.map(derive)),
    kinds: clone(MOCK_AI_KINDS),
  })

  const emit = (event: ServerEvent) => {
    for (const listener of listeners) listener(event)
  }

  const timer = setInterval(() => {
    const running = [...jobs.values()].find((job) => job.state === 'running')
    if (!running) {
      // Nothing in flight — promote the oldest queued download so it doesn't sit
      // at 0% forever (the real server's scheduler does this; the mock imitates it).
      const next = [...jobs.values()]
        .filter((job) => job.state === 'queued' && job.type === 'download')
        .sort((a, b) => a.createdAt.localeCompare(b.createdAt))[0]
      if (next) {
        const started: Job = { ...next, state: 'running', startedAt: new Date().toISOString(), progress: { ...next.progress, stage: 'downloading' } }
        jobs.set(started.id, started)
        emit({ type: 'job', job: clone(started) })
      }
      return
    }
    if (running.progress.bytesTotal === null) return
    const bytesDone = Math.min(running.progress.bytesTotal, running.progress.bytesDone + DOWNLOAD_TICK_BYTES)
    const done = bytesDone >= running.progress.bytesTotal
    const updated: Job = {
      ...running,
      state: done ? 'done' : 'running',
      progress: {
        ...running.progress,
        stage: done ? 'done' : 'downloading',
        bytesDone,
        filesDone: done ? 1 : 0,
        speed: done ? 0 : DOWNLOAD_TICK_BYTES,
        eta: done ? 0 : Math.round((running.progress.bytesTotal - bytesDone) / DOWNLOAD_TICK_BYTES),
      },
      finishedAt: done ? new Date().toISOString() : undefined,
    }
    jobs.set(updated.id, updated)
    emit({ type: 'job', job: clone(updated) })
    if (done) emit({ type: 'models.changed', ids: updated.modelIds })
  }, DOWNLOAD_TICK_MS)
  // Bun/Node timers shouldn't keep a short-lived dev process alive; browsers ignore `unref`.
  ;(timer as unknown as { unref?: () => void }).unref?.()

  function requireJob(id: string): Job {
    const job = jobs.get(id)
    if (!job) throw new Error(`mock job not found: ${id}`)
    return job
  }

  function summaries() {
    return modelSummaries.filter((item) => !removedModels.has(item.id))
  }

  const viewModeOverrides = new Map<ViewStatus['view'], 'symlink' | 'hardlink'>()
  function viewStatusesNow(): ViewStatus[] {
    return viewStatusFixtures.map((v) => ({ ...v, mode: viewModeOverrides.get(v.view) ?? v.mode }))
  }

  // Storage: the fixture models are each their own size on disk (the first is pinned by a host), then `storageFixtures()` (converted
  // copies, a merge, a forged LoRA, duplicates, `other` folders); leftovers: partial downloads (two stale), an inbox file, a cache, an orphan.
  const MOCK_LEFTOVERS: StorageReport['leftovers'] = [
    { kind: 'transfer', path: 'transfers/01JMOCKPART1.partial', bytes: 3_100_000_000, modifiedAt: '2026-09-02T09:00:00.000Z', note: 'Partial download, 3.1 GB of 6.0 GB, untouched since 2 Sep.', removable: true },
    { kind: 'transfer', path: 'transfers/01JMOCKPART2.partial', bytes: 11_400_000_000, modifiedAt: '2026-08-14T17:30:00.000Z', note: 'Partial download, 11.4 GB of 24.0 GB, untouched since 14 Aug.', removable: true },
    { kind: 'transfer', path: 'transfers/01JMOCKPART3.partial', bytes: 1_800_000_000, modifiedAt: null, note: 'Downloading now, 1.8 GB of 4.2 GB.', removable: false },
    { kind: 'inbox', path: 'inbox/merge/qwen-blend-test.safetensors', bytes: 20_500_000_000, modifiedAt: '2026-11-10T21:00:00.000Z', note: 'Made in AIStudio (merge) and never saved to the library; Save would add it, removing it loses it.', removable: true },
    { kind: 'orphan', path: 'store/01JMOCKGONE0000000000000', bytes: 640_000_000, modifiedAt: '2026-10-20T08:00:00.000Z', note: 'A model folder whose record is gone.', removable: true },
    { kind: 'broken-link', path: 'views/comfyui/loras/old-style.safetensors', bytes: 0, modifiedAt: '2026-10-01T08:00:00.000Z', note: 'A link to a file that is gone.', removable: true },
    { kind: 'cache', path: 'cache/sources.sqlite', bytes: 48_000_000, modifiedAt: null, note: 'The search and model page cache: an open database, kept.', removable: false },
  ]
  function storageRecords(): StorageRecord[] {
    const fromSummaries: StorageRecord[] = modelSummaries.filter((item) => !removedModels.has(item.id)).map((item, index) => ({
      id: item.id, name: item.name, version: item.version ?? null, kind: item.kind, family: item.family, familyLabel: item.family, source: item.source,
      origin: 'download', sourceRef: item.sourceRef, createdAt: item.createdAt, lastAskedAt: index === 0 ? '2026-11-18T10:00:00.000Z' : null,
      bytes: item.size, sharedBytes: 0, sharedWith: [], duplicateOf: [], extraBytes: 200_000, links: item.links,
      uses: index === 0 ? [{ by: 'AIStudio · image stage', pinned: true }] : [], copies: [], copyOf: null, variant: null, parents: [], children: [],
      hostWants: true, folder: item.links.find((link) => link.view === 'comfyui')?.folder.split('/')[0] ?? null, missingFiles: 0,
    }))
    const present = storageFixtures().filter((record) => !removedModels.has(record.id) && !(record.copyOf && removedModels.has(record.copyOf)))
    const ids = new Set(present.map((record) => record.id))
    // what a removal took away leaves the relations: copies go with their source, a parent that is gone is no longer in the library
    return [...fromSummaries, ...present.map((record) => ({
      ...record,
      copies: record.copies.filter((id) => ids.has(id)),
      children: record.children.filter((id) => ids.has(id)),
      duplicateOf: record.duplicateOf.filter((id) => ids.has(id)),
      parents: record.parents.map((parent) => ({ ...parent, id: parent.id && ids.has(parent.id) ? parent.id : null })),
    }))]
  }
  function storageNow(): StorageReport {
    const records = storageRecords()
    const leftovers = MOCK_LEFTOVERS.filter((item) => !removedLeftovers.has(item.path))
    const models = records.reduce((sum, record) => sum + record.bytes, 0)
    const leftoverBytes = leftovers.reduce((sum, item) => sum + item.bytes, 0)
    const bucket = (id: (record: StorageRecord) => string | null) => {
      const buckets = new Map<string | null, { id: string | null; label: string; bytes: number; count: number }>()
      for (const record of records) {
        const key = id(record)
        const item = buckets.get(key) ?? { id: key, label: key ?? 'Unknown', bytes: 0, count: 0 }
        item.bytes += record.bytes + record.extraBytes
        item.count++
        buckets.set(key, item)
      }
      return [...buckets.values()].sort((a, b) => b.bytes - a.bytes)
    }
    return {
      measuredAt: new Date().toISOString(), usageSince: new Date(Date.now() - 200 * 86_400_000).toISOString(), durationMs: 1200, home: '/mock/weightroom', disk: { total: 4_000_000_000_000, free: 900_000_000_000 },
      totals: { home: models + leftoverBytes + 10_000_000, models, metadata: 10_000_000, leftovers: leftoverBytes },
      byKind: bucket((record) => record.kind), byFamily: bucket((record) => record.family), bySource: bucket((record) => record.source),
      records, hidden: { count: 0, bytes: 0 }, leftovers,
    }
  }
  function planNow(request: RemovalRequest): RemovalPlan {
    const report = storageNow()
    const byId = new Map(report.records.map((record) => [record.id, record]))
    // a converted copy is removed with its source: its bytes are freed by that item, and a copy asked for beside it is not listed twice
    const asked = new Set(request.ids ?? [])
    const items = (request.ids ?? []).flatMap((id) => {
      const record = byId.get(id)
      if (!record || (record.copyOf && asked.has(record.copyOf))) return []
      const copies = record.copies.flatMap((copyId) => byId.get(copyId) ?? [])
      const uses = [...record.uses, ...copies.flatMap((copy) => copy.uses)]
      return [{
        id, name: record.name, version: record.version, copies: copies.map((copy) => ({ id: copy.id, name: copy.name })),
        frees: [record, ...copies].reduce((sum, item) => sum + item.bytes + item.extraBytes, 0), keeps: 0, uses,
        pinned: uses.some((use) => use.pinned), links: record.links,
      }]
    })
    const leftovers = report.leftovers.filter((item) => request.leftovers?.includes(item.path) && item.removable)
    return {
      items, leftovers, frees: items.reduce((sum, item) => sum + item.frees, 0) + leftovers.reduce((sum, item) => sum + item.bytes, 0),
      pinned: items.filter((item) => item.pinned).map((item) => item.id), unknown: (request.ids ?? []).filter((id) => !byId.has(id)),
    }
  }

  // Shared by `download` and `ensure` (which starts a download the same way for a 'missing' item).
  function createDownloadJob(body: DownloadRequest): Job {
    const id = `01JMOCKDOWNLOAD${fakeHash(body.ref).slice(0, 10).toUpperCase()}`
    // A real job's size comes from the resolved revision; the mock guesses from whichever
    // fixture detail the ref looks like it belongs to, so the Downloads tab has something
    // believable to animate instead of sitting at 0 B forever.
    const bytesTotal = body.ref.startsWith('hf:')
      ? modelDetailHf.versions[0]?.files[0]?.size ?? 150_000_000
      : modelDetailCivitai.versions[0]?.files[0]?.size ?? 150_000_000
    const job: Job = {
      id, type: 'download', state: 'queued', title: body.title?.trim() || body.ref,
      params: { ref: body.ref, files: body.files, link: body.link, asFolder: body.asFolder },
      progress: { stage: 'queued', bytesDone: 0, bytesTotal, filesDone: 0, filesTotal: body.files?.length ?? 1, speed: 0, eta: null },
      modelIds: [], createdAt: new Date().toISOString(),
    }
    jobs.set(id, job)
    emit({ type: 'job', job: clone(job) })
    return job
  }

  function mockJob(type: Job['type'], title: string, ids: string[], bytesDone = 0, items = ids.length): Job {
    const id = `01JMOCK${type.toUpperCase().replace('-', '')}${Date.now()}`
    const job: Job = {
      id, type, state: 'done', title, params: { ids },
      progress: { stage: 'done', bytesDone, bytesTotal: null, filesDone: items, filesTotal: items, speed: 0, eta: null },
      modelIds: ids, createdAt: new Date().toISOString(),
    }
    jobs.set(id, job)
    emit({ type: 'job', job: clone(job) })
    return clone(job)
  }

  // each source's own filters, applied to its fixtures the way the source would
  function searchFixtures(query: SearchParams): SearchPage {
    if (query.source === 'modelscope') {
      return searchPage([])
    }
    if (query.source === 'hf') {
      return searchPage(searchHitsHf.filter((hit) =>
        matchesQuery(hit.name, query.q) &&
        (!query.task || hit.hf.task === query.task) &&
        (!query.library || hit.hf.library === query.library || hit.tags.includes(query.library)) &&
        (!query.author || hit.creator?.name === query.author) &&
        (!query.baseModel || hit.hf.baseModels.some((base) => base.repo === query.baseModel && (!query.relation || base.relation === query.relation))) &&
        (query.nsfw || !hit.nsfw)
      ))
    }
    return searchPage(searchHitsCivitai.filter((hit) =>
      matchesQuery(hit.name, query.q) &&
      (!query.types?.length || query.types.includes(hit.civitai.type)) &&
      (!query.baseModels?.length || hit.civitai.baseModels.some((base) => query.baseModels!.includes(base))) &&
      (!query.username || hit.creator?.name === query.username) &&
      (!query.tag || hit.tags.includes(query.tag)) &&
      (query.nsfw || !hit.nsfw)
    ))
  }

  let configuration: WeightroomConfiguration = {}

  // research notes as the server keeps them, one per model, author and topic
  const notes: ResearchNote[] = []
  const detailFor = (source: SourceId, id: string): ModelDetail => clone(source === 'hf' || id.includes('/') ? modelDetailHf : modelDetailCivitai)
  const notesOf = (source: SourceId, id: string) =>
    notes.filter((note) => note.source === source && note.modelId === id).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
  function summaryOf(source: SourceId, id: string): NotesSummary | null {
    const own = notesOf(source, id)
    if (!own.length) return null
    const count = (verdict: ResearchNote['verdict']) => own.filter((note) => note.verdict === verdict).length
    return { notes: own.length, recommended: count('recommended'), promising: count('promising'), rejected: count('rejected'), updatedAt: own[0].updatedAt }
  }
  function withNotes<T extends SearchHit>(hit: T): T {
    const summary = summaryOf(hit.source, hit.id)
    return summary ? { ...hit, notes: summary } : hit
  }
  function researchFor(source: SourceId, id: string, params: DigestParams = {}): ModelResearch {
    const detail = detailFor(source, id)
    return { digest: modelDigest(detail, digestOptionsOf(params)), notes: clone(notesOf(source, detail.id)) }
  }

  return {
    health: async (): Promise<Health> => clone(healthFixture),

    configure: async (next: WeightroomConfiguration): Promise<WeightroomConfiguration> => {
      configuration = clone(next)
      emit({ type: 'configuration.changed', configuration: clone(configuration) })
      return clone(configuration)
    },

    configuration: async (): Promise<WeightroomConfiguration> => clone(configuration),

    taxonomy: async (): Promise<Taxonomy> => clone(taxonomyFixture),

    search: async (query: SearchParams): Promise<SearchPage> => {
      const page = searchFixtures(query)
      return { ...page, hits: page.hits.map(withNotes) }
    },

    // the fixtures as the source cache's local catalog would hold them after seeing them in searches
    catalog: async (query: CatalogQuery): Promise<CatalogPage> => {
      const words = (query.q ?? '').toLowerCase().split(/\s+/).filter(Boolean)
      const families = query.family?.length ? query.lineage === false ? query.family : familiesWithin(query.family) : null
      const hits = [...searchHitsCivitai, ...searchHitsHf].filter((hit) =>
        (!query.source || hit.source === query.source) &&
        (!query.kind?.length || (hit.kind !== null && query.kind.includes(hit.kind))) &&
        (!families || (hit.family !== null && families.includes(hit.family))) &&
        (!query.tags?.length || query.tags.every((tag) => hit.tags.some((own) => own.toLowerCase() === tag.toLowerCase()))) &&
        (query.content !== 'sfw' || !hit.nsfw) && (query.content !== 'nsfw' || hit.nsfw) &&
        words.every((word) => `${hit.name} ${hit.tags.join(' ')} ${hit.creator?.name ?? ''}`.toLowerCase().includes(word)))
      const offset = query.offset ?? 0
      const limit = query.limit ?? 50
      const seenAt = new Date(0).toISOString()
      return {
        items: hits.slice(offset, offset + limit).map((hit) => ({ hit: withNotes(clone(hit)), seenAt, detailAt: null })),
        total: hits.length, next: offset + limit < hits.length ? offset + limit : null,
      }
    },

    research: async (source: SourceId, id: string, options?: DigestParams): Promise<ModelResearch> => researchFor(source, id, options),

    digests: async (request: ResearchRequest): Promise<ResearchResults> => {
      const checked = checkedResearchRequest(request)
      return { items: checked.models.map(({ source, id }) => ({ source, id, research: researchFor(source, id, checked) })) }
    },

    notes: async (query: NotesQuery = {}): Promise<NotesPage> => {
      const words = (query.q ?? '').toLowerCase().split(/\s+/).filter(Boolean)
      const families = query.family?.length ? query.lineage === false ? query.family : familiesWithin(query.family) : null
      const found = notes.filter((note) =>
        (!query.source || note.source === query.source) && (!query.model || note.modelId === query.model) &&
        (!query.author || note.author === query.author) && (!query.verdict?.length || query.verdict.includes(note.verdict)) &&
        (!query.kind?.length || (note.kind !== null && query.kind.includes(note.kind))) &&
        (!families || (note.family !== null && families.includes(note.family))) &&
        words.every((word) => `${note.topic} ${note.text} ${note.prompting ?? ''}`.toLowerCase().includes(word)))
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
      const offset = query.offset ?? 0
      const limit = query.limit ?? NOTES_PAGE.limit
      return {
        items: found.slice(offset, offset + limit).map((note) => ({ ...clone(note), model: null })),
        total: found.length, next: offset + limit < found.length ? offset + limit : null,
      }
    },

    saveNote: async (input: ResearchNoteInput): Promise<ResearchNote> => {
      const checked = checkedNote(input)
      const detail = detailFor(checked.source, checked.modelId)
      const at = new Date().toISOString()
      const index = notes.findIndex((note) => note.source === checked.source && note.modelId === detail.id && note.author === checked.author && note.topic === checked.topic)
      const note: ResearchNote = {
        id: index >= 0 ? notes[index].id : `01JMOCKNOTE${Date.now()}${notes.length}`, source: checked.source, modelId: detail.id, versionId: checked.versionId ?? null,
        modelName: detail.name, kind: detail.kind, family: detail.family, nsfw: detail.nsfw, author: checked.author, topic: checked.topic, verdict: checked.verdict,
        text: checked.text, prompting: checked.prompting ?? null, strength: checked.strength ?? null, createdAt: index >= 0 ? notes[index].createdAt : at, updatedAt: at,
      }
      if (index >= 0) notes[index] = note
      else notes.push(note)
      return clone(note)
    },

    removeNote: async (id: string) => {
      const index = notes.findIndex((note) => note.id === id)
      if (index < 0) throw new Error(`mock note not found: ${id}`)
      notes.splice(index, 1)
      return { ok: true as const }
    },

    vocabulary: async (source: SourceId): Promise<SourceVocabulary> => fallbackVocabulary(source),

    // the fixtures hold no weights to read
    tensors: async () => ({ files: [] }),
    variants: async () => ({ variants: [] }),

    // the fixtures hold no convertible weights
    variant: async (): Promise<VariantResponse> => ({ state: 'unsupported', reason: 'The mock library has no model files to convert.' }),

    sourceModel: async (source: SourceId, id: string): Promise<ModelDetail> => detailFor(source, id),

    resolve: async (body: ResolveRequest): Promise<ResolvePreview> => {
      const civitai = body.ref.startsWith('civitai')
      const detail = civitai ? modelDetailCivitai : modelDetailHf
      const version = detail.versions[0]
      const keys = keysOfRef(body.ref)
      const holding = keys ? installedFor(keys, installedSourcesOf(summaries())) : []
      return {
        resolution: {
          source: civitai
            ? { type: 'civitai', modelId: 12345, versionId: Number(version.id), fileIds: [1001] }
            : { type: 'hf', repo: detail.id, commit: version.id, paths: version.files.map((file) => file.path) },
          name: detail.name, version: version.id, kind: detail.kind, family: detail.family,
          files: version.files, selected: body.files?.filter((path) => version.files.some((file) => file.path === path)) ?? version.files.map((file) => file.path),
          meta: {
            description: detail.description, card: detail.card, triggerWords: version.triggerWords,
            tags: detail.tags, baseModel: version.baseModel, license: detail.license, creator: detail.creator,
            stats: detail.stats, nsfw: detail.nsfw, images: version.images, url: detail.url,
          },
          claims: [],
        },
        // what the real server finds by sha256: here, every file of a version the mock library holds
        installed: Object.fromEntries(holding.length ? version.files.map((file) => [file.path, holding[0]]) : []),
        fits: [{ target: civitai ? 'comfyui/sdxl-illustrious' : 'comfyui/qwen-image-2.1', level: 'native', reason: 'family match' }],
        // A real preflight reads two small ranges from the main file's header; the mock
        // just echoes the detail's own kind/family with a plausible precision reading.
        classification: {
          kind: detail.kind ?? 'other',
          family: detail.family,
          format: version.files[0]?.format ?? 'safetensors',
          precision: { dominant: civitai ? 'fp16' : 'bf16', shares: civitai ? { fp16: 1 } : { bf16: 1 }, mixed: false },
          confidence: civitai ? 0.93 : 0.97,
          claims: [
            { attr: 'kind', value: detail.kind ?? 'other', from: civitai ? 'civitai.type' : 'hf.pipeline_tag', weight: 0.9 },
            ...(detail.family ? [{ attr: 'family' as const, value: detail.family, from: 'signature:header-preflight', weight: 0.85 }] : []),
          ],
          conflicts: [],
        },
      }
    },

    download: async (body: DownloadRequest): Promise<Job> => clone(createDownloadJob(body)),

    // the mock has no inbox: the job ends at once and registers nothing
    registerLocal: async (body: { name: string }) => ({ job: mockJob('register', `Register ${body.name}`, []) }),

    reportUsage: async (names: string[]): Promise<{ matched: number }> => ({ matched: names.length }),

    ensure: async (body: EnsureRequest): Promise<EnsureResponse> => {
      const dryRun = Boolean(body.dryRun)
      const linkEquals = (a: ViewLink, b: ViewLink) => a.view === b.view && a.folder === b.folder && a.name === b.name
      const items: EnsureResponse['items'] = []
      for (const item of body.models) {
        const ref = item.ref?.trim() || undefined
        const present = summaries().find((s) => s.links.some((l) => linkEquals(l, item.link)))
        if (present) {
          items.push({ ref, link: item.link, state: 'present', modelId: present.id })
          continue
        }
        const shaMatch = item.sha256 ? summaries().find((s) => recordFor(s.id).files.some((f) => f.sha256 === item.sha256)) : undefined
        if (shaMatch) {
          items.push({ ref, link: item.link, state: dryRun ? 'linkable' : 'linked', modelId: shaMatch.id })
          continue
        }
        const pending = ref
          ? [...jobs.values()].find((j) =>
            j.type === 'download' && (j.state === 'queued' || j.state === 'running' || j.state === 'paused') &&
            (j.params as { ref?: string; link?: ViewLink }).ref === ref &&
            linkEquals((j.params as { link: ViewLink }).link, item.link)
          )
          : undefined
        if (pending) {
          items.push({ ref, link: item.link, state: 'queued', jobId: pending.id })
          continue
        }
        if (dryRun || !ref) {
          items.push({ ref, link: item.link, state: 'missing' })
          continue
        }
        const job = createDownloadJob({ ref, title: item.title, files: item.files, allowUnsafe: item.allowUnsafe, link: item.link, asFolder: item.asFolder })
        items.push({ ref, link: item.link, state: 'queued', jobId: job.id })
      }
      return { items }
    },

    jobs: async (query?: JobsQuery): Promise<Job[]> =>
      [...jobs.values()]
        .filter((job) => (!query?.state || query.state.includes(job.state)) && (!query?.type || job.type === query.type))
        .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
        .map(clone),

    job: async (id: string): Promise<Job> => clone(requireJob(id)),

    jobAction: async (id: string, action): Promise<Job> => {
      const job = requireJob(id)
      const state = action === 'pause' ? 'paused' : action === 'resume' ? 'running' : 'cancelled'
      const updated: Job = { ...job, state, progress: { ...job.progress, stage: action === 'cancel' ? 'done' : job.progress.stage } }
      jobs.set(id, updated)
      emit({ type: 'job', job: clone(updated) })
      return clone(updated)
    },

    removeJob: async (id: string) => {
      jobs.delete(id)
      emit({ type: 'job.removed', id })
      return { ok: true }
    },

    clearJobs: async (states?: JobState[]): Promise<ClearedJobs> => {
      const finished: JobState[] = (states ?? ['done', 'cancelled']).filter((state) => state === 'done' || state === 'cancelled' || state === 'failed')
      const removed = [...jobs.values()].filter((job) => finished.includes(job.state)).map((job) => job.id)
      for (const id of removed) {
        jobs.delete(id)
        emit({ type: 'job.removed', id })
      }
      return { removed }
    },

    models: async (query?: ModelsQuery): Promise<ModelPage> => {
      const filtered = summaries().filter((item) =>
        matchesQuery(item.name, query?.q) &&
        (!query?.kind || item.kind === query.kind) &&
        (!query?.family || item.family === query.family) &&
        (!query?.source || item.source === query.source) &&
        (!query?.tag || item.tags.includes(query.tag))
      )
      return modelPage(filtered)
    },

    model: async (id: string): Promise<ModelView> => modelViewFor(id),

    updateModel: async (id: string, patch: RecordPatch): Promise<ModelView> => {
      patches.set(id, { ...patches.get(id), ...patch })
      const view = modelViewFor(id)
      // the server's merge: a key set to null clears that override, a key left out keeps it
      const overrides: Record<string, unknown> = { ...view.record.overrides }
      for (const [key, value] of Object.entries(patch.overrides ?? {})) {
        if (value == null) delete overrides[key]
        else overrides[key] = value
      }
      const record = { ...view.record, ...patch, overrides: overrides as ModelView['record']['overrides'] }
      emit({ type: 'models.changed', ids: [id] })
      return { ...view, record, nsfw: nsfwVerdict(record) }
    },

    storage: async (): Promise<StorageReport> => storageNow(),

    storagePlan: async (request: RemovalRequest): Promise<RemovalPlan> => planNow(request),

    removeStorage: async (request: RemovalRequest): Promise<Job> => {
      const plan = planNow(request)
      if (plan.pinned.length && !request.force) throw new Error(`The host needs ${plan.items.filter((item) => item.pinned).map((item) => item.name).join(', ')}.`)
      for (const item of plan.items) {
        removedModels.add(item.id)
        for (const copy of item.copies) removedModels.add(copy.id)
      }
      for (const item of plan.leftovers) removedLeftovers.add(item.path)
      emit({ type: 'models.changed', ids: plan.items.map((item) => item.id) })
      const job = mockJob('remove', `Remove ${plan.items.length} models and ${plan.leftovers.length} leftovers`, plan.items.map((item) => item.id), plan.frees, plan.items.length + plan.leftovers.length)
      return job
    },

    removeModel: async (id: string) => {
      removedModels.add(id)
      emit({ type: 'models.changed', ids: [id] })
      return { ok: true }
    },

    cardText: async (id: string): Promise<string> => {
      const view = modelViewFor(id)
      return view.record.source.type === 'hf' ? (modelDetailHf.card ?? '') : (modelDetailCivitai.card ?? '')
    },

    resync: async (id: string): Promise<ModelView> => {
      emit({ type: 'models.changed', ids: [id] })
      return modelViewFor(id)
    },

    learn: async (id: string): Promise<Job> => mockJob('learn', 'Learn 1 model(s)', [id]),

    learnAll: async (): Promise<Job> => mockJob('learn-all', 'Learn every model that needs it', summaries().map((item) => item.id)),

    resyncAll: async (): Promise<Job> => {
      const ids = summaries().filter((item) => item.source === 'civitai' || item.source === 'hf' || item.source === 'modelscope').map((item) => item.id)
      const id = `01JMOCKRESYNC${Date.now()}`
      const job: Job = {
        id, type: 'resync', state: 'done', title: `Resync ${ids.length} model(s)`, params: { ids },
        progress: { stage: 'done', bytesDone: 0, bytesTotal: null, filesDone: ids.length, filesTotal: ids.length, speed: 0, eta: null },
        modelIds: ids, createdAt: new Date().toISOString(),
      }
      jobs.set(id, job)
      emit({ type: 'job', job: clone(job) })
      return clone(job)
    },

    ai: async (): Promise<AiSettings> => aiSettings(),

    updateAssistant: async (input: AssistantSettingsInput): Promise<AiSettings> => {
      assistant = { ...assistant, ...input }
      emit({ type: 'ai.changed' })
      return aiSettings()
    },

    addAiProvider: async (input: AiProviderInput): Promise<AiProvider> => {
      const info = MOCK_AI_KINDS.find((item) => item.kind === input.kind)!
      const provider: AiProvider = {
        id: `${input.kind}-${aiProviders.length + 1}`, kind: input.kind, label: input.label || info.label, enabled: input.enabled ?? true,
        baseUrl: info.baseUrl ?? input.baseUrl ?? '', auth: 'key', builtin: false, configured: true, using: 'key', keySet: Boolean(input.apiKey),
        account: info.account ? { signedIn: false, email: null, expiresAt: null, login: null } : null,
      }
      aiProviders.push(provider)
      emit({ type: 'ai.changed' })
      return clone(provider)
    },

    updateAiProvider: async (id: string, patch: AiProviderPatch): Promise<AiProvider> => {
      const provider = aiProviders.find((item) => item.id === id)!
      const { apiKey, ...rest } = patch
      Object.assign(provider, rest)
      if (apiKey !== undefined) provider.keySet = Boolean(apiKey)
      emit({ type: 'ai.changed' })
      return clone(derive(provider))
    },

    removeAiProvider: async (id: string) => {
      aiProviders = aiProviders.filter((item) => item.id !== id)
      if (assistant.providerId === id) assistant = { ...assistant, providerId: null, enabled: false }
      emit({ type: 'ai.changed' })
      return { ok: true }
    },

    aiModels: async (): Promise<AiModels> => ({ models: ['deepseek-v4.1', 'deepseek-chat'] }),

    testAiProvider: async (): Promise<AiTestResult> => ({ ok: true, models: 2 }),

    startAiSignIn: async (id: string): Promise<AiProvider> => clone(aiProviders.find((item) => item.id === id)!),

    endAiSignIn: async (id: string): Promise<AiProvider> => clone(aiProviders.find((item) => item.id === id)!),

    page: async (id: string): Promise<SourcePage> => {
      const view = modelViewFor(id)
      const source = view.record.source.type === 'hf' ? 'hf' : 'civitai'
      return { schema: 1, source, fetchedAt: new Date().toISOString(), url: view.record.url ?? '', raw: source === 'hf' ? modelDetailHf : modelDetailCivitai, gallery: [] }
    },

    installed: async (): Promise<InstalledSources> => installedSourcesOf(summaries()),

    verify: async (ids?: string[]): Promise<Job> => {
      const id = `01JMOCKVERIFY${Date.now()}`
      const job: Job = {
        id, type: 'verify', state: 'queued', title: 'Verify files', params: { ids },
        progress: { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: ids?.length ?? null, speed: 0, eta: null },
        modelIds: ids ?? [], createdAt: new Date().toISOString(),
      }
      jobs.set(id, job)
      emit({ type: 'job', job: clone(job) })
      return clone(job)
    },

    views: async (): Promise<ViewStatus[]> => clone(viewStatusesNow()),

    syncViews: async (): Promise<ViewSync[]> => {
      const results: ViewSync[] = viewStatusesNow().map((view) => ({ view: view.view, created: 0, removed: 0, unchanged: view.entries, errors: [] }))
      emit({ type: 'views.changed', results })
      return results
    },

    setViewMode: async (view, mode): Promise<ViewSync[]> => {
      viewModeOverrides.set(view, mode)
      const results: ViewSync[] = viewStatusesNow().map((v) => ({ view: v.view, created: 0, removed: 0, unchanged: v.entries, errors: [] }))
      emit({ type: 'views.changed', results })
      return results
    },

    targets: async (): Promise<Target[]> => clone(targetFixtures),

    targetPlan: async (id: string): Promise<TargetPlan> => clone(targetPlans[id] ?? { target: id, roles: [], ready: false }),

    comfy: async (folder: string): Promise<ComfyEntry[]> => clone(comfyEntries[folder] ?? []),

    mediaUrl: (path: string) => `api/media/${path.replace(/^\/+/, '')}`,
    thumbUrl: (remoteUrl: string) => remoteUrl,

    events: (onEvent: (event: ServerEvent) => void) => {
      listeners.add(onEvent)
      return () => listeners.delete(onEvent)
    },
  }
}
