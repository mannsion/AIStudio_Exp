import * as v from 'valibot'
import { emptyMemory } from '~/lib/agents/context'
import { appendMessages, clearConversation, deleteFailedMessage, failPendingMessages, finishMessage, retryFailedMessage, setMemory, updateMessage } from '~/lib/agents/conversation'
import { createAgentSessionOverridesSchema } from '~/lib/agents/override-validation'
import type { AgentMessage } from '~/lib/agents/types'
import { createAgentValidation } from '~/lib/agents/validation'
import { uuidv7 } from '~/lib/ids'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { AppPolicies } from '~/lib/policies/schema'
import type { SubjectDocument, SubjectStore } from '~/server/agents/subjects'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import type { MergeAnalysisResult, MergeArchitectureId, MergeExperiment, MergeKind, MergeLibrary, MergePresetLibrary, MergeRender, MergeTraceHeader } from '../../contracts/merge'
import { forgeIdSchema } from '../../contracts/validation'
import type { ForgeConversationStore, MergeStore } from '../context'

/**
 * What Merge Exp v2 adds to the store beside `MergeStore` (server/context.ts): analysis results, the preset library, and the
 * trace and mask files of renders. `MergeStoreV2` is the store `createMergeStore` makes.
 */
export type MergeStoreExtras = {
  /** The result file of a finished analysis (null before it ran). */
  analysisResult(id: string, analysisId: string): Promise<MergeAnalysisResult | null>
  writeAnalysisResult(id: string, analysisId: string, result: MergeAnalysisResult): Promise<void>
  deleteAnalysisResult(id: string, analysisId: string): Promise<void>
  /** The user's weight presets (the workspace's, shared by every experiment). */
  presets(): Promise<MergePresetLibrary>
  /** One serialized read-modify-write of the preset library. */
  updatePresets(change: (library: MergePresetLibrary) => MergePresetLibrary): Promise<MergePresetLibrary>
  /** A render's activation trace: its header and the float16 maps. */
  writeTrace(id: string, renderId: string, header: MergeTraceHeader, bin: Uint8Array): Promise<void>
  readTrace(id: string, renderId: string): Promise<{ header: MergeTraceHeader; bin: Uint8Array } | null>
  /** A region mask of a render (PNG). */
  writeMask(id: string, renderId: string, maskId: string, png: Uint8Array): Promise<void>
  readMask(id: string, renderId: string, maskId: string): Promise<Uint8Array | null>
  deleteMask(id: string, renderId: string, maskId: string): Promise<void>
}
export type MergeStoreV2 = MergeStore & MergeStoreExtras
/** A store from the context (typed `MergeStore`) as the store `createMergeStore` made. */
export const v2 = (store: MergeStore): MergeStoreV2 => store as MergeStoreV2

/**
 * Merge Exp's persistence, mirroring the forge's session store: per workspace, atomic writes through the workspace's file
 * queue (`files().serial`), limits from the policies' `studio.merge`.
 *   studio/merge/library.json                            MergeLibrary (the experiments' summaries and the current one)
 *   studio/merge/<id>/experiment.json                    one experiment (MergeExperiment)
 *   studio/merge/<id>/renders.json                       its test renders (MergeRender[])
 *   studio/merge/<id>/renders/<render>.png               a render's picture
 *   studio/merge/<id>/analyses/<analysis>.json           an analysis result (MergeAnalysisResult)
 *   studio/merge/<id>/traces/<render>.json | .bin        a render's activation trace (MergeTraceHeader, float16 maps)
 *   studio/merge/<id>/masks/<render>/<mask>.png          a region mask of a render
 *   studio/merge/presets.json                            MergePresetLibrary (the workspace's weight presets)
 *   studio/merge/<id>/conversation.json                  the Merge agent's conversation
 */
const ROOT = 'studio/merge'
const libraryFile = () => `${ROOT}/library.json`
const experimentFolder = (id: string) => `${ROOT}/${id}/`
const experimentFile = (id: string) => `${ROOT}/${id}/experiment.json`
const rendersFile = (id: string) => `${ROOT}/${id}/renders.json`
const renderImage = (id: string, renderId: string) => `${ROOT}/${id}/renders/${renderId}.png`
const conversationFile = (id: string) => `${ROOT}/${id}/conversation.json`
const analysisFile = (id: string, analysisId: string) => `${ROOT}/${id}/analyses/${analysisId}.json`
const traceHeaderFile = (id: string, renderId: string) => `${ROOT}/${id}/traces/${renderId}.json`
const traceBinFile = (id: string, renderId: string) => `${ROOT}/${id}/traces/${renderId}.bin`
const maskFolder = (id: string, renderId: string) => `${ROOT}/${id}/masks/${renderId}/`
const maskFile = (id: string, renderId: string, maskId: string) => `${ROOT}/${id}/masks/${renderId}/${maskId}.png`
const presetsFile = () => `${ROOT}/presets.json`

const clip = (text: string, length: number) => text.length > length ? text.slice(0, length) : text
const newestFirst = (a: { updatedAt: number }, b: { updatedAt: number }) => b.updatedAt - a.updatedAt

function parseExperiment(value: unknown, id: string): MergeExperiment {
  const experiment = value as Partial<MergeExperiment> | null
  if (!experiment || typeof experiment !== 'object' || experiment.kind !== 'merge-experiment' || experiment.schemaVersion !== 1) throw new Error('This experiment document is damaged.')
  if (experiment.id !== id) throw new Error('Experiment identity does not match its folder.')
  // fields added in v2 default on read, so an older experiment opens as it was
  const view: Partial<MergeExperiment['view']> = experiment.view ?? {}
  return {
    ...experiment,
    analyses: experiment.analyses ?? [], plots: experiment.plots ?? [], optimizations: experiment.optimizations ?? [],
    view: {
      ...view, candidate: view.candidate ?? null, compare: view.compare ?? null, tab: view.tab ?? 'build', node: view.node ?? null,
      overlay: view.overlay ?? { analysis: null, metric: null, source: null },
    },
  } as MergeExperiment
}

function summarize(experiment: MergeExperiment): MergeLibrary['experiments'][number] {
  return {
    id: experiment.id, name: experiment.name, architecture: experiment.architecture, mergeKind: experiment.mergeKind,
    updatedAt: experiment.updatedAt, candidates: experiment.candidates.length,
  }
}

function createBoundMergeStore(source: FileStore, policies: AppPolicies): Omit<MergeStore, 'capture' | 'key' | 'source'> & MergeStoreExtras {
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const MAX_DOCUMENT_BYTES = policies.storage.sessionBytes
  const MAX_IMAGE_BYTES = Math.min(policies.storage.scratchImageBytes, desktopBootstrap.storage.binaryReadBytes)
  // an analysis result lists every tensor of a model (thousands), so it may be larger than a session document
  const MAX_ANALYSIS_BYTES = Math.min(desktopBootstrap.storage.documentReadBytes, Math.max(MAX_DOCUMENT_BYTES, 32_000_000))
  const merge = policies.studio.merge
  const id = (value: string) => v.parse(forgeIdSchema, value)

  async function readExperiment(experimentId: string): Promise<MergeExperiment | null> {
    id(experimentId)
    const value = await documents.read(experimentFile(experimentId))
    return value ? parseExperiment(value, experimentId) : null
  }

  async function requireExperiment(experimentId: string): Promise<MergeExperiment> {
    const experiment = await readExperiment(experimentId)
    if (!experiment) throw new Error('This experiment no longer exists.')
    return experiment
  }

  async function experimentIds(): Promise<string[]> {
    const found: string[] = []
    const pattern = new RegExp(`^${ROOT}/([^/]+)/experiment\\.json$`)
    for (const file of await files().list(ROOT)) {
      const match = pattern.exec(file.path)
      if (match && v.is(forgeIdSchema, match[1])) found.push(match[1])
    }
    return found
  }

  /** The library; rebuilt from the experiments when missing or unreadable (inside the queue when it writes). */
  async function readLibrary(): Promise<MergeLibrary> {
    try {
      const value = await documents.read(libraryFile()) as MergeLibrary | null
      if (value && value.kind === 'merge-library') return value
    } catch {
      // fall through to a rebuild
    }
    const summaries: MergeLibrary['experiments'] = []
    for (const experimentId of await experimentIds()) {
      const experiment = await readExperiment(experimentId).catch(() => null)
      if (experiment) summaries.push(summarize(experiment))
    }
    return { schemaVersion: 1, kind: 'merge-library', experiments: summaries.sort(newestFirst), current: null }
  }

  const writeLibrary = async (library: MergeLibrary) => {
    await documents.write(libraryFile(), library, MAX_DOCUMENT_BYTES)
    return library
  }

  /** Writes an experiment and its line in the library (inside the queue). */
  async function saveExperiment(experiment: MergeExperiment): Promise<MergeExperiment> {
    if (experiment.candidates.length > merge.candidatesMax) throw new Error(`An experiment holds at most ${merge.candidatesMax} candidates. Delete some first.`)
    await documents.write(experimentFile(experiment.id), experiment, MAX_DOCUMENT_BYTES)
    const library = await readLibrary()
    const line = summarize(experiment)
    const known = library.experiments.some((item) => item.id === experiment.id)
    await writeLibrary({
      ...library, experiments: (known ? library.experiments.map((item) => item.id === experiment.id ? line : item) : [...library.experiments, line]).sort(newestFirst),
    })
    return experiment
  }

  async function readRenders(experimentId: string): Promise<MergeRender[]> {
    id(experimentId)
    const value = await documents.read(rendersFile(experimentId))
    return Array.isArray(value) ? value as MergeRender[] : []
  }
  const writeRenders = (experimentId: string, renders: MergeRender[]) => documents.write(rendersFile(experimentId), renders, MAX_DOCUMENT_BYTES)

  async function readPresets(): Promise<MergePresetLibrary> {
    const value = await documents.read(presetsFile()) as Partial<MergePresetLibrary> | null
    return value && value.kind === 'merge-presets' && Array.isArray(value.presets) ? value as MergePresetLibrary : { schemaVersion: 1, kind: 'merge-presets', presets: [] }
  }

  async function readImageFile(experimentId: string, renderId: string): Promise<Uint8Array | null> {
    id(experimentId); id(renderId)
    const bytes = await files().readBytes(renderImage(experimentId, renderId), desktopBootstrap.storage.binaryReadBytes)
    if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
    return bytes
  }

  return {
    library: readLibrary,
    setCurrent: (current: string | null) => files().serial(async () => {
      if (current) await requireExperiment(current)
      return writeLibrary({ ...await readLibrary(), current })
    }),
    experiment: readExperiment,
    createExperiment: (input: { name: string; mergeKind: MergeKind; architecture?: MergeArchitectureId | null; engine?: string | null }) => files().serial(async (): Promise<MergeExperiment> => {
      const name = input.name.trim()
      if (!name) throw new Error('Name the experiment first.')
      if ((await experimentIds()).length >= merge.experimentsMax) throw new Error(`A workspace holds at most ${merge.experimentsMax} merge experiments. Delete some first.`)
      const now = Date.now()
      const experiment: MergeExperiment = {
        schemaVersion: 1, kind: 'merge-experiment', id: uuidv7(now), name: clip(name, policies.validation.labelChars), createdAt: now, updatedAt: now, mergeKind: input.mergeKind,
        architecture: input.architecture ?? null, engine: input.architecture ? input.engine ?? null : null, sources: [], nextSource: 0, blocks: {}, recipe: null, candidates: [],
        tests: { prompts: [], setup: { width: null, height: null, steps: null, sampler: null, cfg: null }, columns: [] }, saveForm: null, status: null,
        view: { candidate: null, compare: null },
      }
      await saveExperiment(experiment)
      await writeLibrary({ ...await readLibrary(), current: experiment.id })
      return experiment
    }),
    updateExperiment: (experimentId: string, change: (experiment: MergeExperiment) => MergeExperiment) => files().serial(async () => {
      const experiment = await requireExperiment(experimentId)
      const next = { ...change(experiment), updatedAt: Date.now() }
      if (next.id !== experiment.id || next.kind !== experiment.kind || next.createdAt !== experiment.createdAt) throw new Error('An experiment keeps its identity.')
      return saveExperiment(next)
    }),
    deleteExperiment: (experimentId: string) => files().serial(async () => {
      id(experimentId)
      await files().remove(experimentFolder(experimentId), true)
      const library = await readLibrary()
      await writeLibrary({ ...library, experiments: library.experiments.filter((item) => item.id !== experimentId), current: library.current === experimentId ? null : library.current })
    }),

    renders: readRenders,
    addRenders: (experimentId: string, added: readonly MergeRender[]) => files().serial(async () => {
      await requireExperiment(experimentId)
      const current = await readRenders(experimentId)
      if (current.length + added.length > merge.rendersMax) throw new Error(`An experiment holds at most ${merge.rendersMax} test renders. Delete some first.`)
      await writeRenders(experimentId, [...current, ...added])
      return [...added]
    }),
    updateRender: (experimentId: string, renderId: string, change: (render: MergeRender) => MergeRender) => files().serial(async () => {
      const current = await readRenders(experimentId)
      const found = current.find((render) => render.id === renderId)
      if (!found) throw new Error('This render no longer exists.')
      const next = change(found)
      if (next.id !== found.id) throw new Error('A render keeps its identity.')
      const stored = { ...next, error: next.error === null ? null : clip(next.error, policies.validation.errorChars) }
      await writeRenders(experimentId, current.map((render) => render.id === renderId ? stored : render))
      return stored
    }),
    deleteRenders: (experimentId: string, renderIds: readonly string[]) => files().serial(async () => {
      id(experimentId)
      const gone = new Set(renderIds)
      for (const renderId of gone) {
        id(renderId)
        await files().remove(renderImage(experimentId, renderId))
        // its activation trace and region masks go with it
        await files().remove(traceHeaderFile(experimentId, renderId))
        await files().remove(traceBinFile(experimentId, renderId))
        await files().remove(maskFolder(experimentId, renderId), true)
      }
      const current = await readRenders(experimentId)
      const kept = current.filter((render) => !gone.has(render.id))
      if (kept.length !== current.length) await writeRenders(experimentId, kept)
      return current.length - kept.length
    }),

    writeImage: (experimentId: string, renderId: string, png: Uint8Array) => files().serial(async () => {
      id(experimentId); id(renderId)
      if (!isCompletePng(png)) throw new Error('The file is not a valid PNG image.')
      if (png.byteLength > MAX_IMAGE_BYTES) throw new Error(`The picture is larger than the ${Math.floor(MAX_IMAGE_BYTES / 1_000_000)} MB limit.`)
      const size = pngSize(png)
      if (!(size.width > 0 && size.height > 0)) throw new Error('The picture has no size.')
      await files().writeBytes(renderImage(experimentId, renderId), png, 'image/png', MAX_IMAGE_BYTES)
    }),
    readImage: readImageFile,

    analysisResult: async (experimentId: string, analysisId: string): Promise<MergeAnalysisResult | null> => {
      id(experimentId); id(analysisId)
      const value = await documents.read(analysisFile(experimentId, analysisId))
      return value ? value as MergeAnalysisResult : null
    },
    writeAnalysisResult: (experimentId: string, analysisId: string, result: MergeAnalysisResult) => files().serial(async () => {
      id(experimentId); id(analysisId)
      await requireExperiment(experimentId)
      await documents.write(analysisFile(experimentId, analysisId), result, MAX_ANALYSIS_BYTES)
    }),
    deleteAnalysisResult: (experimentId: string, analysisId: string) => files().serial(async () => {
      id(experimentId); id(analysisId)
      await files().remove(analysisFile(experimentId, analysisId))
    }),

    presets: readPresets,
    updatePresets: (change: (library: MergePresetLibrary) => MergePresetLibrary) => files().serial(async () => {
      const next = change(await readPresets())
      if (next.presets.length > merge.presetsMax) throw new Error(`The library holds at most ${merge.presetsMax} presets. Delete some first.`)
      await documents.write(presetsFile(), next, MAX_DOCUMENT_BYTES)
      return next
    }),

    // the bytes go first: a header on disk always has its maps
    writeTrace: (experimentId: string, renderId: string, header: MergeTraceHeader, bin: Uint8Array) => files().serial(async () => {
      id(experimentId); id(renderId)
      await requireExperiment(experimentId)
      await files().writeBytes(traceBinFile(experimentId, renderId), bin, 'application/octet-stream', desktopBootstrap.storage.binaryReadBytes)
      await documents.write(traceHeaderFile(experimentId, renderId), header, MAX_DOCUMENT_BYTES)
    }),
    readTrace: async (experimentId: string, renderId: string): Promise<{ header: MergeTraceHeader; bin: Uint8Array } | null> => {
      id(experimentId); id(renderId)
      const header = await documents.read(traceHeaderFile(experimentId, renderId)) as MergeTraceHeader | null
      if (!header) return null
      const bin = await files().readBytes(traceBinFile(experimentId, renderId), desktopBootstrap.storage.binaryReadBytes)
      return { header, bin: bin ?? new Uint8Array(0) }
    },

    writeMask: (experimentId: string, renderId: string, maskId: string, png: Uint8Array) => files().serial(async () => {
      id(experimentId); id(renderId); id(maskId)
      if (!isCompletePng(png)) throw new Error('The mask is not a valid PNG image.')
      if (png.byteLength > MAX_IMAGE_BYTES) throw new Error(`The mask is larger than the ${Math.floor(MAX_IMAGE_BYTES / 1_000_000)} MB limit.`)
      await files().writeBytes(maskFile(experimentId, renderId, maskId), png, 'image/png', MAX_IMAGE_BYTES)
    }),
    readMask: async (experimentId: string, renderId: string, maskId: string): Promise<Uint8Array | null> => {
      id(experimentId); id(renderId); id(maskId)
      return await files().readBytes(maskFile(experimentId, renderId, maskId), desktopBootstrap.storage.binaryReadBytes)
    },
    deleteMask: (experimentId: string, renderId: string, maskId: string) => files().serial(async () => {
      id(experimentId); id(renderId); id(maskId)
      await files().remove(maskFile(experimentId, renderId, maskId))
    }),
    thumbnail: async (experimentId: string, renderId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null> => {
      id(experimentId); id(renderId)
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const key = `${source.key}\n${source.incarnation ?? ''}\nmerge/${experimentId}/${renderId}@${size}`
      return thumbnailCache.get(key, cacheBytes, () => readImageFile(experimentId, renderId), (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },
  }
}

type Bound = ReturnType<typeof createBoundMergeStore>

/** Bound to whichever workspace is open (or, captured, to the one open when the work began) and one policy snapshot. */
export function createMergeStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): MergeStoreV2 {
  const workspace = () => typeof source === 'function' ? source() : source
  const call = <K extends keyof Bound>(name: K) =>
    (async (...args: unknown[]) => (createBoundMergeStore(workspace(), await policies())[name] as (...values: unknown[]) => unknown)(...args)) as Bound[K]
  return {
    async capture(captured?: AppPolicies) {
      const snapshot = structuredClone(captured ?? await policies())
      return createMergeStore(workspace(), async () => snapshot)
    },
    get key() { return workspace().key },
    get source() { return workspace() },
    library: call('library'), setCurrent: call('setCurrent'), experiment: call('experiment'), createExperiment: call('createExperiment'),
    updateExperiment: call('updateExperiment'), deleteExperiment: call('deleteExperiment'),
    renders: call('renders'), addRenders: call('addRenders'), updateRender: call('updateRender'), deleteRenders: call('deleteRenders'),
    writeImage: call('writeImage'), readImage: call('readImage'), thumbnail: call('thumbnail'),
    analysisResult: call('analysisResult'), writeAnalysisResult: call('writeAnalysisResult'), deleteAnalysisResult: call('deleteAnalysisResult'),
    presets: call('presets'), updatePresets: call('updatePresets'),
    writeTrace: call('writeTrace'), readTrace: call('readTrace'), writeMask: call('writeMask'), readMask: call('readMask'), deleteMask: call('deleteMask'),
  }
}

export const mergeStore = createMergeStore()

// ---- The Merge agent's conversation: one document per experiment ----------------------------

const FULL = 'This conversation reached its storage limit. Start fresh by deleting its oldest messages.'

function createBoundConversationStore(source: FileStore, policies: AppPolicies): SubjectStore {
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const stored = createAgentValidation(null)
  const schema = v.strictObject({ id: forgeIdSchema, name: v.string(), messages: v.array(stored.agentMessageSchema), memory: stored.agentMemorySchema, overrides: v.optional(createAgentSessionOverridesSchema()) })
  const file = (id: string) => conversationFile(v.parse(forgeIdSchema, id))
  // the document is named after its experiment
  const nameOf = async (id: string) => {
    const value = await documents.read(experimentFile(v.parse(forgeIdSchema, id))).catch(() => null) as { name?: unknown } | null
    return typeof value?.name === 'string' ? value.name : 'Merge experiment'
  }
  async function read(id: string): Promise<SubjectDocument> {
    const value = await documents.read(file(id))
    const name = await nameOf(id)
    return value ? { ...(v.parse(schema, value) as SubjectDocument), name } : { id, name, messages: [], memory: emptyMemory() }
  }
  // an operation that changes nothing writes nothing: a write is an event every reader refetches on
  const change = (id: string, next: (doc: SubjectDocument) => SubjectDocument) => files().serial(async () => {
    const current = await read(id)
    const doc = next(current)
    if (doc !== current) await documents.write(file(id), doc, policies.storage.sessionBytes)
    return doc
  })
  const limit = policies.history.messages
  return {
    get: (id) => files().serial(() => read(id)),
    appendMessages: (id, messages: AgentMessage[]) => change(id, (doc) => appendMessages(doc, messages, limit, FULL)),
    retryMessage: (id, messageId, replacement) => change(id, (doc) => retryFailedMessage(doc, messageId, replacement, limit, FULL)),
    finishMessage: (id, messageId, outcome) => change(id, (doc) => finishMessage(doc, messageId, outcome, policies.agents.traceSavedChars)),
    updateMessage: (id, messageId, patch) => change(id, (doc) => updateMessage(doc, messageId, patch)),
    failPendingMessages: (id, reason) => change(id, (doc) => failPendingMessages(doc, reason) ?? doc),
    setMemory: (id, memory) => change(id, (doc) => setMemory(doc, v.parse(createAgentValidation(policies).agentMemorySchema, memory))),
    deleteMessage: (id, messageId) => change(id, (doc) => deleteFailedMessage(doc, messageId)),
    clearConversation: (id, keepMessageId) => change(id, (doc) => clearConversation(doc, keepMessageId)),
    setOverrides: (id, overrides) => change(id, (doc) => ({ ...doc, overrides: v.parse(createAgentSessionOverridesSchema(policies.validation.instructionChars), overrides) })),
  }
}

/** Bound to whichever workspace is open (or, captured, to the one open when a turn started). */
export function createMergeConversationStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): ForgeConversationStore {
  const bound = async () => createBoundConversationStore(typeof source === 'function' ? source() : source, await policies())
  const call = <K extends keyof SubjectStore>(name: K) => (async (...args: unknown[]) => ((await bound())[name] as (...values: unknown[]) => unknown)(...args)) as SubjectStore[K]
  return {
    async capture(captured?: AppPolicies) {
      const workspace = typeof source === 'function' ? source() : source
      const snapshot = structuredClone(captured ?? await policies())
      return createMergeConversationStore(workspace, async () => snapshot)
    },
    get: call('get'), appendMessages: call('appendMessages'), retryMessage: call('retryMessage'), finishMessage: call('finishMessage'),
    updateMessage: call('updateMessage'), failPendingMessages: call('failPendingMessages'), setMemory: call('setMemory'), deleteMessage: call('deleteMessage'),
    clearConversation: call('clearConversation'),
    setOverrides: call('setOverrides'),
  }
}

export const mergeConversationStore = createMergeConversationStore()
