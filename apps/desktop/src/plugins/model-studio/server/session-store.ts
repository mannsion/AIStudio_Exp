import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { RunParameters } from '~/lib/image-inference/loras'
import { madePicture } from '~/lib/pictures/carry'
import type { StoredPicture } from '~/lib/pictures/types'
import { uuidv7 } from '~/lib/ids'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments, validateAssetChange } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import {
  fingerprintFile, huntFile, indexFile, libraryFile, maskImage, renderFile, renderFolder, renderImage, sessionFile, sessionFolder, STUDIO_LORA, traceData, traceHeaderFile,
} from '../contracts/storage'
import type {
  Fingerprint, ForgeCreate, ForgeFolder, ForgeHunt, ForgeLibrary, ForgeRender, ForgeRenderSummary, ForgeSession, ForgeSessionSummary, ForgeSetup, TraceHeader,
} from '../contracts/types'
import { createForgeValidation, forgeIdSchema, type ForgeIndex } from '../contracts/validation'
import { emptyLibrary, folderDescendants, folderMoveProblem, moveFolder, removeFolder } from '../domain/library'
import type { ForgeMoveResult, ForgeMoveTarget, ForgeRenderInit, ForgeStore } from './context'

const clip = (text: string, length: number) => text.length > length ? text.slice(0, length) : text
const newestFirst = <T extends { id: string }>(a: T, b: T) => a.id < b.id ? 1 : a.id > b.id ? -1 : 0
const oldestFirst = <T extends { id: string }>(a: T, b: T) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0
const SHA256 = /^[0-9a-f]{64}$/
const EMPTY_SETUP: ForgeSetup = { model: '', steps: null, size: null, sampler: null }

/** The renders column's line of a render (index.json). */
export function summarizeRender(render: ForgeRender): ForgeRenderSummary {
  return {
    id: render.id, label: render.label, status: render.status, image: render.image, tags: render.tags, createdAt: render.createdAt,
    concept: render.scores.concept, traced: render.trace !== null, features: render.features.length,
    loras: render.recipe.rack.filter((lora) => !lora.muted).map((lora) => ({ name: lora.name, strength: lora.strength })),
    error: render.error,
  }
}

function summarizeSession(session: ForgeSession, renders: readonly ForgeRenderSummary[]): ForgeSessionSummary {
  const cover = [...renders].reverse().find((render) => render.status === 'complete' && render.image)?.id ?? null
  return { id: session.id, name: session.name, line: session.line, folder: session.folder, mode: session.mode, createdAt: session.createdAt, updatedAt: session.updatedAt, renders: renders.length, cover }
}

function createBoundForgeStore(source: FileStore, policies: AppPolicies) {
  const validation = createForgeValidation(policies)
  const stored = createForgeValidation(null)
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const MAX_DOCUMENT_BYTES = policies.storage.sessionBytes
  const MAX_INDEX_BYTES = policies.storage.indexBytes
  const MAX_IMAGE_BYTES = Math.min(policies.storage.scratchImageBytes, desktopBootstrap.storage.binaryReadBytes)
  const MAX_TRACE_BYTES = Math.min(policies.studio.trace.bytesMax, desktopBootstrap.storage.binaryReadBytes)
  const ids = (...values: string[]) => { for (const value of values) v.parse(forgeIdSchema, value) }
  const hash = (sha256: string) => { if (!SHA256.test(sha256)) throw new Error('A LoRA hash is 64 lowercase hex characters.'); return sha256 }

  // ---- Library ------------------------------------------------------------------------------

  async function readLibrary(): Promise<ForgeLibrary> {
    const value = await documents.read(libraryFile())
    return value ? stored.parseForgeLibrary(value) : emptyLibrary()
  }

  async function writeLibrary(library: ForgeLibrary, previous?: ForgeLibrary) {
    validateAssetChange(validation.librarySchema, library, previous)
    await documents.write(libraryFile(), library, MAX_DOCUMENT_BYTES)
    return library
  }

  // ---- Sessions -----------------------------------------------------------------------------

  async function readSession(sessionId: string): Promise<ForgeSession | null> {
    ids(sessionId)
    const value = await documents.read(sessionFile(sessionId))
    if (!value) return null
    const session = stored.parseForgeSession(value)
    if (session.id !== sessionId) throw new Error('Session identity does not match its folder.')
    return session
  }

  async function requireSession(sessionId: string): Promise<ForgeSession> {
    const session = await readSession(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    return session
  }

  async function saveSession(session: ForgeSession, previous?: ForgeSession) {
    validateAssetChange(validation.sessionSchema, session, previous)
    await documents.write(sessionFile(session.id), session, MAX_DOCUMENT_BYTES)
    return session
  }

  async function sessionIds(): Promise<string[]> {
    const found: string[] = []
    const pattern = new RegExp(`^${STUDIO_LORA}/sessions/([^/]+)/session\\.json$`)
    for (const file of await files().list(`${STUDIO_LORA}/sessions`)) {
      const match = pattern.exec(file.path)
      if (match && v.is(forgeIdSchema, match[1])) found.push(match[1])
    }
    return found
  }

  // ---- Renders and their index --------------------------------------------------------------

  async function readRender(sessionId: string, renderId: string): Promise<ForgeRender | null> {
    ids(sessionId, renderId)
    const value = await documents.read(renderFile(sessionId, renderId))
    if (!value) return null
    const render = stored.parseForgeRender(value)
    if (render.id !== renderId || render.session !== sessionId) throw new Error('Render identity does not match its folder.')
    return render
  }

  async function requireRender(sessionId: string, renderId: string): Promise<ForgeRender> {
    const render = await readRender(sessionId, renderId)
    if (!render) throw new Error('This render no longer exists.')
    return render
  }

  async function writeIndex(sessionId: string, renders: ForgeRenderSummary[], rebuild = false) {
    const index: ForgeIndex = { schemaVersion: 1, kind: 'forge-index', sessionId, renders }
    // Reconstructing this derived cache does not admit new asset data.
    await documents.write(indexFile(sessionId), index, rebuild ? desktopBootstrap.storage.documentReadBytes : MAX_INDEX_BYTES)
  }

  async function renderIds(sessionId: string): Promise<string[]> {
    const found: string[] = []
    const pattern = new RegExp(`^${STUDIO_LORA}/sessions/${sessionId}/renders/([^/]+)/render\\.json$`)
    for (const file of await files().list(`${STUDIO_LORA}/sessions/${sessionId}/renders`)) {
      const match = pattern.exec(file.path)
      if (match && v.is(forgeIdSchema, match[1])) found.push(match[1])
    }
    return found
  }

  /** The renders' summaries; rebuilt from the render files when the index is missing or unreadable. Runs inside the queue when it rebuilds. */
  async function readIndex(sessionId: string): Promise<ForgeRenderSummary[]> {
    try {
      const value = await documents.read(indexFile(sessionId))
      if (value) return stored.parseForgeIndex(value).renders
    } catch {
      // fall through to a rebuild
    }
    const summaries: ForgeRenderSummary[] = []
    for (const id of await renderIds(sessionId)) {
      const render = await readRender(sessionId, id).catch(() => null)
      if (render) summaries.push(summarizeRender(render))
    }
    summaries.sort(oldestFirst)
    if (await readSession(sessionId)) await writeIndex(sessionId, summaries, true)
    return summaries
  }

  /** The index without the queue; only one that has to be rebuilt waits for it. */
  async function indexOf(sessionId: string): Promise<ForgeRenderSummary[]> {
    ids(sessionId)
    const quick = await documents.read(indexFile(sessionId)).then((value) => value ? stored.parseForgeIndex(value).renders : null, () => null)
    return quick ?? await files().serial(() => readIndex(sessionId))
  }

  /** Saves a render and its line in the session's index (inside the queue). */
  async function saveRender(render: ForgeRender, previous?: ForgeRender) {
    validateAssetChange(validation.renderSchema, render, previous)
    await documents.write(renderFile(render.session, render.id), render, MAX_DOCUMENT_BYTES)
    const summary = summarizeRender(render)
    const current = await readIndex(render.session)
    const next = current.some((item) => item.id === render.id) ? current.map((item) => item.id === render.id ? summary : item) : [...current, summary].sort(oldestFirst)
    await writeIndex(render.session, next)
    return render
  }

  /** One read-modify-write of a render (inside the queue). */
  async function changeRender(sessionId: string, renderId: string, change: (render: ForgeRender) => ForgeRender) {
    const render = await requireRender(sessionId, renderId)
    const next = change(render)
    if (next.id !== render.id || next.session !== render.session) throw new Error('A render keeps its identity.')
    if (JSON.stringify(next.recipe) !== JSON.stringify(render.recipe)) throw new Error('A render keeps its recipe.')
    return saveRender(next, render)
  }

  function checkPng(png: Uint8Array) {
    if (!isCompletePng(png)) throw new Error('The file is not a valid PNG image.')
    if (png.byteLength > MAX_IMAGE_BYTES) throw new Error(`The picture is larger than the ${Math.floor(MAX_IMAGE_BYTES / 1_000_000)} MB limit.`)
    const size = pngSize(png)
    if (!(size.width > 0 && size.height > 0)) throw new Error('The picture has no size.')
    return size
  }

  async function readImageFile(sessionId: string, renderId: string): Promise<Uint8Array | null> {
    ids(sessionId, renderId)
    const bytes = await files().readBytes(renderImage(sessionId, renderId), desktopBootstrap.storage.binaryReadBytes)
    if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
    return bytes
  }

  // ---- Moves --------------------------------------------------------------------------------

  /** Every session the move touches: the one session, or those in the folder and the folders inside it. */
  function affected(library: ForgeLibrary, summaries: readonly ForgeSessionSummary[], item: { kind: 'session' | 'folder'; id: string }) {
    if (item.kind === 'session') return summaries.filter((session) => session.id === item.id)
    const inside = new Set([item.id, ...folderDescendants(library, item.id).map((folder) => folder.id)])
    return summaries.filter((session) => session.folder !== null && inside.has(session.folder))
  }

  async function allSessions(): Promise<ForgeSession[]> {
    const out: ForgeSession[] = []
    for (const id of await sessionIds()) {
      const session = await readSession(id).catch(() => null)
      if (session) out.push(session)
    }
    return out
  }

  /** A session placed on a line and in a folder; its model never crosses lines. */
  const placed = (session: ForgeSession, line: string, folder: string | null): ForgeSession => ({
    ...session, line, folder, setup: line === session.line ? session.setup : { ...session.setup, model: '' }, updatedAt: Date.now(),
  })

  return {
    // ---- Library ----
    library: readLibrary,
    createFolder: (input: { name: string; line: string; parent: string | null }) => files().serial(async (): Promise<ForgeFolder> => {
      const library = await readLibrary()
      const name = v.parse(validation.nameSchema, input.name)
      v.parse(validation.lineIdSchema, input.line)
      if (input.parent) {
        const parent = library.folders.find((folder) => folder.id === input.parent)
        if (!parent) throw new Error('The folder to create it in no longer exists.')
        if (parent.line !== input.line) throw new Error('A folder stays on its engine line.')
      }
      const folder: ForgeFolder = { id: uuidv7(), name, line: input.line, parent: input.parent, createdAt: Date.now() }
      await writeLibrary({ ...library, folders: [...library.folders, folder] }, library)
      return folder
    }),
    renameFolder: (folderId: string, name: string) => files().serial(async (): Promise<ForgeFolder> => {
      ids(folderId)
      const library = await readLibrary()
      const folder = library.folders.find((item) => item.id === folderId)
      if (!folder) throw new Error('That folder no longer exists.')
      const next = { ...folder, name: v.parse(validation.nameSchema, name) }
      await writeLibrary({ ...library, folders: library.folders.map((item) => item.id === folderId ? next : item) }, library)
      return next
    }),
    removeFolder: (folderId: string) => files().serial(async () => {
      ids(folderId)
      const library = await readLibrary()
      if (!library.folders.some((folder) => folder.id === folderId)) throw new Error('That folder no longer exists.')
      const result = removeFolder(library, folderId)
      let movedSessions = 0
      for (const session of await allSessions()) {
        if (session.folder !== folderId) continue
        await saveSession({ ...session, folder: result.parent, updatedAt: Date.now() }, session)
        movedSessions++
      }
      await writeLibrary(result.library, library)
      return { movedSessions, movedFolders: result.movedFolders }
    }),
    move: (item: { kind: 'session' | 'folder'; id: string }, to: ForgeMoveTarget, blocked?: (sessions: ForgeSessionSummary[]) => string | null) => files().serial(async (): Promise<ForgeMoveResult> => {
      ids(item.id)
      v.parse(validation.lineIdSchema, to.line)
      const library = await readLibrary()
      if (to.folder) {
        const target = library.folders.find((folder) => folder.id === to.folder)
        if (!target) throw new Error('The folder to move it into no longer exists.')
        if (target.line !== to.line) throw new Error('A folder belongs to one engine line.')
      }
      const sessions = await allSessions()
      const summaries = sessions.map((session) => summarizeSession(session, []))
      if (item.kind === 'folder') {
        const problem = folderMoveProblem(library, item.id, to.folder)
        if (problem) throw new Error(problem)
      } else if (!sessions.some((session) => session.id === item.id)) throw new Error('That session no longer exists.')
      const touched = affected(library, summaries, item)
      const reason = blocked?.(touched)
      if (reason) throw new Error(reason)
      if (item.kind === 'session') {
        const session = sessions.find((entry) => entry.id === item.id)!
        await saveSession(placed(session, to.line, to.folder), session)
        return { sessions: 1, folders: 0, line: to.line, changedLine: session.line !== to.line }
      }
      const moved = moveFolder(library, item.id, to.line, to.folder)
      const relined = new Set(moved.relined)
      // every session in a folder that changed line follows it
      const followers = sessions.filter((session) => session.folder !== null && relined.has(session.folder))
      for (const session of followers) await saveSession(placed(session, to.line, session.folder), session)
      await writeLibrary(moved.library, library)
      return { sessions: followers.length, folders: moved.relined.length, line: to.line, changedLine: moved.relined.length > 0 }
    }),
    setLineSetup: (line: string, setup: Partial<ForgeSetup>) => files().serial(async () => {
      v.parse(validation.lineIdSchema, line)
      const library = await readLibrary()
      const next = v.parse(validation.setupPatchSchema, setup)
      return writeLibrary({ ...library, lines: { ...library.lines, [line]: { setup: { ...library.lines[line]?.setup, ...next } } } }, library)
    }),

    // ---- Sessions ----
    sessions: async (): Promise<ForgeSessionSummary[]> => {
      const out: ForgeSessionSummary[] = []
      for (const id of await sessionIds()) {
        const session = await readSession(id).catch(() => null)
        if (!session) continue
        out.push(summarizeSession(session, await indexOf(id).catch(() => [])))
      }
      return out.sort(newestFirst)
    },
    session: (sessionId: string) => readSession(sessionId),
    createSession: (input: ForgeCreate) => files().serial(async (): Promise<ForgeSession> => {
      const data = v.parse(validation.createSchema, input)
      const library = await readLibrary()
      if (data.folder) {
        const folder = library.folders.find((item) => item.id === data.folder)
        if (!folder) throw new Error('That folder no longer exists.')
        if (folder.line !== data.line) throw new Error('A folder belongs to one engine line.')
      }
      if ((await sessionIds()).length >= policies.studio.sessionsMax) throw new Error(`A workspace holds at most ${policies.studio.sessionsMax} forge sessions. Delete some first.`)
      const now = Date.now()
      const session: ForgeSession = {
        schemaVersion: 1, kind: 'forge-session', id: uuidv7(now), name: data.name, line: data.line, folder: data.folder ?? null,
        concept: { prompt: data.concept ?? '', negative: '' }, setup: { ...EMPTY_SETUP, ...library.lines[data.line]?.setup }, rack: [], mode: 'explore',
        selected: null, task: null, lastTask: null, status: null, signatures: [], drafts: [], createdAt: now, updatedAt: now,
      }
      v.parse(validation.sessionSchema, session)
      await documents.write(sessionFile(session.id), session, MAX_DOCUMENT_BYTES)
      await writeIndex(session.id, [])
      return session
    }),
    updateSession: (sessionId: string, change: (session: ForgeSession) => ForgeSession) => files().serial(async (): Promise<ForgeSession> => {
      const session = await requireSession(sessionId)
      const next = { ...change(session), updatedAt: Date.now() }
      if (next.id !== session.id || next.kind !== session.kind || next.createdAt !== session.createdAt) throw new Error('A session keeps its identity.')
      return saveSession(next, session)
    }),
    deleteSession: (sessionId: string) => files().serial(async () => {
      ids(sessionId)
      await files().remove(sessionFolder(sessionId), true)
    }),

    // ---- Renders ----
    renders: async (sessionId: string) => {
      await requireSession(sessionId)
      return indexOf(sessionId)
    },
    render: (sessionId: string, renderId: string) => readRender(sessionId, renderId),
    addRenders: (sessionId: string, work: readonly ForgeRenderInit[]) => files().serial(async (): Promise<ForgeRender[]> => {
      await requireSession(sessionId)
      const current = await readIndex(sessionId)
      if (current.length + work.length > policies.studio.rendersMax) throw new Error(`A session holds at most ${policies.studio.rendersMax} renders. Delete some first.`)
      const now = Date.now()
      const made: ForgeRender[] = []
      for (const item of work) {
        ids(item.id)
        const render: ForgeRender = {
          schemaVersion: 1, id: item.id, session: sessionId, recipe: item.recipe, label: clip(item.label.trim() || 'Render', policies.validation.labelChars),
          workflow: null, parameters: {}, image: null, status: 'queued', error: null, scores: { concept: null, features: {} }, verdict: null, features: [],
          trace: null, tags: item.tags, createdAt: now, finishedAt: null,
        }
        v.parse(validation.renderSchema, render)
        await documents.write(renderFile(sessionId, render.id), render, MAX_DOCUMENT_BYTES)
        made.push(render)
      }
      await writeIndex(sessionId, [...current, ...made.map(summarizeRender)].sort(oldestFirst))
      return made
    }),
    startRender: (sessionId: string, renderId: string, planned: { workflow: string; parameters: RunParameters }) => files().serial(() => changeRender(sessionId, renderId, (render) => {
      if (render.status !== 'queued' && render.status !== 'running') throw new Error('Only a queued render starts.')
      return { ...render, status: 'running', workflow: planned.workflow, parameters: planned.parameters, error: null }
    })),
    completeRender: (sessionId: string, renderId: string, png: Uint8Array, recorded: RunParameters) => files().serial(async () => {
      const size = checkPng(png)
      const render = await requireRender(sessionId, renderId)
      await files().writeBytes(renderImage(sessionId, renderId), png, 'image/png', MAX_IMAGE_BYTES)
      const now = Date.now()
      return saveRender({ ...render, status: 'complete', image: size, parameters: { ...render.parameters, ...recorded }, picture: render.picture ?? madePicture({ by: 'generated' }, [], now), error: null, finishedAt: now }, render)
    }),
    setRenderPicture: (sessionId: string, renderId: string, patch: Partial<StoredPicture>) => files().serial(async (): Promise<boolean> => {
      const render = await readRender(sessionId, renderId)
      if (!render || render.status !== 'complete') return false
      await saveRender({ ...render, picture: { ...(render.picture ?? { origin: { by: 'generated' as const }, lineage: [] }), ...patch } }, render)
      return true
    }),
    failRender: (sessionId: string, renderId: string, status: 'failed' | 'cancelled', error: string | null) => files().serial(async () => {
      const render = await requireRender(sessionId, renderId)
      if (render.status === 'complete') return render
      return saveRender({ ...render, status, error: error === null ? null : clip(error, policies.validation.errorChars), finishedAt: Date.now() }, render)
    }),
    requeueRender: (sessionId: string, renderId: string) => files().serial(() => changeRender(sessionId, renderId, (render) => {
      if (render.status !== 'failed' && render.status !== 'cancelled') return render
      return { ...render, status: 'queued', error: null, finishedAt: null }
    })),
    updateRender: (sessionId: string, renderId: string, change: (render: ForgeRender) => ForgeRender) => files().serial(() => changeRender(sessionId, renderId, change)),
    deleteRenders: (sessionId: string, renderIdList: readonly string[]) => files().serial(async () => {
      ids(sessionId)
      let removed = 0
      const gone = new Set<string>()
      for (const id of new Set(renderIdList)) {
        ids(id)
        if (await files().remove(renderFolder(sessionId, id), true)) removed++
        await files().remove(traceData(sessionId, id))
        await files().remove(traceHeaderFile(sessionId, id))
        gone.add(id)
      }
      if (gone.size && await readSession(sessionId)) await writeIndex(sessionId, (await readIndex(sessionId)).filter((item) => !gone.has(item.id)))
      return removed
    }),
    pending: async (sessionId: string) => {
      const out: ForgeRender[] = []
      for (const item of await indexOf(sessionId)) {
        if (item.status !== 'queued' && item.status !== 'running') continue
        const render = await readRender(sessionId, item.id).catch(() => null)
        if (render) out.push(render)
      }
      return out.sort((a, b) => a.createdAt - b.createdAt || (a.id < b.id ? -1 : 1))
    },

    readImage: (sessionId: string, renderId: string) => readImageFile(sessionId, renderId),
    thumbnail: async (sessionId: string, renderId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null> => {
      ids(sessionId, renderId)
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const key = `${source.key}\n${source.incarnation ?? ''}\n${sessionId}/${renderId}@${size}`
      return thumbnailCache.get(key, cacheBytes, () => readImageFile(sessionId, renderId), (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },

    // ---- Feature masks ----
    writeMask: (sessionId: string, renderId: string, featureId: string, png: Uint8Array) => files().serial(async () => {
      ids(sessionId, renderId, featureId)
      checkPng(png)
      await requireRender(sessionId, renderId)
      await files().writeBytes(maskImage(sessionId, renderId, featureId), png, 'image/png', MAX_IMAGE_BYTES)
    }),
    readMask: async (sessionId: string, renderId: string, featureId: string) => {
      ids(sessionId, renderId, featureId)
      const bytes = await files().readBytes(maskImage(sessionId, renderId, featureId), desktopBootstrap.storage.binaryReadBytes)
      if (bytes && !isCompletePng(bytes)) throw new Error('The mask is damaged or was changed outside AIStudio.')
      return bytes
    },

    // ---- Traces ----
    writeTrace: (sessionId: string, renderId: string, header: TraceHeader, data: Uint8Array) => files().serial(async () => {
      const render = await requireRender(sessionId, renderId)
      if (data.byteLength > MAX_TRACE_BYTES) throw new Error(`The trace is larger than the ${Math.floor(MAX_TRACE_BYTES / 1_000_000)} MB limit.`)
      const parsed = v.parse(validation.traceHeaderSchema, header)
      for (const array of parsed.arrays) {
        if (array.offset + array.shape.reduce((total, side) => total * side, 1) * 2 > data.byteLength) throw new Error(`The trace array ${array.name} reaches past the trace data.`)
      }
      await files().writeBytes(traceData(sessionId, renderId), data, 'application/octet-stream', MAX_TRACE_BYTES)
      await documents.write(traceHeaderFile(sessionId, renderId), parsed, MAX_DOCUMENT_BYTES)
      return saveRender({ ...render, trace: { file: traceData(sessionId, renderId), bytes: data.byteLength, at: Date.now() } }, render)
    }),
    readTraceHeader: async (sessionId: string, renderId: string) => {
      ids(sessionId, renderId)
      const value = await documents.read(traceHeaderFile(sessionId, renderId))
      return value ? stored.parseTraceHeader(value) : null
    },
    readTraceData: (sessionId: string, renderId: string) => {
      ids(sessionId, renderId)
      return files().readBytes(traceData(sessionId, renderId), desktopBootstrap.storage.binaryReadBytes)
    },

    // ---- Hunts ----
    hunts: async (sessionId: string): Promise<ForgeHunt[]> => {
      ids(sessionId)
      const out: ForgeHunt[] = []
      const pattern = new RegExp(`^${STUDIO_LORA}/sessions/${sessionId}/hunts/([^/]+)\\.json$`)
      for (const file of await files().list(`${STUDIO_LORA}/sessions/${sessionId}/hunts`)) {
        const match = pattern.exec(file.path)
        if (!match || !v.is(forgeIdSchema, match[1])) continue
        const value = await documents.read(huntFile(sessionId, match[1])).catch(() => null)
        if (value) out.push(stored.parseForgeHunt(value))
      }
      return out.sort(newestFirst)
    },
    hunt: async (sessionId: string, huntId: string) => {
      ids(sessionId, huntId)
      const value = await documents.read(huntFile(sessionId, huntId))
      return value ? stored.parseForgeHunt(value) : null
    },
    saveHunt: (sessionId: string, hunt: ForgeHunt) => files().serial(async () => {
      ids(sessionId, hunt.id)
      await requireSession(sessionId)
      const previous = await documents.read(huntFile(sessionId, hunt.id)).then((value) => value ? stored.parseForgeHunt(value) : undefined, () => undefined)
      const next = { ...hunt, updatedAt: Date.now() }
      validateAssetChange(validation.huntSchema, next, previous)
      await documents.write(huntFile(sessionId, hunt.id), next, MAX_DOCUMENT_BYTES)
      return next
    }),
    updateHunt: (sessionId: string, huntId: string, change: (hunt: ForgeHunt) => ForgeHunt) => files().serial(async () => {
      ids(sessionId, huntId)
      const value = await documents.read(huntFile(sessionId, huntId))
      if (!value) throw new Error('This hunt no longer exists.')
      const hunt = stored.parseForgeHunt(value)
      const next = { ...change(hunt), id: hunt.id, updatedAt: Date.now() }
      validateAssetChange(validation.huntSchema, next, hunt)
      await documents.write(huntFile(sessionId, huntId), next, MAX_DOCUMENT_BYTES)
      return next
    }),

    // ---- Fingerprints ----
    fingerprints: async (): Promise<Fingerprint[]> => {
      const out: Fingerprint[] = []
      const pattern = new RegExp(`^${STUDIO_LORA}/fingerprints/([0-9a-f]{64})\\.json$`)
      for (const file of await files().list(`${STUDIO_LORA}/fingerprints`)) {
        const match = pattern.exec(file.path)
        if (!match) continue
        const value = await documents.read(fingerprintFile(match[1])).catch(() => null)
        if (value) out.push(stored.parseFingerprint(value))
      }
      return out.sort((a, b) => b.updatedAt - a.updatedAt)
    },
    fingerprint: async (sha256: string) => {
      const value = await documents.read(fingerprintFile(hash(sha256)))
      return value ? stored.parseFingerprint(value) : null
    },
    updateFingerprint: (sha256: string, change: (current: Fingerprint | null) => Fingerprint) => files().serial(async () => {
      hash(sha256)
      const value = await documents.read(fingerprintFile(sha256))
      const current = value ? stored.parseFingerprint(value) : null
      const next = { ...change(current), sha256, updatedAt: Date.now() }
      validateAssetChange(validation.fingerprintSchema, next, current ?? undefined)
      await documents.write(fingerprintFile(sha256), next, MAX_DOCUMENT_BYTES)
      return next
    }),
  }
}

type Bound = ReturnType<typeof createBoundForgeStore>

/** Bound to whichever workspace is open (or, captured, to the one open when the work began) and one policy snapshot. */
export function createForgeStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): ForgeStore {
  const workspace = () => typeof source === 'function' ? source() : source
  const call = <K extends keyof Bound>(name: K) =>
    (async (...args: unknown[]) => (createBoundForgeStore(workspace(), await policies())[name] as (...values: unknown[]) => unknown)(...args)) as Bound[K]
  return {
    async capture(captured?: AppPolicies) {
      const snapshot = structuredClone(captured ?? await policies())
      return createForgeStore(workspace(), async () => snapshot)
    },
    get key() { return workspace().key },
    get source() { return workspace() },
    library: call('library'), createFolder: call('createFolder'), renameFolder: call('renameFolder'), removeFolder: call('removeFolder'), move: call('move'), setLineSetup: call('setLineSetup'),
    sessions: call('sessions'), session: call('session'), createSession: call('createSession'), updateSession: call('updateSession'), deleteSession: call('deleteSession'),
    renders: call('renders'), render: call('render'), addRenders: call('addRenders'), startRender: call('startRender'), completeRender: call('completeRender'),
    failRender: call('failRender'), requeueRender: call('requeueRender'), updateRender: call('updateRender'), setRenderPicture: call('setRenderPicture'), deleteRenders: call('deleteRenders'), pending: call('pending'),
    readImage: call('readImage'), thumbnail: call('thumbnail'), writeMask: call('writeMask'), readMask: call('readMask'),
    writeTrace: call('writeTrace'), readTraceHeader: call('readTraceHeader'), readTraceData: call('readTraceData'),
    hunts: call('hunts'), hunt: call('hunt'), saveHunt: call('saveHunt'), updateHunt: call('updateHunt'),
    fingerprints: call('fingerprints'), fingerprint: call('fingerprint'), updateFingerprint: call('updateFingerprint'),
  }
}

export const forgeStore = createForgeStore()
