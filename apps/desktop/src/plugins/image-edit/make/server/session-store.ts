import { SCRATCH_IMAGES, SCRATCH_LIBRARY } from '~/plugins/image-edit/make/contracts/storage'
import * as v from 'valibot'
import {
  appendMessages, clearConversation, deleteFailedMessage, failPendingMessages, finishMessage, retryFailedMessage, setMemory, updateMessage,
} from '~/lib/agents/conversation'
import { emptyMemory } from '~/lib/agents/context'
import { createAgentValidation } from '~/lib/agents/validation'
import type { AppPolicies } from '~/lib/policies/schema'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { AgentMessage, AgentTurnRecord } from '~/lib/agents/types'
import type {
  ImageFolder, ImageJudgement, ImageLibrary, ImageSession, ImageSessionCreate, SessionKnowledge, SessionOverrides, SessionRule, SessionTask, ScopeConfig, ScopeKey,
  TaskAttempt, ImageSessionSummary, ImageSessionUpdate, ImageSettings, ScratchImageLocation, ScratchImageMetadata, ScratchImagePage, ScratchImageSummary,
} from '~/plugins/image-edit/make/contracts/types'
import { createImageValidation, imageIdSchema, matchesImageQuery } from '~/plugins/image-edit/make/contracts/validation'
import { emptyLibrary, folderDescendants, folderMoveProblem, levelsAbove, type ScopeLevel } from '~/plugins/image-edit/make/domain/scopes'
import { forgetSessionInference } from '~/plugins/image-edit/make/server/setup-cache'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import type { RecordedParameters, SavedImage } from '~/server/image-runs/runner'
import type { StoredPicture } from '~/lib/pictures/types'
import { readWorkspaceConfiguration, type WorkspaceConfiguration } from '~/server/policies/configuration'
import { uuidv7 } from '~/lib/ids'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { createAssetDocuments, validateAssetChange } from '~/server/storage/asset-validation'
import { activeFileStore } from '~/server/workspaces/session'
import '~/plugins/image-edit/make/server/picture-adapter'

/** Layout and record shapes: see lib/images/types.ts. */

export class ImageSessionConflictError extends Error {
  constructor(expected: number, actual: number) {
    super(`This session changed (revision ${expected} → ${actual}). Reload before saving.`)
    this.name = 'ImageSessionConflictError'
  }
}

async function sha256(bytes: Uint8Array): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>))
  return [...digest].map((byte) => byte.toString(16).padStart(2, '0')).join('')
}

/** The model a run used (its parameters' `model`, else the GGUF file), when recorded. */
function modelOf(meta: ScratchImageMetadata): string | undefined {
  const { model, model_gguf: gguf } = meta.parameters as Record<string, unknown>
  return typeof model === 'string' && model ? model : typeof gguf === 'string' && gguf ? gguf : undefined
}

/** Only the images made on one of `engines` (an empty or absent list is all). */
function onEngines<T extends { engine?: string }>(images: T[], engines?: string[]): T[] {
  return engines?.length ? images.filter((image) => image.engine && engines.includes(image.engine)) : images
}

function summarizeImage(meta: ScratchImageMetadata, promptExcerpt: number): ScratchImageSummary {
  const prompt = meta.prompt.replace(/\s+/g, ' ').trim()
  return {
    id: meta.id, sessionId: meta.session.id, status: meta.status, operation: meta.operation, label: meta.label, tags: meta.tags,
    prompt: prompt.length > promptExcerpt ? `${prompt.slice(0, promptExcerpt)}…` : prompt,
    sourceImageId: meta.sourceImageId, width: meta.image?.width ?? null, height: meta.image?.height ?? null,
    createdAt: meta.createdAt, finishedAt: meta.finishedAt,
    ...(meta.judgements?.length ? { score: meta.judgements.at(-1)!.score } : {}),
    ...(meta.engine ? { engine: meta.engine } : {}),
    ...(modelOf(meta) ? { model: modelOf(meta) } : {}),
  }
}

/** Newest first: image ids are time-ordered UUIDs. */
const newestFirst = (a: { id: string }, b: { id: string }) => (a.id < b.id ? 1 : a.id > b.id ? -1 : 0)

/** An image record as lists show it: with its session's name. */
type ListedImage = ScratchImageSummary & { sessionName: string }

function createBoundImageSessionStore(
  source: FileStore,
  onChange: () => void,
  configuration: WorkspaceConfiguration,
) {
  const { policies, creation } = configuration
  const validation = createImageValidation(policies)
  const { imageSettingsSchema, imageTagsSchema, sessionNameSchema, parseImageJudgement, parseSessionKnowledge, parseSessionRules, parseSessionTask, parseSessionOverrides } = validation
  const { parseImageSession, parseImageSessionUpdate, parseScratchImageIndex, parseScratchImageMetadata, parseImageLibrary } = createImageValidation(null)
  const agentValidation = createAgentValidation(policies)
  const MAX_SESSION_BYTES = policies.storage.sessionBytes
  const MAX_INDEX_BYTES = policies.storage.indexBytes
  const MAX_METADATA_BYTES = policies.storage.metadataBytes
  const MAX_SCRATCH_IMAGE_BYTES = Math.min(policies.storage.scratchImageBytes, desktopBootstrap.storage.binaryReadBytes)
  const IMAGE_SESSION_MESSAGE_LIMIT = policies.history.messages
  const summary = (meta: ScratchImageMetadata) => summarizeImage(meta, policies.images.promptExcerptChars)
  /** The workspace's files; a function source follows whichever workspace is open. */
  const files = () => createFiles(source, onChange)
  const documents = createAssetDocuments(files)

  const sessionDir = (id: string) => `${SCRATCH_IMAGES}/${v.parse(imageIdSchema, id)}`
  const sessionFile = (id: string) => `${sessionDir(id)}/session.json`
  const indexFile = (id: string) => `${sessionDir(id)}/index.json`
  const imageDir = (sessionId: string, imageId: string) => `${sessionDir(sessionId)}/images/${v.parse(imageIdSchema, imageId)}`
  const imageFile = (sessionId: string, imageId: string) => `${imageDir(sessionId, imageId)}/image.png`
  const metadataFile = (sessionId: string, imageId: string) => `${imageDir(sessionId, imageId)}/metadata.json`

  async function getRaw(id: string): Promise<ImageSession | null> {
    const value = await documents.read(sessionFile(id))
    if (!value) return null
    const session = parseImageSession(value)
    if (session.id !== id) throw new Error('Session identity does not match its folder.')
    return session
  }

  async function requireSession(id: string, expectedRevision?: number): Promise<ImageSession> {
    const session = await getRaw(id)
    if (!session) throw new Error('This image session no longer exists.')
    if (expectedRevision !== undefined && session.revision !== expectedRevision) throw new ImageSessionConflictError(expectedRevision, session.revision)
    return session
  }

  async function save(session: ImageSession): Promise<ImageSession> {
    const parsed = parseImageSession(session)
    await documents.write(sessionFile(parsed.id), parsed, MAX_SESSION_BYTES)
    // its resolved engine (setup-cache.ts) is forgotten here, before the write's event: the next image reads the new setup
    forgetSessionInference(parsed.id)
    return parsed
  }

  // The internal helpers below never take the store's queue: public operations call them while holding it.

  /** The folders (empty until one is made). */
  async function readLibrary(): Promise<ImageLibrary> {
    const value = await documents.read(SCRATCH_LIBRARY)
    return value ? parseImageLibrary(value) : emptyLibrary()
  }

  /** Saves the library with the next revision: every change bumps it. */
  async function writeLibrary(next: ImageLibrary, previous: ImageLibrary): Promise<ImageLibrary> {
    const saved = { ...next, revision: previous.revision + 1 }
    validateAssetChange(validation.imageLibrarySchema, saved, previous)
    await documents.write(SCRATCH_LIBRARY, saved, policies.storage.sessionBytes)
    forgetSessionInference()
    return saved
  }

  /** Throws unless the folder exists. */
  function requireFolder(library: ImageLibrary, folderId: string) {
    if (!library.folders.some((item) => item.id === folderId)) throw new Error('That folder no longer exists.')
  }

  async function readMetadata(sessionId: string, imageId: string): Promise<ScratchImageMetadata | null> {
    const value = await documents.read(metadataFile(sessionId, imageId))
    if (!value) return null
    const meta = parseScratchImageMetadata(value)
    if (meta.id !== imageId || meta.session.id !== sessionId) throw new Error('Image metadata does not match its folder.')
    return meta
  }

  async function writeMetadata(meta: ScratchImageMetadata) {
    const parsed = parseScratchImageMetadata(meta)
    await documents.write(metadataFile(parsed.session.id, parsed.id), parsed, MAX_METADATA_BYTES)
  }

  /** The gallery catalog, rebuilt from the metadata files when it is missing or unreadable. */
  async function readIndex(sessionId: string): Promise<ScratchImageSummary[]> {
    try {
      const value = await documents.read(indexFile(sessionId))
      if (value) return parseScratchImageIndex(value).images
    } catch {
      // fall through to a rebuild
    }
    const images: ScratchImageSummary[] = []
    const prefix = `${sessionDir(sessionId)}/images/`
    for (const file of await files().list(`${sessionDir(sessionId)}/images`)) {
      const match = new RegExp(`^${prefix}([^/]+)/metadata\\.json$`).exec(file.path)
      if (!match || !v.is(imageIdSchema, match[1])) continue
      const meta = await readMetadata(sessionId, match[1]).catch(() => null)
      if (meta && (meta.status === 'complete' || meta.status === 'running')) images.push(summary(meta))
    }
    images.sort((a, b) => -newestFirst(a, b))
    if (await getRaw(sessionId)) await writeIndex(sessionId, images, true)
    return images
  }

  async function writeIndex(sessionId: string, images: ScratchImageSummary[], rebuild = false) {
    // Reconstructing this derived cache does not admit new asset data.
    await documents.write(indexFile(sessionId), { schemaVersion: 1, images }, rebuild ? desktopBootstrap.storage.documentReadBytes : MAX_INDEX_BYTES)
  }

  async function updateIndex(sessionId: string, change: (images: ScratchImageSummary[]) => ScratchImageSummary[]) {
    await writeIndex(sessionId, change(await readIndex(sessionId)))
  }

  /** Remove an image that did not finish (or that the user deleted) with its folder. */
  async function dropImage(sessionId: string, imageId: string) {
    await files().remove(imageDir(sessionId, imageId), true)
    // A run stopped because its session was deleted must not write the session's index back.
    if (await getRaw(sessionId)) await updateIndex(sessionId, (images) => images.filter((image) => image.id !== imageId))
  }

  async function sessionIds(): Promise<string[]> {
    const ids = new Set<string>()
    for (const file of await files().list(SCRATCH_IMAGES)) {
      const match = /^scratch\/images\/([^/]+)\/session\.json$/.exec(file.path)
      if (match && v.is(imageIdSchema, match[1])) ids.add(match[1])
    }
    return [...ids]
  }

  function summarizeSession(session: ImageSession, images: ScratchImageSummary[]): ImageSessionSummary {
    const finished = images.filter((image) => image.status === 'complete')
    const { id, name, description, tags, createdAt, updatedAt, currentImageId } = session
    return {
      id, name, description, tags, createdAt, updatedAt, currentImageId,
      engine: session.config?.engine ?? null, folder: session.folder ?? null, concept: session.concept ?? '',
      imageCount: finished.length, latestImageId: finished.at(-1)?.id ?? null, running: images.some((image) => image.status === 'running'),
    }
  }

  /**
   * The finished images a list shows, newest first: those matching `query`, none newer than `asOf` (a snapshot a gallery
   * holds while it is scrolled away from its top, so images arriving meanwhile do not move what it shows); `newer`
   * counts the ones left out for it.
   */
  function listing(images: ListedImage[], options: { query?: string; asOf?: string | null; engines?: string[] }): { listed: ListedImage[]; newer: number } {
    const matching = onEngines(images, options.engines).filter((image) => image.status === 'complete' && matchesImageQuery(image, options.query ?? '')).sort(newestFirst)
    if (!options.asOf) return { listed: matching, newer: 0 }
    const newer = matching.findIndex((image) => image.id <= options.asOf!)
    return newer < 0 ? { listed: [], newer: matching.length } : { listed: matching.slice(newer), newer }
  }

  /** A page of the listing: after `cursor` (an image id), else from `offset`. */
  function page(images: ListedImage[], options: { cursor?: string | null; offset?: number; limit?: number; query?: string; asOf?: string | null; engines?: string[] }): ScratchImagePage {
    const limit = Math.min(policies.images.pageMax, Math.max(1, options.limit ?? policies.images.pageDefault))
    const { listed, newer } = listing(images, options)
    const start = options.cursor ? listed.findIndex((image) => image.id < options.cursor!) : Math.max(0, options.offset ?? 0)
    const slice = start < 0 ? [] : listed.slice(start, start + limit)
    const last = slice.at(-1)
    return { images: slice, nextCursor: last && listed.at(-1)?.id !== last.id ? last.id : null, total: listed.length, offset: Math.max(0, start), newer }
  }

  /**
   * Every image record of one session (or of all), each with its session's name. Whole documents are written at once,
   * so they are read without the store's queue (a gallery never waits behind an agent's writes); only an index that has
   * to be rebuilt goes through it.
   */
  async function imagesOf(sessionId: string | null): Promise<ListedImage[]> {
    const read = async (rebuild: boolean): Promise<ListedImage[] | null> => {
      const ids = sessionId ? [sessionId] : await sessionIds()
      const all: ListedImage[] = []
      for (const id of ids) {
        const session = sessionId ? await requireSession(id) : await getRaw(id).catch(() => null)
        if (!session) continue
        const index = rebuild ? await readIndex(id) : await documents.read(indexFile(id)).then((value) => value ? parseScratchImageIndex(value).images : null, () => null)
        if (!index) return null
        for (const image of index) all.push({ ...image, sessionName: session.name })
      }
      return all
    }
    return await read(false) ?? await files().serial(async () => (await read(true))!)
  }

  /** An image file, read without the queue: an image is written before its metadata lists it, and never changes after. */
  async function readImageFile(sessionId: string, imageId: string): Promise<Uint8Array | null> {
    const bytes = await files().readBytes(imageFile(sessionId, imageId), desktopBootstrap.storage.binaryReadBytes)
    if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
    return bytes
  }

  async function complete(sessionId: string, imageId: string, png: Uint8Array, recorded: RecordedParameters) {
    if (!isCompletePng(png)) throw new Error('ComfyUI returned an invalid PNG.')
    const session = await requireSession(sessionId)
    const meta = await readMetadata(sessionId, imageId)
    if (meta?.status !== 'running') throw new Error('This run is no longer active.')
    const size = pngSize(png)
    const finished: ScratchImageMetadata = {
      ...meta, status: 'complete', error: null, finishedAt: Date.now(),
      parameters: { ...meta.parameters, ...recorded },
      image: { file: 'image.png', type: 'image/png', ...size, bytes: png.byteLength, sha256: await sha256(png) },
    }
    validateAssetChange(validation.scratchImageMetadataSchema, finished, meta)
    await files().writeBytes(imageFile(sessionId, imageId), png, 'image/png', MAX_SCRATCH_IMAGE_BYTES)
    await writeMetadata(finished)
    await updateIndex(sessionId, (images) => images.map((image) => image.id === imageId ? summary(finished) : image))
    await save({ ...session, currentImageId: imageId, lastRunEnded: null, updatedAt: Date.now() })
    return finished
  }

  /**
   * Removes images from the gallery for good, in one go: each one's folder, its index entry and the running task's hold
   * on it (`withoutMissingImages`); the current image moves to the newest one left when it goes. An image still being
   * made is refused (`refused`: its run has to stop first); an id the session no longer has counts as deleted.
   */
  async function removeImages(sessionId: string, imageIds: readonly string[]): Promise<{ session: ImageSession; refused: string[] }> {
    // One read of the session and its index; the index is the gallery's record, metadata only covers a stale index.
    const session = await requireSession(sessionId)
    const index = await readIndex(sessionId)
    const statusOf = new Map(index.map((image) => [image.id, image.status]))
    const doomed = new Set<string>()
    const refused: string[] = []
    for (const imageId of new Set(imageIds)) {
      const status = statusOf.get(imageId) ?? (await readMetadata(sessionId, imageId).catch(() => null))?.status
      if (status === 'running') refused.push(imageId)
      else if (status) doomed.add(imageId)
    }
    if (!doomed.size) return { session, refused }
    for (const imageId of doomed) await files().remove(imageDir(sessionId, imageId), true)
    const remaining = index.filter((image) => !doomed.has(image.id))
    await writeIndex(sessionId, remaining)
    const stays = (id: string) => !doomed.has(id)
    const task = session.task ? withoutMissingImages(session.task, stays) : session.task
    const lastTask = session.lastTask ? withoutMissingImages(session.lastTask, stays) : session.lastTask
    const currentImageId = session.currentImageId && doomed.has(session.currentImageId)
      ? remaining.filter((image) => image.status === 'complete').at(-1)?.id ?? null
      : session.currentImageId
    if (currentImageId === session.currentImageId && task === session.task && lastTask === session.lastTask) return { session, refused }
    return { session: await save({ ...session, task, lastTask, currentImageId, updatedAt: Date.now() }), refused }
  }

  return {
    get: (id: string) => files().serial(() => getRaw(id)),
    list: () => files().serial(async (): Promise<ImageSessionSummary[]> => {
      const sessions: ImageSessionSummary[] = []
      for (const id of await sessionIds()) {
        const session = await getRaw(id).catch(() => null)
        if (session) sessions.push(summarizeSession(session, await readIndex(id)))
      }
      return sessions.sort((a, b) => b.updatedAt - a.updatedAt || a.name.localeCompare(b.name))
    }),
    /** A new session, at the root or in a folder; `engine` is its own engine choice (else it follows its folders and the workspace). */
    async create(input: ImageSessionCreate) {
      const workspace = files()
      const defaults = creation.imageSession
      return workspace.serial(async () => {
        const folder = input.folder ?? null
        if (folder) requireFolder(await readLibrary(), folder)
        const config = { ...(input.config ? validation.parseScopeConfig(input.config) : {}), ...(input.engine ? { engine: v.parse(validation.engineIdSchema, input.engine) } : {}) }
        const now = Date.now()
        const session = await save(validation.parseImageSession({
          schemaVersion: 1, kind: 'image-session', id: crypto.randomUUID(),
          name: v.parse(sessionNameSchema, input.name), description: input.description ?? '', tags: v.parse(imageTagsSchema, input.tags ?? []),
          createdAt: now, updatedAt: now, revision: 1, folder, concept: input.concept ?? '',
          ...(Object.keys(config).length ? { config } : {}),
          ...(input.rules ? { rules: parseSessionRules(input.rules) } : {}),
          settings: v.parse(imageSettingsSchema, structuredClone(input.settings ?? defaults.settings)),
          currentImageId: null, messages: [], memory: emptyMemory(),
        }))
        await writeIndex(session.id, [])
        return session
      })
    },
    /** Moves a session to any folder, or to the root (null). */
    moveSession: (sessionId: string, folder: string | null) => files().serial(async () => {
      const session = await requireSession(sessionId)
      if (folder) requireFolder(await readLibrary(), folder)
      return save({ ...session, folder, updatedAt: Date.now() })
    }),
    /**
     * Moves a session, or a folder with everything inside it, into any folder or to the root (dragged in the workspace tree).
     * Setups stay as they are. `refuse` names a session that must not move now (its agent or an image run is working on it);
     * then nothing moves.
     */
    move: (item: { kind: 'session' | 'folder'; id: string }, target: { folder: string | null }, refuse: (sessions: { id: string; name: string }[]) => string | null = () => null) => files().serial(async (): Promise<{ sessions: number; folders: number }> => {
      const library = await readLibrary()
      if (target.folder) requireFolder(library, target.folder)
      if (item.kind === 'session') {
        const session = await requireSession(item.id)
        const problem = (session.folder ?? null) !== target.folder ? refuse([{ id: session.id, name: session.name }]) : null
        if (problem) throw new Error(problem)
        await save({ ...session, folder: target.folder, updatedAt: Date.now() })
        return { sessions: 1, folders: 0 }
      }
      const folder = library.folders.find((entry) => entry.id === item.id)
      if (!folder) throw new Error('That folder no longer exists.')
      const problem = folderMoveProblem(library, folder.id, target.folder)
      if (problem) throw new Error(problem)
      if (folder.parent !== target.folder) {
        await writeLibrary({ ...library, folders: library.folders.map((entry) => entry.id === folder.id ? validation.parseImageFolder({ ...entry, parent: target.folder, updatedAt: Date.now() }) : entry) }, library)
      }
      const inside = new Set([folder, ...folderDescendants(library, folder.id)].map((entry) => entry.id))
      let sessions = 0
      for (const id of await sessionIds()) {
        const session = await getRaw(id).catch(() => null)
        if (session?.folder && inside.has(session.folder)) sessions += 1
      }
      return { sessions, folders: inside.size }
    }),
    /** The workspace's folders. */
    library: () => files().serial(() => readLibrary()),
    /** A folder, at the root or inside another folder. */
    createFolder: (input: { name: string; parent?: string | null; description?: string; config?: ScopeConfig; rules?: SessionRule[] }) => files().serial(async (): Promise<ImageFolder> => {
      const library = await readLibrary()
      const parent = input.parent ?? null
      if (parent) requireFolder(library, parent)
      const now = Date.now()
      const folder = validation.parseImageFolder({
        id: crypto.randomUUID(), name: input.name, description: (input.description ?? '').trim(), parent,
        config: validation.parseScopeConfig(input.config ?? {}), rules: parseSessionRules(input.rules ?? []), hiddenRules: [],
        createdAt: now, updatedAt: now,
      })
      await writeLibrary({ ...library, folders: [...library.folders, folder] }, library)
      return folder
    }),
    /** Renames, describes or moves a folder; it never moves into itself or a folder inside it. */
    updateFolder: (folderId: string, changes: { name?: string; description?: string; parent?: string | null }) => files().serial(async (): Promise<ImageFolder> => {
      const library = await readLibrary()
      const folder = library.folders.find((item) => item.id === folderId)
      if (!folder) throw new Error('That folder no longer exists.')
      const parent = changes.parent === undefined ? folder.parent : changes.parent
      if (parent !== folder.parent) {
        const problem = folderMoveProblem(library, folderId, parent)
        if (problem) throw new Error(problem)
      }
      const next = validation.parseImageFolder({
        ...folder, name: changes.name ?? folder.name, description: (changes.description ?? folder.description).trim(), parent, updatedAt: Date.now(),
      })
      await writeLibrary({ ...library, folders: library.folders.map((item) => item.id === folderId ? next : item) }, library)
      return next
    }),
    /**
     * Deletes a folder: its sessions and its direct subfolders move up to its parent (the root when it had none).
     * Nothing else is deleted.
     */
    removeFolder: (folderId: string) => files().serial(async () => {
      const library = await readLibrary()
      const folder = library.folders.find((item) => item.id === folderId)
      if (!folder) throw new Error('That folder no longer exists.')
      const now = Date.now()
      let movedSessions = 0
      for (const id of await sessionIds()) {
        const session = await getRaw(id).catch(() => null)
        if (!session || session.folder !== folderId) continue
        await save({ ...session, folder: folder.parent, updatedAt: now })
        movedSessions += 1
      }
      const movedFolders = library.folders.filter((item) => item.parent === folderId).length
      const folders = library.folders
        .filter((item) => item.id !== folderId)
        .map((item) => item.parent === folderId ? { ...item, parent: folder.parent, updatedAt: now } : item)
      await writeLibrary({ ...library, folders }, library)
      return { movedSessions, movedFolders }
    }),
    /** A scope's own setup: a folder's or a session's (an empty config clears a session's own setup). */
    setScopeConfig: (scope: ScopeKey, config: ScopeConfig) => files().serial(async (): Promise<void> => {
      const key = v.parse(validation.scopeKeySchema, scope)
      const parsed = validation.parseScopeConfig(config)
      const now = Date.now()
      if (key.kind === 'session') {
        const { config: _previous, ...session } = await requireSession(key.id)
        await save({ ...session, ...(Object.keys(parsed).length ? { config: parsed } : {}), updatedAt: now })
        return
      }
      const library = await readLibrary()
      const folder = library.folders.find((item) => item.id === key.id)
      if (!folder) throw new Error('That folder no longer exists.')
      await writeLibrary({ ...library, folders: library.folders.map((item) => item.id === key.id ? { ...item, config: parsed, updatedAt: now } : item) }, library)
    }),
    /**
     * A scope's own rules, and for a folder or a session the inherited rules it turns off (`hidden`). The rules replace the scope's own list.
     */
    setScopeRules: (scope: ScopeKey, rules: SessionRule[], hidden?: string[]) => files().serial(async (): Promise<void> => {
      const key = v.parse(validation.scopeKeySchema, scope)
      const parsedRules = parseSessionRules(rules)
      const parsedHidden = hidden === undefined ? undefined : v.parse(validation.ruleIdsSchema, hidden)
      const now = Date.now()
      if (key.kind === 'session') {
        const session = await requireSession(key.id)
        await save({ ...session, rules: parsedRules, ...(parsedHidden ? { hiddenRules: parsedHidden } : {}), updatedAt: now })
        return
      }
      const library = await readLibrary()
      const folder = library.folders.find((item) => item.id === key.id)
      if (!folder) throw new Error('That folder no longer exists.')
      await writeLibrary({ ...library, folders: library.folders.map((item) => item.id === key.id ? { ...item, rules: parsedRules, hiddenRules: parsedHidden ?? item.hiddenRules, updatedAt: now } : item) }, library)
    }),
    /** The levels a scope's setup and rules come from (its folders, outermost first), and the scope's own. */
    scopeLevels: (scope: ScopeKey): Promise<ScopeLevels> => files().serial(async (): Promise<ScopeLevels> => {
      const key = v.parse(validation.scopeKeySchema, scope)
      const library = await readLibrary()
      if (key.kind === 'folder') {
        const folder = library.folders.find((item) => item.id === key.id)
        if (!folder) throw new Error('That folder no longer exists.')
        return { label: folder.name, above: levelsAbove(library, folder.parent), own: { config: folder.config, rules: folder.rules, hidden: folder.hiddenRules } }
      }
      const session = await requireSession(key.id)
      return { label: session.name, above: levelsAbove(library, session.folder ?? null), own: { config: session.config ?? {}, rules: session.rules ?? [], hidden: session.hiddenRules ?? [] } }
    }),
    /** The session's update: name, description, concept, tags and settings (its setup is not). */
    update: (value: ImageSessionUpdate) => files().serial(async () => {
      const { sessionId, expectedRevision, ...changes } = parseImageSessionUpdate(value)
      const session = await requireSession(sessionId, expectedRevision)
      const next = { ...session, ...changes, revision: session.revision + 1, updatedAt: Date.now() }
      validateAssetChange(validation.imageSessionSchema, next, session)
      return save(next)
    }),
    /** Delete the session with every image in it. */
    remove: (id: string) => files().serial(async () => {
      await requireSession(id)
      await files().remove(sessionDir(id), true)
    }),

    /** Finished images, newest first: one session, or every session when `sessionId` is null (`page`). */
    images: async (sessionId: string | null, options: { cursor?: string | null; offset?: number; limit?: number; query?: string; asOf?: string | null; engines?: string[] } = {}) =>
      page(await imagesOf(sessionId), options),
    /** The ids of a whole listing (`listing`), newest first: a gallery's select-all. */
    imageIds: async (sessionId: string | null, options: { query?: string; asOf?: string | null; engines?: string[] } = {}) =>
      listing(await imagesOf(sessionId), options).listed.map((image) => image.id),
    /** Where an image sits in a listing (`listing`), with its neighbours; `index` null when the listing does not show it. */
    locate: async (sessionId: string | null, imageId: string, options: { query?: string; asOf?: string | null; engines?: string[] } = {}): Promise<ScratchImageLocation> => {
      const { listed, newer } = listing(await imagesOf(sessionId), options)
      const index = listed.findIndex((image) => image.id === imageId)
      return {
        index: index < 0 ? null : index, total: listed.length, newer,
        image: listed[index] ?? null, previous: index > 0 ? listed[index - 1] : null, next: index >= 0 ? listed[index + 1] ?? null : null,
      }
    },
    /** The engines a session's finished images were made on with how many each, most images first. */
    engines: async (sessionId: string): Promise<{ engine: string; count: number }[]> => {
      const counts = new Map<string, number>()
      for (const image of await imagesOf(sessionId)) {
        if (image.status === 'complete' && image.engine) counts.set(image.engine, (counts.get(image.engine) ?? 0) + 1)
      }
      return [...counts].map(([engine, count]) => ({ engine, count })).sort((a, b) => b.count - a.count || a.engine.localeCompare(b.engine))
    },
    /** Every image record of a session (running and finished), oldest first. */
    catalog: (sessionId: string) => files().serial(() => readIndex(sessionId)),
    metadata: (sessionId: string, imageId: string) => files().serial(() => readMetadata(sessionId, imageId)),
    readImage: (sessionId: string, imageId: string) => readImageFile(sessionId, imageId),
    /**
     * A gallery thumbnail of an image (image-runs/thumbnail.ts) at the smallest configured edge that covers `edge`, kept
     * in memory per workspace; the image itself when it cannot be scaled; null when there is no such image.
     */
    thumbnail: (sessionId: string, imageId: string, edge: number) => {
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const key = `${source.key}\n${source.incarnation ?? ''}\n${sessionId}/${imageId}@${size}`
      return thumbnailCache.get(key, cacheBytes, () => readImageFile(sessionId, imageId), (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },
    /**
     * Add a picture copied in from another place (a drag, "Add from imports": `copyInto` of src/server/pictures) as a finished
     * image of the session. `picture` is the stored block the copy keeps (its origin, lineage and the vision and judge records
     * it already has, so vision does not run again). It is an `upload`: no recipe to repeat. The session's current image does
     * not change.
     */
    addPicture: (sessionId: string, input: { png: Uint8Array; label: string; picture: StoredPicture }) => files().serial(async () => {
      const bytes = input.png
      if (!isCompletePng(bytes)) throw new Error('The picture is not a valid PNG image.')
      const header = pngSize(bytes)
      if (header.width < 1 || header.height < 1) throw new Error('The picture is not a valid PNG image.')
      const session = await requireSession(sessionId)
      const label = (input.label.replace(/\s+/g, ' ').trim() || 'Copied image').slice(0, policies.validation.labelChars).trim()
      const now = Date.now()
      const id = uuidv7(now)
      const meta: ScratchImageMetadata = {
        schemaVersion: 1, kind: 'scratch-image', id, session: { id: session.id, name: session.name }, status: 'complete', operation: 'upload',
        label, tags: [], workflow: '', prompt: '', parameters: {}, sourceImageId: null, replayOf: null, variationOf: null,
        origin: { by: 'upload', filename: label },
        image: { file: 'image.png', type: 'image/png', width: header.width, height: header.height, bytes: bytes.byteLength, sha256: await sha256(bytes) },
        error: null, createdAt: now, finishedAt: now, picture: input.picture,
      }
      validateAssetChange(validation.scratchImageMetadataSchema, meta, { session: { name: session.name } })
      await files().writeBytes(imageFile(sessionId, id), bytes, 'image/png', MAX_SCRATCH_IMAGE_BYTES)
      await writeMetadata(meta)
      await updateIndex(sessionId, (images) => [...images, summary(meta)])
      return { imageId: id, label }
    }),

    /** Record a run before it is submitted, so it is never lost or repeated. One run per session at a time. */
    beginImage: (meta: ScratchImageMetadata) => files().serial(async () => {
      const sessionId = meta.session.id
      const session = await requireSession(sessionId)
      validateAssetChange(validation.scratchImageMetadataSchema, meta, { session: { name: session.name } })
      if ((await readIndex(sessionId)).some((image) => image.status === 'running')) throw new Error('This session already has an image in progress.')
      if (meta.status !== 'running') throw new Error('A new image starts as running.')
      if (meta.sourceImageId && (await readMetadata(sessionId, meta.sourceImageId))?.status !== 'complete') throw new Error('Edits must start from a finished image.')
      await writeMetadata(meta)
      await updateIndex(sessionId, (images) => [...images, summary(meta)])
    }),
    /** Finish a run: write the image (validated), complete its record and make it the session's current image. */
    completeImage: (sessionId: string, imageId: string, png: Uint8Array, recorded: RecordedParameters) => files().serial(() => complete(sessionId, imageId, png, recorded)),
    /** `completeImage` for an image run: answers where the picture was saved (its store and path), for the vision step. */
    completeImageSaved: (sessionId: string, imageId: string, png: Uint8Array, recorded: RecordedParameters) => files().serial(async (): Promise<SavedImage> => {
      await complete(sessionId, imageId, png, recorded)
      return { store: source, path: imageFile(sessionId, imageId) }
    }),
    /**
     * A run that ended without an image leaves no image behind (the gallery shows only pictures), but the session
     * keeps why it ended (`lastRunEnded`), so the reason is still shown after a reload or restart.
     */
    failImage: (sessionId: string, imageId: string, status: 'error' | 'cancelled' = 'error', error: string | null = null) => files().serial(async () => {
      if ((await readMetadata(sessionId, imageId).catch(() => null))?.status === 'complete') return
      await dropImage(sessionId, imageId)
      const session = await getRaw(sessionId)
      if (session) await save({ ...session, lastRunEnded: { status, error: error?.slice(0, 2000) ?? null, at: Date.now() } })
    }),
    /** Runs left "running" by an application restart can never finish. */
    interruptRunning: (sessionId: string) => files().serial(async () => {
      if (!await getRaw(sessionId)) return
      for (const image of (await readIndex(sessionId)).filter((item) => item.status === 'running')) await dropImage(sessionId, image.id)
    }),
    /**
     * The user deletes images from the gallery (its Delete, a tile's ✕, the viewer), at once (`removeImages`): `refused`
     * names the ones still being made. Works while the agent or a run is busy: the running task lets go of them.
     */
    deleteImages: (sessionId: string, imageIds: readonly string[]) => files().serial(() => removeImages(sessionId, imageIds)),
    /** One image (`removeImages`); one still being made is refused with an error. */
    deleteImage: (sessionId: string, imageId: string) => files().serial(async () => {
      const { session, refused } = await removeImages(sessionId, [imageId])
      if (refused.length) throw new Error('Stop the run before deleting its image.')
      return session
    }),
    /** Make a finished image the one edits apply to. */
    select: (sessionId: string, imageId: string) => files().serial(async () => {
      const session = await requireSession(sessionId)
      if ((await readMetadata(sessionId, imageId))?.status !== 'complete') throw new Error('Only finished images can be selected.')
      return save({ ...session, currentImageId: imageId, updatedAt: Date.now() })
    }),
    /** Add tags to images, or replace their tags. */
    tagImages: (sessionId: string, imageIds: string[], tags: string[], mode: 'add' | 'replace') => files().serial(async () => {
      v.parse(imageTagsSchema, tags)
      const changed: ScratchImageMetadata[] = []
      for (const imageId of new Set(imageIds)) {
        const meta = await readMetadata(sessionId, imageId)
        if (meta?.status !== 'complete') throw new Error(`Image ${imageId} is not a finished image in this session.`)
        const next = { ...meta, tags: v.parse(imageTagsSchema, mode === 'add' ? [...new Set([...meta.tags, ...tags])] : tags) }
        await writeMetadata(next)
        changed.push(next)
      }
      const byId = new Map(changed.map((meta) => [meta.id, summary(meta)]))
      await updateIndex(sessionId, (images) => images.map((image) => byId.get(image.id) ?? image))
      return changed.length
    }),

    /** The image agent's session knowledge: `change` gets the current one (empty when there is none) and returns the next. */
    updateKnowledge: (sessionId: string, change: (current: SessionKnowledge) => SessionKnowledge) => files().serial(async () => {
      const session = await requireSession(sessionId)
      const knowledge = parseSessionKnowledge(change(structuredClone(session.knowledge ?? { entries: [], revision: 0, alignedAt: null, previous: null })))
      return save({ ...session, knowledge, updatedAt: Date.now() })
    }),
    /** The user's image rules (/rule add, /rules), highest priority first. */
    setRules: (sessionId: string, rules: SessionRule[]) => files().serial(async () => {
      const session = await requireSession(sessionId)
      return save({ ...session, rules: parseSessionRules(rules), updatedAt: Date.now() })
    }),
    /** The running loop or learn task, or null to clear it. */
    setTask: (sessionId: string, task: SessionTask | null) => files().serial(async () => {
      const session = await requireSession(sessionId)
      // a step that started before the user deleted its best image must not bring that image back into the task
      const finished = task ? new Set((await readIndex(sessionId)).filter((image) => image.status === 'complete').map((image) => image.id)) : null
      return save({ ...session, task: parseSessionTask(task && finished ? withoutMissingImages(task, (id) => finished.has(id)) : task), updatedAt: Date.now() })
    }),
    /**
     * A task that ended with its turn stops running and is kept as `lastTask`, so a later request can carry on where it
     * left off (null clears it).
     */
    finishTask: (sessionId: string, last: SessionTask | null) => files().serial(async () => {
      const session = await requireSession(sessionId)
      const finished = last ? new Set((await readIndex(sessionId)).filter((image) => image.status === 'complete').map((image) => image.id)) : null
      return save({ ...session, task: null, lastTask: parseSessionTask(last && finished ? withoutMissingImages(last, (id) => finished.has(id)) : last), updatedAt: Date.now() })
    }),
    /** Session-only overrides of the rendered agent (`/sysprompt`, `/tools`). */
    setOverrides: (sessionId: string, overrides: SessionOverrides) => files().serial(async () => {
      const session = await requireSession(sessionId)
      return save({ ...session, overrides: parseSessionOverrides(overrides), updatedAt: Date.now() })
    }),
    /** A verdict on the image (the rater's, or the user's feedback card), kept with the image and its latest score in the gallery index. */
    addJudgement: (sessionId: string, imageId: string, judgement: ImageJudgement) => files().serial(async () => {
      const meta = await readMetadata(sessionId, imageId)
      if (meta?.status !== 'complete') throw new Error('Only finished images of this session can be judged.')
      const next = { ...meta, judgements: [...(meta.judgements ?? []), parseImageJudgement(judgement)] }
      await writeMetadata(next)
      await updateIndex(sessionId, (images) => images.map((image) => image.id === imageId ? summary(next) : image))
      return next
    }),

    // Conversation (src/server/agents/turns.ts drives these).
    appendMessages: (id: string, messages: AgentMessage[]) => files().serial(async () => {
      v.parse(v.array(agentValidation.agentMessageSchema), messages)
      const session = await requireSession(id)
      return save({ ...appendMessages(session, messages, IMAGE_SESSION_MESSAGE_LIMIT, 'This conversation reached its storage limit. Start a new session.'), updatedAt: Date.now() })
    }),
    retryMessage: (id: string, messageId: string, replacement: AgentMessage) => files().serial(async () => {
      v.parse(agentValidation.agentMessageSchema, replacement)
      return save({ ...retryFailedMessage(await requireSession(id), messageId, replacement, IMAGE_SESSION_MESSAGE_LIMIT, 'This conversation reached its storage limit. Start a new session.'), updatedAt: Date.now() })
    }),
    finishMessage: (id: string, messageId: string, outcome: { status: 'done' | 'failed'; error: string | null; turn?: AgentTurnRecord }) =>
      files().serial(async () => {
        if (outcome.turn) v.parse(agentValidation.agentTurnRecordSchema, outcome.turn)
        return save(finishMessage(await requireSession(id), messageId, outcome, policies.agents.traceSavedChars))
      }),
    updateMessage: (id: string, messageId: string, patch: Parameters<typeof updateMessage>[2]) => files().serial(async () => save(updateMessage(await requireSession(id), messageId, patch))),
    failPendingMessages: (id: string, reason: string) => files().serial(async () => {
      const session = await getRaw(id)
      const failed = session ? failPendingMessages(session, reason) : null
      return failed ? save(failed) : session
    }),
    setMemory: (id: string, memory: ImageSession['memory']) => files().serial(async () => save(setMemory(await requireSession(id), v.parse(agentValidation.agentMemorySchema, memory)))),
    deleteMessage: (id: string, messageId: string) => files().serial(async () => save({ ...deleteFailedMessage(await requireSession(id), messageId), updatedAt: Date.now() })),
    /** Start fresh: clear the conversation and its summary, keeping the request that asked for it. Images stay. */
    clearConversation: (id: string, keepMessageId: string | null) => files().serial(async () => save({ ...clearConversation(await requireSession(id), keepMessageId), updatedAt: Date.now() })),
  }
}

/** Bind each operation to the captured workspace and one current, coherent settings snapshot. */
/** A scope as the store reads it (`scopeLevels`): its label, the levels above it and its own setup and rules. */
export type ScopeLevels = { label: string; above: ScopeLevel[]; own: { config: ScopeConfig; rules: SessionRule[]; hidden: string[] } }

/**
 * A running task without the attempts whose images are gone (deleted while it runs): a missing best gives way
 * to the last attempt (or none, which the next rated image then becomes), a missing last or awaited image is dropped.
 */
export function withoutMissingImages(task: SessionTask, exists: (imageId: string) => boolean): SessionTask {
  const present = (attempt: TaskAttempt | null | undefined) => attempt && exists(attempt.image) ? attempt : null
  // a LoRA search keeps every combination it tried; only its best image can go
  if (task.kind === 'loras') return { ...task, best: present(task.best) }
  const last = present(task.last)
  const best = present(task.best) ?? last
  const reset = (task.best ?? null) !== null && best?.image !== task.best?.image
  if (task.kind === 'loop') return { ...task, best, last, ...(reset ? { stale: 0 } : {}) }
  return { ...task, best, last, awaiting: task.awaiting && exists(task.awaiting) ? task.awaiting : null, ...(reset ? { stale: 0 } : {}) }
}

export function createImageSessionStore(source: FileStore | (() => FileStore), onChange: () => void = () => {}, configuration: () => Promise<WorkspaceConfiguration> = readWorkspaceConfiguration): ImageSessionStore {
  type Bound = ReturnType<typeof createBoundImageSessionStore>
  async function run<T>(operation: (store: Bound) => Promise<T>): Promise<T> {
    const workspace = typeof source === 'function' ? source() : source
    const snapshot = await configuration()
    return operation(createBoundImageSessionStore(workspace, onChange, snapshot))
  }
  return {
    async capture(policies?: AppPolicies) {
      const workspace = typeof source === 'function' ? source() : source
      const snapshot = structuredClone(await configuration())
      if (policies) snapshot.policies = structuredClone(policies)
      return createImageSessionStore(workspace, onChange, async () => snapshot)
    },
    get: (...args: Parameters<Bound['get']>) => run((store) => store.get(...args)),
    list: (...args: Parameters<Bound['list']>) => run((store) => store.list(...args)),
    create: (...args: Parameters<Bound['create']>) => run((store) => store.create(...args)),
    moveSession: (...args: Parameters<Bound['moveSession']>) => run((store) => store.moveSession(...args)),
    move: (...args: Parameters<Bound['move']>) => run((store) => store.move(...args)),
    library: (...args: Parameters<Bound['library']>) => run((store) => store.library(...args)),
    createFolder: (...args: Parameters<Bound['createFolder']>) => run((store) => store.createFolder(...args)),
    updateFolder: (...args: Parameters<Bound['updateFolder']>) => run((store) => store.updateFolder(...args)),
    removeFolder: (...args: Parameters<Bound['removeFolder']>) => run((store) => store.removeFolder(...args)),
    setScopeConfig: (...args: Parameters<Bound['setScopeConfig']>) => run((store) => store.setScopeConfig(...args)),
    setScopeRules: (...args: Parameters<Bound['setScopeRules']>) => run((store) => store.setScopeRules(...args)),
    scopeLevels: (...args: Parameters<Bound['scopeLevels']>) => run((store) => store.scopeLevels(...args)),
    update: (...args: Parameters<Bound['update']>) => run((store) => store.update(...args)),
    remove: (...args: Parameters<Bound['remove']>) => run((store) => store.remove(...args)),
    images: (...args: Parameters<Bound['images']>) => run((store) => store.images(...args)),
    imageIds: (...args: Parameters<Bound['imageIds']>) => run((store) => store.imageIds(...args)),
    engines: (...args: Parameters<Bound['engines']>) => run((store) => store.engines(...args)),
    catalog: (...args: Parameters<Bound['catalog']>) => run((store) => store.catalog(...args)),
    metadata: (...args: Parameters<Bound['metadata']>) => run((store) => store.metadata(...args)),
    readImage: (...args: Parameters<Bound['readImage']>) => run((store) => store.readImage(...args)),
    locate: (...args: Parameters<Bound['locate']>) => run((store) => store.locate(...args)),
    thumbnail: (...args: Parameters<Bound['thumbnail']>) => run((store) => store.thumbnail(...args)),
    addPicture: (...args: Parameters<Bound['addPicture']>) => run((store) => store.addPicture(...args)),
    beginImage: (...args: Parameters<Bound['beginImage']>) => run((store) => store.beginImage(...args)),
    completeImage: (...args: Parameters<Bound['completeImage']>) => run((store) => store.completeImage(...args)),
    completeImageSaved: (...args: Parameters<Bound['completeImageSaved']>) => run((store) => store.completeImageSaved(...args)),
    failImage: (...args: Parameters<Bound['failImage']>) => run((store) => store.failImage(...args)),
    interruptRunning: (...args: Parameters<Bound['interruptRunning']>) => run((store) => store.interruptRunning(...args)),
    deleteImages: (...args: Parameters<Bound['deleteImages']>) => run((store) => store.deleteImages(...args)),
    deleteImage: (...args: Parameters<Bound['deleteImage']>) => run((store) => store.deleteImage(...args)),
    select: (...args: Parameters<Bound['select']>) => run((store) => store.select(...args)),
    tagImages: (...args: Parameters<Bound['tagImages']>) => run((store) => store.tagImages(...args)),
    updateKnowledge: (...args: Parameters<Bound['updateKnowledge']>) => run((store) => store.updateKnowledge(...args)),
    setRules: (...args: Parameters<Bound['setRules']>) => run((store) => store.setRules(...args)),
    setTask: (...args: Parameters<Bound['setTask']>) => run((store) => store.setTask(...args)),
    finishTask: (...args: Parameters<Bound['finishTask']>) => run((store) => store.finishTask(...args)),
    setOverrides: (...args: Parameters<Bound['setOverrides']>) => run((store) => store.setOverrides(...args)),
    addJudgement: (...args: Parameters<Bound['addJudgement']>) => run((store) => store.addJudgement(...args)),
    appendMessages: (...args: Parameters<Bound['appendMessages']>) => run((store) => store.appendMessages(...args)),
    retryMessage: (...args: Parameters<Bound['retryMessage']>) => run((store) => store.retryMessage(...args)),
    finishMessage: (...args: Parameters<Bound['finishMessage']>) => run((store) => store.finishMessage(...args)),
    updateMessage: (...args: Parameters<Bound['updateMessage']>) => run((store) => store.updateMessage(...args)),
    failPendingMessages: (...args: Parameters<Bound['failPendingMessages']>) => run((store) => store.failPendingMessages(...args)),
    setMemory: (...args: Parameters<Bound['setMemory']>) => run((store) => store.setMemory(...args)),
    deleteMessage: (...args: Parameters<Bound['deleteMessage']>) => run((store) => store.deleteMessage(...args)),
    clearConversation: (...args: Parameters<Bound['clearConversation']>) => run((store) => store.clearConversation(...args)),
  }
}

export type ImageSessionStore = ReturnType<typeof createBoundImageSessionStore> & { capture(policies?: AppPolicies): Promise<ImageSessionStore> }

/** Image sessions of whichever workspace is open (see server/workspaces/session.ts). */
export const imageSessionStore = createImageSessionStore(activeFileStore)
