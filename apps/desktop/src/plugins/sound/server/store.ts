import { uuidv7 } from '~/lib/ids'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { AppPolicies } from '~/lib/policies/schema'
import { processSingleton } from '~/server/process-singleton'
import { cleanStorePath, createFiles, type FileStore, type StoredFile } from '~/server/storage/file-store'
import {
  SOUND_LIBRARY_FILE, SOUND_ROOT, SOUND_SESSIONS_ROOT, SOUND_VOICES_FILE, SOUND_VOICES_ROOT,
  soundClipAudioFile, soundClipDir, soundClipMetaFile, soundSessionDir, soundSessionFile, soundSessionIndexFile,
  soundVoiceDir, soundVoiceSampleFile,
} from '../contracts/storage'
import type {
  SoundAcousticMetrics, SoundClip, SoundClipRecipe, SoundClipSummary, SoundExportFormat, SoundFolder,
  SoundLibrary, SoundScopeConfig, SoundSession, SoundSessionSummary, SoundTasteEntry, SoundVoice,
} from '../contracts/types'
import { wouldCycleFolder } from '../domain/scopes'

/**
 * FileStore-backed persistence for the Sound plugin (all under `sound/` in the workspace's videos area).
 * Uses dedicated process-wide queues keyed per resource so we never nest `FileStore.serial()`.
 */

const DOC_BYTES = desktopBootstrap.storage.documentReadBytes
const MAX_AUDIO_BYTES = 512 * 1024 * 1024
const TASTE_CAP = 40
const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/

export const newSoundId = () => uuidv7()
export const isSoundId = (value: string) => ID_RE.test(value)
export function assertSoundId(value: string, what = 'id'): string {
  if (!ID_RE.test(value)) throw new Error(`Invalid ${what}.`)
  return value
}

const queues = processSingleton('sound.store.queues', () => new Map<string, Promise<unknown>>())

function queue<T>(key: string, fn: () => Promise<T>): Promise<T> {
  const prev = queues.get(key) ?? Promise.resolve()
  const next = prev.catch(() => {}).then(fn)
  queues.set(key, next)
  void next.finally(() => { if (queues.get(key) === next) queues.delete(key) }).catch(() => {})
  return next
}

export function defaultSoundLibrary(): SoundLibrary {
  return { version: 1, defaults: {}, rules: [], folders: [] }
}

export function summarizeClip(clip: SoundClip): SoundClipSummary {
  return {
    id: clip.id,
    sessionId: clip.sessionId,
    label: clip.label,
    operation: clip.operation,
    engine: clip.engine,
    variant: clip.variant,
    text: clip.text,
    speakerLabel: clip.speakerLabel,
    language: clip.language,
    seconds: clip.seconds,
    lufs: clip.lufs,
    peakDbfs: clip.peakDbfs,
    clippedSamples: clip.clippedSamples,
    peaks: clip.peaks,
    seed: clip.seed,
    tags: clip.tags,
    kept: clip.kept,
    exportFormat: clip.exportFormat ?? null,
    createdAt: clip.createdAt,
  }
}

export function summarizeSession(session: SoundSession, fallbackEngine = 'qwen3-tts', fallbackVariant = '1.7b'): SoundSessionSummary {
  return {
    id: session.id,
    name: session.name,
    concept: session.concept,
    description: session.description,
    tags: session.tags,
    folder: session.folder,
    engine: session.setup.engine ?? fallbackEngine,
    variant: session.setup.variant ?? fallbackVariant,
    clipCount: session.clipCount,
    keptCount: session.keptCount,
    currentClipId: session.currentClipId,
    updatedAt: session.updatedAt,
    createdAt: session.createdAt,
  }
}

function tasteFromClip(clip: Pick<SoundClip, 'label' | 'operation' | 'engine' | 'variant' | 'speakerLabel' | 'text' | 'recipe'>): SoundTasteEntry {
  const flat = clip.text.replace(/\s+/g, ' ').trim()
  return {
    at: Date.now(),
    label: clip.label,
    operation: clip.operation,
    engine: clip.engine,
    variant: clip.variant,
    speakerLabel: clip.speakerLabel,
    instruct: clip.recipe.instruct?.trim() || undefined,
    textExcerpt: flat.length > 100 ? `${flat.slice(0, 97)}…` : flat,
  }
}

function normalizeLibrary(raw: unknown): SoundLibrary {
  if (!raw || typeof raw !== 'object') return defaultSoundLibrary()
  const obj = raw as Partial<SoundLibrary>
  return {
    version: 1,
    defaults: obj.defaults && typeof obj.defaults === 'object' ? obj.defaults : {},
    rules: Array.isArray(obj.rules) ? obj.rules.filter((r): r is string => typeof r === 'string') : [],
    folders: Array.isArray(obj.folders) ? obj.folders.filter((f): f is SoundFolder => Boolean(f && typeof f === 'object' && typeof f.id === 'string')) : [],
  }
}

function normalizeSession(raw: unknown): SoundSession | null {
  if (!raw || typeof raw !== 'object') return null
  const obj = raw as Partial<SoundSession>
  if (typeof obj.id !== 'string' || typeof obj.name !== 'string') return null
  return {
    id: obj.id,
    name: obj.name,
    concept: typeof obj.concept === 'string' ? obj.concept : '',
    description: typeof obj.description === 'string' ? obj.description : '',
    tags: Array.isArray(obj.tags) ? obj.tags.filter((t): t is string => typeof t === 'string') : [],
    folder: typeof obj.folder === 'string' ? obj.folder : null,
    setup: obj.setup && typeof obj.setup === 'object' ? obj.setup : {},
    rules: Array.isArray(obj.rules) ? obj.rules.filter((r): r is string => typeof r === 'string') : [],
    hiddenRules: Array.isArray(obj.hiddenRules) ? obj.hiddenRules.filter((r): r is string => typeof r === 'string') : [],
    currentClipId: typeof obj.currentClipId === 'string' ? obj.currentClipId : null,
    clipCount: typeof obj.clipCount === 'number' ? obj.clipCount : 0,
    keptCount: typeof obj.keptCount === 'number' ? obj.keptCount : 0,
    taste: obj.taste && typeof obj.taste === 'object'
      ? {
          kept: Array.isArray(obj.taste.kept) ? obj.taste.kept : [],
          yeeted: Array.isArray(obj.taste.yeeted) ? obj.taste.yeeted : [],
        }
      : { kept: [], yeeted: [] },
    lastRunEnded: obj.lastRunEnded ?? null,
    createdAt: typeof obj.createdAt === 'number' ? obj.createdAt : Date.now(),
    updatedAt: typeof obj.updatedAt === 'number' ? obj.updatedAt : Date.now(),
  }
}

export type SoundStoreLimits = {
  sessionsMax: number
  clipsMax: number
  voicesMax: number
  uploadMaxBytes: number
}

export function soundLimitsFromPolicies(policies?: AppPolicies | null): SoundStoreLimits {
  return {
    sessionsMax: policies?.sound?.sessionsMax ?? 300,
    clipsMax: policies?.sound?.clipsMax ?? 500,
    voicesMax: policies?.sound?.voicesMax ?? 200,
    uploadMaxBytes: policies?.sound?.uploadMaxBytes ?? 50_000_000,
  }
}

export type SoundStore = ReturnType<typeof createSoundStore>

export function createSoundStore(source: FileStore, limits: SoundStoreLimits = soundLimitsFromPolicies()) {
  const files = createFiles(source)
  const libKey = `${source.key}:sound:library`
  const voicesKey = `${source.key}:sound:voices`
  const sessionKey = (id: string) => `${source.key}:sound:session:${id}`

  async function readLibraryRaw(): Promise<SoundLibrary> {
    const value = await files.readJson(SOUND_LIBRARY_FILE, DOC_BYTES)
    return normalizeLibrary(value)
  }

  async function writeLibraryRaw(library: SoundLibrary): Promise<SoundLibrary> {
    await files.writeJson(SOUND_LIBRARY_FILE, library, DOC_BYTES)
    return library
  }

  async function readSessionRaw(sessionId: string): Promise<SoundSession | null> {
    assertSoundId(sessionId, 'session')
    const raw = await files.readJson(soundSessionFile(sessionId), DOC_BYTES)
    return normalizeSession(raw)
  }

  async function writeSessionRaw(session: SoundSession): Promise<SoundSession> {
    await files.writeJson(soundSessionFile(session.id), session, DOC_BYTES)
    return session
  }

  async function rebuildClipIndex(sessionId: string): Promise<SoundClipSummary[]> {
    const listed = await files.list(`${soundSessionDir(sessionId)}/clips`)
    const metaPaths = listed.filter((item) => /\/metadata\.json$/.test(item.path))
    const summaries: SoundClipSummary[] = []
    for (const item of metaPaths) {
      try {
        const raw = await files.readJson(item.path, DOC_BYTES) as SoundClip | null
        if (raw && typeof raw.id === 'string') summaries.push(summarizeClip(raw))
      } catch {
        // skip unreadable clip metadata
      }
    }
    summaries.sort((a, b) => b.createdAt - a.createdAt)
    await files.writeJson(soundSessionIndexFile(sessionId), summaries, DOC_BYTES)
    return summaries
  }

  async function readClipIndexRaw(sessionId: string): Promise<SoundClipSummary[]> {
    const raw = await files.readJson(soundSessionIndexFile(sessionId), DOC_BYTES)
    if (Array.isArray(raw)) return raw as SoundClipSummary[]
    return await rebuildClipIndex(sessionId)
  }

  async function readVoicesRaw(): Promise<SoundVoice[]> {
    const raw = await files.readJson(SOUND_VOICES_FILE, DOC_BYTES)
    if (!Array.isArray(raw)) return []
    return (raw as SoundVoice[]).filter((item) => item && typeof item.id === 'string').sort((a, b) => b.updatedAt - a.updatedAt)
  }

  return {
    key: source.key,
    source,
    limits,

    // --- Library & Folders ----------------------------------------------------------------------

    getLibrary: () => queue(libKey, readLibraryRaw),

    updateLibrary: (fn: (current: SoundLibrary) => SoundLibrary) => queue(libKey, async () => {
      const current = await readLibraryRaw()
      const next = fn(current)
      return await writeLibraryRaw(next)
    }),

    createFolder: (input: { name: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[] }) =>
      queue(libKey, async () => {
        const name = input.name.trim().slice(0, 120)
        if (!name) throw new Error('Folder name cannot be empty.')
        const library = await readLibraryRaw()
        const parent = input.parent ?? null
        if (parent && !library.folders.some((f) => f.id === parent)) throw new Error('Parent folder not found.')
        const now = Date.now()
        const folder: SoundFolder = {
          id: newSoundId(),
          name,
          description: (input.description ?? '').trim().slice(0, 600),
          parent,
          setup: input.setup ?? {},
          rules: (input.rules ?? []).map((r) => r.trim()).filter(Boolean),
          hiddenRules: [],
          createdAt: now,
          updatedAt: now,
        }
        library.folders.push(folder)
        await writeLibraryRaw(library)
        return folder
      }),

    updateFolder: (
      folderId: string,
      patch: { name?: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] },
    ) => queue(libKey, async () => {
      assertSoundId(folderId, 'folder')
      const library = await readLibraryRaw()
      const idx = library.folders.findIndex((f) => f.id === folderId)
      if (idx < 0) throw new Error('Folder not found.')
      const existing = library.folders[idx]!
      const nextParent = patch.parent === undefined ? existing.parent : patch.parent
      if (nextParent && !library.folders.some((f) => f.id === nextParent)) throw new Error('Target parent folder not found.')
      if (wouldCycleFolder(library, folderId, nextParent)) throw new Error('Cannot move a folder inside itself.')
      const nextName = patch.name !== undefined ? patch.name.trim().slice(0, 120) : existing.name
      if (!nextName) throw new Error('Folder name cannot be empty.')
      const updated: SoundFolder = {
        ...existing,
        name: nextName,
        description: patch.description !== undefined ? patch.description.trim().slice(0, 600) : existing.description,
        parent: nextParent,
        setup: patch.setup !== undefined ? patch.setup : existing.setup,
        rules: patch.rules !== undefined ? patch.rules.map((r) => r.trim()).filter(Boolean) : existing.rules,
        hiddenRules: patch.hiddenRules !== undefined ? patch.hiddenRules.map((r) => r.trim()).filter(Boolean) : existing.hiddenRules,
        updatedAt: Date.now(),
      }
      library.folders[idx] = updated
      await writeLibraryRaw(library)
      return updated
    }),

    deleteFolder: (folderId: string) => queue(libKey, async () => {
      assertSoundId(folderId, 'folder')
      const library = await readLibraryRaw()
      const target = library.folders.find((f) => f.id === folderId)
      if (!target) throw new Error('Folder not found.')
      const reparentTo = target.parent
      const now = Date.now()
      library.folders = library.folders
        .filter((f) => f.id !== folderId)
        .map((f) => f.parent === folderId ? { ...f, parent: reparentTo, updatedAt: now } : f)
      await writeLibraryRaw(library)
      // Move any sessions directly in this folder up to reparentTo
      const entries = (await files.list(SOUND_SESSIONS_ROOT)).filter((file) => /^sound\/sessions\/[^/]+\/session\.json$/.test(file.path))
      for (const entry of entries) {
        const session = normalizeSession(await files.readJson(entry.path, DOC_BYTES))
        if (session && session.folder === folderId) {
          await queue(sessionKey(session.id), async () => {
            const fresh = await readSessionRaw(session.id)
            if (fresh && fresh.folder === folderId) {
              await writeSessionRaw({ ...fresh, folder: reparentTo, updatedAt: now })
            }
          })
        }
      }
      return { deleted: folderId, movedTo: reparentTo }
    }),

    // --- Sessions -------------------------------------------------------------------------------

    async listSessions(): Promise<SoundSession[]> {
      const listed = (await files.list(SOUND_SESSIONS_ROOT)).filter((file) => /^sound\/sessions\/[^/]+\/session\.json$/.test(file.path))
      const sessions = await Promise.all(listed.map(async (entry) => {
        try {
          return normalizeSession(await files.readJson(entry.path, DOC_BYTES))
        } catch {
          return null
        }
      }))
      return sessions
        .filter((s): s is SoundSession => Boolean(s))
        .sort((a, b) => b.updatedAt - a.updatedAt)
    },

    getSession: async (sessionId: string): Promise<SoundSession> => {
      const session = await readSessionRaw(sessionId)
      if (!session) throw new Error('Sound session not found.')
      return session
    },

    createSession: async (input: {
      name: string
      concept?: string
      description?: string
      tags?: string[]
      folder?: string | null
      setup?: SoundScopeConfig
      rules?: string[]
    }): Promise<SoundSession> => {
      const existing = await files.list(SOUND_SESSIONS_ROOT)
      const count = existing.filter((f) => /^sound\/sessions\/[^/]+\/session\.json$/.test(f.path)).length
      if (count >= limits.sessionsMax) throw new Error(`Reached the limit of ${limits.sessionsMax} Sound sessions in this workspace.`)
      const name = input.name.trim().slice(0, 120)
      if (!name) throw new Error('Give the session a name.')
      const folder = input.folder ?? null
      if (folder) {
        const library = await readLibraryRaw()
        if (!library.folders.some((f) => f.id === folder)) throw new Error('Selected folder does not exist.')
      }
      const now = Date.now()
      const session: SoundSession = {
        id: newSoundId(),
        name,
        concept: (input.concept ?? '').trim().slice(0, 1000),
        description: (input.description ?? '').trim().slice(0, 1000),
        tags: [...new Set((input.tags ?? []).map((t) => t.trim()).filter(Boolean))].slice(0, 24),
        folder,
        setup: input.setup ?? {},
        rules: (input.rules ?? []).map((r) => r.trim()).filter(Boolean),
        hiddenRules: [],
        currentClipId: null,
        clipCount: 0,
        keptCount: 0,
        taste: { kept: [], yeeted: [] },
        lastRunEnded: null,
        createdAt: now,
        updatedAt: now,
      }
      await writeSessionRaw(session)
      await files.writeJson(soundSessionIndexFile(session.id), [], DOC_BYTES)
      return session
    },

    updateSession: (sessionId: string, fn: (current: SoundSession) => SoundSession) => queue(sessionKey(sessionId), async () => {
      const current = await readSessionRaw(sessionId)
      if (!current) throw new Error('Sound session not found.')
      const next = fn(current)
      return await writeSessionRaw({ ...next, id: current.id, updatedAt: Date.now() })
    }),

    deleteSession: (sessionId: string) => queue(sessionKey(sessionId), async () => {
      assertSoundId(sessionId, 'session')
      await files.remove(soundSessionDir(sessionId), true)
      return { deleted: sessionId }
    }),

    // --- Clips ----------------------------------------------------------------------------------

    listClips: async (sessionId: string): Promise<SoundClipSummary[]> => {
      assertSoundId(sessionId, 'session')
      return await readClipIndexRaw(sessionId)
    },

    getClip: async (sessionId: string, clipId: string): Promise<SoundClip> => {
      assertSoundId(sessionId, 'session')
      assertSoundId(clipId, 'clip')
      const raw = await files.readJson(soundClipMetaFile(sessionId, clipId), DOC_BYTES) as SoundClip | null
      if (!raw || typeof raw.id !== 'string') throw new Error('Clip not found.')
      return raw
    },

    addClip: (
      sessionId: string,
      input: {
        id?: string
        label: string
        operation: SoundClip['operation']
        engine: string
        variant: string
        text: string
        speakerLabel: string
        language: string
        seed: number | null
        tags?: string[]
        notes?: string
        recipe: SoundClipRecipe
        metrics: SoundAcousticMetrics
        cues?: SoundClip['cues']
        parentClipId?: string | null
        wavBytes: Uint8Array
        exportFile?: { format: SoundExportFormat; bytes: Uint8Array } | null
        selectAsCurrent?: boolean
      },
    ) => queue(sessionKey(sessionId), async () => {
      const session = await readSessionRaw(sessionId)
      if (!session) throw new Error('Sound session not found.')
      const index = await readClipIndexRaw(sessionId)
      if (index.length >= limits.clipsMax) throw new Error(`This session has reached the limit of ${limits.clipsMax} clips. Delete old takes first.`)

      const clipId = input.id ? assertSoundId(input.id, 'clip') : newSoundId()
      const now = Date.now()
      const clip: SoundClip = {
        id: clipId,
        sessionId,
        label: input.label.trim().slice(0, 140) || 'Clip',
        operation: input.operation,
        engine: input.engine,
        variant: input.variant,
        text: input.text,
        speakerLabel: input.speakerLabel,
        language: input.language,
        seconds: input.metrics.seconds,
        lufs: input.metrics.lufs,
        peakDbfs: input.metrics.peakDbfs,
        clippedSamples: input.metrics.clippedSamples,
        peaks: input.metrics.peaks,
        seed: input.seed,
        tags: [...new Set((input.tags ?? []).map((t) => t.trim()).filter(Boolean))].slice(0, 24),
        kept: false,
        keptAt: null,
        exportFormat: input.exportFile?.format ?? null,
        createdAt: now,
        recipe: input.recipe,
        metrics: input.metrics,
        cues: input.cues,
        notes: input.notes,
        parentClipId: input.parentClipId ?? null,
      }

      await files.writeBytes(soundClipAudioFile(sessionId, clipId, 'wav'), input.wavBytes, 'audio/wav', MAX_AUDIO_BYTES)
      if (input.exportFile && input.exportFile.format !== 'wav') {
        await files.writeBytes(
          soundClipAudioFile(sessionId, clipId, input.exportFile.format),
          input.exportFile.bytes,
          audioMimeForFormat(input.exportFile.format),
          MAX_AUDIO_BYTES,
        )
      }
      await files.writeJson(soundClipMetaFile(sessionId, clipId), clip, DOC_BYTES)

      const nextIndex = [summarizeClip(clip), ...index.filter((item) => item.id !== clipId)]
      await files.writeJson(soundSessionIndexFile(sessionId), nextIndex, DOC_BYTES)

      const nextSession: SoundSession = {
        ...session,
        currentClipId: input.selectAsCurrent === false ? session.currentClipId : clipId,
        clipCount: nextIndex.length,
        keptCount: nextIndex.filter((c) => c.kept).length,
        lastRunEnded: null,
        updatedAt: now,
      }
      await writeSessionRaw(nextSession)
      return { clip, session: nextSession }
    }),

    updateClip: (
      sessionId: string,
      clipId: string,
      patch: { label?: string; tags?: string[]; notes?: string; kept?: boolean },
    ) => queue(sessionKey(sessionId), async () => {
      assertSoundId(sessionId, 'session')
      assertSoundId(clipId, 'clip')
      const session = await readSessionRaw(sessionId)
      if (!session) throw new Error('Sound session not found.')
      const existing = await files.readJson(soundClipMetaFile(sessionId, clipId), DOC_BYTES) as SoundClip | null
      if (!existing) throw new Error('Clip not found.')
      const now = Date.now()
      const updated: SoundClip = {
        ...existing,
        label: patch.label !== undefined ? (patch.label.trim().slice(0, 140) || existing.label) : existing.label,
        tags: patch.tags !== undefined ? [...new Set(patch.tags.map((t) => t.trim()).filter(Boolean))].slice(0, 24) : existing.tags,
        notes: patch.notes !== undefined ? patch.notes.slice(0, 2000) : existing.notes,
        kept: patch.kept !== undefined ? patch.kept : existing.kept,
        keptAt: patch.kept !== undefined ? (patch.kept ? now : null) : existing.keptAt,
      }
      await files.writeJson(soundClipMetaFile(sessionId, clipId), updated, DOC_BYTES)
      const index = await readClipIndexRaw(sessionId)
      const nextIndex = index.map((item) => item.id === clipId ? summarizeClip(updated) : item)
      await files.writeJson(soundSessionIndexFile(sessionId), nextIndex, DOC_BYTES)
      const nextTaste = patch.kept && !existing.kept
        ? { ...session.taste, kept: [tasteFromClip(updated), ...session.taste.kept].slice(0, TASTE_CAP) }
        : session.taste
      await writeSessionRaw({
        ...session,
        keptCount: nextIndex.filter((c) => c.kept).length,
        taste: nextTaste,
        updatedAt: now,
      })
      return updated
    }),

    reviewClips: (
      sessionId: string,
      input: { keep?: string[]; unkeep?: string[]; yeet?: string[] },
    ) => queue(sessionKey(sessionId), async () => {
      const session = await readSessionRaw(sessionId)
      if (!session) throw new Error('Sound session not found.')
      const keepSet = new Set((input.keep ?? []).filter(isSoundId))
      const unkeepSet = new Set((input.unkeep ?? []).filter(isSoundId))
      const yeetSet = new Set((input.yeet ?? []).filter(isSoundId))
      const now = Date.now()
      let index = await readClipIndexRaw(sessionId)
      const addedKept: SoundTasteEntry[] = []
      const addedYeeted: SoundTasteEntry[] = []

      for (const clipId of keepSet) {
        if (yeetSet.has(clipId)) continue
        const clip = await files.readJson(soundClipMetaFile(sessionId, clipId), DOC_BYTES) as SoundClip | null
        if (!clip || clip.kept) continue
        const next: SoundClip = { ...clip, kept: true, keptAt: now }
        await files.writeJson(soundClipMetaFile(sessionId, clipId), next, DOC_BYTES)
        index = index.map((item) => item.id === clipId ? summarizeClip(next) : item)
        addedKept.push(tasteFromClip(next))
      }

      for (const clipId of unkeepSet) {
        if (yeetSet.has(clipId) || keepSet.has(clipId)) continue
        const clip = await files.readJson(soundClipMetaFile(sessionId, clipId), DOC_BYTES) as SoundClip | null
        if (!clip || !clip.kept) continue
        const next: SoundClip = { ...clip, kept: false, keptAt: null }
        await files.writeJson(soundClipMetaFile(sessionId, clipId), next, DOC_BYTES)
        index = index.map((item) => item.id === clipId ? summarizeClip(next) : item)
      }

      for (const clipId of yeetSet) {
        const clip = await files.readJson(soundClipMetaFile(sessionId, clipId), DOC_BYTES) as SoundClip | null
        if (clip) addedYeeted.push(tasteFromClip(clip))
        await files.remove(soundClipDir(sessionId, clipId), true)
      }
      index = index.filter((item) => !yeetSet.has(item.id))
      await files.writeJson(soundSessionIndexFile(sessionId), index, DOC_BYTES)

      const currentClipId = session.currentClipId && index.some((c) => c.id === session.currentClipId)
        ? session.currentClipId
        : (index[0]?.id ?? null)

      const nextSession: SoundSession = {
        ...session,
        currentClipId,
        clipCount: index.length,
        keptCount: index.filter((c) => c.kept).length,
        taste: {
          kept: [...addedKept, ...session.taste.kept].slice(0, TASTE_CAP),
          yeeted: [...addedYeeted, ...session.taste.yeeted].slice(0, TASTE_CAP),
        },
        updatedAt: now,
      }
      await writeSessionRaw(nextSession)
      return { session: nextSession, clips: index, kept: addedKept.length, yeeted: addedYeeted.length }
    }),

    deleteClips: (sessionId: string, clipIds: string[]) => queue(sessionKey(sessionId), async () => {
      const session = await readSessionRaw(sessionId)
      if (!session) throw new Error('Sound session not found.')
      const ids = new Set(clipIds.filter(isSoundId))
      for (const clipId of ids) {
        await files.remove(soundClipDir(sessionId, clipId), true)
      }
      const index = (await readClipIndexRaw(sessionId)).filter((item) => !ids.has(item.id))
      await files.writeJson(soundSessionIndexFile(sessionId), index, DOC_BYTES)
      const currentClipId = session.currentClipId && index.some((c) => c.id === session.currentClipId)
        ? session.currentClipId
        : (index[0]?.id ?? null)
      const nextSession = await writeSessionRaw({
        ...session,
        currentClipId,
        clipCount: index.length,
        keptCount: index.filter((c) => c.kept).length,
        updatedAt: Date.now(),
      })
      return { session: nextSession, deleted: [...ids] }
    }),

    readClipAudio: async (sessionId: string, clipId: string, ext = 'wav'): Promise<Uint8Array> => {
      assertSoundId(sessionId, 'session')
      assertSoundId(clipId, 'clip')
      const bytes = await files.readBytes(soundClipAudioFile(sessionId, clipId, ext), MAX_AUDIO_BYTES)
      if (!bytes) throw new Error(`Clip audio (${ext}) not found.`)
      return bytes
    },

    // --- Workspace Voice Bank -------------------------------------------------------------------

    listVoices: () => queue(voicesKey, readVoicesRaw),

    getVoice: async (voiceId: string): Promise<SoundVoice> => {
      assertSoundId(voiceId, 'voice')
      const voices = await queue(voicesKey, readVoicesRaw)
      const voice = voices.find((v) => v.id === voiceId)
      if (!voice) throw new Error('Voice not found in Workspace Voice Bank.')
      return voice
    },

    saveVoice: (input: {
      id?: string
      name: string
      description?: string
      origin: SoundVoice['origin']
      engine: string
      refText: string
      designInstruct?: string
      language: string
      tags?: string[]
      notes?: string
      metrics: SoundAcousticMetrics
      sourceSessionId?: string | null
      sourceClipId?: string | null
      wavBytes: Uint8Array
    }) => queue(voicesKey, async () => {
      const voices = await readVoicesRaw()
      if (voices.length >= limits.voicesMax) throw new Error(`Voice Bank reached the limit of ${limits.voicesMax} saved voices.`)
      const name = input.name.trim().slice(0, 120)
      if (!name) throw new Error('Give the voice a name.')
      const id = input.id ? assertSoundId(input.id, 'voice') : newSoundId()
      const now = Date.now()
      const voice: SoundVoice = {
        id,
        name,
        description: (input.description ?? '').trim().slice(0, 600),
        origin: input.origin,
        engine: input.engine,
        refText: input.refText.trim(),
        designInstruct: input.designInstruct?.trim() || undefined,
        language: input.language || 'Auto',
        tags: [...new Set((input.tags ?? []).map((t) => t.trim()).filter(Boolean))].slice(0, 24),
        notes: (input.notes ?? '').trim().slice(0, 2000),
        metrics: input.metrics,
        sourceSessionId: input.sourceSessionId ?? null,
        sourceClipId: input.sourceClipId ?? null,
        createdAt: now,
        updatedAt: now,
      }
      await files.writeBytes(soundVoiceSampleFile(id), input.wavBytes, 'audio/wav', MAX_AUDIO_BYTES)
      const next = [voice, ...voices.filter((v) => v.id !== id)]
      await files.writeJson(SOUND_VOICES_FILE, next, DOC_BYTES)
      return voice
    }),

    updateVoice: (
      voiceId: string,
      patch: { name?: string; description?: string; refText?: string; language?: string; tags?: string[]; notes?: string },
    ) => queue(voicesKey, async () => {
      assertSoundId(voiceId, 'voice')
      const voices = await readVoicesRaw()
      const idx = voices.findIndex((v) => v.id === voiceId)
      if (idx < 0) throw new Error('Voice not found.')
      const existing = voices[idx]!
      const nextName = patch.name !== undefined ? patch.name.trim().slice(0, 120) : existing.name
      if (!nextName) throw new Error('Voice name cannot be empty.')
      const updated: SoundVoice = {
        ...existing,
        name: nextName,
        description: patch.description !== undefined ? patch.description.trim().slice(0, 600) : existing.description,
        refText: patch.refText !== undefined ? patch.refText.trim() : existing.refText,
        language: patch.language !== undefined ? (patch.language.trim() || 'Auto') : existing.language,
        tags: patch.tags !== undefined ? [...new Set(patch.tags.map((t) => t.trim()).filter(Boolean))].slice(0, 24) : existing.tags,
        notes: patch.notes !== undefined ? patch.notes.trim().slice(0, 2000) : existing.notes,
        updatedAt: Date.now(),
      }
      voices[idx] = updated
      await files.writeJson(SOUND_VOICES_FILE, voices, DOC_BYTES)
      return updated
    }),

    deleteVoice: (voiceId: string) => queue(voicesKey, async () => {
      assertSoundId(voiceId, 'voice')
      const voices = await readVoicesRaw()
      const next = voices.filter((v) => v.id !== voiceId)
      await files.remove(soundVoiceDir(voiceId), true)
      await files.writeJson(SOUND_VOICES_FILE, next, DOC_BYTES)
      return { deleted: voiceId }
    }),

    readVoiceSample: async (voiceId: string): Promise<Uint8Array> => {
      assertSoundId(voiceId, 'voice')
      const bytes = await files.readBytes(soundVoiceSampleFile(voiceId), MAX_AUDIO_BYTES)
      if (!bytes) throw new Error('Voice sample WAV not found.')
      return bytes
    },

    // --- Streaming / stat helpers for API routes ------------------------------------------------

    stat: async (path: string): Promise<StoredFile | null> => {
      const clean = cleanStorePath(path)
      if (!clean.startsWith(SOUND_ROOT)) return null
      if (source.stat) return await source.stat(clean)
      const bytes = await source.read(clean, MAX_AUDIO_BYTES)
      return bytes ? { path: clean, size: bytes.byteLength, type: 'audio/wav', mtime: Date.now() } : null
    },

    openRead: async (path: string, range?: { start: number; end?: number }): Promise<ReadableStream<Uint8Array> | null> => {
      const clean = cleanStorePath(path)
      if (!clean.startsWith(SOUND_ROOT)) return null
      if (source.openRead) return await source.openRead(clean, range)
      const bytes = await source.read(clean, MAX_AUDIO_BYTES)
      if (!bytes) return null
      const slice = range ? bytes.subarray(range.start, (range.end ?? bytes.byteLength - 1) + 1) : bytes
      return new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(slice)
          controller.close()
        },
      })
    },
  }
}

export function audioMimeForFormat(format: string): string {
  switch (format.toLowerCase()) {
    case 'mp3': return 'audio/mpeg'
    case 'flac': return 'audio/flac'
    case 'ogg': return 'audio/ogg'
    case 'm4a': return 'audio/mp4'
    default: return 'audio/wav'
  }
}

export { SOUND_VOICES_ROOT }
