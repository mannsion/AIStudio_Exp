import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { withTabSession } from '~/lib/session/tab-session'
import type {
  SoundDialogueInput, SoundExportFormat, SoundGenerateInput, SoundProcessInput,
  SoundReviewInput, SoundScopeConfig, SoundStitchInput,
} from '../contracts/types'
import type { SoundScopeTarget } from '../server/service'

/**
 * Sound plugin client-to-server bindings. Every function validates input and calls the one
 * `soundService` (also used by Bit's tools). `cancelSoundRun` and `stopAllSoundRuns` are listed
 * in `soundManifest.api.cleanup` so stopping runs works across workspace/plugin teardown.
 */

const service = async () => (await import('~/plugins/sound/server/service')).soundService
const idSchema = v.pipe(v.string(), v.regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/))

export const getSoundEngines = createServerFn({ method: 'GET' }).handler(async () => (await service()).engines())
export const getSoundEngineStatuses = createServerFn({ method: 'GET' }).handler(async () => (await service()).engineStatuses())

export const getSoundLibrary = createServerFn({ method: 'GET' }).handler(async () => (await service()).getLibrary())
export const listSoundSessions = createServerFn({ method: 'GET' }).handler(async () => (await service()).listSessions())

export const getSoundSession = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string }) => v.parse(v.object({ sessionId: idSchema }), data))
  .handler(async ({ data }) => (await service()).getSession(data.sessionId))

export const getSoundLive = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string }) => v.parse(v.object({ sessionId: idSchema }), data))
  .handler(async ({ data }) => (await service()).live(data.sessionId))

export const getSoundClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string }) => v.parse(v.object({ sessionId: idSchema, clipId: idSchema }), data))
  .handler(async ({ data }) => (await service()).getClip(data.sessionId, data.clipId))

export const createSoundSession = createServerFn({ method: 'POST' })
  .validator((data: { name: string; concept?: string; description?: string; folder?: string | null; setup?: SoundScopeConfig; rules?: string[] }) => data)
  .handler(async ({ data }) => (await service()).createSession(data))

export const updateSoundSession = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; patch: { name?: string; concept?: string; description?: string; tags?: string[]; folder?: string | null; setup?: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] } }) => data)
  .handler(async ({ data }) => (await service()).updateSession(data.sessionId, data.patch))

export const deleteSoundSession = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string }) => v.parse(v.object({ sessionId: idSchema }), data))
  .handler(async ({ data }) => (await service()).deleteSession(data.sessionId))

export const createSoundFolder = createServerFn({ method: 'POST' })
  .validator((data: { name: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[] }) => data)
  .handler(async ({ data }) => (await service()).createFolder(data))

export const updateSoundFolder = createServerFn({ method: 'POST' })
  .validator((data: { folderId: string; patch: { name?: string; description?: string; parent?: string | null; setup?: SoundScopeConfig; rules?: string[]; hiddenRules?: string[] } }) => data)
  .handler(async ({ data }) => (await service()).updateFolder(data.folderId, data.patch))

export const deleteSoundFolder = createServerFn({ method: 'POST' })
  .validator((data: { folderId: string }) => v.parse(v.object({ folderId: idSchema }), data))
  .handler(async ({ data }) => (await service()).deleteFolder(data.folderId))

export const getSoundScopeView = createServerFn({ method: 'POST' })
  .validator((data: { target: SoundScopeTarget }) => data)
  .handler(async ({ data }) => (await service()).scopeView(data.target))

export const setSoundScopeSetup = createServerFn({ method: 'POST' })
  .validator((data: { target: SoundScopeTarget; setup: SoundScopeConfig }) => data)
  .handler(async ({ data }) => (await service()).setScopeSetup(data.target, data.setup))

export const setSoundScopeRules = createServerFn({ method: 'POST' })
  .validator((data: { target: SoundScopeTarget; rules: string[]; hiddenRules?: string[] }) => data)
  .handler(async ({ data }) => (await service()).setScopeRules(data.target, data.rules, data.hiddenRules))

export const generateSound = createServerFn({ method: 'POST' })
  .validator((data: SoundGenerateInput) => data)
  .handler(async ({ data }) => (await service()).generate(data))

export const generateSoundDialogue = createServerFn({ method: 'POST' })
  .validator((data: SoundDialogueInput) => data)
  .handler(async ({ data }) => (await service()).dialogue(data))

export const processSoundClip = createServerFn({ method: 'POST' })
  .validator((data: SoundProcessInput) => data)
  .handler(async ({ data }) => (await service()).processClip(data))

export const stitchSoundClips = createServerFn({ method: 'POST' })
  .validator((data: SoundStitchInput) => data)
  .handler(async ({ data }) => (await service()).stitchClips(data))

export const tokenizeSoundClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string; tokenizerPath?: string | null }) => data)
  .handler(async ({ data }) => (await service()).tokenizeCheck(data))

export const rerunSoundClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string; mode: 'variation' | 'replay' }) => data)
  .handler(async ({ data }) => (await service()).rerunClip(data))

export const selectSoundClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string }) => v.parse(v.object({ sessionId: idSchema, clipId: idSchema }), data))
  .handler(async ({ data }) => (await service()).selectClip(data.sessionId, data.clipId))

export const updateSoundClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string; patch: { label?: string; tags?: string[]; notes?: string; kept?: boolean } }) => data)
  .handler(async ({ data }) => (await service()).updateClip(data.sessionId, data.clipId, data.patch))

export const reviewSoundClips = createServerFn({ method: 'POST' })
  .validator((data: SoundReviewInput) => data)
  .handler(async ({ data }) => (await service()).reviewClips(data))

export const deleteSoundClips = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipIds: string[] }) => data)
  .handler(async ({ data }) => (await service()).deleteClips(data.sessionId, data.clipIds))

export const listSoundVoices = createServerFn({ method: 'GET' }).handler(async () => (await service()).listVoices())

export const saveSoundVoiceFromClip = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string; clipId: string; name: string; description?: string; refText?: string; language?: string; tags?: string[]; notes?: string }) => data)
  .handler(async ({ data }) => (await service()).saveVoiceFromClip(data))

export const designSoundVoice = createServerFn({ method: 'POST' })
  .validator((data: { name: string; instruct: string; sampleText: string; description?: string; language?: string; seed?: number | null; tags?: string[]; notes?: string; engine?: string; modelPath?: string | null }) => data)
  .handler(async ({ data }) => (await service()).designVoiceToBank(data))

export const updateSoundVoice = createServerFn({ method: 'POST' })
  .validator((data: { voiceId: string; patch: { name?: string; description?: string; refText?: string; language?: string; tags?: string[]; notes?: string } }) => data)
  .handler(async ({ data }) => (await service()).updateVoice(data.voiceId, data.patch))

export const deleteSoundVoice = createServerFn({ method: 'POST' })
  .validator((data: { voiceId: string }) => v.parse(v.object({ voiceId: idSchema }), data))
  .handler(async ({ data }) => (await service()).deleteVoice(data.voiceId))

/** Declared in `soundManifest.api.cleanup`. */
export const cancelSoundRun = createServerFn({ method: 'POST' })
  .validator((data: { sessionId: string }) => v.parse(v.object({ sessionId: idSchema }), data))
  .handler(async ({ data }) => (await service()).cancel(data.sessionId))

/** Declared in `soundManifest.api.cleanup`. */
export const stopAllSoundRuns = createServerFn({ method: 'POST' }).handler(async () => (await service()).stopAll())

// --- Browser URL & Multipart Upload Helpers -----------------------------------------------------

export function clipAudioUrl(sessionId: string, clipId: string, options?: { format?: SoundExportFormat; download?: boolean; name?: string }): string {
  const params = new URLSearchParams()
  if (options?.format && options.format !== 'wav') params.set('format', options.format)
  if (options?.download) params.set('download', '1')
  if (options?.name) params.set('name', options.name)
  const qs = params.toString()
  const base = `/api/sound/sessions/${encodeURIComponent(sessionId)}/clips/${encodeURIComponent(clipId)}/file${qs ? `?${qs}` : ''}`
  return withTabSession(base)
}

export function voiceSampleUrl(voiceId: string, options?: { download?: boolean; name?: string }): string {
  const params = new URLSearchParams()
  if (options?.download) params.set('download', '1')
  if (options?.name) params.set('name', options.name)
  const qs = params.toString()
  return withTabSession(`/api/sound/voices/${encodeURIComponent(voiceId)}/sample${qs ? `?${qs}` : ''}`)
}

export async function uploadSessionAudioFile(input: {
  sessionId: string
  file: Blob
  fileName: string
  origin: 'upload' | 'record'
  label?: string
  refText?: string
  language?: string
}) {
  const form = new FormData()
  form.set('audio', input.file, input.fileName)
  form.set('name', input.fileName)
  form.set('origin', input.origin)
  if (input.label?.trim()) form.set('label', input.label.trim())
  if (input.refText?.trim()) form.set('refText', input.refText.trim())
  if (input.language?.trim()) form.set('language', input.language.trim())
  const res = await fetch(withTabSession(`/api/sound/sessions/${encodeURIComponent(input.sessionId)}/upload`), {
    method: 'POST',
    body: form,
  })
  if (!res.ok) throw new Error((await res.text().catch(() => '')).trim() || `Audio upload failed (${res.status}).`)
  return await res.json() as { clip: import('../contracts/types').SoundClip; advisories: string[] }
}

export async function uploadVoiceSampleFile(input: {
  name: string
  file: Blob
  fileName: string
  origin: 'upload' | 'record'
  description?: string
  refText?: string
  language?: string
  tags?: string[]
  notes?: string
}) {
  const form = new FormData()
  form.set('audio', input.file, input.fileName)
  form.set('fileName', input.fileName)
  form.set('name', input.name.trim())
  form.set('origin', input.origin)
  if (input.description?.trim()) form.set('description', input.description.trim())
  if (input.refText?.trim()) form.set('refText', input.refText.trim())
  if (input.language?.trim()) form.set('language', input.language.trim())
  if (input.tags?.length) form.set('tags', input.tags.join(','))
  if (input.notes?.trim()) form.set('notes', input.notes.trim())
  const res = await fetch(withTabSession('/api/sound/voices/upload'), { method: 'POST', body: form })
  if (!res.ok) throw new Error((await res.text().catch(() => '')).trim() || `Voice upload failed (${res.status}).`)
  return await res.json() as { voice: import('../contracts/types').SoundVoice; advisories: string[] }
}
