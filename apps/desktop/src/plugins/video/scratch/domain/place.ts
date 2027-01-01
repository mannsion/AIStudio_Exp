import { H3_LIMITS, h3Clip, h3Problems } from '~/lib/video/h3'
import type { H3AudioRetention, H3Control, H3ControlType, H3Retention } from '~/lib/video/types'
import type { PlaceRole } from '../contracts/targets'
import type { MediaItem, MediaKind, ScratchParts } from '../contracts/types'

/**
 * Putting bin items into the draft and taking them out: the operations the page's drops and Bit's `place` and `unplace` tools
 * share. Pure over the draft's parts (media are ids; a `take:<id>` key is a take's clip, set by the service). A refused
 * placement says why in a sentence and changes nothing.
 */
export type PlaceOptions = {
  /** Seconds: where a guide or the audio clip sits. */
  at?: number
  /** A cast picture's name (default: the media's label). */
  name?: string
  notes?: string
  /** A cast video's or audio clip's use, or a control video's type. */
  use?: string
  /** A cast video: its own sound goes in beside it; a continued clip: its sound opens the next one. */
  audio?: boolean
  /** A voice reference's speaker id (`S1`). */
  speaker?: string | null
  retention?: string
  /** A cast item's position (default: the end). */
  index?: number
}
export type PlaceResult = { parts: ScratchParts } | { problem: string }

const KINDS: Record<PlaceRole, MediaKind> = {
  first: 'picture', last: 'picture', guide: 'picture', picture: 'picture', mask: 'picture',
  video: 'video', continue: 'video', control: 'video', audio: 'audio', audio_at: 'audio',
}
const NOUN: Record<MediaKind, string> = { picture: 'a picture', video: 'a video', audio: 'an audio clip' }
const RETENTIONS: H3Retention[] = ['fully_preserved', 'partially_preserved', 'attribute_transfer', 'weak_reference']
const AUDIO_RETENTIONS: H3AudioRetention[] = ['fully_copy', 'partially_copy', 'reference', 'weak_reference']
const VIDEO_USES = ['edit', 'continue', 'structure', 'reference'] as const
const AUDIO_USES = ['voice', 'music', 'copy'] as const
export const CONTROL_TYPES: H3ControlType[] = ['pose', 'depth', 'canny', 'hed', 'mlsd', 'scribble', 'layout', 'gray']

const problem = (text: string): { problem: string } => ({ problem: text })
const choices = (values: readonly string[]) => values.join(', ')

/** The sentence h3Problems gives when the reference model is asked to hold an exact frame, or null. */
export function frameConflict(parts: ScratchParts): string | null {
  const clip = { ...h3Clip('frames', 5, { width: 768, height: 768 }), ...parts }
  const words = { style: '', shots: [], speakers: [], lines: [], soundscape: '', music: '', summary: '', embeddings: [], raw: 'x' }
  return h3Problems(clip, words).find((text) => text.startsWith('The reference model cannot hold')) ?? null
}

function insert<T>(list: readonly T[], item: T, index: number | undefined): T[] {
  const next = [...list]
  next.splice(index === undefined ? next.length : Math.max(0, Math.min(next.length, Math.trunc(index))), 0, item)
  return next
}

/** Puts `media` into the draft in `role`. */
export function placeMedia(parts: ScratchParts, media: MediaItem, role: PlaceRole, options: PlaceOptions = {}): PlaceResult {
  const kind = KINDS[role]
  if (media.kind !== kind) return problem(`"${media.label}" is ${NOUN[media.kind]}; ${role.replace('_', ' ')} takes ${NOUN[kind]}.`)
  if (media.state === 'running') return problem(`"${media.label}" is still being made: wait for it to finish.`)
  if (media.state !== 'ready' || !media.file) return problem(`"${media.label}" has no file${media.error ? ` (${media.error})` : ''}.`)
  const seconds = media.file.seconds
  const key = media.id
  const castFiles = parts.pictures.length + parts.videos.length + parts.audios.length
  // a start or end picture beside references is pinned as a guide when the row renders (rows.ts `rowDraft`), so both stay
  const checked = (next: ScratchParts): PlaceResult => ({ parts: next })
  const castLimit = (count: number, limit: number, noun: string) =>
    count >= limit ? problem(`A clip takes at most ${limit} ${noun}: take one out first.`) : castFiles >= H3_LIMITS.files ? problem(`A clip takes at most ${H3_LIMITS.files} reference files in all: take one out first.`) : null
  const castLength = (what: string) =>
    seconds !== null && (seconds < H3_LIMITS.mediaSeconds.min || seconds > H3_LIMITS.mediaSeconds.max)
      ? problem(`"${media.label}" is ${Math.round(seconds * 10) / 10} s long; a ${what} runs ${H3_LIMITS.mediaSeconds.min} to ${H3_LIMITS.mediaSeconds.max} seconds: cut a piece of it first.`) : null

  switch (role) {
    case 'first': return checked({ ...parts, first: key })
    case 'last': return checked({ ...parts, last: key })
    case 'guide': {
      if (options.at === undefined || !Number.isFinite(options.at) || options.at < 0) return problem('Say when the guide picture appears: its time in seconds from the start.')
      const guides = parts.guides.filter((guide) => !(guide.key === key && guide.at === options.at))
      if (guides.length >= H3_LIMITS.guides) return problem(`A clip takes at most ${H3_LIMITS.guides} guide pictures: take one out first.`)
      return { parts: { ...parts, guides: [...guides, { key, at: options.at }].sort((a, b) => a.at - b.at) } }
    }
    case 'picture': {
      const full = castLimit(parts.pictures.length, H3_LIMITS.pictures, 'reference pictures')
      if (full) return full
      if (parts.pictures.some((item) => item.key === key)) return problem(`"${media.label}" is already in the cast.`)
      const name = (options.name ?? media.label).trim()
      if (!name) return problem('Give the cast picture a name: the words refer to it as {{Name}}.')
      if (parts.pictures.some((item) => item.name.trim().toLowerCase() === name.toLowerCase())) return problem(`A cast picture is already called "${name}": give this one another name.`)
      const retention = (options.retention ?? 'fully_preserved') as H3Retention
      if (!RETENTIONS.includes(retention)) return problem(`Retention is one of ${choices(RETENTIONS)}.`)
      return checked({ ...parts, pictures: insert(parts.pictures, { key, name, notes: options.notes ?? '', retention }, options.index) })
    }
    case 'video': {
      const full = castLimit(parts.videos.length, H3_LIMITS.videos, 'reference videos') ?? castLength('reference video')
      if (full) return full
      if (parts.videos.some((item) => item.key === key)) return problem(`"${media.label}" is already in the cast.`)
      const use = (options.use ?? 'reference') as (typeof VIDEO_USES)[number]
      if (!VIDEO_USES.includes(use)) return problem(`A reference video's use is one of ${choices(VIDEO_USES)}.`)
      const retention = (options.retention ?? 'fully_preserved') as H3Retention
      if (!RETENTIONS.includes(retention)) return problem(`Retention is one of ${choices(RETENTIONS)}.`)
      return checked({ ...parts, videos: insert(parts.videos, { key, use, audio: options.audio ?? Boolean(media.file.audio), notes: options.notes ?? '', retention }, options.index) })
    }
    case 'audio': {
      const full = castLimit(parts.audios.length, H3_LIMITS.audios, 'reference audio clips') ?? castLength('reference audio clip')
      if (full) return full
      if (parts.audios.some((item) => item.key === key)) return problem(`"${media.label}" is already in the cast.`)
      const use = (options.use ?? 'voice') as (typeof AUDIO_USES)[number]
      if (!AUDIO_USES.includes(use)) return problem(`A reference audio clip's use is one of ${choices(AUDIO_USES)}.`)
      const retention = (options.retention ?? 'reference') as H3AudioRetention
      if (!AUDIO_RETENTIONS.includes(retention)) return problem(`Audio retention is one of ${choices(AUDIO_RETENTIONS)}.`)
      return checked({ ...parts, audios: insert(parts.audios, { key, use, speaker: options.speaker ?? null, notes: options.notes ?? '', retention }, options.index) })
    }
    case 'audio_at': {
      const at = options.at ?? 0
      if (!Number.isFinite(at) || at < 0) return problem('The audio clip starts at 0 seconds or later.')
      return { parts: { ...parts, audioAt: { key, at } } }
    }
    case 'continue': return checked({ ...parts, continueFrom: { key, audio: options.audio ?? Boolean(media.file.audio) } })
    case 'control': {
      const type = (options.use ?? (parts.control && parts.control.type !== 'inpaint' ? parts.control.type : 'pose')) as H3ControlType
      if (!CONTROL_TYPES.includes(type)) return problem(`A control video's type is one of ${choices(CONTROL_TYPES)}.`)
      const previous = parts.control
      const timing = previous ? { strength: previous.strength, start: previous.start, end: previous.end } : { strength: 1, start: 0, end: 1 }
      const control: H3Control = previous?.type === 'inpaint' && !options.use
        ? { ...previous, source: { kind: 'video', key } }
        : { type, source: { kind: 'video', key, preprocess: true }, ...timing }
      return { parts: { ...parts, control } }
    }
    case 'mask': {
      const previous = parts.control
      const source = previous?.source.kind === 'video' ? previous.source.key : null
      if (!source) return problem('Place the video to work on in the control slot first, then its mask.')
      return { parts: { ...parts, control: { type: 'inpaint', source: { kind: 'video', key: source }, mask: key, strength: previous!.strength, start: previous!.start, end: previous!.end } } }
    }
  }
}

/** Takes what is in `role` out of the draft: one item with `index`, else every item of a list role. */
export function unplace(parts: ScratchParts, role: PlaceRole, index?: number): ScratchParts {
  const without = <T>(list: readonly T[]) => index === undefined ? [] : list.filter((_item, at) => at !== index)
  switch (role) {
    case 'first': return { ...parts, first: null }
    case 'last': return { ...parts, last: null }
    case 'guide': return { ...parts, guides: without(parts.guides) }
    case 'picture': return { ...parts, pictures: without(parts.pictures) }
    case 'video': return { ...parts, videos: without(parts.videos) }
    case 'audio': return { ...parts, audios: without(parts.audios) }
    case 'audio_at': return { ...parts, audioAt: null }
    case 'continue': return { ...parts, continueFrom: null }
    case 'control': return { ...parts, control: null }
    case 'mask': {
      const control = parts.control
      // the video stays as a plain control; the mask was what made it inpaint
      return control?.type === 'inpaint' ? { ...parts, control: { type: 'pose', source: { kind: 'video', key: control.source.key, preprocess: true }, strength: control.strength, start: control.start, end: control.end } } : parts
    }
  }
}

/** Moves guide `index` to `at` seconds (the guides stay in time order); the parts unchanged when there is no such guide. */
export function moveGuide(parts: ScratchParts, index: number, at: number): ScratchParts {
  const guide = parts.guides[index]
  if (!guide || !Number.isFinite(at)) return parts
  const moved = parts.guides.map((item, position) => position === index ? { ...item, at: Math.max(0, Math.round(at * 100) / 100) } : item)
  return { ...parts, guides: moved.sort((a, b) => a.at - b.at) }
}

/** Every place the draft uses a media item: the role and, for a list, the position. */
export function mediaUses(parts: ScratchParts, mediaId: string): { role: PlaceRole; index: number | null }[] {
  const uses: { role: PlaceRole; index: number | null }[] = []
  if (parts.first === mediaId) uses.push({ role: 'first', index: null })
  if (parts.last === mediaId) uses.push({ role: 'last', index: null })
  parts.guides.forEach((guide, index) => { if (guide.key === mediaId) uses.push({ role: 'guide', index }) })
  parts.pictures.forEach((item, index) => { if (item.key === mediaId) uses.push({ role: 'picture', index }) })
  parts.videos.forEach((item, index) => { if (item.key === mediaId) uses.push({ role: 'video', index }) })
  parts.audios.forEach((item, index) => { if (item.key === mediaId) uses.push({ role: 'audio', index }) })
  if (parts.audioAt?.key === mediaId) uses.push({ role: 'audio_at', index: null })
  if (parts.continueFrom?.key === mediaId) uses.push({ role: 'continue', index: null })
  if (parts.control?.source.kind === 'video' && parts.control.source.key === mediaId) uses.push({ role: 'control', index: null })
  if (parts.control?.type === 'inpaint' && parts.control.mask === mediaId) uses.push({ role: 'mask', index: null })
  return uses
}

/** The draft without any use of a media item (a deleted file must not stay in it). */
export function withoutMedia(parts: ScratchParts, mediaId: string): ScratchParts {
  const control = parts.control
  const lost = control && ((control.source.kind === 'video' && control.source.key === mediaId) || (control.type === 'inpaint' && control.mask === mediaId))
  return {
    ...parts,
    first: parts.first === mediaId ? null : parts.first, last: parts.last === mediaId ? null : parts.last,
    guides: parts.guides.filter((item) => item.key !== mediaId), pictures: parts.pictures.filter((item) => item.key !== mediaId),
    videos: parts.videos.filter((item) => item.key !== mediaId), audios: parts.audios.filter((item) => item.key !== mediaId),
    audioAt: parts.audioAt?.key === mediaId ? null : parts.audioAt, continueFrom: parts.continueFrom?.key === mediaId ? null : parts.continueFrom,
    control: lost ? null : control,
  }
}
