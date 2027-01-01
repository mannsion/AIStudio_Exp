/**
 * Where Video keeps Scratch in the workspace (the `videos` area; types.ts lists the documents):
 *   video/scratch/<session>/session.json                                 ScratchSession (setup, the draft, overrides, rules)
 *   video/scratch/<session>/conversation.json                            Bit's conversation
 *   video/scratch/<session>/media/<media>/{media.json,file.<ext>,thumb.jpg}  the bin: pictures, videos, audio (thumb: a poster)
 *   video/scratch/<session>/takes/<take>/{take.json,clip.mp4,poster.jpg,last.png,sheet.png}
 *     poster: the first frame; last: the last frame (for chaining, made on demand); sheet: a contact sheet for the judge
 */
import type { PictureRef } from '~/lib/pictures/types'

export const VIDEO_ROOT = 'video'
export const SCRATCH_ROOT = `${VIDEO_ROOT}/scratch`
export const scratchFolder = (sessionId: string) => `${SCRATCH_ROOT}/${sessionId}/`
export const sessionFile = (sessionId: string) => `${SCRATCH_ROOT}/${sessionId}/session.json`
/** H3Test's Auto run (domain/h3run.ts): its plan and progress, so a restart resumes it. */
export const runFile = (sessionId: string) => `${SCRATCH_ROOT}/${sessionId}/run.json`
export const conversationFile = (sessionId: string) => `${SCRATCH_ROOT}/${sessionId}/conversation.json`
export const mediaFolder = (sessionId: string, mediaId: string) => `${SCRATCH_ROOT}/${sessionId}/media/${mediaId}/`
export const mediaFile = (sessionId: string, mediaId: string) => `${mediaFolder(sessionId, mediaId)}media.json`
/** The media's own file: `file.<ext>` by its type (png, jpg, webp, mp4, webm, mov, wav, mp3, flac, ogg, m4a). */
export const mediaData = (sessionId: string, mediaId: string, ext: string) => `${mediaFolder(sessionId, mediaId)}file.${ext}`
export const mediaThumb = (sessionId: string, mediaId: string) => `${mediaFolder(sessionId, mediaId)}thumb.jpg`
export const takeFolder = (sessionId: string, takeId: string) => `${SCRATCH_ROOT}/${sessionId}/takes/${takeId}/`
export const takeFile = (sessionId: string, takeId: string) => `${takeFolder(sessionId, takeId)}take.json`
export const takeClip = (sessionId: string, takeId: string) => `${takeFolder(sessionId, takeId)}clip.mp4`
export const takePoster = (sessionId: string, takeId: string) => `${takeFolder(sessionId, takeId)}poster.jpg`
export const takeLast = (sessionId: string, takeId: string) => `${takeFolder(sessionId, takeId)}last.png`
export const takeSheet = (sessionId: string, takeId: string) => `${takeFolder(sessionId, takeId)}sheet.png`

/** The take files the browser may fetch. */
export const TAKE_FILES = ['clip', 'poster', 'last', 'sheet'] as const
export type TakeFileKind = (typeof TAKE_FILES)[number]

const part = encodeURIComponent
/**
 * What the browser fetches (routes/api/video/**; client code wraps them in `withTabSession`). Media and clips honour HTTP Range;
 * `?thumb=1` asks for a media's poster or thumbnail, `?download=1` sends the file as a download.
 */
export const mediaUrl = (sessionId: string, mediaId: string, options: { thumb?: boolean; download?: boolean; version?: number } = {}) =>
  `/api/video/${part(sessionId)}/media/${part(mediaId)}${query(options)}`
export const takeFileUrl = (sessionId: string, takeId: string, file: TakeFileKind, options: { download?: boolean; version?: number } = {}) =>
  `/api/video/${part(sessionId)}/takes/${part(takeId)}/${file}${query(options)}`
/** Uploads (multipart: one or more files) go here; the server makes each a media item of the session. */
export const mediaUploadUrl = (sessionId: string) => `/api/video/${part(sessionId)}/media`

function query(options: { thumb?: boolean; download?: boolean; version?: number }): string {
  const parts = [options.thumb ? 'thumb=1' : '', options.download ? 'download=1' : '', options.version ? `v=${options.version}` : ''].filter(Boolean)
  return parts.length ? `?${parts.join('&')}` : ''
}

/** Pictures (src/lib/pictures): a bin picture is the source `scratch-media`, its ref `<session>/<media>`; only a picture's `file.png` is one (a take's last frame is not, until it is cut into the bin). */
export const MEDIA_PICTURE_SOURCE = 'scratch-media'
export const mediaPictureRef = (sessionId: string, mediaId: string): PictureRef => ({ source: MEDIA_PICTURE_SOURCE, ref: `${sessionId}/${mediaId}` })
export function parseMediaPictureRef(ref: PictureRef): { sessionId: string; mediaId: string } | null {
  const parts = ref.ref.split('/')
  return ref.source === MEDIA_PICTURE_SOURCE && parts.length === 2 && parts[0] && parts[1] ? { sessionId: parts[0], mediaId: parts[1] } : null
}
/** The bin picture a store path is the file of (`video/scratch/<session>/media/<media>/file.png`), or null. */
export function mediaPictureAt(path: string): PictureRef | null {
  const match = /^video\/scratch\/([^/]+)\/media\/([^/]+)\/file\.png$/.exec(path)
  return match ? mediaPictureRef(match[1]!, match[2]!) : null
}
