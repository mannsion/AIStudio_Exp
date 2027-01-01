import { soundClipAudioFile, soundVoiceSampleFile } from '../contracts/storage'
import { SOUND_EXPORT_FORMATS, type SoundExportFormat } from '../contracts/types'
import { audioMimeForFormat, isSoundId, type SoundStore } from './store'

/**
 * Streaming HTTP file responses with Range support (206 Partial Content) so browsers can smoothly scrub
 * long speech/dialogue WAV/MP3/FLAC/OGG/M4A clips and Voice Bank samples.
 */

export function parseByteRange(header: string | null, size: number): { start: number; end: number } | 'all' | 'bad' {
  if (!header) return 'all'
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim())
  if (!match || (match[1] === '' && match[2] === '')) return 'all'
  let start: number
  let end: number
  if (match[1] === '') {
    const length = Number(match[2])
    if (length <= 0) return 'bad'
    start = Math.max(0, size - length)
    end = size - 1
  } else {
    start = Number(match[1])
    end = match[2] === '' ? size - 1 : Math.min(Number(match[2]), size - 1)
  }
  return start >= size || start > end ? 'bad' : { start, end }
}

async function serveAudioPath(
  store: Pick<SoundStore, 'stat' | 'openRead'>,
  path: string,
  mime: string,
  request: Request,
  downloadName?: string,
): Promise<Response> {
  const info = await store.stat(path)
  if (!info) return new Response('Not found', { status: 404 })
  const headers: Record<string, string> = {
    'content-type': mime,
    'accept-ranges': 'bytes',
    'cache-control': 'private, no-cache',
  }
  if (downloadName) {
    const clean = downloadName.replace(/["\\\r\n]/g, '').slice(0, 120) || 'clip.wav'
    headers['content-disposition'] = `attachment; filename="${clean}"`
  }
  const range = parseByteRange(request.headers.get('range'), info.size)
  if (range === 'bad') {
    return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${info.size}` } })
  }
  const head = request.method === 'HEAD'
  if (range === 'all') {
    const body = head ? null : await store.openRead(path)
    if (!body && !head) return new Response('Not found', { status: 404 })
    return new Response(body, { status: 200, headers: { ...headers, 'content-length': String(info.size) } })
  }
  const body = head ? null : await store.openRead(path, range)
  if (!body && !head) return new Response('Not found', { status: 404 })
  return new Response(body, {
    status: 206,
    headers: {
      ...headers,
      'content-length': String(range.end - range.start + 1),
      'content-range': `bytes ${range.start}-${range.end}/${info.size}`,
    },
  })
}

export async function serveClipFile(
  store: Pick<SoundStore, 'stat' | 'openRead'>,
  sessionId: string,
  clipId: string,
  request: Request,
): Promise<Response> {
  if (!isSoundId(sessionId) || !isSoundId(clipId)) return new Response('Not found', { status: 404 })
  const url = new URL(request.url)
  const reqFormat = (url.searchParams.get('format') ?? 'wav').toLowerCase()
  const ext: SoundExportFormat = (SOUND_EXPORT_FORMATS as readonly string[]).includes(reqFormat)
    ? reqFormat as SoundExportFormat
    : 'wav'
  const download = url.searchParams.get('download') === '1'
  const requestedName = url.searchParams.get('name') ?? `${clipId}.${ext}`
  return await serveAudioPath(
    store,
    soundClipAudioFile(sessionId, clipId, ext),
    audioMimeForFormat(ext),
    request,
    download ? requestedName : undefined,
  )
}

export async function serveVoiceSample(
  store: Pick<SoundStore, 'stat' | 'openRead'>,
  voiceId: string,
  request: Request,
): Promise<Response> {
  if (!isSoundId(voiceId)) return new Response('Not found', { status: 404 })
  const url = new URL(request.url)
  const download = url.searchParams.get('download') === '1'
  const requestedName = url.searchParams.get('name') ?? `${voiceId}.wav`
  return await serveAudioPath(
    store,
    soundVoiceSampleFile(voiceId),
    'audio/wav',
    request,
    download ? requestedName : undefined,
  )
}
