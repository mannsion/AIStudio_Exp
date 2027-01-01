import { STAGES, type StageId } from '../contracts/types'
import { isRunPath, mediaType } from '../domain/files'
import { isCharacterId, runFilePath, type CharactersStore } from './store'

/**
 * Serving a run's file: `GET /api/characters/<characterId>/files/<stage>/<runId>/<path>`, streamed, with HTTP Range (a viewer reads
 * a large mesh in parts). Every part of the address is checked before anything is read; a path that would leave the run's folder is
 * not found.
 */

/** The store path the route's parts name, or null when they do not name a file inside a run's folder. */
export function routedPath(characterId: string, stage: string, runId: string, path: string): string | null {
  if (!isCharacterId(characterId) || !isCharacterId(runId) || !(STAGES as readonly string[]).includes(stage)) return null
  let decoded: string
  try {
    decoded = path.split('/').map((part) => decodeURIComponent(part)).join('/')
  } catch {
    return null
  }
  if (!isRunPath(decoded)) return null
  try {
    return runFilePath(characterId, stage as StageId, runId, decoded)
  } catch {
    return null
  }
}

/** A `Range: bytes=…` header against a file of `size` bytes: the inclusive range, 'all', or 'bad' (unsatisfiable). */
export function parseRange(header: string | null, size: number): { start: number; end: number } | 'all' | 'bad' {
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

export async function serveRunFile(store: Pick<CharactersStore, 'stat' | 'open'>, path: string, request: Request): Promise<Response> {
  const info = await store.stat(path)
  if (!info) return new Response('Not found', { status: 404 })
  // a run's files never change once written, except the passing live parts, which are named by their number
  const headers: Record<string, string> = { 'content-type': mediaType(path), 'accept-ranges': 'bytes', 'cache-control': 'private, no-cache' }
  const range = parseRange(request.headers.get('range'), info.size)
  if (range === 'bad') return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${info.size}` } })
  const head = request.method === 'HEAD'
  if (range === 'all') {
    const body = head ? null : await store.open(path)
    if (!body && !head) return new Response('Not found', { status: 404 })
    return new Response(body, { status: 200, headers: { ...headers, 'content-length': String(info.size) } })
  }
  const body = head ? null : await store.open(path, range)
  if (!body && !head) return new Response('Not found', { status: 404 })
  return new Response(body, { status: 206, headers: { ...headers, 'content-length': String(range.end - range.start + 1), 'content-range': `bytes ${range.start}-${range.end}/${info.size}` } })
}
