import type { ScratchStore } from './context'

/** A parsed `Range: bytes=…` header against a file of `size` bytes: the inclusive range, 'all', or 'bad' (unsatisfiable). */
export function parseRange(header: string | null, size: number): { start: number; end: number } | 'all' | 'bad' {
  if (!header) return 'all'
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim())
  if (!match || (match[1] === '' && match[2] === '')) return 'all'
  let start: number
  let end: number
  if (match[1] === '') {
    // a suffix: the last N bytes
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

/** Serves one stored file with HTTP Range support. `download` sends it as an attachment named so. */
export async function serveFile(store: Pick<ScratchStore, 'stat' | 'open'>, path: string, request: Request, options: { type: string; download?: string | null; cache?: string }): Promise<Response> {
  const info = await store.stat(path)
  if (!info) return new Response('Not found', { status: 404 })
  const headers: Record<string, string> = {
    'content-type': options.type, 'accept-ranges': 'bytes', 'cache-control': options.cache ?? 'private, no-cache',
    ...options.download ? { 'content-disposition': `attachment; filename="${options.download.replace(/[^\w.\- ]+/g, '_')}"` } : {},
  }
  const range = parseRange(request.headers.get('range'), info.size)
  if (range === 'bad') return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${info.size}` } })
  if (range === 'all') {
    const body = request.method === 'HEAD' ? null : await store.open(path)
    if (!body && request.method !== 'HEAD') return new Response('Not found', { status: 404 })
    return new Response(body, { status: 200, headers: { ...headers, 'content-length': String(info.size) } })
  }
  const body = request.method === 'HEAD' ? null : await store.open(path, range)
  if (!body && request.method !== 'HEAD') return new Response('Not found', { status: 404 })
  return new Response(body, { status: 206, headers: { ...headers, 'content-length': String(range.end - range.start + 1), 'content-range': `bytes ${range.start}-${range.end}/${info.size}` } })
}

