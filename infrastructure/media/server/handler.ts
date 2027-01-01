import { mkdir, rename, rm, stat } from 'node:fs/promises'
import type { MediaJobRequest, MediaJobStatus } from '../contracts/api.ts'
import { isValidName, SpecError } from '../lib/ffmpeg/names.ts'
import { ffmpegVersion } from '../lib/ffmpeg/run.ts'
import { JobManager } from './jobs.ts'
import { mimeFor } from './mime.ts'

const json = (body: unknown, status = 200) => Response.json(body, { status })
const fail = (status: number, error: string) => json({ error }, status)

/** A single `bytes=a-b` range of `size` bytes: [start, end] inclusive, or null when unsatisfiable. */
export function parseRange(header: string, size: number): [number, number] | null {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim())
  if (!match || (!match[1] && !match[2])) return null
  let start: number
  let end: number
  if (!match[1]) {
    const suffix = Number(match[2])
    if (suffix <= 0) return null
    start = Math.max(0, size - suffix)
    end = size - 1
  } else {
    start = Number(match[1])
    end = match[2] ? Math.min(Number(match[2]), size - 1) : size - 1
  }
  return start >= size || start > end ? null : [start, end]
}

async function putFile(manager: JobManager, job: string, name: string, request: Request): Promise<Response> {
  const dir = manager.dir(job)
  await mkdir(dir, { recursive: true })
  const part = `${dir}/${name}.part`
  const writer = Bun.file(part).writer()
  if (request.body) {
    try {
      for await (const chunk of request.body) writer.write(chunk)
      await writer.end()
    } catch (error) {
      await writer.end().catch(() => {})
      await rm(part, { force: true }).catch(() => {})
      throw error
    }
  } else {
    await writer.end()
  }
  await rename(part, `${dir}/${name}`)
  return json({ name, size: (await stat(`${dir}/${name}`)).size })
}

async function getFile(manager: JobManager, job: string, name: string, request: Request): Promise<Response> {
  const path = `${manager.dir(job)}/${name}`
  let size: number
  try {
    const info = await stat(path)
    if (!info.isFile()) return fail(404, 'Not found.')
    size = info.size
  } catch {
    return fail(404, 'Not found.')
  }
  const headers = { 'content-type': mimeFor(name), 'accept-ranges': 'bytes' }
  const rangeHeader = request.headers.get('range')
  if (rangeHeader) {
    const range = parseRange(rangeHeader, size)
    if (!range) return new Response(null, { status: 416, headers: { 'content-range': `bytes */${size}` } })
    const [start, end] = range
    return new Response(Bun.file(path).slice(start, end + 1), {
      status: 206,
      headers: { ...headers, 'content-range': `bytes ${start}-${end}/${size}`, 'content-length': String(end - start + 1) },
    })
  }
  if (request.method === 'HEAD') return new Response(null, { headers: { ...headers, 'content-length': String(size) } })
  return new Response(Bun.file(path), { headers: { ...headers, 'content-length': String(size) } })
}

function events(manager: JobManager, id: string, signal: AbortSignal): Response {
  const encoder = new TextEncoder()
  let unsubscribe: (() => void) | null = null
  let heartbeat: ReturnType<typeof setInterval> | undefined
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const close = () => {
        unsubscribe?.()
        clearInterval(heartbeat)
        try {
          controller.close()
        } catch { /* closed */ }
      }
      const send = (status: MediaJobStatus) => {
        controller.enqueue(encoder.encode(`event: status\ndata: ${JSON.stringify(status)}\n\n`))
        if (status.state === 'done' || status.state === 'failed' || status.state === 'cancelled') close()
      }
      unsubscribe = manager.subscribe(id, send)
      const current = manager.get(id)
      if (current) send(current)
      heartbeat = setInterval(() => controller.enqueue(encoder.encode(': keep-alive\n\n')), 15000)
      signal.addEventListener('abort', close)
    },
    cancel() {
      unsubscribe?.()
      clearInterval(heartbeat)
    },
  })
  return new Response(stream, { headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' } })
}

export function createHandler(manager: JobManager, ffmpeg: string[]): (request: Request) => Promise<Response> {
  let version: string | null = null
  return async (request) => {
    const url = new URL(request.url)
    const parts = url.pathname.split('/').filter(Boolean).map(decodeURIComponent)
    const method = request.method
    try {
      if (parts[0] === 'health' && parts.length === 1 && method === 'GET') {
        version ??= await ffmpegVersion(ffmpeg)
        return json({ ok: true, ffmpeg: version })
      }
      if (parts[0] === 'files') {
        const [, job, name] = parts
        if (!isValidName(job)) return fail(400, 'Invalid job id.')
        if (parts.length === 2 && method === 'DELETE') return json({ deleted: await manager.deleteFiles(job) })
        if (parts.length === 3) {
          if (!isValidName(name)) return fail(400, 'Invalid file name.')
          if (method === 'PUT') return await putFile(manager, job, name, request)
          if (method === 'GET' || method === 'HEAD') return await getFile(manager, job, name, request)
        }
        return fail(404, 'Not found.')
      }
      if (parts[0] === 'jobs') {
        if (parts.length === 1 && method === 'POST') {
          const body = await request.json().catch(() => null) as MediaJobRequest | null
          if (!body) return fail(400, 'Expected a JSON job request.')
          return json(manager.submit(body))
        }
        const id = parts[1]
        if (id && !isValidName(id)) return fail(400, 'Invalid job id.')
        if (parts.length === 2 && method === 'GET') {
          const status = manager.get(id)
          return status ? json(status) : fail(404, 'Unknown job.')
        }
        if (parts.length === 3 && parts[2] === 'events' && method === 'GET') {
          return manager.get(id) ? events(manager, id, request.signal) : fail(404, 'Unknown job.')
        }
        if (parts.length === 3 && parts[2] === 'cancel' && method === 'POST') {
          const status = manager.cancel(id)
          return status ? json(status) : fail(404, 'Unknown job.')
        }
      }
      return fail(404, 'Not found.')
    } catch (error) {
      if (error instanceof SpecError) return fail(400, error.message)
      return fail(500, error instanceof Error ? error.message : String(error))
    }
  }
}
