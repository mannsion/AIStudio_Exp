import { browserPolicy } from './configuration.ts'
import { BrowserHttpError, type BrowserPool } from './pool.ts'
import { runBack, runClick, runFind, runOpen, runRead, runSearch, runType } from './session.ts'
import type { BrowserError, BrowserErrorCode } from './types.ts'

const SESSION_ID_RE = /^[A-Za-z0-9._:-]+$/
const SESSION_ACTION_RE = /^\/sessions\/([^/]+)\/(search|open|read|find|click|type|back)$/
const SESSION_ONLY_RE = /^\/sessions\/([^/]+)$/

function json(value: unknown, status = 200): Response {
  return new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } })
}

function errorResponse(status: number, code: BrowserErrorCode, message: string): Response {
  const body: BrowserError = { error: { code, message } }
  return json(body, status)
}

/** Constant-time: a 401 must not leak how many leading bytes of the token were right. */
function constantTimeEqual(a: string, b: string): boolean {
  const left = new TextEncoder().encode(a)
  const right = new TextEncoder().encode(b)
  if (left.length !== right.length) return false
  let diff = 0
  for (let index = 0; index < left.length; index++) diff |= left[index] ^ right[index]
  return diff === 0
}

async function readJsonBody(request: Request): Promise<Record<string, unknown>> {
  const chunks: Uint8Array[] = []
  let total = 0
  if (request.body) {
    const reader = request.body.getReader()
    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        total += value.byteLength
        if (total > browserPolicy.request.bodyBytes) { await reader.cancel(); throw new BrowserHttpError(413, 'bad_request', 'Request body exceeds the configured limit.') }
        chunks.push(value)
      }
    } finally { reader.releaseLock() }
  }
  const bytes = new Uint8Array(total)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length }
  const text = new TextDecoder().decode(bytes)
  if (!text) return {}
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new BrowserHttpError(400, 'bad_request', 'Expected a JSON body.')
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new BrowserHttpError(400, 'bad_request', 'Expected a JSON object.')
  }
  return value as Record<string, unknown>
}

function optionalNumber(value: unknown, field: string): number | undefined {
  if (value === undefined) return undefined
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new BrowserHttpError(400, 'bad_request', `${field} must be a number.`)
  return value
}

function requiredString(value: unknown, field: string, maxChars: number): string {
  if (typeof value !== 'string' || value.length === 0) throw new BrowserHttpError(400, 'bad_request', `${field} is required.`)
  if (value.length > maxChars) throw new BrowserHttpError(400, 'bad_request', `${field} exceeds the configured limit.`)
  return value
}

function validSessionId(id: string): string {
  if (!SESSION_ID_RE.test(id) || id.length > browserPolicy.request.sessionIdChars) {
    throw new BrowserHttpError(400, 'bad_request', `Session id must be 1-${browserPolicy.request.sessionIdChars} characters of [A-Za-z0-9._:-].`)
  }
  return id
}

export type HandlerOptions = { token: string; pool: BrowserPool }

export function createHandler({ token, pool }: HandlerOptions) {
  return async function handle(request: Request): Promise<Response> {
    const url = new URL(request.url)

    if (request.method === 'GET' && url.pathname === '/health') {
      return json(pool.health())
    }

    if (!constantTimeEqual(request.headers.get('authorization') ?? '', `Bearer ${token}`)) {
      return errorResponse(401, 'unauthorized', 'Missing or invalid bearer token.')
    }

    try {
      if (request.method === 'GET' && url.pathname === '/sessions') {
        return json(pool.listSessions())
      }

      const actionMatch = request.method === 'POST' ? url.pathname.match(SESSION_ACTION_RE) : null
      if (actionMatch) {
        const id = validSessionId(decodeURIComponent(actionMatch[1]))
        const action = actionMatch[2]
        const body = await readJsonBody(request)

        switch (action) {
          case 'search': {
            const query = requiredString(body.query, 'query', browserPolicy.request.queryChars)
            const limit = optionalNumber(body.limit, 'limit')
            return json(await runSearch(pool, id, query, limit))
          }
          case 'open': {
            const pageUrl = requiredString(body.url, 'url', browserPolicy.request.urlChars)
            return json(await runOpen(pool, id, pageUrl))
          }
          case 'read': {
            const offset = optionalNumber(body.offset, 'offset')
            const length = optionalNumber(body.length, 'length')
            return json(await runRead(pool, id, offset, length))
          }
          case 'find': {
            const text = requiredString(body.text, 'text', browserPolicy.request.findChars)
            const limit = optionalNumber(body.limit, 'limit')
            return json(await runFind(pool, id, text, limit))
          }
          case 'click': {
            const ref = optionalNumber(body.ref, 'ref')
            if (ref === undefined) throw new BrowserHttpError(400, 'bad_request', 'ref is required.')
            return json(await runClick(pool, id, ref))
          }
          case 'type': {
            const ref = optionalNumber(body.ref, 'ref')
            if (ref === undefined) throw new BrowserHttpError(400, 'bad_request', 'ref is required.')
            const text = requiredString(body.text, 'text', browserPolicy.request.typeChars)
            const submit = body.submit === undefined ? undefined : Boolean(body.submit)
            return json(await runType(pool, id, ref, text, submit))
          }
          case 'back':
            return json(await runBack(pool, id))
        }
      }

      if (request.method === 'DELETE') {
        const idMatch = url.pathname.match(SESSION_ONLY_RE)
        if (idMatch) {
          const id = validSessionId(decodeURIComponent(idMatch[1]))
          const closed = await pool.closeSession(id)
          return json({ closed })
        }
      }

      return errorResponse(404, 'not_found', 'Not found.')
    } catch (error) {
      if (error instanceof BrowserHttpError) return errorResponse(error.status, error.code, error.message)
      console.error('[browser]', error)
      return errorResponse(500, 'browser_failed', 'The browser service failed to handle the request.')
    }
  }
}
