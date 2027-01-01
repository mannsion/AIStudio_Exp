import { normalizeAccessPath } from '../access/path'

type AccessTarget =
  | { kind: 'serverFn'; meta?: { name?: string; filename?: string } }
  | { kind: 'request'; pathname: string }

export const EVENT_STREAM_PATH = '/api/events'

const entryPoints = new Map([
  ['src/lib/storage/api.ts', new Set(['getStorageCheck', 'setStorageRoot'])],
  ['src/lib/startup/api.ts', new Set(['getStartupStatus'])],
])

function requiresStorage(target: AccessTarget): boolean {
  if (target.kind === 'serverFn') {
    const meta = target.meta
    // This is compiler metadata, never a request header or user-provided function name.
    return !(typeof meta?.name === 'string' && typeof meta.filename === 'string' &&
      entryPoints.get(meta.filename.replaceAll('\\', '/'))?.has(meta.name))
  }
  // Match routing-equivalent API paths, including encoded separators and case-insensitive routes.
  const path = normalizeAccessPath(target.pathname)
  // The event stream guards itself: it forwards nothing but `resync` while storage is unavailable.
  if (path === EVENT_STREAM_PATH) return false
  return path === null || path === '/api' || path.startsWith('/api/')
}

type StorageStatus = { ok: true } | { ok: false; path: string }

/** A null decision continues to the route/function; every denial prevents its handler from running. */
export function createStorageAccess(deps: {
  check: () => Promise<StorageStatus>
  invalidate: () => void | Promise<void>
}) {
  const denied = async (message: string) => {
    // Cache maintenance must never turn a denied request into an allowed request or expose its error.
    try { await deps.invalidate() } catch { /* the response remains denied */ }
    return new Response(message, { status: 503, headers: {
      'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
    } })
  }
  return async (target: AccessTarget): Promise<Response | null> => {
    if (!requiresStorage(target)) return null
    let status: StorageStatus
    try {
      status = await deps.check()
      if (!status || typeof status.ok !== 'boolean') throw new Error('Invalid storage status.')
    } catch {
      return denied('Storage is unavailable.')
    }
    return status.ok ? null : denied(`Storage is unavailable: ${status.path}`)
  }
}

/** Runtime dependencies load only for protected server operations, never for the storage page. */
export const storageAccess = createStorageAccess({
  check: async () => (await import('../storage/service')).storage.check(),
  invalidate: async () => (await import('../settings-engine/service')).settingsEngine.invalidate(),
})

/** RPC callers need a serialized rejection; native forms need to return to the start screen. */
export function rejectStorageFunction(denied: Response, request: Request, response: {
  setStatus: (status: number) => void
  setHeader: (name: string, value: string) => void
}): never {
  response.setHeader('cache-control', 'no-store')
  if (request.headers.get('x-tsr-serverFn') === 'true') {
    response.setStatus(503)
    const error = new Error('Storage is unavailable.')
    error.name = 'StorageUnavailableError'
    throw error
  }
  throw new Response(null, { status: 303, headers: { location: '/', 'cache-control': 'no-store' } })
}
