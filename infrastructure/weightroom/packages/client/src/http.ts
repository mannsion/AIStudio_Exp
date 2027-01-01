import { WeightroomError } from './errors.ts'
import type { ApiError } from '../../server/src/contract.ts'

export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

export type HttpOptions = {
  baseUrl: string
  token?: string
  fetch: FetchLike
}

/** Query values: `undefined`/`null` are dropped, arrays repeat the key, everything else is `String()`-ed. */
export type QueryValue = string | number | boolean | undefined | null | readonly (string | number)[]
export type Query = Record<string, QueryValue>

/** Accepts any plain object (contract query types included) — unknown-shaped values are dropped, not stringified. */
export function toSearchParams(query?: Record<string, unknown>): URLSearchParams {
  const params = new URLSearchParams()
  if (!query) return params
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null) continue
    if (Array.isArray(value)) {
      for (const item of value) params.append(key, String(item))
    } else if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      params.append(key, String(value))
    }
  }
  return params
}

/**
 * `path` never starts with `/` — every caller in this package passes a root-relative
 * segment like `'api/health'`. With no `baseUrl`, the joined string is passed to
 * `fetch`/`EventSource` as-is, which resolves it against the page's own location
 * (`document.baseURI`), so the app works unmodified behind a stripped path prefix
 * (e.g. served at `/weightroom/` through a reverse proxy, embedded in an iframe).
 * With a `baseUrl` (Bun/CLI use), it's joined with exactly one `/`.
 */
function buildUrl(baseUrl: string, path: string, query?: Record<string, unknown>): string {
  const qs = toSearchParams(query).toString()
  const joined = baseUrl ? `${baseUrl}/${path}` : path
  return `${joined}${qs ? `?${qs}` : ''}`
}

export type RequestOptions = {
  method?: 'GET' | 'POST' | 'PATCH' | 'PUT' | 'DELETE'
  query?: Record<string, unknown>
  body?: unknown
  signal?: AbortSignal
  /** how to read a successful response; default 'json' */
  parse?: 'json' | 'text' | 'none'
}

/** One request against the weightroom HTTP API. Throws `WeightroomError` on any failure. */
export async function request<T>(http: HttpOptions, path: string, options: RequestOptions = {}): Promise<T> {
  const url = buildUrl(http.baseUrl, path, options.query)
  const headers: Record<string, string> = {}
  if (http.token) headers['authorization'] = `Bearer ${http.token}`
  if (options.body !== undefined) headers['content-type'] = 'application/json'

  let res: Response
  try {
    res = await http.fetch(url, {
      method: options.method ?? 'GET',
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      credentials: 'same-origin',
      signal: options.signal,
    })
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === 'AbortError') {
      throw new WeightroomError('Request aborted', { code: 'aborted', status: 0, cause })
    }
    throw new WeightroomError('Could not reach the weightroom server', { code: 'network', status: 0, cause })
  }

  if (!res.ok) {
    let code = `http_${res.status}`
    let message = res.statusText || `Request failed (${res.status})`
    try {
      const data = (await res.json()) as ApiError
      if (data?.error?.code) code = data.error.code
      if (data?.error?.message) message = data.error.message
    } catch {
      // body wasn't JSON (proxy error page, empty body, …) — keep the status text
    }
    throw new WeightroomError(message, { code, status: res.status })
  }

  if (options.parse === 'none' || res.status === 204) return undefined as T
  if (options.parse === 'text') return (await res.text()) as T
  const text = await res.text()
  return (text ? JSON.parse(text) : undefined) as T
}
