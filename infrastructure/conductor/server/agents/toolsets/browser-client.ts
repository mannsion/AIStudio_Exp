import type { ConductorPolicy } from '../../../contracts/policy.ts'
import type { BrowserServiceConfig } from '../../types.ts'

/**
 * HTTP client for the browser service (infrastructure/browser). The response
 * types are the parts of its contract (infrastructure/browser/server/types.ts)
 * these tools read; they are declared here so the proxy image does not need the
 * other service's files, and tests/browser-tools.test.ts checks they still match.
 */
export type PageView = { url: string; title: string; status: number | null; content: string; offset: number; total: number; nextOffset: number | null }
export type SearchResult = { query: string; results: { title: string; url: string; snippet: string }[] }
export type FindResult = { url: string; matches: { offset: number; excerpt: string }[]; total: number }

export class BrowserServiceError extends Error {
  constructor(readonly status: number, readonly code: string, message: string) {
    super(message)
    this.name = 'BrowserServiceError'
  }
}

export function createBrowserClient(config: BrowserServiceConfig, policy: Pick<ConductorPolicy['browserTools'], 'requestTimeoutMs' | 'closeTimeoutMs'>) {
  async function call<T>(method: string, path: string, body: unknown, signal?: AbortSignal, timeoutMs = policy.requestTimeoutMs): Promise<T> {
    if (timeoutMs > 0) signal = AbortSignal.any([...(signal ? [signal] : []), AbortSignal.timeout(timeoutMs)])
    let response: Response
    try {
      response = await fetch(`${config.baseUrl.replace(/\/+$/, '')}${path}`, {
        method, signal,
        headers: { authorization: `Bearer ${config.token}`, 'content-type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
      })
    } catch (error) {
      if (signal?.aborted) throw error
      throw new BrowserServiceError(0, 'unreachable', "The browser service isn't running. Start it from runtime setup.")
    }
    if (response.ok) return await response.json() as T
    const failure = await response.json().catch(() => null) as { error?: { code?: string; message?: string } } | null
    throw new BrowserServiceError(response.status, failure?.error?.code ?? 'error', failure?.error?.message ?? `The browser service answered ${response.status}.`)
  }
  const session = (id: string) => `/sessions/${encodeURIComponent(id)}`
  return {
    search: (id: string, query: string, signal?: AbortSignal) => call<SearchResult>('POST', `${session(id)}/search`, { query }, signal),
    open: (id: string, url: string, signal?: AbortSignal) => call<PageView>('POST', `${session(id)}/open`, { url }, signal),
    read: (id: string, offset: number | undefined, length: number | undefined, signal?: AbortSignal) =>
      call<PageView>('POST', `${session(id)}/read`, { ...(offset === undefined ? {} : { offset }), ...(length === undefined ? {} : { length }) }, signal),
    find: (id: string, text: string, signal?: AbortSignal) => call<FindResult>('POST', `${session(id)}/find`, { text }, signal),
    click: (id: string, ref: number, signal?: AbortSignal) => call<PageView>('POST', `${session(id)}/click`, { ref }, signal),
    type: (id: string, ref: number, text: string, submit: boolean, signal?: AbortSignal) => call<PageView>('POST', `${session(id)}/type`, { ref, text, submit }, signal),
    back: (id: string, signal?: AbortSignal) => call<PageView>('POST', `${session(id)}/back`, {}, signal),
    close: (id: string) => call<{ closed: boolean }>('DELETE', session(id), undefined, undefined, policy.closeTimeoutMs),
  }
}

export type BrowserClient = ReturnType<typeof createBrowserClient>
