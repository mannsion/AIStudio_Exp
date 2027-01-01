import type { Http } from './http.ts'
import { HttpError, snippet } from './errors.ts'

/** Fetches a remote image/video through the shared HTTP layer, size-capped. Matches `ports.ts` MediaFetcher. */
export type MediaFetcher = (url: string, signal?: AbortSignal) => Promise<{ bytes: Uint8Array; contentType: string }>

export type MediaFetcherOptions = {
  /** Hostnames allowed to be fetched. Supports a leading `*.` wildcard (`*.hf.co`) and a trailing `*`
   *  segment wildcard (`cdn-lfs*.huggingface.co`). */
  allowHosts: string[]
  /** Hard cap on response size, in bytes. */
  maxBytes: number
}

function hostAllowed(hostname: string, patterns: string[]): boolean {
  return patterns.some((pattern) => {
    if (pattern.startsWith('*.')) {
      const suffix = pattern.slice(1) // '.hf.co'
      return hostname.endsWith(suffix) && hostname.length > suffix.length
    }
    if (pattern.includes('*')) {
      const [prefix, suffix] = pattern.split('*', 2)
      return hostname.startsWith(prefix) && hostname.endsWith(suffix) && hostname.length >= prefix.length + suffix.length
    }
    return hostname === pattern
  })
}

export function createMediaFetcher(http: Http, options: MediaFetcherOptions): MediaFetcher {
  return async (url: string, signal?: AbortSignal) => {
    const target = new URL(url)
    if (!hostAllowed(target.hostname, options.allowHosts)) {
      throw new Error(`media host '${target.hostname}' is not allowlisted`)
    }
    const response = await http.request(url, { signal, retry: true })
    if (!response.ok) {
      throw new HttpError(response.status, url, await snippet(response))
    }
    const contentType = response.headers.get('content-type') ?? ''
    if (!contentType.startsWith('image/') && !contentType.startsWith('video/')) {
      await response.body?.cancel().catch(() => {})
      throw new Error(`media at '${target.hostname}' has unsupported content-type '${contentType}'`)
    }
    const len = response.headers.get('content-length')
    if (len && Number(len) > options.maxBytes) {
      await response.body?.cancel().catch(() => {})
      throw new Error(`media exceeds ${options.maxBytes} byte limit`)
    }
    if (!response.body) return { bytes: new Uint8Array(0), contentType }
    const reader = response.body.getReader()
    const chunks: Uint8Array[] = []
    let total = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.byteLength
      if (total > options.maxBytes) {
        await reader.cancel().catch(() => {})
        throw new Error(`media exceeds ${options.maxBytes} byte limit`)
      }
      chunks.push(value)
    }
    const bytes = new Uint8Array(total)
    let offset = 0
    for (const chunk of chunks) {
      bytes.set(chunk, offset)
      offset += chunk.byteLength
    }
    return { bytes, contentType }
  }
}
