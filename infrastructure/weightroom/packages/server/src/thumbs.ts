import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { MediaFetcher } from '../../core/src/ports.ts'

/**
 * Remote images for search results, fetched once through the media fetcher
 * (allowlisted hosts, size cap) and kept on disk under `<home>/cache/thumbs`,
 * so the UI never hot-links third-party URLs.
 */
export function createThumbCache(dir: string, fetchMedia: MediaFetcher) {
  const pending = new Map<string, Promise<{ bytes: Uint8Array; contentType: string }>>()

  async function key(url: string) {
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(url))
    return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
  }

  async function load(url: string, signal?: AbortSignal) {
    const name = await key(url)
    const file = join(dir, name)
    try {
      const [bytes, meta] = await Promise.all([new Uint8Array(await readFile(file)), readFile(`${file}.type`, 'utf8')])
      return { bytes, contentType: meta.trim() }
    } catch {
      // not cached yet
    }
    const fetched = await fetchMedia(url, signal)
    await mkdir(dir, { recursive: true })
    await writeFile(`${file}.tmp`, fetched.bytes)
    await rename(`${file}.tmp`, file)
    await writeFile(`${file}.type`, fetched.contentType, 'utf8')
    return fetched
  }

  return {
    get(url: string, signal?: AbortSignal) {
      let request = pending.get(url)
      if (!request) {
        request = load(url, signal).finally(() => pending.delete(url))
        pending.set(url, request)
      }
      return request
    },
  }
}
