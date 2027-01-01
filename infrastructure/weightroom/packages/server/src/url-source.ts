import type { Source } from '../../core/src/ports.ts'
import type { Format, RemoteFile, Resolution } from '../../core/src/types.ts'
import { type Http, rangedByteSource } from '../../http/mod.ts'

/**
 * A plain URL: one file from a host with no model API (a GitHub release, ModelScope). It has no page, no card and no
 * resync; what it is comes from the name and the placement the caller asked for, and `sha256`, when the caller knows it,
 * is checked against the bytes like any other source's.
 */

function formatOf(name: string): Format {
  const lower = name.toLowerCase()
  if (lower.endsWith('.safetensors')) return 'safetensors'
  if (lower.endsWith('.gguf')) return 'gguf'
  if (lower.endsWith('.onnx')) return 'onnx'
  if (/\.(bin|pt|ckpt|pth)$/.test(lower)) return 'pickle'
  return 'other'
}

/** The size, from a one-byte range: some hosts answer HEAD with an error, or with the size of a redirect. */
async function sizeOf(http: Http, url: string, signal?: AbortSignal): Promise<number | null> {
  const response = await http.request(url, { headers: { range: 'bytes=0-0' }, signal, retry: true })
  await response.body?.cancel().catch(() => {})
  if (!response.ok) throw new Error(`${url}: the host answered ${response.status}`)
  const total = response.headers.get('content-range')?.match(/\/(\d+)$/)?.[1]
  if (total) return Number(total)
  const length = response.status === 200 ? response.headers.get('content-length') : null
  return length ? Number(length) : null
}

export async function resolveUrl(http: Http, url: string, sha256: string | undefined, signal?: AbortSignal): Promise<Resolution> {
  const name = decodeURIComponent(new URL(url).pathname.split('/').filter(Boolean).at(-1) ?? 'model')
  const file: RemoteFile = { path: name, name, size: await sizeOf(http, url, signal), sha256: sha256 ?? null, format: formatOf(name), url }
  return {
    source: { type: 'url', url },
    name,
    kind: null,
    family: null,
    files: [file],
    selected: [name],
    meta: { triggerWords: [], tags: [], nsfw: false, images: [], url },
    claims: [],
  }
}

export function urlBytes(http: Http): Pick<Source, 'bytes'> {
  return { bytes: (file) => rangedByteSource(http, { name: file.name, size: file.size, sha256: file.sha256, url: () => file.url }) }
}
