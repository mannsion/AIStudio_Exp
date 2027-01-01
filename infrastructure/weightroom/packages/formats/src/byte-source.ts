/**
 * Adapts a source's `ByteSource` (an authenticated, ranged-GET-capable remote body) to the plain
 * `RangeReader` the header readers use, so `inspect()` can run as a download preflight before any
 * byte is written to disk (docs/design.md §7: "preflight: safetensors header / GGUF header from
 * two range reads").
 */

import type { ByteSource, RangeReader } from '../../core/src/ports.ts'

export function byteSourceReader(source: ByteSource): RangeReader {
  return {
    name: source.name,
    size: source.size,
    async read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
      const end = offset + length - 1
      const res = await source.get({ start: offset, end }, signal ?? new AbortController().signal)
      if (!res.body && !res.ok) {
        throw new Error(`${source.name}: range read [${offset}-${end}] failed with HTTP ${res.status}`)
      }
      if (res.status !== 200 && res.status !== 206 && !res.ok) {
        throw new Error(`${source.name}: range read [${offset}-${end}] failed with HTTP ${res.status}`)
      }
      // never buffer more than asked: a server that ignores the Range header sends the whole file (200, not 206), which
      // for a model is tens of gigabytes; read only up to the window's end and cancel the rest of the body
      const skip = res.status === 200 ? offset : 0
      return await readWindow(res, skip, length, source.name)
    },
  }
}

/** The `length` bytes after the first `skip` of a response body, read as a stream and cancelled once they are in. */
async function readWindow(res: Response, skip: number, length: number, name: string): Promise<Uint8Array> {
  if (!res.body) return new Uint8Array(0)
  const out = new Uint8Array(length)
  const reader = res.body.getReader()
  let seen = 0
  let filled = 0
  try {
    while (filled < length) {
      const { done, value } = await reader.read()
      if (done) break
      const from = Math.max(0, skip - seen)
      seen += value.length
      if (from >= value.length) continue
      const take = value.subarray(from, from + (length - filled))
      out.set(take, filled)
      filled += take.length
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
  if (filled === 0 && length > 0 && seen <= skip) throw new Error(`${name}: the response ended before byte ${skip}`)
  return filled === length ? out : out.subarray(0, filled)
}
