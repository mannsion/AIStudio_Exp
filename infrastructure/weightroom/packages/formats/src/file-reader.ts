/**
 * The one place in `packages/formats` that touches disk (Bun/Node file I/O) — exported separately
 * (`@weightroom/formats/file`) so `mod.ts` itself stays pure and browser-safe, per the brief and
 * `docs/design.md` §3 ("core and formats stay pure (no I/O) and browser-safe").
 */

import { open } from 'node:fs/promises'
import type { RangeReader } from '../../core/src/ports.ts'

export async function fileReader(path: string): Promise<RangeReader & { close(): void }> {
  const file = await open(path, 'r')
  const stat = await file.stat()
  let closed = false

  return {
    name: path,
    size: stat.size,
    async read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
      signal?.throwIfAborted()
      if (closed) throw new Error(`${path}: read after close`)
      const buf = new Uint8Array(length)
      let total = 0
      while (total < length) {
        const { bytesRead } = await file.read(buf, total, length - total, offset + total)
        if (bytesRead === 0) break // EOF: shorter than requested is fine, callers check the length they got
        total += bytesRead
      }
      return total === length ? buf : buf.subarray(0, total)
    },
    close(): void {
      if (closed) return
      closed = true
      void file.close().catch(() => {})
    },
  }
}
