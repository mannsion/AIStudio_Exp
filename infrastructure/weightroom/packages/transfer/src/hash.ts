import { createHash } from 'node:crypto'
import { open } from 'node:fs/promises'

/** Streaming digest of a file on disk, optionally prefixed (used for git blob sha1). */
async function digestFile(
  path: string,
  algorithm: 'sha256' | 'sha1',
  options?: { prefix?: Uint8Array; onProgress?: (bytesDone: number, total: number) => void; signal?: AbortSignal },
): Promise<string> {
  const signal = options?.signal
  signal?.throwIfAborted()
  const file = await open(path, 'r')
  try {
    const total = (await file.stat()).size
    const hash = createHash(algorithm)
    if (options?.prefix) hash.update(options.prefix)
    let bytesDone = 0
    const buf = new Uint8Array(1024 * 1024)
    while (true) {
      signal?.throwIfAborted()
      const { bytesRead } = await file.read(buf, 0, buf.length, null)
      if (bytesRead === 0) break
      hash.update(buf.subarray(0, bytesRead))
      bytesDone += bytesRead
      options?.onProgress?.(bytesDone, total)
    }
    return hash.digest('hex')
  } finally {
    await file.close().catch(() => {})
  }
}

/** Streaming SHA-256 hex digest of a file. */
export function hashFile(
  path: string,
  options?: { onProgress?: (bytesDone: number, total: number) => void; signal?: AbortSignal },
): Promise<string> {
  return digestFile(path, 'sha256', options)
}

/** Git blob SHA-1: sha1("blob " + size + "\0" + content). */
export function gitBlobSha1(
  path: string,
  size: number,
  options?: { onProgress?: (bytesDone: number, total: number) => void; signal?: AbortSignal },
): Promise<string> {
  const prefix = new TextEncoder().encode(`blob ${size}\0`)
  return digestFile(path, 'sha1', { ...options, prefix })
}

/** Deterministic id for a destination path, used to name its partial/state/lock files. */
export function destId(dest: string): string {
  return createHash('sha256').update(dest, 'utf8').digest('hex')
}
