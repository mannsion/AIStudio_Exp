import { lstat, open, rename, rm } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'

export function missingFile(error: unknown): boolean {
  return !!error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT'
}

/** Caller owns directory authorization; replacement never follows file symlinks. */
export async function writeAtomicJson(path: string, value: unknown, maxBytes: number) {
  const content = `${JSON.stringify(value, null, 2)}\n`
  await writeAtomicFile(path, content, maxBytes)
}

export async function writeAtomicFile(path: string, content: string | Uint8Array, maxBytes: number) {
  const size = typeof content === 'string' ? Buffer.byteLength(content) : content.byteLength
  if (size > maxBytes) throw new Error('Document exceeds the storage limit.')
  try {
    const stat = await lstat(path)
    if (stat.isSymbolicLink() || !stat.isFile()) throw new Error('Cannot replace a symlink or non-file JSON document.')
  } catch (error) {
    if (!missingFile(error)) throw error
  }
  const temporary = join(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  try {
    const handle = await open(temporary, 'wx', 0o600)
    try {
      if (typeof content === 'string') await handle.writeFile(content, 'utf8')
      else await handle.writeFile(content)
      await handle.sync()
    } finally { await handle.close() }
    await rename(temporary, path)
  } finally { await rm(temporary, { force: true }) }
}
