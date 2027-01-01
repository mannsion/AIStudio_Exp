import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

/** Persisted resume state for one in-flight transfer, keyed by `destId(dest)`. */
export type PartialState = {
  schema: 1
  dest: string
  /** total size in bytes; null when the source size was unknown at start (single-stream mode) */
  size: number | null
  rangeSize: number
  /** completion bitmap, one entry per range (meaningless in single-stream mode) */
  ranges: boolean[]
  mode: 'ranged' | 'single'
  createdAt: string
  updatedAt: string
}

/** Atomic write: tmp file in the same directory, then rename. */
export async function writeJsonAtomic(path: string, data: unknown): Promise<void> {
  const dir = dirname(path)
  await mkdir(dir, { recursive: true })
  const tmp = `${path}.${crypto.randomUUID()}.tmp`
  await writeFile(tmp, JSON.stringify(data), 'utf8')
  await rename(tmp, path)
}

export async function readJson<T>(path: string): Promise<T | null> {
  try {
    const text = await readFile(path, 'utf8')
    return JSON.parse(text) as T
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') return null
    throw err
  }
}

export async function removeQuiet(path: string): Promise<void> {
  try {
    await rm(path, { force: true })
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err
  }
}
