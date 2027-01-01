import { statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

function isFile(path: string): boolean {
  try { return statSync(path).isFile() } catch { return false }
}

function isDirectory(path: string): boolean {
  try { return statSync(path).isDirectory() } catch { return false }
}

/** The nearest folder at or above `start` that contains `relativePath`, or null. */
export function findUp(start: string, relativePath: string, kind: 'file' | 'directory' = 'file'): string | null {
  const test = kind === 'file' ? isFile : isDirectory
  let dir = resolve(start)
  while (true) {
    if (test(join(dir, relativePath))) return dir
    const parent = dirname(dir)
    if (parent === dir) return null
    dir = parent
  }
}

/** A repository folder (for example infrastructure/configuration/workflows/comfyui) at or above the working directory. */
export function findRepositoryPath(relativePath: string, start = process.cwd()): string | null {
  const owner = findUp(start, relativePath, 'directory')
  return owner ? join(owner, relativePath) : null
}
