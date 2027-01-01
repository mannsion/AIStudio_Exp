import { lstat, readdir, readFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { decodeSettingsDocument, MAX_SETTINGS_DOCUMENT_BYTES, MAX_SETTINGS_DOCUMENTS, MAX_SETTINGS_TOTAL_BYTES } from '../../lib/settings-engine/documents'
import { findRepositoryPath, findUp } from '../workspace-root'

export function defaultSettingsDirectory(start = process.cwd()): string {
  const configured = process.env.AISTUDIO_DEFAULT_SETTINGS_DIR?.trim()
  if (configured) return resolve(configured)
  const repository = findRepositoryPath(join('apps', 'desktop', 'defaultSettings'), start)
  if (repository) return repository
  const owner = findUp(dirname(fileURLToPath(import.meta.url)), 'defaultSettings', 'directory')
  const found = owner ? join(owner, 'defaultSettings') : null
  if (found) return found
  throw new Error('Cannot find apps/desktop/defaultSettings. Set AISTUDIO_DEFAULT_SETTINGS_DIR to its directory.')
}

/** Reads one bounded, validated source tree; links and unrelated files are never followed. */
export async function readDefaultSettings(directory: string): Promise<Record<string, string>> {
  const sources: Record<string, string> = Object.create(null)
  let total = 0
  async function walk(path: string, prefix: string) {
    const info = await lstat(path)
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error('The default settings directory must be a real directory.')
    for (const entry of await readdir(path, { withFileTypes: true })) {
      const child = join(path, entry.name)
      const relative = prefix ? `${prefix}/${entry.name}` : entry.name
      if (entry.isSymbolicLink()) throw new Error('Default settings cannot contain symbolic links.')
      if (entry.isDirectory()) await walk(child, relative)
      else if (entry.isFile()) {
        const stat = await lstat(child)
        if (stat.size > MAX_SETTINGS_DOCUMENT_BYTES) throw new Error('A default settings document exceeds the size limit.')
        const source = await readFile(child, 'utf8')
        const document = decodeSettingsDocument(relative, source)
        total += new TextEncoder().encode(document.source).byteLength
        if (Object.keys(sources).length >= MAX_SETTINGS_DOCUMENTS || total > MAX_SETTINGS_TOTAL_BYTES) throw new Error('Default settings exceed the source tree limit.')
        sources[relative] = document.source
      } else throw new Error('Default settings must contain only directories and document files.')
    }
  }
  await walk(resolve(directory), '')
  if (!Object.keys(sources).length) throw new Error('The default settings directory is empty.')
  return sources
}
