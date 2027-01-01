import type { Stats } from 'node:fs'
import { link, lstat, readFile, rename, rm, writeFile } from 'node:fs/promises'
import type { WeightroomRuntimePolicy } from '../../contracts/weightroom.ts'

export type BootstrapSession = { version: 1; session: string }
export async function readBootstrapSession(policy: WeightroomRuntimePolicy): Promise<BootstrapSession | null> {
  const path = `${policy.handoff.directory}/${policy.handoff.waiting}`
  let stat: Stats
  try { stat = await lstat(path) } catch (error) { if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return null; throw error }
  if (!stat.isFile() || stat.isSymbolicLink() || stat.size > policy.handoff.maxBytes || (stat.mode !== null && (stat.mode & 0o077) !== 0)) throw new Error('The model library startup marker is invalid.')
  const marker = JSON.parse(await readFile(path, 'utf8')) as BootstrapSession
  if (marker.version !== 1 || typeof marker.session !== 'string' || !/^[0-9a-f-]{36}$/i.test(marker.session)) throw new Error('The model library startup protocol is outdated. Retry to recreate its container.')
  return marker
}

/** Publish complete private bytes atomically; the receiving process never sees a partial write. */
export async function publishBootstrapFile(path: string, bytes: Uint8Array, exclusive = false) {
  const temporary = `${path}.${crypto.randomUUID()}.tmp`
  try {
    await writeFile(temporary, bytes, { mode: 0o600, flag: 'wx' })
    if (exclusive) { await link(temporary, path); await rm(temporary, { force: true }) }
    else await rename(temporary, path)
  } finally { await rm(temporary, { force: true }).catch(() => {}) }
}
