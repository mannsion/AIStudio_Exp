import { withTabSession } from '~/lib/session/tab-session'
import { uploadUrl } from '../../contracts/storage'
import type { ScriptsItem } from '../../contracts/types'

/**
 * Uploads files into a script's pool: one multipart request with a `file` part each (the server probes each and answers the items it
 * made). `target` says what they are for; it goes along as a `target` part holding JSON.
 */
export async function uploadScriptsFiles(sessionId: string, files: readonly File[], target: ScriptsItem['for'] | null): Promise<ScriptsItem[]> {
  const form = new FormData()
  for (const file of files) form.append('file', file, file.name)
  if (target) form.append('target', JSON.stringify(target))
  const response = await fetch(withTabSession(uploadUrl(sessionId)), { method: 'POST', body: form })
  if (!response.ok) throw new Error(await response.text() || `The upload failed (${response.status}).`)
  return await response.json() as ScriptsItem[]
}
