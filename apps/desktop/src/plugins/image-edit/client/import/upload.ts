import { errorMessage } from '~/lib/format'
import { withTabSession } from '~/lib/session/tab-session'
import { IMPORT_UPLOAD_URL, type ImportAdded } from '~/plugins/image-edit/contracts/import'
import type { PickedFile } from './files'
import { type ImportLimits, preparePicture } from './prepare'

/** What an upload run counted: the line the page shows. Plain numbers, so the page redraws only when one changes. */
export type UploadProgress = { total: number; done: number; added: number; duplicates: number; skipped: number }
export type UploadReport = { duplicates: { name: string; of: string }[]; skipped: { name: string; reason: string }[] }

async function failure(response: Response): Promise<string> {
  const body = await response.text().catch(() => '')
  return body.trim().slice(0, 300) || `The upload failed (${response.status}).`
}

/** Calls `fn` at most every `ms` (and once more at the end), keeping the newest value: progress never redraws per file. */
export function throttle<T>(fn: (value: T) => void, ms: number): { push(value: T): void; flush(): void } {
  let latest: T | undefined
  let has = false
  let timer: ReturnType<typeof setTimeout> | null = null
  const run = () => { timer = null; if (has) { has = false; fn(latest as T) } }
  return {
    push(value) { latest = value; has = true; if (!timer) timer = setTimeout(run, ms) },
    flush() { if (timer) { clearTimeout(timer); timer = null } run() },
  }
}

/**
 * Prepares and uploads `picked`, `concurrency` at a time. A file the server already has (`known`: SHA-256 to name) is
 * skipped before it is uploaded; the server decides the rest. A file that cannot come in is skipped with its reason and the
 * rest carry on. `onProgress` is called with every change (the caller batches it).
 */
export async function uploadPictures(picked: readonly PickedFile[], options: {
  limits: ImportLimits
  concurrency: number
  known(sha256: string): string | undefined
  onProgress(progress: UploadProgress): void
  signal?: AbortSignal
}): Promise<UploadReport> {
  const report: UploadReport = { duplicates: [], skipped: [] }
  const progress: UploadProgress = { total: picked.length, done: 0, added: 0, duplicates: 0, skipped: 0 }
  const seen = new Map<string, string>()
  const emit = () => options.onProgress({ ...progress })
  let next = 0
  emit()
  async function worker() {
    for (;;) {
      if (options.signal?.aborted) return
      const item = picked[next++]
      if (!item) return
      const name = item.file.name || 'Picture'
      try {
        const prepared = await preparePicture(item.file, options.limits)
        const already = options.known(prepared.sha256) ?? seen.get(prepared.sha256)
        if (already !== undefined) { report.duplicates.push({ name, of: already }); progress.duplicates++ } else {
          seen.set(prepared.sha256, name)
          const form = new FormData()
          form.set('image', prepared.png, 'picture.png')
          for (const [key, value] of Object.entries({
            name: prepared.name, folder: item.folder, format: prepared.format, bytes: prepared.bytes, sha256: prepared.sha256,
            width: prepared.width, height: prepared.height, taken: prepared.taken ?? '', camera: prepared.camera ?? '',
          })) form.set(key, String(value))
          const response = await fetch(withTabSession(IMPORT_UPLOAD_URL), { method: 'POST', body: form, signal: options.signal })
          if (!response.ok) throw new Error(await failure(response))
          const answer = await response.json() as ImportAdded
          if (answer.status === 'duplicate') { report.duplicates.push({ name, of: answer.picture.name }); progress.duplicates++ } else progress.added++
        }
      } catch (cause) {
        if (options.signal?.aborted) return
        report.skipped.push({ name, reason: errorMessage(cause) })
        progress.skipped++
      }
      progress.done++
      emit()
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(options.concurrency, picked.length)) }, worker))
  return report
}
