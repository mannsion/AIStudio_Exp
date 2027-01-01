import { classify, type Claim, type Inspection, type ModelRecord, type ProgressSink, sourceModelKey } from '../../core/mod.ts'
import { defaultViewLink } from '../../core/src/views.ts'
import { inspect } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { hashFile } from '../../transfer/mod.ts'
import type { LibraryContext } from './library.ts'
import { resolvePath } from './paths.ts'
import { readAllRecords, readRecord, writeRecord } from './records.ts'
import { predictionFieldsOf } from './summary.ts'

/** Claims a file's own header makes (tensor signatures, safetensors/GGUF metadata); re-read on every verify. */
const HEADER_CLAIM = /^(?:signature|metadata|gguf):/

/**
 * The record classified again from its files' headers as they read now (the source, name and placement claims it
 * was installed with are kept), so a better reader reaches models already in the library. A view link that was the
 * default for the old kind and family follows the new one; a link someone chose stays.
 */
async function reclassified(ctx: LibraryContext, record: ModelRecord): Promise<ModelRecord> {
  const inspections: { size: number; inspection: Inspection }[] = []
  for (const file of record.files) {
    if (file.format !== 'safetensors' && file.format !== 'gguf') continue
    const reader = await fileReader(resolvePath(ctx.home, file.path)).catch(() => undefined)
    if (!reader) continue
    try {
      inspections.push({ size: file.size ?? 0, inspection: await inspect(reader) })
    } catch {
      // an unreadable header just means fewer claims
    } finally {
      reader.close()
    }
  }
  if (!inspections.length) return record
  const primary = inspections.reduce((a, b) => (b.size > a.size ? b : a)).inspection
  const claims: Claim[] = [...record.classification.claims.filter((claim) => !HEADER_CLAIM.test(claim.from)), ...inspections.flatMap((item) => item.inspection.claims)]
  const curatedSource = record.source.type === 'civitai' ? { source: sourceModelKey('civitai', String(record.source.modelId)) } : {}
  const classification = classify(claims, { overrides: record.overrides, precision: primary.precision ?? null, format: record.classification.format === 'diffusers' ? 'diffusers' : primary.format, ...curatedSource })
  const was = (link: ModelRecord['links'][number]) => {
    const fallback = defaultViewLink({ kind: record.classification.kind, family: record.classification.family, fileName: link.name.split('/').pop()!, familyDirs: ctx.config.familyDirs })
    return fallback.view === link.view && fallback.folder === link.folder && fallback.name === link.name
  }
  const links = record.links.map((link) => was(link) ? defaultViewLink({ kind: classification.kind, family: classification.family, fileName: link.name.split('/').pop()!, familyDirs: ctx.config.familyDirs }) : link)
  // a re-read header refreshes the prediction fields; a header that is not read leaves the record's own as they were
  return { ...record, classification, links, ...(primary.prediction ? predictionFieldsOf(classification.kind, primary.prediction) : {}) }
}

export async function verify(
  ctx: LibraryContext,
  ids: string[] | 'all',
  options: { progress: ProgressSink; signal: AbortSignal },
): Promise<{ ok: string[]; failed: { id: string; error: string }[]; relinked: string[] }> {
  const targetIds = ids === 'all' ? (await readAllRecords(ctx.home)).map((r) => r.id) : ids
  const ok: string[] = []
  const failed: { id: string; error: string }[] = []
  const relinked: string[] = []

  let filesDone = 0
  const filesTotal = targetIds.length

  for (const id of targetIds) {
    options.signal.throwIfAborted()
    const record = await readRecord(ctx.home, id)
    if (!record) {
      failed.push({ id, error: 'record not found' })
      continue
    }
    let recordOk = true
    let firstError: string | undefined
    let filled = false
    const files = record.files.map((file) => ({ ...file }))
    for (const file of files) {
      if (!file.sha256) {
        // a file imported without a hash (or before pickles were hashed): record it now
        if (file.format === 'diffusers' || file.format === 'folder') continue
        options.progress({ stage: 'hashing', current: file.name, filesDone, filesTotal })
        try {
          file.sha256 = await hashFile(resolvePath(ctx.home, file.path), { signal: options.signal })
          filled = true
        } catch (err) {
          recordOk = false
          firstError ??= `${file.name}: ${err instanceof Error ? err.message : String(err)}`
        }
        continue
      }
      options.progress({ stage: 'verifying', current: file.name, filesDone, filesTotal })
      try {
        const got = await hashFile(resolvePath(ctx.home, file.path), { signal: options.signal })
        if (got !== file.sha256) {
          recordOk = false
          firstError ??= `${file.name}: sha256 mismatch (expected ${file.sha256}, got ${got})`
        }
      } catch (err) {
        recordOk = false
        firstError ??= `${file.name}: ${err instanceof Error ? err.message : String(err)}`
      }
    }
    filesDone++
    if (recordOk) {
      options.progress({ stage: 'verifying', current: record.name, filesDone, filesTotal })
      const classified = await reclassified(ctx, { ...record, ...(filled ? { files } : {}) })
      if (JSON.stringify(classified.links) !== JSON.stringify(record.links)) relinked.push(id)
      const updated = { ...classified, verifiedAt: new Date().toISOString() }
      await writeRecord(ctx.home, updated)
      ctx.indexDb.upsertRecord(updated)
      ok.push(id)
    } else {
      failed.push({ id, error: firstError ?? 'verification failed' })
    }
  }

  options.progress({ stage: 'done', filesDone, filesTotal })
  return { ok, failed, relinked }
}
