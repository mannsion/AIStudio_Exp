import { rename } from 'node:fs/promises'
import { parseReference, referenceOf } from '../../core/mod.ts'
import type { MediaFetcher, ModelRecord, Sources } from '../../core/mod.ts'
import { removeQuiet, writeTextAtomic } from './atomic.ts'
import { dedupeImages, fetchMedia, fetchPage } from './install.ts'
import type { LibraryContext } from './library.ts'
import { cardPath, mediaDir } from './paths.ts'
import { readRecord, writeRecord } from './records.ts'

/**
 * Re-resolves a record's pinned source (same model, same version) and rebuilds its page, card,
 * description, triggerWords, tags, baseModel, license, creator, stats, nsfw and media from the
 * fresh source — keeping the user's overrides, notes, files, classification, links and origin.
 * The source and its page are fetched first and must both succeed (a resync never reports success
 * without a page); media is fetched beside the current media and swapped in only when something
 * arrived, so a failed resync (network down, the source removed the model) loses nothing stored.
 */
export async function resync(
  ctx: LibraryContext, id: string, options: { sources: Sources; media: MediaFetcher; signal: AbortSignal },
): Promise<ModelRecord> {
  const record = await readRecord(ctx.home, id)
  if (!record) throw new Error(`no such record: ${id}`)
  if (record.source.type === 'url' || record.source.type === 'local') throw new Error('This model has no remote source to resync from.')
  const source = options.sources[record.source.type]
  if (!source) throw new Error(`resync: no source configured for '${record.source.type}'`)

  const ref = parseReference(referenceOf(record.source))
  const resolution = await source.resolve(ref, options.signal)
  const { relPath: page, gallery } = await fetchPage(ctx, id, resolution, options.sources, options.signal)

  // Card: written beside the current one and only replaced once the new text exists.
  let card = record.card
  if (resolution.meta.card) {
    card = `cards/${id}.md`
    await writeTextAtomic(cardPath(ctx.home, id), resolution.meta.card)
  }

  // Media: fetched into a staging dir, swapped in only when something arrived (fetchMedia's own
  // best-effort skips — a refused host, an SVG badge — never fail this).
  const images = dedupeImages([...resolution.meta.images, ...gallery])
  const staging = `${id}.resync`
  await removeQuiet(mediaDir(ctx.home, staging), { recursive: true })
  const fetchedMedia = await fetchMedia(ctx.home, staging, images, options.media, options.signal)
  let media = record.media
  if (fetchedMedia.length > 0) {
    await removeQuiet(mediaDir(ctx.home, id), { recursive: true })
    await rename(mediaDir(ctx.home, staging), mediaDir(ctx.home, id))
    media = fetchedMedia.map((item) => ({ ...item, path: item.path.replace(`media/${staging}/`, `media/${id}/`) }))
  } else {
    await removeQuiet(mediaDir(ctx.home, staging), { recursive: true })
  }

  const updated: ModelRecord = {
    ...record,
    card,
    page,
    description: resolution.meta.description,
    triggerWords: resolution.meta.triggerWords,
    tags: resolution.meta.tags,
    baseModel: resolution.meta.baseModel,
    license: resolution.meta.license,
    creator: resolution.meta.creator,
    stats: resolution.meta.stats,
    nsfw: resolution.meta.nsfw,
    media,
    updatedAt: new Date().toISOString(),
  }
  await writeRecord(ctx.home, updated)
  return updated
}
