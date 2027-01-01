import type { PictureLineage, PictureMetadata, PictureOrigin, PictureRef, StoredPicture } from './types'

/**
 * How metadata moves: a copy of a picture into another place keeps everything it knows (where it came
 * from, its vision and judge records, never run again) and adds one lineage step; a picture a run makes from others starts
 * fresh (vision runs on it as it is saved) with those others in its lineage. Pure.
 */

/** The stored block of a picture copied (dropped, sent, picked) from `source`. */
export function copiedPicture(source: PictureMetadata, at: number): StoredPicture {
  return {
    origin: source.origin,
    lineage: [...source.lineage, { ref: source.ref, label: source.label, how: 'copied', at }],
    ...(source.vision ? { vision: source.vision } : {}),
    ...(source.judge ? { judge: source.judge } : {}),
  }
}

/** The stored block of a picture a run made: `origin` says what kind of run, `from` the pictures it started from (the first is the one it changed), `how` each one's part. */
export function madePicture(origin: Exclude<PictureOrigin, { by: 'imported' }>, from: readonly { ref: PictureRef; label: string; how: PictureLineage['how'] }[], at: number): StoredPicture {
  return { origin, lineage: from.map((item) => ({ ref: item.ref, label: item.label, how: item.how, at })) }
}

/** What a record from before pictures carried metadata reads as: made by the plugin's own operation, nothing known about where from. */
export function defaultStoredPicture(by: Exclude<PictureOrigin['by'], 'imported'>): StoredPicture {
  return { origin: { by } as Exclude<PictureOrigin, { by: 'imported' }>, lineage: [] }
}
