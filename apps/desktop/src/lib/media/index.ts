import type { MediaLineage, StoredMedia } from './types'
import type { MediaRef } from './types'

/**
 * The media record's pure side, as `src/lib/pictures/` is for pictures: reading a stored block
 * back in its shape, merging a patch into it, and what a copy keeps. A clip or audio file travels with its `StoredMedia`.
 */
export type { AudioAnalysis, ClipAnalysis, DraggedMedia, MediaLineage, MediaRef, StoredMedia } from './types'
export { MEDIA_MIME } from './types'

const ORIGINS = new Set<StoredMedia['origin']['by']>(['generated', 'cut', 'rendered', 'imported', 'recorded'])
const HOWS = new Set<MediaLineage['how']>(['copied', 'cut', 'rendered', 'derived', 'imported'])
const STATES = new Set(['pending', 'ready', 'failed'])
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const text = (value: unknown): value is string => typeof value === 'string'

function readLineage(value: unknown): MediaLineage | null {
  if (!record(value) || !record(value.ref) || !text(value.ref.source) || !text(value.ref.ref) || !text(value.label)) return null
  if (!HOWS.has(value.how as MediaLineage['how']) || typeof value.at !== 'number') return null
  return { ref: { source: value.ref.source, ref: value.ref.ref }, label: value.label, how: value.how as MediaLineage['how'], at: value.at }
}

/**
 * The stored media block in its shape, or undefined when it is missing or damaged (the record then reads as one made before
 * media carried metadata). An analysis is kept as it is when it says its state.
 */
export function readStoredMedia(value: unknown): StoredMedia | undefined {
  if (!record(value) || !record(value.origin) || !ORIGINS.has(value.origin.by as StoredMedia['origin']['by']) || !text(value.origin.label) || typeof value.origin.at !== 'number') return undefined
  if (!Array.isArray(value.lineage)) return undefined
  const lineage = value.lineage.map(readLineage)
  if (lineage.some((step) => step === null)) return undefined
  const origin = value.origin
  return {
    origin: {
      by: origin.by as StoredMedia['origin']['by'], label: origin.label as string, at: origin.at as number,
      ...text(origin.filename) ? { filename: origin.filename } : {}, ...text(origin.sha256) ? { sha256: origin.sha256 } : {},
    },
    lineage: lineage as MediaLineage[],
    ...record(value.analysis) && STATES.has(value.analysis.state as string) && typeof value.analysis.at === 'number' ? { analysis: value.analysis as unknown as NonNullable<StoredMedia['analysis']> } : {},
  }
}

/** `patch` merged over `current`: a key the patch leaves undefined keeps the current value, and an analysis merges into the one there (the clip and audio readings it does not name stay). */
export function mergeStoredMedia(current: StoredMedia, patch: Partial<StoredMedia>): StoredMedia {
  const next: StoredMedia = { ...current }
  if (patch.origin !== undefined) next.origin = patch.origin
  if (patch.lineage !== undefined) next.lineage = patch.lineage
  if (patch.analysis !== undefined) next.analysis = { ...current.analysis, ...patch.analysis }
  return next
}

/** The stored block of media made by a run or cut here: where it came from is `origin`, with no lineage yet. */
export function madeMedia(by: StoredMedia['origin']['by'], label: string, at: number): StoredMedia {
  return { origin: { by, label, at }, lineage: [] }
}

/** The stored block of media copied from `source` (dropped, sent, picked): everything it knew, one more lineage step; the analysis is not run again. */
export function copiedMedia(source: StoredMedia, from: MediaRef, label: string, at: number): StoredMedia {
  return { ...source, lineage: [...source.lineage, { ref: from, label, how: 'copied', at }] }
}
