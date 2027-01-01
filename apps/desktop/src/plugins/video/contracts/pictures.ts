import * as v from 'valibot'
import type { PictureLineage, StoredPicture } from '~/lib/pictures/types'

/**
 * The part of the Video plugin's pictures (src/lib/pictures/types.ts) Scratch and Scripts share: a Scratch bin
 * picture keeps its `StoredPicture` as `picture` in its own record, read back through `readStoredPicture`, and takes pictures
 * dropped on it as the same list of refs (`pictureRefsSchema`).
 */

const ORIGINS = new Set(['generated', 'edited', 'derived', 'frame', 'imported'])
const HOWS = new Set<PictureLineage['how']>(['copied', 'edited', 'derived', 'reference', 'frame', 'imported'])
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const text = (value: unknown): value is string => typeof value === 'string'

function readLineage(value: unknown): PictureLineage | null {
  if (!record(value) || !record(value.ref) || !text(value.ref.source) || !text(value.ref.ref) || !text(value.label)) return null
  if (!HOWS.has(value.how as PictureLineage['how']) || typeof value.at !== 'number') return null
  return { ref: { source: value.ref.source, ref: value.ref.ref }, label: value.label, how: value.how as PictureLineage['how'], at: value.at }
}

/**
 * The `picture` block of a stored record in its shape, or undefined when it is missing or damaged (the record then reads as
 * one from before pictures carried metadata). The vision and judge records are kept as they are when they say their state.
 */
export function readStoredPicture(value: unknown): StoredPicture | undefined {
  if (!record(value) || !record(value.origin) || !ORIGINS.has(value.origin.by as string) || !Array.isArray(value.lineage)) return undefined
  const origin = value.origin
  if (origin.by === 'imported' && !(text(origin.filename) && text(origin.folder) && text(origin.format) && text(origin.sha256) && typeof origin.bytes === 'number')) return undefined
  const lineage = value.lineage.map(readLineage)
  if (lineage.some((step) => step === null)) return undefined
  return {
    origin: origin as StoredPicture['origin'],
    lineage: lineage as PictureLineage[],
    ...record(value.vision) && text(value.vision.state) ? { vision: value.vision as unknown as NonNullable<StoredPicture['vision']> } : {},
    ...record(value.judge) && text(value.judge.state) ? { judge: value.judge as unknown as NonNullable<StoredPicture['judge']> } : {},
  }
}

/** `patch` merged over `current` (a key the patch leaves undefined keeps the current value). */
export function mergeStored(current: StoredPicture, patch: Partial<StoredPicture>): StoredPicture {
  const next = { ...current }
  for (const [key, value] of Object.entries(patch)) if (value !== undefined) (next as Record<string, unknown>)[key] = value
  return next
}

/** Pictures named by a drop or a pick, as the server functions take them (the ref is the source adapter's own handle). */
export const pictureRefsSchema = v.pipe(
  v.array(v.strictObject({ source: v.pipe(v.string(), v.minLength(1), v.maxLength(80)), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(400)) })),
  v.minLength(1), v.maxLength(24),
)
