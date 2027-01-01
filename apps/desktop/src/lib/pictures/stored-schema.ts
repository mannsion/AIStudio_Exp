import * as v from 'valibot'
import type { StoredPicture } from './types'

/**
 * The `picture` block a plugin keeps in its record (src/lib/pictures/types.ts `StoredPicture`), for the plugin's validation
 * schema. The origin and lineage are checked closely; the vision and judge records are written by their own services and
 * checked only for their state, so a record from a newer analyzer still opens.
 */
const count = v.pipe(v.number(), v.finite(), v.minValue(0))
const pictureRef = v.strictObject({ source: v.pipe(v.string(), v.minLength(1)), ref: v.pipe(v.string(), v.minLength(1)) })
const origin = v.variant('by', [
  v.strictObject({ by: v.literal('generated') }),
  v.strictObject({ by: v.literal('edited') }),
  v.strictObject({ by: v.literal('derived') }),
  v.strictObject({ by: v.literal('frame') }),
  v.strictObject({
    by: v.literal('imported'), filename: v.string(), folder: v.string(), format: v.string(), bytes: count, width: count, height: count,
    sha256: v.string(), importedAt: count, taken: v.nullable(v.string()), camera: v.nullable(v.string()),
  }),
])
const lineageStep = v.strictObject({
  ref: pictureRef, label: v.string(), how: v.picklist(['copied', 'edited', 'derived', 'reference', 'frame', 'imported']), at: count,
})

const storedPictureShape = v.strictObject({
  origin,
  lineage: v.array(lineageStep),
  vision: v.optional(v.looseObject({ state: v.picklist(['pending', 'ready', 'failed', 'unavailable']) })),
  judge: v.optional(v.looseObject({ state: v.picklist(['pending', 'ready', 'failed', 'unavailable']), at: count })),
})
/** The block as a record schema field: checked as above, typed as the contract's `StoredPicture`. */
export const storedPictureSchema = v.pipe(storedPictureShape, v.transform((value) => value as unknown as StoredPicture))

/** The block as a record keeps it: the validated value typed as `StoredPicture`. */
export const parseStoredPicture = (value: unknown): StoredPicture => v.parse(storedPictureSchema, value) as unknown as StoredPicture
