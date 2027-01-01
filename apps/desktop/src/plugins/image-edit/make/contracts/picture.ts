import * as v from 'valibot'
import { agentIdSchema } from '~/lib/agents/validation'
import type { PictureRef, StoredPicture } from '~/lib/pictures/types'

/**
 * Make images as pictures (src/lib/pictures/types.ts): the source name, a picture's ref (`<sessionId>/<imageId>`) and
 * the shape of the `picture` block kept in an image's metadata.json.
 */
export const SCRATCH_PICTURE_SOURCE = 'scratch-image'

export const scratchPictureRef = (sessionId: string, imageId: string): PictureRef => ({ source: SCRATCH_PICTURE_SOURCE, ref: `${sessionId}/${imageId}` })

/** The session and image a scratch-image ref names, or null when it is not one. */
export function parseScratchPictureRef(ref: PictureRef): { sessionId: string; imageId: string } | null {
  if (ref.source !== SCRATCH_PICTURE_SOURCE) return null
  const [sessionId, imageId, ...rest] = ref.ref.split('/')
  return !rest.length && v.is(agentIdSchema, sessionId) && v.is(agentIdSchema, imageId) ? { sessionId, imageId } : null
}

const text = v.pipe(v.string(), v.minLength(1))
const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))
const pictureRefSchema = v.strictObject({ source: text, ref: text })

/**
 * The stored block as metadata.json holds it. The vision and judge records are written by their own services and checked
 * only for the part this record depends on (their state), so a newer record shape never makes an image unreadable.
 */
export const storedPictureSchema: v.GenericSchema<StoredPicture> = v.strictObject({
  origin: v.variant('by', [
    v.strictObject({ by: v.literal('generated') }),
    v.strictObject({ by: v.literal('edited') }),
    v.strictObject({ by: v.literal('derived') }),
    v.strictObject({ by: v.literal('frame') }),
    v.strictObject({
      by: v.literal('imported'), filename: v.string(), folder: v.string(), format: v.string(),
      bytes: v.number(), width: v.number(), height: v.number(), sha256: v.string(), importedAt: timestamp,
      taken: v.nullable(v.string()), camera: v.nullable(v.string()),
    }),
  ]),
  lineage: v.array(v.strictObject({ ref: pictureRefSchema, label: v.string(), how: v.picklist(['copied', 'edited', 'derived', 'reference', 'frame', 'imported']), at: timestamp })),
  vision: v.optional(v.looseObject({ version: v.literal(1), state: v.picklist(['pending', 'ready', 'failed', 'unavailable']) })),
  judge: v.optional(v.looseObject({ state: v.picklist(['pending', 'ready', 'failed', 'unavailable']), at: timestamp })),
}) as unknown as v.GenericSchema<StoredPicture>
