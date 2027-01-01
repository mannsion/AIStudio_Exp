import { alphaBounds, blurAlpha, cropRgba, decodeRgba, encodeRgba, growBox, maskAlpha, polygonAlpha, resizeRgba, type Box, type Point, type Rgba, withAlpha } from './raster'

export * from './raster'
export { SEGMENT_STAGE, SEGMENT_WORKFLOW, segmentPrepare, segmentRequest, type SegmentInput } from './phrase'

/**
 * Cutouts: an object lifted out of a picture as an RGBA PNG, cropped to the object, to be laid
 * over a base in Compose's staging canvas or kept as a prop's cutout. Two ways to say what the object is: an outline (the
 * polygon the vision service found, `VisionObject.polygon`) or a phrase SAM 3.1 finds ("the lamp", `./phrase.ts`, the same
 * run Model Studio's Dissect makes), whose mask this turns into the cutout.
 */
export type Cutout = {
  /** The RGBA PNG, cropped to the object (and a small margin). */
  png: Uint8Array
  width: number
  height: number
  /** Where the cutout sat in the source picture. */
  box: Box
}

/** A margin around the object, so its soft edge is not cut off: 1% of the picture's longer side, at least 2 pixels. */
const marginOf = (picture: Rgba) => Math.max(2, Math.round(Math.max(picture.width, picture.height) * 0.01))

function decoded(png: Uint8Array, what: string): Rgba {
  const picture = decodeRgba(png)
  if (!picture) throw new Error(`The ${what} cannot be read: cutouts work on 8-bit PNG pictures.`)
  return picture
}

function finish(picture: Rgba, alpha: Uint8Array, margin?: number): Cutout {
  const bounds = alphaBounds(alpha, picture.width, picture.height)
  if (!bounds) throw new Error('Nothing to cut out: the outline or phrase matched no pixels of this picture.')
  const box = growBox(bounds, margin ?? marginOf(picture), picture)
  const cut = cropRgba(withAlpha(picture, alpha), box)
  return { png: encodeRgba(cut), width: box.width, height: box.height, box }
}

/** The object inside `polygon` (pixels of the source picture): the outline is filled with anti-aliased edges. */
export function cutoutFromOutline(source: Uint8Array, polygon: readonly Point[], options: { margin?: number } = {}): Cutout {
  const picture = decoded(source, 'picture')
  return finish(picture, polygonAlpha(picture.width, picture.height, polygon), options.margin)
}

/**
 * The object a mask picks out (white is the object, as SAM's mask comes): read at the source's size and softened by a pixel,
 * since a segmentation mask has hard steps.
 */
export function cutoutFromMask(source: Uint8Array, mask: Uint8Array, options: { margin?: number } = {}): Cutout {
  const picture = decoded(source, 'picture')
  const alpha = maskAlpha(resizeRgba(decoded(mask, 'mask'), picture.width, picture.height))
  return finish(picture, blurAlpha(alpha, picture.width, picture.height, 1), options.margin)
}
