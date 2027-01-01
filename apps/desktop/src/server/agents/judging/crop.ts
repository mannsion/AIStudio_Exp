import { decodePng, encodePng, fitWithin, type Raster } from '~/server/image-runs/thumbnail'

/**
 * Crops for judging one feature of a picture: the rectangle around a mask's white (the feature), with a margin, so the
 * judge looks at the feature and not the whole scene. Pure; PNGs the thumbnail codec cannot decode give no crop.
 */

export type CropBox = { x: number; y: number; width: number; height: number }

/** The mask's white pixels (above 127 in its first channel), as a fraction of the picture, and their bounding box in the mask's own pixels. */
export function maskBounds(mask: Raster): { box: CropBox; coverage: number } | null {
  let minX = mask.width, minY = mask.height, maxX = -1, maxY = -1, count = 0
  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      if (mask.data[(y * mask.width + x) * mask.channels] <= 127) continue
      count++
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }
  if (!count) return null
  return { box: { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }, coverage: count / (mask.width * mask.height) }
}

/** A mask's box on a picture of another size, grown by `margin` of its own size on every side and kept inside the picture. */
export function boxOnPicture(box: CropBox, mask: { width: number; height: number }, picture: { width: number; height: number }, margin: number): CropBox {
  const sx = picture.width / mask.width
  const sy = picture.height / mask.height
  const growX = box.width * sx * margin
  const growY = box.height * sy * margin
  const x = Math.max(0, Math.floor(box.x * sx - growX))
  const y = Math.max(0, Math.floor(box.y * sy - growY))
  const right = Math.min(picture.width, Math.ceil((box.x + box.width) * sx + growX))
  const bottom = Math.min(picture.height, Math.ceil((box.y + box.height) * sy + growY))
  return { x, y, width: Math.max(1, right - x), height: Math.max(1, bottom - y) }
}

/** The rectangle of a raster as a raster. */
export function cropRaster(source: Raster, box: CropBox): Raster {
  const width = Math.min(box.width, source.width - box.x)
  const height = Math.min(box.height, source.height - box.y)
  const data = new Uint8Array(width * height * source.channels)
  for (let y = 0; y < height; y++) {
    const from = ((box.y + y) * source.width + box.x) * source.channels
    data.set(source.data.subarray(from, from + width * source.channels), y * width * source.channels)
  }
  return { width, height, channels: source.channels, data }
}

export type FeatureCrop = { png: Uint8Array; box: CropBox; coverage: number }

/**
 * The picture cropped to the mask's feature (both PNG bytes), the crop's longest side capped at `edge`; null when either
 * cannot be decoded or the mask is empty. `box` is where the crop sits on the picture (reuse it with `cropWithBox` on
 * another picture of the same shape, e.g. an ablation render, to judge the same region).
 */
export function cropToMask(picture: Uint8Array, mask: Uint8Array, options: { margin: number; edge: number }): FeatureCrop | null {
  const raster = decodePng(picture)
  const maskRaster = decodePng(mask)
  if (!raster || !maskRaster) return null
  const bounds = maskBounds(maskRaster)
  if (!bounds) return null
  const box = boxOnPicture(bounds.box, maskRaster, raster, options.margin)
  return { png: encodePng(fitWithin(cropRaster(raster, box), options.edge)), box, coverage: bounds.coverage }
}

/** The same region of another picture (of the picture's shape), capped like `cropToMask`; null when it cannot be decoded. */
export function cropWithBox(picture: Uint8Array, box: CropBox, edge: number): Uint8Array | null {
  const raster = decodePng(picture)
  if (!raster) return null
  const clipped: CropBox = { x: Math.min(box.x, raster.width - 1), y: Math.min(box.y, raster.height - 1), width: box.width, height: box.height }
  return encodePng(fitWithin(cropRaster(raster, clipped), edge))
}
