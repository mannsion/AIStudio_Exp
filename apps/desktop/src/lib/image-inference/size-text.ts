/**
 * Size text, the one format the size choosers share: "WxH" (a size), "a:b" (an aspect) or null (auto).
 * Replaces the copies in the forge panel (`parseSize`/`sizeText`), the hero prompt panel (`snapDimension`),
 * and the image-inference dialog's `snap`.
 */

export type SizeText = { kind: 'size'; width: number; height: number } | { kind: 'aspect'; width: number; height: number }

/** "2688x1536" / "2688×1536" → a size; "16:9" → an aspect (its parts as width and height); anything else → null. */
export function parseSizeText(text: string | null | undefined): SizeText | null {
  const value = text?.trim() ?? ''
  const size = /^(\d+)\s*[x×]\s*(\d+)$/i.exec(value)
  if (size) return { kind: 'size', width: Number(size[1]), height: Number(size[2]) }
  const aspect = /^(\d+)\s*:\s*(\d+)$/.exec(value)
  if (aspect && Number(aspect[1]) > 0 && Number(aspect[2]) > 0) return { kind: 'aspect', width: Number(aspect[1]), height: Number(aspect[2]) }
  return null
}

/** The text of a size ("2688x1536"); null for null. */
export const sizeText = (size: { width: number; height: number } | null | undefined): string | null => size ? `${size.width}x${size.height}` : null

/** A side snapped to the nearest multiple, within min and max (min defaults to one multiple). A bad number gives the minimum. */
export function snapSide(value: number, multiple: number, min?: number, max?: number): number {
  const step = multiple > 0 ? multiple : 1
  const low = Math.max(step, Math.ceil((min ?? step) / step) * step)
  const high = max === undefined ? Infinity : Math.max(low, Math.floor(max / step) * step)
  if (!Number.isFinite(value)) return low
  return Math.min(high, Math.max(low, Math.round(value / step) * step))
}

/** Pixels in a size. */
export const areaOf = (size: { width: number; height: number }) => size.width * size.height

/** Megapixels with one decimal ("4.1 MP"). */
export const megapixels = (size: { width: number; height: number }) => `${(areaOf(size) / 1_000_000).toFixed(1)} MP`
