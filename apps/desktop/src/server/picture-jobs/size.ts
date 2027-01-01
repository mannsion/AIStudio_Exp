import { autoSize, resolveImageSize, sizeAtModelScale, type ActiveImageEngine } from '~/lib/image-inference/config'
import { H3_CANVAS_ASPECTS, h3Canvas } from '~/lib/video/h3'

/** Sizes of pictures: what a generation draws at, and the box an enhancement comes out as. Pure. */
export type Size = { width: number; height: number }
export type Bounds = { min: number; max: number; multiple: number }

/** The shape an aspect text names: a named H3 aspect ("16:9") is H3's own canvas of it (1344×768), any other `a:b` as written; null for text that is none. */
export function shapeOfAspect(aspect: string | null | undefined): Size | null {
  const text = aspect?.trim()
  if (!text) return null
  const named = H3_CANVAS_ASPECTS.find((item) => item === text)
  if (named) return h3Canvas(named)
  const match = /^(\d+)\s*[:/]\s*(\d+)$/.exec(text)
  return match && Number(match[1]) > 0 && Number(match[2]) > 0 ? { width: Number(match[1]), height: Number(match[2]) } : null
}

/**
 * The size a generation draws at: an explicit width and height (snapped to the model's own multiple, within its bounds),
 * else the shape asked for (`aspect`, then `shape`) at the model's own size (Qwen-Image: H3's 1344×768 as 2688×1536) so a
 * picture that becomes a first frame is never stretched; the model's nearest listed size when it has none of exactly that
 * shape; with no shape at all, the model's own default. No size known fails with a sentence instead of substituting one.
 */
export function generationSize(
  inference: Pick<ActiveImageEngine, 'sizes' | 'definition' | 'model'>,
  request: { width?: number | null; height?: number | null; aspect?: string | null; shape?: Size | null },
  bounds: Bounds,
): Size {
  const label = inference.model.title ?? inference.model.name ?? inference.definition.label
  if (request.width && request.height) return resolveImageSize({ width: request.width, height: request.height }, null, inference.sizes, bounds, label)
  const aspect = request.aspect?.trim()
  if (aspect && !shapeOfAspect(aspect)) throw new Error(`aspect is "16:9" or any "width:height" ratio; "${aspect}" is neither.`)
  const shape = shapeOfAspect(aspect) ?? request.shape ?? null
  if (!shape) return resolveImageSize(null, null, inference.sizes, bounds, label)
  const exact = inference.sizes ? sizeAtModelScale(shape, inference.sizes) : null
  return exact ?? autoSize(inference.sizes, `${shape.width}:${shape.height}`, label)
}

/** A side snapped to the grid and kept within the bounds. */
function snap(value: number, bounds: Bounds): number {
  const high = Math.max(bounds.multiple, Math.floor(bounds.max / bounds.multiple) * bounds.multiple)
  const low = Math.min(high, Math.max(bounds.multiple, Math.ceil(bounds.min / bounds.multiple) * bounds.multiple))
  return Math.min(high, Math.max(low, Math.round(value / bounds.multiple) * bounds.multiple))
}

/** The largest scale an enhancement may ask for (a 16x upscale of a thumbnail is a mistake, not a wish). */
const MAX_FACTOR = 16

/**
 * The box an enhancement comes out at, from the text people and agents write: "2048x2048" (the picture fits inside it, its
 * shape kept), "2x" a scale, "4096" the longest side, "same". Sides snap to the grid within the bounds; a result too big or
 * too small for them is scaled as a whole first, so the shape stays. `crop` is true when the box has another shape than the
 * picture and fills the box exactly from the picture's middle: here the shape is always kept, so it is false.
 */
export function enhanceBox(text: string, source: Size, bounds: Bounds): Size & { crop: boolean } {
  if (!(source.width > 0 && source.height > 0)) throw new Error('The picture has no size.')
  const value = text.trim().toLowerCase()
  const failure = () => new Error(`size is a box ("2048x2048"), a scale ("2x"), a longest side ("4096") or "same"; "${text}" is none of them.`)
  if (!value) throw failure()
  const keep = (width: number, height: number) => {
    // one scale for both sides keeps the shape inside the bounds
    const limit = Math.floor(bounds.max / bounds.multiple) * bounds.multiple
    const down = Math.min(1, limit / Math.max(width, height))
    const up = down < 1 ? 1 : Math.max(1, bounds.min / Math.min(width, height))
    const factor = down * up
    return { width: snap(width * factor, bounds), height: snap(height * factor, bounds), crop: false }
  }
  if (value === 'same') return keep(source.width, source.height)
  const box = /^(\d{1,5})\s*[x×*]\s*(\d{1,5})$/.exec(value)
  if (box) {
    const width = Number(box[1])
    const height = Number(box[2])
    if (width < 1 || height < 1) throw new Error('A size needs a width and a height above 0.')
    const scale = Math.min(width / source.width, height / source.height)
    return keep(source.width * scale, source.height * scale)
  }
  const scale = /^(\d+(?:\.\d+)?)\s*x$/.exec(value)
  if (scale) {
    const factor = Number(scale[1])
    if (!(factor > 0 && factor <= MAX_FACTOR)) throw new Error(`A scale is above 0 and at most ${MAX_FACTOR}x; "${text}" is not.`)
    return keep(source.width * factor, source.height * factor)
  }
  const long = /^(\d{1,5})\s*(?:px)?$/.exec(value)
  if (long && Number(long[1]) > 0) {
    const factor = Number(long[1]) / Math.max(source.width, source.height)
    return keep(source.width * factor, source.height * factor)
  }
  throw failure()
}
