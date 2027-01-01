import type { ResizeFit } from '../contracts/types'

/**
 * Size text as people and agents write it, and the pixel box it becomes (pure). A request is "2048x2048" a box, "2x" or
 * "1.5x" a scale, "4096" the longest side, "16:9" a shape (edits and fills only: the engine picks its own size for it)
 * or "same". Resizes and enhancements turn it into a box with `targetBox`; edits and fills hand it to the shared edit
 * planner (`editOutput`, lib/image-inference/plan.ts), after `editSizeText` has turned scales and long sides into boxes.
 */
export type Size = { width: number; height: number }

export type Target =
  | { kind: 'box'; width: number; height: number }
  | { kind: 'scale'; factor: number }
  | { kind: 'long'; edge: number }
  | { kind: 'shape'; ratio: number; text: string }
  | { kind: 'same' }

export type SizeBounds = { min: number; max: number; multiple: number }

/** The largest scale a request may ask for (a 16x upscale of a thumbnail is a mistake, not a wish). */
const MAX_FACTOR = 16

/** `_source` is the picture the size is asked for (reserved: every kind parses without it today). */
export function parseTarget(text: string, _source?: Size): Target {
  const value = text.trim().toLowerCase()
  const failure = () => new Error(`size is a box ("2048x2048"), a scale ("2x"), a longest side ("4096"), a shape ("16:9") or "same"; "${text}" is none of them.`)
  if (!value) throw failure()
  if (value === 'same') return { kind: 'same' }
  const box = /^(\d{1,5})\s*[x×*]\s*(\d{1,5})$/.exec(value)
  if (box) {
    const width = Number(box[1]), height = Number(box[2])
    if (width < 1 || height < 1) throw new Error('A size needs a width and a height above 0.')
    return { kind: 'box', width, height }
  }
  const scale = /^(\d+(?:\.\d+)?)\s*x$/.exec(value)
  if (scale) {
    const factor = Number(scale[1])
    if (!(factor > 0 && factor <= MAX_FACTOR)) throw new Error(`A scale is above 0 and at most ${MAX_FACTOR}x; "${text}" is not.`)
    return { kind: 'scale', factor }
  }
  const long = /^(\d{1,5})\s*(?:px)?$/.exec(value)
  if (long) {
    const edge = Number(long[1])
    if (edge < 1) throw new Error('A longest side is above 0 pixels.')
    return { kind: 'long', edge }
  }
  const shape = /^(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)$/.exec(value)
  if (shape && Number(shape[1]) > 0 && Number(shape[2]) > 0) return { kind: 'shape', ratio: Number(shape[1]) / Number(shape[2]), text: `${shape[1]}:${shape[2]}` }
  throw failure()
}

/** The size text an edit or fill hands to `editOutput`: scales and long sides become the box they mean, the rest stays as written. */
export function editSizeText(text: string, source: Size): string {
  const target = parseTarget(text, source)
  if (target.kind === 'scale') return `${Math.max(1, Math.round(source.width * target.factor))}x${Math.max(1, Math.round(source.height * target.factor))}`
  if (target.kind === 'long') {
    const scale = target.edge / Math.max(source.width, source.height)
    return `${Math.max(1, Math.round(source.width * scale))}x${Math.max(1, Math.round(source.height * scale))}`
  }
  return text.trim()
}

/** "2048×2048" for labels and messages. */
export function describeSize(width: number, height: number): string {
  return `${width}×${height}`
}

/** Within the bounds and on the grid: each side at least `min`, at most `max`, a multiple of `multiple`. */
function snap(value: number, bounds: SizeBounds): number {
  const high = Math.max(bounds.multiple, Math.floor(bounds.max / bounds.multiple) * bounds.multiple)
  const low = Math.min(high, Math.max(bounds.multiple, Math.ceil(bounds.min / bounds.multiple) * bounds.multiple))
  return Math.min(high, Math.max(low, Math.round(value / bounds.multiple) * bounds.multiple))
}

/**
 * The box a resize or enhancement comes out at and how the picture takes it. `contain` keeps the picture's shape inside
 * the box, `crop` fills the box exactly by cutting the picture's middle (`crop: true`), `stretch` fills it exactly by
 * distorting. A scale, a longest side and "same" keep the shape, so `fit` does not matter for them. Sides snap to
 * `multiple` and stay within `min` and `max`; a shape-keeping size too big or small for the bounds is scaled as a whole
 * first, so its shape is kept.
 */
export function targetBox(target: Target, source: Size, fit: ResizeFit, bounds: SizeBounds): Size & { crop: boolean } {
  if (!(source.width > 0 && source.height > 0)) throw new Error('The picture has no size.')
  if (target.kind === 'shape') throw new Error(`A shape ("${target.text}") sets no size; give a box ("2048x2048"), a scale ("2x") or a longest side ("4096").`)
  const keep = (width: number, height: number) => {
    // one scale for both sides keeps the shape inside the bounds
    const limit = Math.floor(bounds.max / bounds.multiple) * bounds.multiple
    const down = Math.min(1, limit / Math.max(width, height))
    const up = Math.max(1, bounds.min / Math.min(width * down, height * down))
    const factor = down * (down < 1 ? 1 : up)
    return { width: snap(width * factor, bounds), height: snap(height * factor, bounds), crop: false }
  }
  if (target.kind === 'same') return keep(source.width, source.height)
  if (target.kind === 'scale') return keep(source.width * target.factor, source.height * target.factor)
  if (target.kind === 'long') {
    const scale = target.edge / Math.max(source.width, source.height)
    return keep(source.width * scale, source.height * scale)
  }
  const { width, height } = target
  for (const [label, value] of [['Width', width], ['Height', height]] as const) {
    if (value < bounds.min || value > bounds.max) throw new Error(`${label} must be between ${bounds.min} and ${bounds.max} pixels.`)
  }
  const sameShape = Math.abs(width / height - source.width / source.height) / (source.width / source.height) < 0.02
  if (fit === 'contain' && !sameShape) {
    const scale = Math.min(width / source.width, height / source.height)
    return { width: snap(source.width * scale, bounds), height: snap(source.height * scale, bounds), crop: false }
  }
  return { width: snap(width, bounds), height: snap(height, bounds), crop: fit === 'crop' && !sameShape }
}
