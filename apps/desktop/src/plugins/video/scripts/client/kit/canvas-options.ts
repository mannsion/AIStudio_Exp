import type { SizeOption } from '~/components/image-inference/size-picker'
import { sizeText } from '~/lib/image-inference/size-text'
import { H3_CANVAS_ASPECTS } from '~/lib/video/h3'
import { aspectCanvas } from '../../domain/canvas'

/**
 * MiniMax H3's canvas shapes for the Canvas pickers (the New script dialog, Settings › Script): Fast (long edge 1216, about 15%
 * faster) first, then each at its full trained size (long edge 1344).
 */
export const CANVAS_OPTIONS: readonly SizeOption[] = [
  ...H3_CANVAS_ASPECTS.map((aspect): SizeOption => {
    const canvas = aspectCanvas(aspect, 'fast')
    return { label: `${aspect} Fast`, value: sizeText(canvas)!, detail: `${canvas.width}×${canvas.height}`, group: 'MiniMax H3 Fast (about 15% faster)' }
  }),
  ...H3_CANVAS_ASPECTS.map((aspect): SizeOption => {
    const canvas = aspectCanvas(aspect, 'full')
    return { label: `${aspect} Full`, value: sizeText(canvas)!, detail: `${canvas.width}×${canvas.height}`, group: 'MiniMax H3 Full' }
  }),
]

/** What the Canvas field says under it. */
export const CANVAS_HINT = 'The picture size of drawings, frames and takes: multiples of 32. Fast (1216 on the long edge) renders about 15% faster than Full (1344).'
