import { H3_CANVAS_ASPECTS, H3_FAST_EDGE, H3_FULL_EDGE, H3_MAX_PIXELS, H3_MULTIPLE, h3Canvas } from '~/lib/video/h3'

/**
 * A script's canvas (the picture size of its drawings, frames and takes) as MiniMax H3 takes it: one of H3's own aspects at the Fast
 * (1216) or Full (1344) long edge, the New script and Settings dialogs' picker, or an exact size in multiples of 32 within H3's area.
 * Pure: the create call, `set_engines(job="video", canvas=...)` and the dialogs read it.
 */

export type Canvas = { width: number; height: number }

/** The shortest side a canvas has. */
export const CANVAS_MIN = 256
/** The edges a canvas of an aspect is made at: Fast, about 15% faster, and Full, H3's trained size. */
export type CanvasEdge = 'fast' | 'full'
const EDGES: Record<CanvasEdge, number> = { fast: H3_FAST_EDGE, full: H3_FULL_EDGE }

/** The canvas of one of H3's aspects at an edge. */
export const aspectCanvas = (aspect: (typeof H3_CANVAS_ASPECTS)[number], edge: CanvasEdge): Canvas => edge === 'fast' ? h3Canvas(aspect, null, EDGES.fast) : h3Canvas(aspect)

/** What is wrong with a canvas for H3, in a sentence; null when it is fine. */
export function canvasProblem(canvas: Canvas): string | null {
  const { width, height } = canvas
  if (!Number.isInteger(width) || !Number.isInteger(height)) return 'A canvas is whole pixels.'
  if (width % H3_MULTIPLE || height % H3_MULTIPLE) return `A canvas is in multiples of ${H3_MULTIPLE}: ${width}×${height} is not.`
  if (width < CANVAS_MIN || height < CANVAS_MIN) return `Each side of a canvas is at least ${CANVAS_MIN}: ${width}×${height} is under it.`
  if (width * height > H3_MAX_PIXELS) return `${width}×${height} is over MiniMax H3's largest area (${H3_MAX_PIXELS} pixels, 1344×768).`
  return null
}

/** The canvas's aspect and edge when it is one of H3's own ("16:9 Fast"), else null. */
export function canvasName(canvas: Canvas): string | null {
  for (const edge of ['fast', 'full'] as const) {
    for (const aspect of H3_CANVAS_ASPECTS) {
      const own = aspectCanvas(aspect, edge)
      if (own.width === canvas.width && own.height === canvas.height) return `${aspect} ${edge === 'fast' ? 'Fast' : 'Full'}`
    }
  }
  return null
}

/**
 * The canvas words ask for: an exact size ("1344x768", "1344 by 768"), else one of H3's aspects ("16:9", "9:16 full", "square",
 * "portrait") at the edge they name ("full" or 1344; "fast" or 1216, the default). An error names what is wrong.
 */
export function canvasFrom(words: string): { canvas: Canvas } | { error: string } {
  const text = words.trim().toLowerCase()
  const exact = /(\d{2,5})\s*(?:x|×|by|\*)\s*(\d{2,5})/.exec(text)
  if (exact) {
    const canvas = { width: Number(exact[1]), height: Number(exact[2]) }
    const problem = canvasProblem(canvas)
    return problem ? { error: problem } : { canvas }
  }
  const named = /\bsquare\b/.test(text) ? '1:1' : /\b(?:portrait|vertical)\b/.test(text) ? '9:16' : /\b(?:landscape|widescreen|horizontal)\b/.test(text) ? '16:9' : null
  const aspect = H3_CANVAS_ASPECTS.find((one) => new RegExp(`(?<![\\d.])${one.replace(':', '\\s*[:/]\\s*')}(?![\\d.])`).test(text)) ?? named
  if (!aspect) return { error: `"${words}" names no canvas: give an aspect (${H3_CANVAS_ASPECTS.join(', ')}) with "fast" or "full", or an exact size like 1344x768.` }
  const edge: CanvasEdge = /\b(?:full|1344|max(?:imum)?|largest)\b/.test(text) ? 'full' : 'fast'
  return { canvas: aspectCanvas(aspect, edge) }
}
