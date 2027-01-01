import { decodePng, encodePng, fitWithin, type Raster } from '../image-runs/thumbnail'

/**
 * Pixels for cutouts and compositing: a picture as four channels (red, green, blue, alpha), rows
 * from the top, and the few operations the cutout and the staging collage need: an outline filled into a coverage mask, a
 * mask softened or cropped to, a layer drawn rotated and scaled over a base, a redrawn region pasted back over the original.
 * Pure and synchronous (`decodePng`/`encodePng` of the thumbnail codec do the PNG part); big pictures hold the event loop
 * for tens of milliseconds, so callers do one picture at a time.
 */
export type Rgba = { width: number; height: number; data: Uint8Array }
export type Box = { x: number; y: number; width: number; height: number }
export type Point = readonly [x: number, y: number]

/** A decoded PNG with an alpha channel (opaque when it had none). */
export function toRgba(raster: Raster): Rgba {
  if (raster.channels === 4) return { width: raster.width, height: raster.height, data: raster.data }
  const data = new Uint8Array(raster.width * raster.height * 4)
  for (let from = 0, to = 0; from < raster.data.length; from += 3, to += 4) {
    data[to] = raster.data[from]!
    data[to + 1] = raster.data[from + 1]!
    data[to + 2] = raster.data[from + 2]!
    data[to + 3] = 255
  }
  return { width: raster.width, height: raster.height, data }
}

/** The pixels of an 8-bit, non-interlaced PNG; null for any other picture. */
export function decodeRgba(png: Uint8Array): Rgba | null {
  const raster = decodePng(png)
  return raster ? toRgba(raster) : null
}

export function encodeRgba(picture: Rgba): Uint8Array {
  return encodePng({ ...picture, channels: 4 })
}

/** The picture at another size, each pixel read between its four nearest (for masks and snapped sizes; not for big reductions). */
export function resizeRgba(source: Rgba, width: number, height: number): Rgba {
  if (source.width === width && source.height === height) return source
  const out = new Uint8Array(width * height * 4)
  const across = source.width / width
  const down = source.height / height
  for (let y = 0; y < height; y++) {
    const fy = Math.min(source.height - 1, Math.max(0, (y + 0.5) * down - 0.5))
    const y0 = Math.floor(fy)
    const y1 = Math.min(source.height - 1, y0 + 1)
    const wy = fy - y0
    for (let x = 0; x < width; x++) {
      const fx = Math.min(source.width - 1, Math.max(0, (x + 0.5) * across - 0.5))
      const x0 = Math.floor(fx)
      const x1 = Math.min(source.width - 1, x0 + 1)
      const wx = fx - x0
      const a = (y0 * source.width + x0) * 4
      const b = (y0 * source.width + x1) * 4
      const c = (y1 * source.width + x0) * 4
      const d = (y1 * source.width + x1) * 4
      const at = (y * width + x) * 4
      for (let channel = 0; channel < 4; channel++) {
        const top = source.data[a + channel]! * (1 - wx) + source.data[b + channel]! * wx
        const bottom = source.data[c + channel]! * (1 - wx) + source.data[d + channel]! * wx
        out[at + channel] = Math.round(top * (1 - wy) + bottom * wy)
      }
    }
  }
  return { width, height, data: out }
}

/** Sample rows inside each pixel row a polygon's coverage is measured on. */
const SAMPLE_ROWS = 4

/**
 * How much of each pixel a polygon covers (0–255, even-odd rule): four sample rows through every pixel row, each measured
 * exactly across, so an outline's edge is anti-aliased. Points are pixels of the picture, x right and y down.
 */
export function polygonAlpha(width: number, height: number, polygon: readonly Point[]): Uint8Array {
  const out = new Uint8Array(width * height)
  if (polygon.length < 3) return out
  const coverage = new Float32Array(width * height)
  let top = Infinity
  let bottom = -Infinity
  for (const [, y] of polygon) {
    top = Math.min(top, y)
    bottom = Math.max(bottom, y)
  }
  const first = Math.max(0, Math.floor(top))
  const last = Math.min(height - 1, Math.ceil(bottom))
  const crossings: number[] = []
  for (let y = first; y <= last; y++) {
    const row = y * width
    for (let sample = 0; sample < SAMPLE_ROWS; sample++) {
      const at = y + (sample + 0.5) / SAMPLE_ROWS
      crossings.length = 0
      for (let index = 0; index < polygon.length; index++) {
        const [ax, ay] = polygon[index]!
        const [bx, by] = polygon[(index + 1) % polygon.length]!
        if ((ay <= at && by > at) || (by <= at && ay > at)) crossings.push(ax + ((at - ay) / (by - ay)) * (bx - ax))
      }
      crossings.sort((a, b) => a - b)
      for (let pair = 0; pair + 1 < crossings.length; pair += 2) {
        const from = Math.max(0, crossings[pair]!)
        const to = Math.min(width, crossings[pair + 1]!)
        if (to <= from) continue
        for (let x = Math.floor(from), end = Math.min(width - 1, Math.ceil(to) - 1); x <= end; x++) {
          coverage[row + x] += (Math.min(x + 1, to) - Math.max(x, from)) / SAMPLE_ROWS
        }
      }
    }
  }
  for (let index = 0; index < out.length; index++) out[index] = Math.round(Math.min(1, coverage[index]!) * 255)
  return out
}

/** How opaque the mask picture says each pixel is: its brightness times its own alpha (white strokes on black or on nothing). */
export function maskAlpha(mask: Rgba): Uint8Array {
  const out = new Uint8Array(mask.width * mask.height)
  for (let pixel = 0, at = 0; pixel < out.length; pixel++, at += 4) {
    const brightness = (mask.data[at]! * 0.299 + mask.data[at + 1]! * 0.587 + mask.data[at + 2]! * 0.114) / 255
    out[pixel] = Math.round(brightness * mask.data[at + 3]!)
  }
  return out
}

/** The mask blurred by a box of `radius` pixels each way (edges repeat): a soft edge. */
export function blurAlpha(alpha: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  const reach = Math.max(0, Math.round(radius))
  if (!reach) return alpha
  const size = 2 * reach + 1
  const across = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    const row = y * width
    let sum = 0
    for (let k = -reach; k <= reach; k++) sum += alpha[row + Math.min(width - 1, Math.max(0, k))]!
    for (let x = 0; x < width; x++) {
      across[row + x] = sum / size
      sum += alpha[row + Math.min(width - 1, x + reach + 1)]! - alpha[row + Math.max(0, x - reach)]!
    }
  }
  const out = new Uint8Array(width * height)
  for (let x = 0; x < width; x++) {
    let sum = 0
    for (let k = -reach; k <= reach; k++) sum += across[Math.min(height - 1, Math.max(0, k)) * width + x]!
    for (let y = 0; y < height; y++) {
      out[y * width + x] = Math.round(sum / size)
      sum += across[Math.min(height - 1, y + reach + 1) * width + x]! - across[Math.max(0, y - reach) * width + x]!
    }
  }
  return out
}

/** The smallest box holding every pixel whose alpha is at least `min`, or null when there is none. */
export function alphaBounds(alpha: Uint8Array, width: number, height: number, min = 8): Box | null {
  let left = width
  let right = -1
  let top = height
  let bottom = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (alpha[y * width + x]! < min) continue
      if (x < left) left = x
      if (x > right) right = x
      if (y < top) top = y
      if (y > bottom) bottom = y
    }
  }
  return right < 0 ? null : { x: left, y: top, width: right - left + 1, height: bottom - top + 1 }
}

/** A box grown by `by` pixels each way, kept inside a picture. */
export function growBox(box: Box, by: number, size: { width: number; height: number }): Box {
  const x = Math.max(0, box.x - by)
  const y = Math.max(0, box.y - by)
  return { x, y, width: Math.min(size.width, box.x + box.width + by) - x, height: Math.min(size.height, box.y + box.height + by) - y }
}

export function cropRgba(source: Rgba, box: Box): Rgba {
  const out = new Uint8Array(box.width * box.height * 4)
  for (let y = 0; y < box.height; y++) {
    const from = ((box.y + y) * source.width + box.x) * 4
    out.set(source.data.subarray(from, from + box.width * 4), y * box.width * 4)
  }
  return { width: box.width, height: box.height, data: out }
}

/** The picture with `alpha` as its transparency (multiplied with the alpha it already has). */
export function withAlpha(source: Rgba, alpha: Uint8Array): Rgba {
  const out = new Uint8Array(source.data)
  for (let pixel = 0; pixel < alpha.length; pixel++) out[pixel * 4 + 3] = Math.round((source.data[pixel * 4 + 3]! * alpha[pixel]!) / 255)
  return { width: source.width, height: source.height, data: out }
}

/** Where a layer sits on a base: its centre and height in pixels, turned clockwise by `rotation` degrees, mirrored first when `flip`. */
export type Placement = { cx: number; cy: number; height: number; rotation: number; flip: boolean }

/** One pixel of a layer read between its four nearest, premultiplied by alpha (red, green and blue on a 0–255 scale, alpha 0–1). */
function sample(layer: Rgba, u: number, v: number): [number, number, number, number] {
  const fx = Math.max(0, Math.min(layer.width - 1, u - 0.5))
  const fy = Math.max(0, Math.min(layer.height - 1, v - 0.5))
  const x0 = Math.floor(fx)
  const y0 = Math.floor(fy)
  const x1 = Math.min(layer.width - 1, x0 + 1)
  const y1 = Math.min(layer.height - 1, y0 + 1)
  const wx = fx - x0
  const wy = fy - y0
  let red = 0
  let green = 0
  let blue = 0
  let alpha = 0
  for (const [x, y, weight] of [[x0, y0, (1 - wx) * (1 - wy)], [x1, y0, wx * (1 - wy)], [x0, y1, (1 - wx) * wy], [x1, y1, wx * wy]] as const) {
    if (weight <= 0) continue
    const at = (y * layer.width + x) * 4
    const covered = (layer.data[at + 3]! / 255) * weight
    red += layer.data[at]! * covered
    green += layer.data[at + 1]! * covered
    blue += layer.data[at + 2]! * covered
    alpha += covered
  }
  return [red, green, blue, alpha]
}

/** Draws a layer over the base in place: scaled to the placement's height, mirrored, turned about its centre, blended over what is there. */
export function drawLayer(base: Rgba, layer: Rgba, place: Placement): void {
  if (layer.width < 1 || layer.height < 1 || !(place.height > 0)) return
  const scale = place.height / layer.height
  const width = layer.width * scale
  const angle = (place.rotation * Math.PI) / 180
  const cos = Math.cos(angle)
  const sin = Math.sin(angle)
  const halfWidth = (Math.abs(width * cos) + Math.abs(place.height * sin)) / 2
  const halfHeight = (Math.abs(width * sin) + Math.abs(place.height * cos)) / 2
  const left = Math.max(0, Math.floor(place.cx - halfWidth))
  const right = Math.min(base.width - 1, Math.ceil(place.cx + halfWidth))
  const top = Math.max(0, Math.floor(place.cy - halfHeight))
  const bottom = Math.min(base.height - 1, Math.ceil(place.cy + halfHeight))
  for (let y = top; y <= bottom; y++) {
    for (let x = left; x <= right; x++) {
      const dx = x + 0.5 - place.cx
      const dy = y + 0.5 - place.cy
      // back into the layer's own frame: undo the turn, then the scale
      const u = (dx * cos + dy * sin) / scale + layer.width / 2
      const v = (-dx * sin + dy * cos) / scale + layer.height / 2
      if (u < 0 || v < 0 || u >= layer.width || v >= layer.height) continue
      const [red, green, blue, alpha] = sample(layer, place.flip ? layer.width - u : u, v)
      if (alpha <= 0) continue
      const at = (y * base.width + x) * 4
      const below = base.data[at + 3]! / 255
      const out = alpha + below * (1 - alpha)
      base.data[at] = Math.round((red + base.data[at]! * below * (1 - alpha)) / out)
      base.data[at + 1] = Math.round((green + base.data[at + 1]! * below * (1 - alpha)) / out)
      base.data[at + 2] = Math.round((blue + base.data[at + 2]! * below * (1 - alpha)) / out)
      base.data[at + 3] = Math.round(out * 255)
    }
  }
}

/** A layer to lay over a base: its picture and where it goes. */
export type CollageLayer = { picture: Rgba; place: Placement }

/** The base with every layer laid over it in the order given (back to front); the base itself is left as it is. */
export function compositeLayers(base: Rgba, layers: readonly CollageLayer[]): Rgba {
  const out: Rgba = { width: base.width, height: base.height, data: new Uint8Array(base.data) }
  for (const layer of layers) drawLayer(out, layer.picture, layer.place)
  return out
}

/**
 * A region redrawn: the edited picture where the mask is white, the original where it is black, softened over `feather`
 * pixels. The edit ran on the whole picture; only the masked region of its result is kept. The original and the mask are read
 * at the edited picture's size, which is the result's.
 */
export function redrawRegion(original: Rgba, edited: Rgba, mask: Rgba, feather: number): Rgba {
  const { width, height } = edited
  const before = resizeRgba(original, width, height)
  const alpha = blurAlpha(maskAlpha(resizeRgba(mask, width, height)), width, height, feather)
  const out = new Uint8Array(width * height * 4)
  for (let pixel = 0, at = 0; pixel < alpha.length; pixel++, at += 4) {
    const edit = alpha[pixel]! / 255
    for (let channel = 0; channel < 3; channel++) out[at + channel] = Math.round(edited.data[at + channel]! * edit + before.data[at + channel]! * (1 - edit))
    out[at + 3] = 255
  }
  return { width, height, data: out }
}

/** The grey a picture is laid on where it has no pixels of its own: a cutout's transparency, the bars of a letterbox. */
export const NEUTRAL_GREY = 128

/** The picture with its transparency laid over `grey`: opaque, as the colours a workflow reads (a picture's alpha is dropped on the way in). */
export function opaqueOn(picture: Rgba, grey = NEUTRAL_GREY): Rgba {
  const out = new Uint8Array(picture.data.length)
  for (let at = 0; at < out.length; at += 4) {
    const alpha = picture.data[at + 3]! / 255
    for (let channel = 0; channel < 3; channel++) out[at + channel] = Math.round(picture.data[at + channel]! * alpha + grey * (1 - alpha))
    out[at + 3] = 255
  }
  return { width: picture.width, height: picture.height, data: out }
}

/** A PNG laid on neutral grey as an opaque PNG: a cutout before it is uploaded (the workflows read a picture's colour and drop its alpha). */
export function flattenOnGrey(png: Uint8Array, grey = NEUTRAL_GREY): Uint8Array {
  const picture = decodeRgba(png)
  if (!picture) throw new Error('The cutout cannot be read: it has to be an 8-bit PNG picture.')
  return encodeRgba(opaqueOn(picture, grey))
}

/**
 * The picture at `width`×`height`, of the same shape: an area average when it shrinks (the thumbnail codec's `fitWithin`, which keeps
 * the detail a bilinear step would alias away), then the exact size (`resizeRgba`, a pixel at most).
 */
export function resampleRgba(source: Rgba, width: number, height: number): Rgba {
  if (source.width === width && source.height === height) return source
  const shrunk = source.width > width || source.height > height ? fitWithin({ width: source.width, height: source.height, channels: 4, data: source.data }, Math.max(width, height)) : source
  return resizeRgba(shrunk, width, height)
}

/**
 * A PNG fitted to a canvas's exact shape, opaque. `cover` crops the picture to the canvas's ratio about its centre and scales it down
 * to the canvas: the crop the node makes of a last frame, made here so nothing is stretched. `contain` scales the whole picture to fit
 * inside the canvas and centres it on grey. A picture too small to cover the canvas is never scaled up: it is centred at its own size on
 * grey (letterboxed), since an enlarged frame only blurs what the model would keep.
 */
export function fitToCanvas(png: Uint8Array, canvas: { width: number; height: number }, mode: 'cover' | 'contain' = 'cover'): Uint8Array {
  const { width, height } = canvas
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) throw new Error(`A canvas has whole sides of at least one pixel; ${width}×${height} does not.`)
  const picture = decodeRgba(png)
  if (!picture) throw new Error('The picture cannot be fitted to the canvas: it has to be an 8-bit PNG picture.')
  const opaque = opaqueOn(picture)
  if (mode === 'cover') {
    const ratio = width / height
    // the largest area of the canvas's ratio inside the picture; rounding may leave it a pixel short, which is still a cover
    const cropWidth = Math.min(opaque.width, Math.round(opaque.height * ratio))
    const cropHeight = Math.min(opaque.height, Math.round(opaque.width / ratio))
    if (cropWidth > 0 && cropHeight > 0 && cropWidth >= width - 1 && cropHeight >= height - 1) {
      const crop = cropRgba(opaque, { x: Math.floor((opaque.width - cropWidth) / 2), y: Math.floor((opaque.height - cropHeight) / 2), width: cropWidth, height: cropHeight })
      return encodeRgba(resampleRgba(crop, width, height))
    }
  }
  const scale = Math.min(1, width / opaque.width, height / opaque.height)
  const fitted = resampleRgba(opaque, Math.max(1, Math.round(opaque.width * scale)), Math.max(1, Math.round(opaque.height * scale)))
  const out = new Uint8Array(width * height * 4).fill(NEUTRAL_GREY)
  for (let at = 3; at < out.length; at += 4) out[at] = 255
  const left = Math.floor((width - fitted.width) / 2)
  const top = Math.floor((height - fitted.height) / 2)
  for (let y = 0; y < fitted.height; y++) out.set(fitted.data.subarray(y * fitted.width * 4, (y + 1) * fitted.width * 4), ((top + y) * width + left) * 4)
  return encodeRgba({ width, height, data: out })
}
