import type { VisionResult } from '~/lib/vision/types'
import type { Rgba } from '~/server/cutout'
import type { Gate, Metric } from '../../contracts/types'
import { largestFace } from './portrait'

/**
 * The bare-scalp check of a design picture. The body picture and the portrait are drawn bald (the hair is the hair model's, made
 * from the hair picture), and hair drawn on them anyway would be sculpted onto the head, so such a picture misses its check. Measured,
 * never judged by a model: the skin's colour is read on the two cheeks, and the head above the brows is compared with it.
 *
 * - `hairShare`: the share of the head's pixels above the brows that are not that skin: much darker than the cheeks (dark hair), or
 *   of another hue or colourfulness (blonde, red, grey, dyed hair). A highlight on a bare scalp is lighter and paler than the
 *   cheek and counts as skin.
 * - `texture`: how much the lightness changes from pixel to pixel on the scalp, over the same on the cheeks. Hair is drawn in
 *   strands; a bare scalp is as smooth as a cheek. This is what catches hair as light as the skin (white, silver, pale blonde).
 *
 * The head is what is not background in the region; the background is whatever is connected to the region's top and sides and
 * looks like the picture's top corners (design pictures have a plain background).
 */

/**
 * At most this share of the scalp may be hair-coloured, and the scalp at most this many times as rough as the cheeks. Measured on 33
 * design pictures: sixteen bald ones (an orc, a goblin, an alien; bodies and portraits) read 0 to 0.05 and 0.41 to 0.97; seventeen
 * with hair tied back read 0.72 to 0.87 and 1.5 to 4.1.
 */
export const SCALP_LIMITS = { hairShare: 0.15, texture: 2 } as const
/** The scalp region about the eyes, in eye spans: from `brow` above the eye line up to `top`, `half` to each side of the face's middle. */
export const SCALP_REGION = { brow: 0.6, top: 2.6, half: 1.35 } as const
/** A cheek patch: its centre this many eye spans under its eye, its half side this many spans. */
const CHEEK = { below: 0.42, half: 0.11 } as const
/** A scalp pixel this much darker (L*) than the cheeks is hair. */
const DARKER = 24
/** ... or this far from the cheeks' colour in a* b* (more allowed the lighter it is: a highlight pales). */
const HUE_OFF = 13
/** A pixel within this of the corners' colour, connected to the region's border, is background. */
const BACKGROUND = 9
/** Fewer scalp pixels than this and nothing is measured (the head is out of the picture or was not found). */
const MIN_PIXELS = 200

export interface ScalpReading {
  /** The scalp's pixels measured; 0 when no face with both eyes was found or the head is not in the picture. */
  pixels: number
  hairShare: number | null
  texture: number | null
}

type Lab = [number, number, number]

/** sRGB (0 to 255) to CIE L*a*b* (D65). */
export function labOf(r: number, g: number, b: number): Lab {
  const lin = (v: number) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4 }
  const R = lin(r), G = lin(g), B = lin(b)
  const f = (t: number) => t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116
  const x = f((0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047)
  const y = f(0.2126729 * R + 0.7151522 * G + 0.072175 * B)
  const z = f((0.0193339 * R + 0.119192 * G + 0.9503041 * B) / 1.08883)
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)]
}

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted.length ? sorted[Math.floor(sorted.length / 2)]! : 0
}

/** The scalp of the largest face in `picture`, measured against its own cheeks. */
export function readScalp(picture: Rgba, result: Pick<VisionResult, 'faces' | 'people'>): ScalpReading {
  const none: ScalpReading = { pixels: 0, hairShare: null, texture: null }
  const face = largestFace(result)
  if (!face?.eyes) return none
  const [a, b] = face.eyes
  const span = Math.hypot(b[0] - a[0], b[1] - a[1])
  if (!(span > 4)) return none
  const { width, height, data } = picture
  const middle = (a[0] + b[0]) / 2, eyeLine = (a[1] + b[1]) / 2
  const lab = (x: number, y: number): Lab => { const i = (y * width + x) * 4; return labOf(data[i]!, data[i + 1]!, data[i + 2]!) }
  const inside = (x: number, y: number) => x >= 0 && y >= 0 && x < width && y < height

  // the cheeks: the skin's colour and its smoothness
  const cheeks: Lab[] = []
  let cheekRough = 0, cheekSteps = 0
  for (const eye of [a, b]) {
    const cx = Math.round(eye[0]), cy = Math.round(eye[1] + CHEEK.below * span), half = Math.max(2, Math.round(CHEEK.half * span))
    for (let y = cy - half; y <= cy + half; y++) {
      for (let x = cx - half; x <= cx + half; x++) {
        if (!inside(x, y) || !inside(x + 1, y + 1)) continue
        const here = lab(x, y)
        cheeks.push(here)
        cheekRough += Math.abs(lab(x + 1, y)[0] - here[0]) + Math.abs(lab(x, y + 1)[0] - here[0])
        cheekSteps += 2
      }
    }
  }
  if (cheeks.length < 8) return none
  const skin: Lab = [median(cheeks.map((c) => c[0])), median(cheeks.map((c) => c[1])), median(cheeks.map((c) => c[2]))]

  // the region above the brows
  const x0 = Math.max(0, Math.round(middle - SCALP_REGION.half * span)), x1 = Math.min(width - 1, Math.round(middle + SCALP_REGION.half * span))
  const y0 = Math.max(0, Math.round(eyeLine - SCALP_REGION.top * span)), y1 = Math.min(height - 1, Math.round(eyeLine - SCALP_REGION.brow * span))
  const w = x1 - x0 + 1, h = y1 - y0 + 1
  if (w < 8 || h < 8) return none
  const corner = (cx: number): Lab => {
    const samples: Lab[] = []
    for (let y = 0; y < Math.min(6, height); y++) for (let x = cx; x < Math.min(cx + 6, width); x++) samples.push(lab(x, y))
    return [median(samples.map((c) => c[0])), median(samples.map((c) => c[1])), median(samples.map((c) => c[2]))]
  }
  const corners = [corner(0), corner(Math.max(0, width - 6))]
  const backgroundLike = (c: Lab) => corners.some((k) => Math.hypot(c[0] - k[0], c[1] - k[1], c[2] - k[2]) <= BACKGROUND)
  const labs = new Array<Lab>(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) labs[y * w + x] = lab(x0 + x, y0 + y)
  // background: flooded in from the region's top and sides (never from below, where the head goes on)
  const back = new Uint8Array(w * h)
  const queue: number[] = []
  const seed = (x: number, y: number) => { const i = y * w + x; if (!back[i] && backgroundLike(labs[i]!)) { back[i] = 1; queue.push(i) } }
  for (let x = 0; x < w; x++) seed(x, 0)
  for (let y = 0; y < h; y++) { seed(0, y); seed(w - 1, y) }
  while (queue.length) {
    const i = queue.pop()!
    const x = i % w, y = (i - x) / w
    if (x > 0) seed(x - 1, y)
    if (x < w - 1) seed(x + 1, y)
    if (y > 0) seed(x, y - 1)
    if (y < h - 1) seed(x, y + 1)
  }
  // the head: not background, two pixels in from its outline (the outline's own step is not texture)
  const head = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && !back[y * w + x]
  let pixels = 0, hair = 0, rough = 0, steps = 0
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      if (!head(x, y) || !head(x - 2, y) || !head(x + 2, y) || !head(x, y - 2) || !head(x, y + 2)) continue
      const c = labs[y * w + x]!
      pixels++
      const lighter = c[0] - skin[0]
      const off = Math.hypot(c[1] - skin[1], c[2] - skin[2])
      // a highlight is lighter and paler: its distance from the cheek's colour may grow with its lightness
      if (lighter < -DARKER || off > HUE_OFF + 0.6 * Math.max(0, lighter)) hair++
      rough += Math.abs(labs[y * w + x + 1]![0] - c[0]) + Math.abs(labs[(y + 1) * w + x]![0] - c[0])
      steps += 2
    }
  }
  if (pixels < MIN_PIXELS) return none
  // half a lightness step is added to both so two very smooth surfaces compare as equals
  const texture = (rough / Math.max(steps, 1) + 0.5) / (cheekRough / Math.max(cheekSteps, 1) + 0.5)
  return { pixels, hairShare: Math.round(hair / pixels * 1000) / 1000, texture: Math.round(texture * 100) / 100 }
}

/** The scalp's numbers of a picture: ids under `id` (`design`, `portrait`), in `group`. */
export function scalpMetrics(reading: ScalpReading, id: string, group: string): Metric[] {
  const rows: Metric[] = []
  if (reading.hairShare !== null) rows.push({ id: `${id}.scalpHair`, label: 'Scalp that is not skin-coloured', value: reading.hairShare, unit: 'share', group })
  if (reading.texture !== null) rows.push({ id: `${id}.scalpTexture`, label: 'Scalp roughness over the cheeks\'', value: reading.texture, unit: '×', group })
  return rows
}

/** The bare-scalp checks of a picture named `name` ("design", "portrait"). A scalp that could not be measured fails. */
export function scalpGates(reading: ScalpReading, id: string, name: string): Gate[] {
  const Name = `${name.charAt(0).toUpperCase()}${name.slice(1)}`
  const hairShare = reading.hairShare ?? 1
  const texture = reading.texture ?? 99
  return [
    { id: `${id}.scalpBare`, label: `${Name}: no hair-coloured scalp`, ok: hairShare <= SCALP_LIMITS.hairShare, value: hairShare, limit: SCALP_LIMITS.hairShare, unit: 'share', comparison: '<=',
      hint: reading.hairShare === null ? `The ${name}'s scalp could not be measured (no face with both eyes found, or the head is cut off).` : `The ${name} has hair on the head.` },
    { id: `${id}.scalpSmooth`, label: `${Name}: scalp as smooth as skin`, ok: texture <= SCALP_LIMITS.texture, value: texture, limit: SCALP_LIMITS.texture, unit: '×', comparison: '<=',
      hint: reading.texture === null ? `The ${name}'s scalp could not be measured.` : `The ${name}'s scalp is drawn in strands like hair.` },
  ]
}

/** The hair picture is the one picture with hair: at least this much of `SCALP_LIMITS` (hair-coloured share or roughness) shows it. */
export const HAIR_SHOWN = 1

/**
 * How plainly a picture's head has hair: the larger of its hair-coloured share over twice `SCALP_LIMITS.hairShare` and its roughness
 * over `SCALP_LIMITS.texture` (1 or more: hair of some colour covers the scalp, or it is drawn in strands). 0 when not measured.
 */
export const hairSigns = (reading: ScalpReading): number => reading.hairShare === null || reading.texture === null ? 0
  : Math.round(Math.max(reading.hairShare / (2 * SCALP_LIMITS.hairShare), reading.texture / SCALP_LIMITS.texture) * 100) / 100

/** The hair picture's own check: it shows hair on the head (a bald hair picture gives the hair model nothing to draw). */
export function hairShownGates(reading: ScalpReading, id: string, name: string): Gate[] {
  const Name = `${name.charAt(0).toUpperCase()}${name.slice(1)}`
  const signs = hairSigns(reading)
  return [{ id: `${id}.hairShown`, label: `${Name}: hair on the head`, ok: signs >= HAIR_SHOWN, value: signs, limit: HAIR_SHOWN, unit: '', comparison: '>=',
    hint: reading.hairShare === null ? `The ${name}'s head could not be measured (no face with both eyes found, or the head is cut off).`
      : `The ${name} shows no hair on the head, so the hair model would draw none.` }]
}
