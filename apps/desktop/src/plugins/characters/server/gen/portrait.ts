import type { VisionPoint, VisionResult } from '~/lib/vision/types'
import type { Gate, Metric } from '../../contracts/types'

/**
 * Whether the portrait shows one face large and level enough for the face's texture and its shapes, measured from the vision
 * service's record: the faces found (SCRFD's when the pipeline has it, else the whole-body points' faces), the face's width as a
 * share of the picture's, and the tilt of the line through the eyes. Pure.
 */

export const PORTRAIT_LIMITS = { faceWidth: 0.35, eyeTilt: 6 } as const

/**
 * What the portrait is drawn from: the head cut out of the body picture, not the whole picture. A T pose fills the picture from
 * fingertip to fingertip, so its face is about a fifteenth of the picture's width (140 px of 2016), and an edit engine reads its
 * reference at about a megapixel: the face it was asked to keep came to some 70 px, too few to keep, and the portrait showed another
 * person in another style. The cut is a square about the face the vision service found on the figure, `widths` face widths wide
 * (the head with its ears, the neck and the shoulders' tops), its top `above` face heights over the face's own (the crown; a knot of
 * hair above it may be cut), enlarged to `edge` px when it is smaller. The edit keeps the framing of the picture it is given (measured:
 * the portrait's face came out 0.95 of the cut's own share), so the cut is what sizes the portrait's face: at 3.2 widths the face was
 * 0.31 of the cut and 0.30 of every portrait, under the portrait's limit; at 2.3 it is 0.43 of the cut.
 */
export const HEAD_CUT = { widths: 2.3, above: 0.85, edge: 1024 } as const

/**
 * What the hair picture is drawn from: a wider square about the same face, the head with the shoulders and the top of the chest,
 * so long hair has room to fall inside the picture (the hair model draws the hair it can see; the portrait's cut ends at the
 * shoulders' tops). The face is 0.29 of this cut, and of the picture drawn from it.
 */
export const HAIR_CUT = { widths: 3.4, above: 1.1, edge: 1024 } as const

/** The hair picture's own limits: its face only has to be found and level (0.2 of the width: a smaller one means the edit stepped far back). */
export const HAIR_PICTURE_LIMITS = { faceWidth: 0.2, eyeTilt: 6 } as const

const round = (value: number, places = 3) => Math.round(value * 10 ** places) / 10 ** places

export interface PortraitReading {
  faces: number
  /** The largest face's width as a share of the picture's width. */
  faceWidth: number | null
  /** Degrees the line through the eyes is off level. */
  eyeTilt: number | null
}

type Box = { x: number; y: number; width: number; height: number }
type Face = { box: Box; width: number; eyes: [VisionPoint, VisionPoint] | null }

/** How much two boxes overlap: the shared area over the area of both together (0 apart, 1 the same box). */
function overlap(a: Box, b: Box): number {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y)
  if (width <= 0 || height <= 0) return 0
  const shared = width * height
  return shared / (a.width * a.height + b.width * b.height - shared)
}

/**
 * The faces of the record, each once. A close-up is often found as two people (the head, and the head with the shoulders),
 * each carrying the same face: faces whose boxes overlap by more than half are one face (the first, largest, is kept).
 */
function facesOf(result: Pick<VisionResult, 'faces' | 'people'>): Face[] {
  const found: Face[] = result.faces.length
    ? result.faces.map((face) => ({ box: face.box, width: face.box.width, eyes: face.landmarks.length >= 2 ? [face.landmarks[0]!, face.landmarks[1]!] as [VisionPoint, VisionPoint] : null }))
    : result.people.flatMap((person) => person.face ? [{
      box: person.face.box,
      width: person.face.box.width,
      eyes: person.face.eyes.left && person.face.eyes.right ? [person.face.eyes.left, person.face.eyes.right] as [VisionPoint, VisionPoint] : null,
    }] : [])
  const faces: Face[] = []
  for (const face of [...found].sort((a, b) => b.width - a.width)) {
    if (!faces.some((kept) => overlap(kept.box, face.box) > 0.5)) faces.push(face)
  }
  return faces
}

/**
 * The square of the body picture a close-up is drawn from (`cut`: the portrait's `HEAD_CUT`, the hair picture's `HAIR_CUT`), in whole
 * pixels inside the picture: about the face of the largest person found, moved in where it would leave the picture and made smaller
 * only when the picture is smaller than the square. Null when no face was found on the figure.
 */
export function headBox(result: Pick<VisionResult, 'people' | 'image'>, cut: { widths: number; above: number } = HEAD_CUT): Box | null {
  const figure = [...result.people].sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)[0]
  const face = figure?.face?.box
  if (!face || face.width <= 0 || face.height <= 0) return null
  const side = Math.max(1, Math.min(Math.round(face.width * cut.widths), result.image.width, result.image.height))
  const x = Math.min(Math.max(0, Math.round(face.x + face.width / 2 - side / 2)), result.image.width - side)
  const y = Math.min(Math.max(0, Math.round(face.y - face.height * cut.above)), result.image.height - side)
  return { x, y, width: side, height: side }
}

/** The largest face of the record (its box and its eyes when they were found), or null: what the checks of a head read. */
export function largestFace(result: Pick<VisionResult, 'faces' | 'people'>): { box: Box; eyes: [VisionPoint, VisionPoint] | null } | null {
  const face = [...facesOf(result)].sort((a, b) => b.width - a.width)[0]
  return face ? { box: face.box, eyes: face.eyes } : null
}

export function readPortrait(result: Pick<VisionResult, 'faces' | 'people' | 'image'>): PortraitReading {
  const faces = facesOf(result)
  const face = [...faces].sort((a, b) => b.width - a.width)[0]
  if (!face) return { faces: 0, faceWidth: null, eyeTilt: null }
  let tilt: number | null = null
  if (face.eyes) {
    const [a, b] = face.eyes
    const degrees = Math.abs(Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI)
    // the eyes in either order: the line's angle off the horizontal
    tilt = round(Math.min(degrees, 180 - degrees), 2)
  }
  return { faces: faces.length, faceWidth: round(face.width / Math.max(result.image.width, 1)), eyeTilt: tilt }
}

/** A close-up's numbers: ids under `id` (`portrait`, `hairPicture`), in `group`. */
export function portraitMetrics(reading: PortraitReading, group = 'Portrait', id = 'portrait'): Metric[] {
  const rows: Metric[] = [{ id: `${id}.faces`, label: 'Faces found', value: reading.faces, unit: '', group }]
  if (reading.faceWidth !== null) rows.push({ id: `${id}.faceWidth`, label: 'Face width', value: reading.faceWidth, unit: '× width', group })
  if (reading.eyeTilt !== null) rows.push({ id: `${id}.eyeTilt`, label: 'Eye line off level', value: reading.eyeTilt, unit: '°', group })
  return rows
}

/** A close-up's checks: exactly one face, at least `limits.faceWidth` of the picture's width, the eyes within `limits.eyeTilt` of level. A face or eyes not found fail. */
function faceGates(reading: PortraitReading, id: string, name: string, limits: { faceWidth: number; eyeTilt: number }): Gate[] {
  const faceWidth = reading.faceWidth ?? 0
  const eyeTilt = reading.eyeTilt ?? 90
  const Name = `${name.charAt(0).toUpperCase()}${name.slice(1)}`
  return [
    { id: `${id}.oneFace`, label: `${Name}: one face`, ok: reading.faces === 1, value: reading.faces === 1 ? 1 : 0, limit: 1, unit: '', comparison: '>=', hint: reading.faces ? `${reading.faces} faces were found in the ${name}.` : `No face was found in the ${name}.` },
    { id: `${id}.faceWidth`, label: `${Name}: face width`, ok: faceWidth >= limits.faceWidth, value: faceWidth, limit: limits.faceWidth, unit: '× width', comparison: '>=', hint: `The face is too small in the ${name}, or none was found.` },
    { id: `${id}.eyesLevel`, label: `${Name}: eyes level`, ok: eyeTilt <= limits.eyeTilt, value: eyeTilt, limit: limits.eyeTilt, unit: '°', comparison: '<=', hint: `The head is tilted in the ${name}, or its eyes were not found.` },
  ]
}

/** Exactly one face, at least 35% of the picture's width, the eyes within 6° of level. A face or eyes not found fail. */
export const portraitGates = (reading: PortraitReading): Gate[] => faceGates(reading, 'portrait', 'portrait', PORTRAIT_LIMITS)

/** The hair picture's checks: exactly one face, at least 20% of the picture's width, the eyes within 6° of level. */
export const hairPictureGates = (reading: PortraitReading): Gate[] => faceGates(reading, 'hairPicture', 'hair picture', HAIR_PICTURE_LIMITS)
