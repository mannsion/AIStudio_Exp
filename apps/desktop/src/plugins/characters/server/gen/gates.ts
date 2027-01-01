import type { Gate } from '../../contracts/types'
import { CAMERAS, type CameraId } from '../../domain/cameras'

/**
 * The views' checks, computed from what the `comfy view-matte` tool measured of each view against its guide (its overlap with the
 * guide's outline and the share drawn outside it). Pure.
 */

/** The limits the views are measured against: a view below this overlap with its guide, or with more of it drawn outside, misses its check. */
export const MIN_OVERLAP = 0.72
export const MAX_STRAY = 0.04

export type MatteView = { label: string; file: string; height: number; guideOverlap: number; strayShare: number }

/** The matte's per-view numbers, read structurally: a view it did not measure is said, never passed. */
export function matteViews(metrics: unknown): MatteView[] {
  const views = (metrics as { views?: unknown } | null)?.views
  if (!Array.isArray(views)) return []
  return views.flatMap((row): MatteView[] => {
    const item = row as Partial<MatteView>
    return typeof item.label === 'string' && typeof item.guideOverlap === 'number' && typeof item.strayShare === 'number'
      ? [{ label: item.label, file: typeof item.file === 'string' ? item.file : '', height: typeof item.height === 'number' ? item.height : 0, guideOverlap: item.guideOverlap, strayShare: item.strayShare }]
      : []
  })
}

/** Each view held to its guide: overlap and stray, one gate each. A camera the matte did not measure fails both. */
export function viewGates(views: readonly MatteView[], ids: readonly CameraId[] = CAMERAS.map((camera) => camera.id)): Gate[] {
  return ids.flatMap((id): Gate[] => {
    const camera = CAMERAS.find((item) => item.id === id)!
    const view = views.find((item) => item.label === id)
    const overlap = view?.guideOverlap ?? 0
    const stray = view?.strayShare ?? 1
    return [
      { id: `overlap.${id}`, label: `${camera.label}: overlap with its guide`, ok: overlap >= MIN_OVERLAP, value: overlap, limit: MIN_OVERLAP, unit: '', comparison: '>=', hint: view ? `The ${camera.label.toLowerCase()} view strays from the 3D guess.` : `The ${camera.label.toLowerCase()} view was not measured.` },
      { id: `stray.${id}`, label: `${camera.label}: drawn outside its guide`, ok: stray <= MAX_STRAY, value: stray, limit: MAX_STRAY, unit: 'share', comparison: '<=', hint: view ? `Too much of the ${camera.label.toLowerCase()} view lies outside the 3D guess.` : `The ${camera.label.toLowerCase()} view was not measured.` },
    ]
  })
}

/**
 * The head ring's limits (the bust grow_bust cuts from the guess, drawn from the portrait; measured above the neck, where the head
 * is). The portrait laid on the bust's front guide by `comfy portrait-frame` overlapped it 0.946 to 0.970 on the five bodies the app
 * has made (anime, realistic, goblin, orc, alien), so a fit below HEAD_FIT_MIN has laid the portrait on something that is not the
 * head (a cut-out that lost its hair, a guide of a broken bust). The views' limits come from the same five: each body view the views
 * stage drew, enlarged onto the bust's frame and set onto the bust's guide as `view-matte` sets a head view (`bust: true`),
 * overlapped 0.84 to 0.975 and drew at most 0.085 of the guide's head outside it grown by HEAD_GUIDE_MARGIN (gen/args.ts), all but
 * one: the anime woman's right side, whose bun the drawing put behind the head and the guess on top of it (overlap 0.79, 0.134
 * outside), a view that disagrees with the others. A head view is held tighter than a body view (0.72 and 0.04
 * outside a margin twice as wide on a figure four times smaller), since above the neck there is only the head to agree on.
 */
export const HEAD_FIT_MIN = 0.85
export const HEAD_MIN_OVERLAP = 0.8
export const HEAD_MAX_STRAY = 0.1

/** The cameras behind the head, where a portrait source can draw a face that is not there. */
export const BACK_VIEWS: readonly CameraId[] = ['back', 'backLeft', 'backRight']

type FaceRecord = {
  faces: readonly { score: number; box?: { width: number }; landmarks?: readonly unknown[] }[]
  people: readonly { face: { score: number; box?: { width: number }; eyes: { left: unknown; right: unknown } } | null }[]
}

/**
 * How far apart a face's two eyes are across the picture, as a share of the face's own width: what says which way the face is
 * turned. Measured on the body ring's views of five characters and on their portraits: 0.45 to 0.53 from the front, 0.35 to 0.38
 * from a front quarter, 0.19 to 0.23 from the side, 0.16 to 0.20 from a back quarter and 0.10 from behind (the points' detector
 * names two eyes on every head, seen or not). Null when the record has no box or not both eyes.
 */
function eyeSpread(left: unknown, right: unknown, width: number | undefined): number | null {
  if (!Array.isArray(left) || !Array.isArray(right) || !width || !(width > 0)) return null
  const a = Number(left[0]), b = Number(right[0])
  return Number.isFinite(a) && Number.isFinite(b) ? Math.abs(b - a) / width : null
}

/**
 * The faces turned toward the camera that the vision service found in a picture: SCRFD's (`faces`, with a score of at least
 * FACE_SCORE) and the whole-body points' faces, each counted only when its eyes are at least FACE_TURNED of its width apart. From
 * behind a head, and from a back quarter, the edge of a cheek, a brow or a tusk is drawn rightly and a detector still names a face
 * with two eyes there, close together; a face drawn on the back of the head has its eyes apart as a face seen from the front has.
 * A face whose spread cannot be measured (no box, an eye missing) is not counted: the detector was not sure of it.
 */
export const FACE_SCORE = 0.5
/** Between the side's and back quarter's largest (0.23) and a front quarter's smallest (0.35). */
export const FACE_TURNED = 0.29
export function facesSeen(result: FaceRecord): number {
  const turned = (spread: number | null) => spread !== null && spread >= FACE_TURNED
  const found = result.faces.filter((face) => face.score >= FACE_SCORE && turned(eyeSpread(face.landmarks?.[0], face.landmarks?.[1], face.box?.width))).length
  const drawn = result.people.filter((person) => person.face && turned(eyeSpread(person.face.eyes.left, person.face.eyes.right, person.face.box?.width))).length
  return Math.max(found, drawn)
}

/** What was seen on each back view: the faces found, or null where the vision service could not read it (never a pass). */
export type BackReading = Partial<Record<CameraId, number | null>>

/** Each head view held to its guide above the neck (overlap and stray), and each back view to having no face. A view not measured or not read fails. */
export function headViewGates(views: readonly MatteView[], back: BackReading, fit: { overlap: number } | null): Gate[] {
  const gates: Gate[] = [{
    id: 'head.fit', label: 'Head: the portrait laid on the bust', ok: (fit?.overlap ?? 0) >= HEAD_FIT_MIN, value: fit?.overlap ?? 0, limit: HEAD_FIT_MIN, unit: '', comparison: '>=',
    hint: fit ? 'The portrait\'s head does not lie on the bust\'s front guide: its cut-out or the bust is not a head. Look at the head ring\'s fit picture.' : `The portrait was not fitted.`,
  }]
  for (const camera of CAMERAS) {
    const view = views.find((item) => item.label === camera.id)
    const overlap = view?.guideOverlap ?? 0
    const stray = view?.strayShare ?? 1
    const name = camera.label.toLowerCase()
    gates.push(
      { id: `head.overlap.${camera.id}`, label: `Head, ${name}: overlap with its guide`, ok: overlap >= HEAD_MIN_OVERLAP, value: overlap, limit: HEAD_MIN_OVERLAP, unit: '', comparison: '>=', hint: view ? `The head's ${name} view strays from the bust.` : `The head's ${name} view was not measured.` },
      { id: `head.stray.${camera.id}`, label: `Head, ${name}: drawn outside its guide`, ok: stray <= HEAD_MAX_STRAY, value: stray, limit: HEAD_MAX_STRAY, unit: 'share', comparison: '<=', hint: view ? `Too much of the head's ${name} view lies outside the bust.` : `The head's ${name} view was not measured.` },
    )
  }
  for (const id of BACK_VIEWS) {
    const name = CAMERAS.find((camera) => camera.id === id)!.label.toLowerCase()
    const seen = back[id]
    gates.push({
      id: `head.noFace.${id}`, label: `Head, ${name}: no face on the back of the head`, ok: seen === 0, value: seen ?? 1, limit: 0, unit: '', comparison: '<=',
      hint: seen === null || seen === undefined ? `The vision service could not read the head's ${name} view. Check that vision is on and running.` : `A face was drawn on the back of the head in the ${name} view.`,
    })
  }
  return gates
}

type Point = readonly [number, number]
type EyeRecord = {
  faces: readonly { score: number; box: { width: number }; landmarks: readonly Point[] }[]
  people: readonly { face: { box: { width: number }; eyes: { left: Point | null; right: Point | null } } | null }[]
}

/** The eyes of the largest face the vision service found ([left, right] in the picture's pixels): SCRFD's first two landmarks, else the whole-body points' eye centres. */
export function eyesOf(result: EyeRecord): [Point, Point] | null {
  const scrfd = [...result.faces].filter((face) => face.landmarks.length >= 2).sort((a, b) => b.box.width - a.box.width)[0]
  if (scrfd) return [scrfd.landmarks[0]!, scrfd.landmarks[1]!]
  const person = result.people.filter((item) => item.face?.eyes.left && item.face.eyes.right).sort((a, b) => b.face!.box.width - a.face!.box.width)[0]
  return person ? [person.face!.eyes.left!, person.face!.eyes.right!] : null
}

/**
 * The cross-check of the portrait's fit, reported, never a check: the portrait's eyes as the fit placed them against the design's eyes
 * seen in the bust's front view. `apart` is how far the two eye lines' middles lie apart over the portrait's eye span; `span` the
 * portrait's eye span over the design's. On the five bodies the app has made: apart 0.02 to 0.09, span 0.97 to 1.10.
 */
export function eyeCheck(portrait: readonly [Point, Point], design: readonly [Point, Point], fit: { scale: number; shift: readonly [number, number] }): { apart: number; span: number } {
  const placed = portrait.map(([x, y]) => [x * fit.scale + fit.shift[0], y * fit.scale + fit.shift[1]] as const)
  const middle = (eyes: readonly Point[]) => [(eyes[0]![0] + eyes[1]![0]) / 2, (eyes[0]![1] + eyes[1]![1]) / 2] as const
  const span = (eyes: readonly Point[]) => Math.hypot(eyes[0]![0] - eyes[1]![0], eyes[0]![1] - eyes[1]![1])
  const [a, b] = [middle(placed), middle(design)]
  const round = (value: number) => Math.round(value * 1000) / 1000
  return { apart: round(Math.hypot(a[0] - b[0], a[1] - b[1]) / Math.max(span(placed), 1)), span: round(span(placed) / Math.max(span(design), 1)) }
}
