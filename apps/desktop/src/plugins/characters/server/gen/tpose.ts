import type { VisionKeypoint, VisionPerson, VisionResult } from '~/lib/vision/types'
import type { Gate, Metric } from '../../contracts/types'

/**
 * Whether a design picture shows one figure in the T pose the sculpt needs, measured from the vision service's body points: arms
 * level at shoulder height and straight, the hands along the arms (palms raised toward the camera turn the fingers a right angle
 * off the arm's line while the wrists stay level), the feet apart and not planted wide. The limits are the People flow's body check
 * (backup/people-pipeline-2026-11-11, server/stages/body-check.ts), as shares of the figure's height. Nothing here judges: every
 * number is a distance between found points. Pure.
 *
 * The arms' length is measured too: the span from fingertip to fingertip over the figure's height. A person's span is about their
 * height (1.0, two standard deviations about ±0.06); the reading may come out a little short of it (the figure's top is the top of
 * its box, so hair on the crown adds to the height, and the points are read at 1024 px): 0.92 is the least a whole arm reads. The
 * five designs drawn on the old 2:3 canvas, whose fingertips touched the frame's sides, read 0.745 to 0.873; nothing in this limit
 * comes from them.
 */

export const LIMITS = { armLift: 0.12, armBend: 0.06, handTurn: 30, feetTogether: 0.06, feetWide: 0.45, armSpan: 0.92 } as const

/**
 * The design's canvas: square. A T pose is about as wide as it is tall (the arm span is about the height), so it needs a canvas whose
 * width is at least its height, and of those shapes the square gives the figure the most rows at the model's own size (sizeAtModelScale:
 * 2048×2048 on MiniMax H3 Image, Qwen-Image 2.1 and FLUX 3 Klein, 1216×1216 on SDXL/Illustrious, 1152×1152 on Chroma, 1024×1024 on
 * FLUX.1 [dev], Krea 2 and the 1-megapixel engines). On 2:3 the arms had to fit two thirds of the height and were drawn short.
 */
export const DESIGN_ASPECT = '1:1'
/** Points the pose model is less sure of than this are not used. */
const SURE = 0.3
/** The four fingers' tips in the vision service's hand points (the thumb points its own way). */
const FINGERTIPS = new Set(['index_4', 'middle_4', 'ring_4', 'little_4'])

const round = (value: number) => Math.round(value * 1000) / 1000

/** The largest person found (the figure), or null. */
export function figureOf(result: Pick<VisionResult, 'people'>): VisionPerson | null {
  return [...result.people].sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)[0] ?? null
}

export interface PoseReading {
  people: number
  /** Per side: how far the wrist is off shoulder height and the elbow off the shoulder–wrist line, as shares of the figure's height. */
  armLift: number | null
  armBend: number | null
  /** Degrees the worse hand (its wrist to its fingertips) points off its arm's line (shoulder to wrist); null unless both hands were found. */
  handTurn: number | null
  /** How far apart the ankles are, as a share of the figure's height. */
  feetApart: number | null
  /** The span from the outermost fingertip of one hand to that of the other, over the figure's height; null unless both hands were found. */
  armSpan: number | null
}

/**
 * The figure's height in pixels: from the top of its box (or a point above it) to the lowest point found, its toes and heels, else its
 * ankles, else the box's bottom (the box can stop above the feet).
 */
function heightOf(person: VisionPerson): number {
  const ys = [...person.body, ...person.feet].filter((point) => point.score >= SURE).map((point) => point.y)
  const top = Math.min(person.box.y, ...ys)
  const bottom = Math.max(person.box.y + person.box.height, ...ys)
  return Math.max(bottom - top, 1)
}

/**
 * The arm span over the height: on each side of the figure's middle (between its shoulders, else its box's), the sure fingertip
 * farthest out, and the distance between the two. Null when either side has none.
 */
export function armSpanOf(person: VisionPerson): number | null {
  const shoulders = person.body.filter((point) => (point.name === 'left_shoulder' || point.name === 'right_shoulder') && point.score >= SURE)
  const middle = shoulders.length === 2 ? (shoulders[0]!.x + shoulders[1]!.x) / 2 : person.box.x + person.box.width / 2
  const tips = person.hands.flatMap((hand) => hand.points.filter((point) => FINGERTIPS.has(point.name) && point.score >= SURE))
  const outermost = (side: 1 | -1) => tips.filter((tip) => (tip.x - middle) * side > 0).sort((a, b) => (b.x - a.x) * side)[0]
  const one = outermost(1)
  const other = outermost(-1)
  if (!one || !other) return null
  return round(Math.hypot(one.x - other.x, one.y - other.y) / heightOf(person))
}

export function readPose(result: Pick<VisionResult, 'people'>): PoseReading {
  const person = figureOf(result)
  if (!person) return { people: 0, armLift: null, armBend: null, handTurn: null, feetApart: null, armSpan: null }
  const unit = Math.max(person.box.height, 1)
  const at = (name: string): VisionKeypoint | null => {
    const point = person.body.find((item) => item.name === name)
    return point && point.score >= SURE ? point : null
  }
  const lifts: number[] = []
  const bends: number[] = []
  const turns: number[] = []
  for (const side of ['left', 'right'] as const) {
    const shoulder = at(`${side}_shoulder`)
    const elbow = at(`${side}_elbow`)
    const wrist = at(`${side}_wrist`)
    if (!shoulder || !wrist) continue
    lifts.push(Math.abs(wrist.y - shoulder.y) / unit)
    if (elbow) bends.push(Math.abs(elbow.y - (shoulder.y + wrist.y) / 2) / unit)
    // the hand's own direction: from its wrist to the middle of the fingertips the pose model is sure of
    const hand = person.hands.find((item) => item.side === side)
    const root = hand?.points.find((point) => point.name === 'wrist' && point.score >= SURE)
    const tips = hand?.points.filter((point) => FINGERTIPS.has(point.name) && point.score >= SURE) ?? []
    if (!root || !tips.length) continue
    const along = [wrist.x - shoulder.x, wrist.y - shoulder.y] as const
    const points = [tips.reduce((sum, tip) => sum + tip.x, 0) / tips.length - root.x, tips.reduce((sum, tip) => sum + tip.y, 0) / tips.length - root.y] as const
    const lengths = Math.hypot(...along) * Math.hypot(...points)
    if (lengths > 0) turns.push(Math.acos(Math.max(-1, Math.min(1, (along[0] * points[0] + along[1] * points[1]) / lengths))) * 180 / Math.PI)
  }
  const left = at('left_ankle')
  const right = at('right_ankle')
  return {
    people: result.people.length,
    armLift: lifts.length === 2 ? round(Math.max(...lifts)) : null,
    armBend: bends.length ? round(Math.max(...bends)) : null,
    handTurn: turns.length === 2 ? Math.round(Math.max(...turns) * 10) / 10 : null,
    feetApart: left && right ? round(Math.abs(left.x - right.x) / unit) : null,
    armSpan: armSpanOf(person),
  }
}

/** The reading as measurements, under `group`. */
export function poseMetrics(reading: PoseReading, group: string, prefix = ''): Metric[] {
  const rows: Metric[] = [{ id: `${prefix}people`, label: 'People found', value: reading.people, unit: '', group }]
  if (reading.armLift !== null) rows.push({ id: `${prefix}armLift`, label: 'Wrist off shoulder height', value: reading.armLift, unit: '× height', group })
  if (reading.armBend !== null) rows.push({ id: `${prefix}armBend`, label: 'Elbow off the arm line', value: reading.armBend, unit: '× height', group })
  if (reading.handTurn !== null) rows.push({ id: `${prefix}handTurn`, label: 'Hand off the arm\'s line', value: reading.handTurn, unit: '°', group })
  if (reading.feetApart !== null) rows.push({ id: `${prefix}feetApart`, label: 'Ankles apart', value: reading.feetApart, unit: '× height', group })
  if (reading.armSpan !== null) rows.push({ id: `${prefix}armSpan`, label: 'Arm span, fingertip to fingertip', value: reading.armSpan, unit: '× height', group })
  return rows
}

const gate = (id: string, label: string, value: number, limit: number, comparison: Gate['comparison'], unit: string, hint: string): Gate => ({
  id, label, value, limit, unit, comparison, hint, ok: comparison === '<=' ? value <= limit : value >= limit,
})

/**
 * The checks the views need of the picture they are drawn from. A point the pose model could not find fails its check (its value is
 * the worst one), so a picture whose arms cannot be found never passes as a T pose.
 */
export function poseGates(reading: PoseReading): Gate[] {
  return [
    gate('onePerson', 'One figure in the picture', reading.people === 1 ? 1 : 0, 1, '>=', '', reading.people ? `${reading.people} people were found.` : `No figure was found.`),
    gate('armsLevel', 'Arms level at shoulder height', reading.armLift ?? 1, LIMITS.armLift, '<=', '× height', `The arms are not straight out at shoulder height, or a wrist was not found.`),
    gate('armsStraight', 'Arms straight', reading.armBend ?? 1, LIMITS.armBend, '<=', '× height', `An arm is bent, or an elbow was not found.`),
    gate('handsAlong', 'Hands along the arms', reading.handTurn ?? 180, LIMITS.handTurn, '<=', '°', `A hand is turned off its arm's line (palms raised, or the forearms pointing at the camera), or a hand was not found.`),
    gate('feetApart', 'Feet apart', reading.feetApart ?? 0, LIMITS.feetTogether, '>=', '× height', `The feet are together, or an ankle was not found.`),
    gate('feetNotWide', 'Feet not planted wide', reading.feetApart ?? 1, LIMITS.feetWide, '<=', '× height', `The legs are planted in a wide stance, or an ankle was not found.`),
    gate('armSpan', 'Arms full length', reading.armSpan ?? 0, LIMITS.armSpan, '>=', '× height', `The arms are drawn short: a person's span from fingertip to fingertip is about their height, or a hand was not found.`),
  ]
}
