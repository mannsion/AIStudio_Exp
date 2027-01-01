import { test } from 'bun:test'
import { deepStrictEqual, equal, ok } from 'node:assert/strict'
import type { VisionKeypoint, VisionPerson } from '../../src/lib/vision/types.ts'
import { DESIGN_ASPECT, LIMITS, armSpanOf, poseGates, poseMetrics, readPose } from '../../src/plugins/characters/server/gen/tpose.ts'
import { sizeAtModelScale } from '../../src/lib/image-inference/config.ts'
import { shapeOfAspect } from '../../src/server/picture-jobs/size.ts'

/** A hand whose fingers point `degrees` off straight out from the body (0: along a level arm), 60 px long, at its body wrist. */
function hand(side: 'left' | 'right', wrist: [number, number], degrees = 0): VisionPerson['hands'][number] {
  const out = side === 'left' ? 1 : -1
  const angle = degrees * Math.PI / 180
  const tip = (spread: number): [number, number] => [wrist[0] + out * 60 * Math.cos(angle) + spread * Math.sin(angle), wrist[1] - 60 * Math.sin(angle) + out * spread * Math.cos(angle)]
  const points: VisionKeypoint[] = [{ name: 'wrist', x: wrist[0], y: wrist[1], score: 0.9 }, ...(['index_4', 'middle_4', 'ring_4', 'little_4'] as const).map((name, index) => {
    const [x, y] = tip((index - 1.5) * 8)
    return { name, x, y, score: 0.9 }
  })]
  return { side, box: { x: wrist[0] - 60, y: wrist[1] - 60, width: 120, height: 120 }, score: 0.9, points }
}

/** A figure 1000 px tall standing from y 0 to 1000, with its body points at the given places and its hands along its arms (or turned). */
function person(points: Record<string, [number, number]>, box = { x: 0, y: 0, width: 1000, height: 1000 }, turn: number | null = 0): VisionPerson {
  const body: VisionKeypoint[] = Object.entries(points).map(([name, [x, y]]) => ({ name, x, y, score: 0.9 }))
  const hands = turn === null ? [] : (['left', 'right'] as const).flatMap((side) => points[`${side}_wrist`] ? [hand(side, points[`${side}_wrist`]!, turn)] : [])
  return { id: 0, score: 0.9, box, object: null, body, face: null, hands, feet: [] }
}

const T: Record<string, [number, number]> = {
  left_shoulder: [580, 200], right_shoulder: [420, 200], left_elbow: [750, 202], right_elbow: [250, 201], left_wrist: [920, 205], right_wrist: [80, 203],
  left_hip: [550, 500], right_hip: [450, 500], left_ankle: [580, 980], right_ankle: [420, 980],
}

const gate = (gates: ReturnType<typeof poseGates>, id: string) => gates.find((item) => item.id === id)!

test('one figure in a T pose passes every check', () => {
  const reading = readPose({ people: [person(T)] })
  deepStrictEqual({ ...reading, handTurn: null }, { people: 1, armLift: 0.005, armBend: 0.001, handTurn: null, feetApart: 0.16, armSpan: 0.96 })
  ok(reading.handTurn !== null && reading.handTurn < 3, `hands along the arms: ${reading.handTurn}`)
  ok(poseGates(reading).every((item) => item.ok), JSON.stringify(poseGates(reading)))
  equal(poseMetrics(reading, 'Design').length, 6)
})

test('palms raised toward the camera fail the hands check though the wrists are level; hands not found fail it too', () => {
  const raised = readPose({ people: [person(T, undefined, 90)] })
  ok(raised.handTurn !== null && Math.abs(raised.handTurn - 90) < 3, `turned: ${raised.handTurn}`)
  ok(gate(poseGates(raised), 'armsLevel').ok && gate(poseGates(raised), 'armsStraight').ok, 'the arm checks alone pass it')
  ok(!gate(poseGates(raised), 'handsAlong').ok, 'the hands check fails it')
  ok(gate(poseGates(readPose({ people: [person(T, undefined, 20)] })), 'handsAlong').ok, 'a relaxed hand passes')
  const unseen = readPose({ people: [person(T, undefined, null)] })
  equal(unseen.handTurn, null)
  ok(!gate(poseGates(unseen), 'handsAlong').ok, 'unmeasured never passes')
})

test('arms down in an A pose fail the level check', () => {
  const a = { ...T, left_elbow: [660, 330] as [number, number], right_elbow: [340, 330] as [number, number], left_wrist: [740, 460] as [number, number], right_wrist: [260, 460] as [number, number] }
  const gates = poseGates(readPose({ people: [person(a)] }))
  ok(!gate(gates, 'armsLevel').ok)
})

test('a bent arm, feet together and feet planted wide each fail their check', () => {
  ok(!gate(poseGates(readPose({ people: [person({ ...T, left_elbow: [720, 300] })] })), 'armsStraight').ok)
  ok(!gate(poseGates(readPose({ people: [person({ ...T, left_ankle: [510, 980], right_ankle: [490, 980] })] })), 'feetApart').ok)
  ok(!gate(poseGates(readPose({ people: [person({ ...T, left_ankle: [800, 980], right_ankle: [200, 980] })] })), 'feetNotWide').ok)
})

test('two figures, no figure, or points the pose model could not find never pass', () => {
  ok(!gate(poseGates(readPose({ people: [person(T), person(T, { x: 0, y: 0, width: 100, height: 100 })] })), 'onePerson').ok)
  const none = poseGates(readPose({ people: [] }))
  ok(none.every((item) => !item.ok))
  const { left_wrist: _wrist, left_ankle: _ankle, ...missing } = T
  const gates = poseGates(readPose({ people: [person(missing)] }))
  ok(!gate(gates, 'armsLevel').ok)
  ok(!gate(gates, 'feetApart').ok)
  ok(!gate(gates, 'feetNotWide').ok)
  equal(readPose({ people: [person(missing)] }).armSpan, null)
  ok(!gate(gates, 'armSpan').ok, 'a hand not found never passes the arm length')
})

test('the arm span is fingertip to fingertip over the height; arms drawn short fail it', () => {
  // the old designs' arms: the wrists pulled in so the fingertips span 0.8 of the height
  const short = { ...T, left_elbow: [670, 202] as [number, number], right_elbow: [330, 201] as [number, number], left_wrist: [760, 205] as [number, number], right_wrist: [240, 203] as [number, number] }
  const reading = readPose({ people: [person(short)] })
  ok(reading.armSpan !== null && Math.abs(reading.armSpan - 0.64) < 0.01, `short: ${reading.armSpan}`)
  ok(gate(poseGates(reading), 'armsLevel').ok && gate(poseGates(reading), 'armsStraight').ok, 'the pose checks alone pass it')
  ok(!gate(poseGates(reading), 'armSpan').ok, 'the arm length fails it')
  equal(LIMITS.armSpan, 0.92)
})

test('the height runs to the lowest foot point when the box stops above the feet, and the span takes the outermost fingertips', () => {
  // the box stops 200 px above the feet, as the vision service's boxes did on the old designs
  const figure = person(T, { x: 0, y: 0, width: 1000, height: 800 })
  figure.feet = [{ name: 'left_big_toe', x: 580, y: 1000, score: 0.9 }, { name: 'right_big_toe', x: 420, y: 1000, score: 0.9 }]
  equal(armSpanOf(figure), 0.96)
  // without the feet the ankles stand in for them (the box's 800 px alone would make the arms read 1.2)
  equal(armSpanOf(person(T, { x: 0, y: 0, width: 1000, height: 800 })), 0.98)
  // a fingertip the pose model is unsure of is not used
  const unsure = person(T)
  for (const hand of unsure.hands) for (const point of hand.points) if (point.name !== 'wrist') point.score = 0.1
  equal(armSpanOf(unsure), null)
})

/** The family sizes Weightroom gives each engine's preferred family (infrastructure/weightroom packages/core/src/sizes.json). */
const FAMILY_SIZES = {
  'minimax-h3-image': { native: [2048, 2048], multipleOf: 32, edge: null, megapixels: { max: 20 } },
  'qwen-image': { native: [2048, 2048], multipleOf: 32, edge: null, megapixels: null },
  'flux3-klein': { native: [2048, 2048], multipleOf: 16, edge: null, megapixels: { max: 4 } },
  sdxl: { native: [1216, 1216], multipleOf: 64, edge: null, megapixels: null },
  'flux1-dev': { native: [1024, 1024], multipleOf: 16, edge: null, megapixels: { min: 0.1, max: 2 } },
  krea2: { native: [1024, 1024], multipleOf: 16, edge: { min: 1024, max: 2048 }, megapixels: null },
  chroma: { native: [1152, 1152], multipleOf: 16, edge: null, megapixels: null },
} as const

test('the design is drawn on a square at each engine\'s own size: as wide as a T pose is tall', () => {
  const sizes = Object.fromEntries(Object.entries(FAMILY_SIZES).map(([engine, family]) => {
    const size = sizeAtModelScale(shapeOfAspect(DESIGN_ASPECT)!, { ...family, native: [...family.native] as [number, number] })
    return [engine, size ? `${size.width}x${size.height}` : null]
  }))
  deepStrictEqual(sizes, {
    'minimax-h3-image': '2048x2048', 'qwen-image': '2048x2048', 'flux3-klein': '2048x2048', sdxl: '1216x1216', 'flux1-dev': '1024x1024', krea2: '1024x1024', chroma: '1152x1152',
  })
  const shape = shapeOfAspect(DESIGN_ASPECT)!
  ok(shape.width >= shape.height, 'the width is at least the height')
})
