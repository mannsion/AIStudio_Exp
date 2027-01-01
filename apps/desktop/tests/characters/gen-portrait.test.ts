import { test } from 'bun:test'
import { deepStrictEqual as deepEqual, equal, ok } from 'node:assert/strict'
import type { VisionFaceId, VisionPerson, VisionResult } from '../../src/lib/vision/types.ts'
import { HAIR_CUT, HAIR_PICTURE_LIMITS, HEAD_CUT, hairPictureGates, headBox, PORTRAIT_LIMITS, portraitGates, portraitMetrics, readPortrait } from '../../src/plugins/characters/server/gen/portrait.ts'

/** A portrait 2048 wide with whole-body faces of these widths, eyes at these points. */
function result(faces: { width: number; left: [number, number] | null; right: [number, number] | null }[], ids: VisionFaceId[] = []): Pick<VisionResult, 'faces' | 'people' | 'image'> {
  const people = faces.map((face, id): VisionPerson => ({
    id, score: 0.9, box: { x: 0, y: 0, width: 2048, height: 2048 }, object: null, body: [], hands: [], feet: [],
    face: { box: { x: 500, y: 300, width: face.width, height: face.width }, score: 0.9, landmarks: [], eyes: { left: face.left, right: face.right }, mouth: null },
  }))
  return { image: { width: 2048, height: 2048 }, people, faces: ids }
}
const gate = (gates: ReturnType<typeof portraitGates>, id: string) => gates.find((item) => item.id === id)!

test('one large level face passes', () => {
  const reading = readPortrait(result([{ width: 1000, left: [1200, 900], right: [800, 910] }]))
  equal(reading.faces, 1)
  equal(reading.faceWidth, 0.488)
  ok(reading.eyeTilt !== null && reading.eyeTilt < 2)
  ok(portraitGates(reading).every((item) => item.ok))
  equal(portraitMetrics(reading).length, 3)
})

test('a small face, a tilted head, two faces or none fail', () => {
  ok(!gate(portraitGates(readPortrait(result([{ width: 600, left: [1200, 900], right: [800, 900] }]))), 'portrait.faceWidth').ok)
  // 10° tilt
  const tilted = readPortrait(result([{ width: 1000, left: [1200, 900 + 400 * Math.tan(Math.PI / 18)], right: [800, 900] }]))
  ok(Math.abs(tilted.eyeTilt! - 10) < 0.01)
  ok(!gate(portraitGates(tilted), 'portrait.eyesLevel').ok)
  const two = portraitGates(readPortrait(result([{ width: 1000, left: [1200, 900], right: [800, 900] }, { width: 300, left: null, right: null }])))
  ok(!gate(two, 'portrait.oneFace').ok)
  const none = portraitGates(readPortrait(result([])))
  ok(none.every((item) => !item.ok))
  ok(!gate(portraitGates(readPortrait(result([{ width: 1000, left: null, right: [800, 900] }]))), 'portrait.eyesLevel').ok)
})

test('SCRFD faces are read first when the pipeline has them', () => {
  const ids: VisionFaceId[] = [{ box: { x: 0, y: 0, width: 900, height: 900 }, score: 0.9, landmarks: [[700, 800], [1100, 800], [900, 950], [750, 1100], [1050, 1100]], embedding: [] }]
  const reading = readPortrait(result([], ids))
  equal(reading.faces, 1)
  equal(reading.eyeTilt, 0)
  ok(portraitGates(reading).every((item) => item.ok))
})

test('the same face found under two people counts once', () => {
  // a close-up is often read as two people (the head, and the head with the shoulders), each carrying the same face
  const reading = readPortrait(result([{ width: 818, left: [1200, 900], right: [800, 902] }, { width: 819, left: [1201, 900], right: [800, 902] }]))
  equal(reading.faces, 1)
  ok(gate(portraitGates(reading), 'portrait.oneFace').ok)
})

/** A body picture with one figure whose face box is this. */
function body(face: { x: number; y: number; width: number; height: number } | null, size = 2016): Pick<VisionResult, 'people' | 'image'> {
  const figure: VisionPerson = {
    id: 1, score: 0.9, box: { x: 300, y: 80, width: 1400, height: 1800 }, object: null, body: [], hands: [], feet: [],
    face: face ? { box: face, score: 0.9, landmarks: [], eyes: { left: null, right: null }, mouth: null } : null,
  }
  // a smaller second person never decides the cut
  const other: VisionPerson = { ...figure, id: 2, box: { x: 0, y: 0, width: 50, height: 50 }, face: { box: { x: 5, y: 5, width: 20, height: 20 }, score: 0.9, landmarks: [], eyes: { left: null, right: null }, mouth: null } }
  return { image: { width: size, height: size }, people: [other, figure] }
}

test('the head cut is a square about the figure\'s face, inside the picture', () => {
  // the face of a design drawn on 2016 px: 140 px wide, near the top
  const box = headBox(body({ x: 937.6, y: 183, width: 139.7, height: 130.6 }))!
  equal(box.width, Math.round(139.7 * HEAD_CUT.widths))
  equal(box.width, box.height)
  // centred on the face, with room above it for the hair on the crown
  ok(Math.abs(box.x + box.width / 2 - (937.6 + 139.7 / 2)) <= 1)
  equal(box.y, Math.round(183 - 130.6 * HEAD_CUT.above))
  ok(box.y + box.height > 183 + 130.6 * 1.4, 'the chin and the neck are inside')
  ok(box.y < 183 - 130.6 * 0.6, 'the crown is inside')
})

test('a head at the picture\'s edge keeps the cut inside, and no face gives no cut', () => {
  const top = headBox(body({ x: 20, y: 10, width: 200, height: 190 }))!
  equal(top.x, 0)
  equal(top.y, 0)
  equal(top.width, Math.round(200 * HEAD_CUT.widths))
  const corner = headBox(body({ x: 1800, y: 1800, width: 200, height: 190 }))!
  equal(corner.x + corner.width, 2016)
  equal(corner.y + corner.height, 2016)
  // a picture smaller than the square: the whole picture
  const small = headBox(body({ x: 100, y: 100, width: 200, height: 190 }, 400))!
  equal(small.width, 400)
  equal(small.x, 0)
  equal(headBox(body(null)), null)
  equal(headBox({ image: { width: 2016, height: 2016 }, people: [] }), null)
})

test('the cut sizes the portrait\'s face above the portrait\'s own limit', () => {
  // the edit keeps the framing of the cut it is given (measured 0.95 of the cut's share), so the face's share of the cut must clear the limit with room
  ok(0.95 / HEAD_CUT.widths >= PORTRAIT_LIMITS.faceWidth * 1.1)
})

test('the hair picture is cut wider than the portrait and has its own checks', () => {
  const figure = body({ x: 937.6, y: 183, width: 139.7, height: 130.6 })
  const head = headBox(figure)!, wide = headBox(figure, HAIR_CUT)!
  equal(wide.width, Math.round(139.7 * HAIR_CUT.widths))
  ok(wide.width > head.width && wide.y <= head.y, 'the wide cut holds the portrait\'s')
  ok(wide.y + wide.height > 183 + 130.6 * 2.5, 'the shoulders and the top of the chest are inside')
  // the face is smaller in it than a portrait may be, and still passes as a hair picture
  const reading = readPortrait(result([{ width: 580, left: [1200, 900], right: [800, 902] }]))
  equal(reading.faceWidth, 0.283)
  ok(!gate(portraitGates(reading), 'portrait.faceWidth').ok)
  const gates = hairPictureGates(reading)
  ok(gates.every((item) => item.ok))
  deepEqual(gates.map((item) => item.id), ['hairPicture.oneFace', 'hairPicture.faceWidth', 'hairPicture.eyesLevel'])
  equal(gates[1]!.limit, HAIR_PICTURE_LIMITS.faceWidth)
  ok(gates[0]!.label.startsWith('Hair picture: '))
  ok(0.95 / HAIR_CUT.widths >= HAIR_PICTURE_LIMITS.faceWidth * 1.1, 'the cut sizes the face above the hair picture\'s limit')
  // a face far too small, or two faces, fail
  ok(!hairPictureGates(readPortrait(result([{ width: 300, left: [1200, 900], right: [800, 900] }])))[1]!.ok)
  ok(!hairPictureGates(readPortrait(result([{ width: 600, left: [1200, 900], right: [800, 900] }, { width: 200, left: null, right: null }])))[0]!.ok)
  deepEqual(portraitMetrics(reading, 'Hair picture', 'hairPicture').map((item) => item.id), ['hairPicture.faces', 'hairPicture.faceWidth', 'hairPicture.eyeTilt'])
})
