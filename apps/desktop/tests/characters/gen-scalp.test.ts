import { test } from 'bun:test'
import { deepStrictEqual, equal, ok } from 'node:assert/strict'
import { HAIR_SHOWN, hairShownGates, hairSigns, labOf, readScalp, SCALP_LIMITS, scalpGates, scalpMetrics } from '../../src/plugins/characters/server/gen/scalp.ts'

/**
 * A head drawn on a plain white picture: an ellipse of skin with its eyes where the reading puts them, and a `cap` painted over its
 * top (a colour, or strands: alternating lighter and darker columns of the skin's own colour).
 */
function head(cap: null | { colour: [number, number, number] } | { strands: number }, size = 400) {
  const data = new Uint8Array(size * size * 4).fill(255)
  const skin: [number, number, number] = [232, 190, 165]
  const cx = size / 2, cy = size * 0.5, rx = size * 0.24, ry = size * 0.33
  const eyeY = cy + ry * 0.05, eyeDx = rx * 0.42
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry
      if (dx * dx + dy * dy > 1) continue
      // soft shading: darker toward the sides, a pale highlight high on the scalp
      const shade = 1 - 0.12 * dx * dx
      const light = Math.max(0, 1 - ((x - cx * 0.9) ** 2 + (y - (cy - ry * 0.7)) ** 2) / (rx * 0.25) ** 2) * 14
      let colour: [number, number, number] = [skin[0] * shade + light, skin[1] * shade + light, skin[2] * shade + light]
      const capped = cap && y < eyeY - rx * 0.55
      if (capped && 'colour' in cap) colour = cap.colour
      if (capped && 'strands' in cap) { const k = Math.floor(x / 2) % 2 ? cap.strands : -cap.strands; colour = [colour[0] + k + 14, colour[1] + k + 22, colour[2] + k + 34] }
      const i = (y * size + x) * 4
      data[i] = Math.min(255, Math.max(0, colour[0])); data[i + 1] = Math.min(255, Math.max(0, colour[1])); data[i + 2] = Math.min(255, Math.max(0, colour[2]))
    }
  }
  const eyes: [[number, number], [number, number]] = [[cx - eyeDx, eyeY], [cx + eyeDx, eyeY]]
  const result = { faces: [{ box: { x: cx - rx * 0.8, y: eyeY - rx * 0.6, width: rx * 1.6, height: rx * 2 }, landmarks: [eyes[0], eyes[1]] }], people: [] }
  return { picture: { width: size, height: size, data }, result: result as unknown as Parameters<typeof readScalp>[1] }
}

test('a colour reads as lightness and hue: white, black and a skin tone', () => {
  const white = labOf(255, 255, 255), black = labOf(0, 0, 0), skin = labOf(232, 190, 165)
  ok(Math.abs(white[0] - 100) < 0.1 && Math.abs(white[1]) < 0.1 && Math.abs(white[2]) < 0.1)
  ok(Math.abs(black[0]) < 0.1)
  ok(skin[0] > 70 && skin[0] < 90 && skin[1] > 5 && skin[2] > 10, JSON.stringify(skin))
})

test('a bald head passes: its scalp is the cheeks\' skin, shaded and with a highlight, and as smooth', () => {
  const { picture, result } = head(null)
  const reading = readScalp(picture, result)
  ok(reading.pixels > 2000, `${reading.pixels} scalp pixels`)
  ok(reading.hairShare !== null && reading.hairShare <= 0.02, `hair share ${reading.hairShare}`)
  ok(reading.texture !== null && reading.texture < 1.5, `texture ${reading.texture}`)
  ok(scalpGates(reading, 'design', 'design').every((gate) => gate.ok))
  deepStrictEqual(scalpMetrics(reading, 'design', 'Design').map((metric) => metric.id), ['design.scalpHair', 'design.scalpTexture'])
  // and it is no hair picture
  ok(hairSigns(reading) < HAIR_SHOWN && !hairShownGates(reading, 'hairPicture', 'hair picture')[0]!.ok)
})

test('hair of any colour on the head fails the bare-scalp check and passes the hair picture\'s', () => {
  for (const [name, colour] of [['black', [28, 24, 22]], ['brown', [92, 60, 40]], ['red', [170, 70, 40]], ['blue', [70, 110, 200]], ['pink', [240, 150, 190]]] as const) {
    const { picture, result } = head({ colour: [...colour] })
    const reading = readScalp(picture, result)
    ok(reading.hairShare !== null && reading.hairShare > 0.6, `${name}: hair share ${reading.hairShare}`)
    const gates = scalpGates(reading, 'portrait', 'portrait')
    equal(gates.find((gate) => gate.id === 'portrait.scalpBare')!.ok, false, name)
    ok(/has hair on the head/.test(gates[0]!.hint))
    ok(hairShownGates(reading, 'hairPicture', 'hair picture')[0]!.ok, `${name}: the hair picture's check`)
  }
})

test('hair as light as the skin is caught by its strands', () => {
  const { picture, result } = head({ strands: 16 })
  const reading = readScalp(picture, result)
  ok(reading.texture !== null && reading.texture > SCALP_LIMITS.texture, `texture ${reading.texture}`)
  equal(scalpGates(reading, 'design', 'design').find((gate) => gate.id === 'design.scalpSmooth')!.ok, false)
  ok(hairShownGates(reading, 'hairPicture', 'hair picture')[0]!.ok)
})

test('a head that cannot be measured fails both ways: no face, no eyes, or the head cut off', () => {
  const { picture, result } = head(null)
  const none = readScalp(picture, { faces: [], people: [] } as unknown as Parameters<typeof readScalp>[1])
  deepStrictEqual(none, { pixels: 0, hairShare: null, texture: null })
  ok(scalpGates(none, 'design', 'design').every((gate) => !gate.ok && /could not be measured/.test(gate.hint)))
  ok(!hairShownGates(none, 'hairPicture', 'hair picture')[0]!.ok)
  const blind = { faces: [{ box: (result as unknown as { faces: { box: unknown }[] }).faces[0]!.box, landmarks: [] }], people: [] } as unknown as Parameters<typeof readScalp>[1]
  equal(readScalp(picture, blind).hairShare, null)
  // the eyes at the very top of the picture: there is no scalp in it to measure
  const high = { faces: [{ box: { x: 100, y: 0, width: 200, height: 200 }, landmarks: [[150, 6], [250, 6]] }], people: [] } as unknown as Parameters<typeof readScalp>[1]
  equal(readScalp(picture, high).hairShare, null)
})
