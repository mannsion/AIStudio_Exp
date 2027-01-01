import { test } from 'bun:test'
import { arcPoints, blastFrames, distance, landingPoints, leanFrames } from '../../../src/components/bit/motion.ts'
import { bodyOf, bubbleBox, bubbleFor, cheapest, dockBubbles, dockFit, handOf, hides, type Rect, samePlace, shareOn, stations } from '../../../src/components/bit/place.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (a: unknown, b: unknown, message = 'Values differ') => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`)
const near = (a: number, b: number, message = 'Numbers differ') => assert(Math.abs(a - b) < 0.01, `${message}: ${a} vs ${b}`)

const SIZE = 64
const VIEW = { width: 1000, height: 800 }
const within = (at: { x: number; y: number }) => at.x >= 0 && at.y >= 0 && at.x <= VIEW.width - SIZE && at.y <= VIEW.height - SIZE

test('stations: beside a control, never on it: left facing it, right turned round, under and over it', () => {
  const button: Rect = { x: 300, y: 200, width: 100, height: 40 }
  const spots = stations(button, VIEW, SIZE)
  same(spots.map((spot) => spot.side), ['left', 'right', 'below', 'above'], 'a small target has no inside spots')
  for (const spot of spots) {
    assert(hides(bodyOf(spot.at, SIZE), button) === 0, `${spot.side} hides the button`)
    assert(within(spot.at), `${spot.side} leaves the view`)
  }
  const [left, right] = spots
  assert(left.face === 1 && right.face === -1, 'he faces it from either side')
  const reach = handOf(left.at, SIZE, left.face), back = handOf(right.at, SIZE, right.face)
  assert(reach.x < button.x && button.x - reach.x < 8, `the left hand reaches its edge: ${reach.x}`)
  near(reach.y, button.y + button.height / 2, 'level with its middle')
  assert(back.x > button.x + button.width && back.x - (button.x + button.width) < 8, `turned round, his hand reaches its other edge: ${back.x}`)
  assert(left.bias < right.bias && right.bias < spots[2].bias && spots[2].bias < spots[3].bias, 'left first, then right, under, over')
})

test('stations: a big target offers its corners; near an edge a spot is kept in the view (and may lie on the target)', () => {
  const panel: Rect = { x: 100, y: 100, width: 400, height: 300 }
  const spots = stations(panel, VIEW, SIZE)
  const corners = spots.filter((spot) => spot.side === 'inside')
  assert(corners.length === 4, 'four inner corners')
  for (const corner of corners) assert(hides(bodyOf(corner.at, SIZE), panel) > 0 && shareOn(bodyOf(corner.at, SIZE), panel) > 0.999, 'a corner lies inside it')
  const edge: Rect = { x: 0, y: 300, width: 80, height: 30 }
  const atEdge = stations(edge, VIEW, SIZE)
  for (const spot of atEdge) assert(within(spot.at), `${spot.side} leaves the view`)
  assert(hides(bodyOf(atEdge[0].at, SIZE), edge) > 0, 'no room on its left: that spot lies on it')
  assert(hides(bodyOf(atEdge[1].at, SIZE), edge) === 0, 'its right is clear')
})

test('stations: seated to watch, his feet are level with its bottom, beside it', () => {
  const take: Rect = { x: 300, y: 100, width: 200, height: 120 }
  const [right, left] = stations(take, VIEW, SIZE, 'seat')
  assert(right.side === 'right' && right.face === -1 && left.side === 'left' && left.face === 1)
  for (const seat of [right, left]) {
    const body = bodyOf(seat.at, SIZE)
    near(body.y + body.height, take.y + take.height, 'feet on its bottom line')
    assert(hides(body, take) === 0, 'beside it, not on it')
  }
})

test('cheapest: the lowest cost wins, the first of equals', () => {
  same(cheapest([3, 1, 2, 1], (n) => n), 1)
  same(cheapest(['a', 'b', 'c'], () => 0), 'a')
})

test('dock: his drawing fills the slot, standing on its floor, centred across it', () => {
  const slot: Rect = { x: 900, y: 2, width: 32, height: 32 }
  const { at, scale } = dockFit(slot, SIZE)
  assert(scale > 0.3 && scale < 0.8, `a small Bit: ${scale}`)
  const drawn = (share: number) => at.y + SIZE / 2 + (SIZE * share - SIZE / 2) * scale
  assert(drawn(0.02) >= slot.y, 'his head stays in the slot')
  near(drawn(0.97), slot.y + slot.height - 1, 'his feet on its floor')
  near(at.x + SIZE / 2, slot.x + slot.width / 2, 'centred across it')
  const bigger = dockFit({ ...slot, height: 36 }, SIZE)
  assert(bigger.scale > scale, 'a taller slot, a bigger Bit')
})

test('bubbles: above him, toward the room; off the target, below the toolbar, away from the pointer', () => {
  const at = { x: 400, y: 300 }
  same(bubbleFor(at, SIZE, VIEW), { toward: 'left', below: false }, 'above him by default')
  same(bubbleFor({ x: 400, y: 10 }, SIZE, VIEW), { toward: 'left', below: true }, 'no room above: below')
  const target: Rect = { x: 200, y: 240, width: 190, height: 60 }
  const place = bubbleFor(at, SIZE, VIEW, { target })
  assert(place.toward === 'right' && shareOn(bubbleBox(at, SIZE, place), target) === 0, `away from what he acts on: ${JSON.stringify(place)}`)
  const pointer = { x: 300, y: 260 }
  const shy = bubbleFor(at, SIZE, VIEW, { pointer })
  const box = bubbleBox(at, SIZE, shy)
  assert(!(pointer.x > box.x && pointer.x < box.x + box.width && pointer.y > box.y && pointer.y < box.y + box.height), 'not under the pointer')
  const bar: Rect = { x: 0, y: 0, width: 1000, height: 36 }
  assert(bubbleFor({ x: 400, y: 70 }, SIZE, VIEW, { bar }).below, 'never over the toolbar')
})

test('bubbles in the dock: under its toolbar along its edge, over the slot when there is no room below', () => {
  const slot: Rect = { x: 900, y: 2, width: 32, height: 32 }
  const bar: Rect = { x: 0, y: 0, width: 1000, height: 36 }
  const { at } = dockFit(slot, SIZE)
  const place = dockBubbles(at, SIZE, slot, VIEW, bar)
  assert(place.below && place.toward === 'left' && place.dock, 'toward the room, hanging below')
  near(at.y + place.dock.edge, bar.height + 4, 'just under the toolbar')
  near(place.dock.inset, SIZE / 2 - slot.width / 2, 'along the slot\'s edge')
  const corner: Rect = { x: 8, y: 760, width: 32, height: 32 }
  const low = dockBubbles(dockFit(corner, SIZE).at, SIZE, corner, VIEW)
  assert(!low.below && low.toward === 'right', 'at the bottom left they open up and to the right')
  assert(samePlace(place, { ...place, dock: { ...place.dock } }) && !samePlace(place, low))
})

test('flights: the trip home lands exactly in the dock, no overshoot; leans follow the way he faces', () => {
  const from = { x: 100, y: 500 }, to = { x: 900, y: -10 }
  const home = landingPoints(from, to, 0.3)
  same(home[0], { offset: 0, x: from.x, y: from.y })
  same(home.at(-1), { offset: 1, x: to.x, y: to.y })
  const length = distance(from, to), ux = (to.x - from.x) / length, uy = (to.y - from.y) / length
  for (const point of home) assert((point.x - from.x) * ux + (point.y - from.y) * uy <= length + 1e-9, 'never past the dock')
  const out = arcPoints(from, to, 0.3)
  assert(out.some((point) => (point.x - from.x) * ux + (point.y - from.y) * uy > length), 'a flight out still settles with an overshoot')
  const lean = (frames: Keyframe[]) => String(frames.find((frame) => frame.offset === 0.45)?.transform)
  same(lean(leanFrames({ x: 0, y: 0 }, { x: 200, y: 0 })), 'rotate(14deg) scale(1,1)')
  same(lean(leanFrames({ x: 0, y: 0 }, { x: 200, y: 0 }, -1)), 'rotate(-14deg) scale(1,1)', 'mirrored, the lean is mirrored back')
  same(lean(blastFrames({ x: 0, y: 0 }, { x: 200, y: 0 }, 1)), 'translateY(0) rotate(16deg) scale(1,1)')
  same(lean(blastFrames({ x: 0, y: 0 }, { x: 200, y: 0 }, -1)), 'translateY(0) rotate(-16deg) scale(1,1)')
})
