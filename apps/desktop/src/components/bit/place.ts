import type { Pt } from './motion'

/**
 * Where Bit stands and where his words go, as plain geometry: the spots beside a target he can act from (never on it), how he
 * fits his dock, and the way his bubbles open. No DOM: the player measures the view and weighs what each spot would hide
 * (`cheapest`). Every box is in the overlay's coordinates; `size` is the avatar's box at his full size.
 */
export type Rect = { x: number; y: number; width: number; height: number }
export type Area = { width: number; height: number }
/** The way Bit faces: 1 right, -1 left (his drawing mirrored, his hand on the left). */
export type Face = 1 | -1

/** The robot inside his box, as shares of its size (arms, antenna and shadow; a prop in hand reaches past it), the same both ways
 * he faces. */
export const BODY = { left: 0.22, right: 0.78, top: 0.02, bottom: 0.97 } as const
/** Where his hand is, facing right. */
export const HAND = { x: 0.75, y: 0.6 } as const
/** The gap he keeps from what he acts on. */
const GAP = 2

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), Math.max(min, max))
const areaOf = (rect: Rect) => Math.max(0, rect.width) * Math.max(0, rect.height)

/** His body with his box at `at`. */
export const bodyOf = (at: Pt, size: number): Rect => ({
  x: at.x + size * BODY.left, y: at.y + size * BODY.top, width: size * (BODY.right - BODY.left), height: size * (BODY.bottom - BODY.top),
})
/** His hand with his box at `at`, facing `face`. */
export const handOf = (at: Pt, size: number, face: Face): Pt => ({ x: at.x + size * (face > 0 ? HAND.x : 1 - HAND.x), y: at.y + size * HAND.y })
/** His box kept inside `bounds`. */
export const inside = (at: Pt, bounds: Area, size: number): Pt => ({ x: clamp(at.x, 0, bounds.width - size), y: clamp(at.y, 0, bounds.height - size) })

/** The area two boxes share. */
export function overlapArea(a: Rect, b: Rect): number {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y)
  return width > 0 && height > 0 ? width * height : 0
}
/** How much of `b` `a` hides, as a share of `b` (0 for an empty `b`). */
export const hides = (a: Rect, b: Rect): number => { const whole = areaOf(b); return whole ? overlapArea(a, b) / whole : 0 }
/** How much of `a` lies on `b`, as a share of `a` (0 for an empty `a`). */
export const shareOn = (a: Rect, b: Rect): number => { const whole = areaOf(a); return whole ? overlapArea(a, b) / whole : 0 }

/** The item `cost` rates lowest (the first of equals). */
export function cheapest<T>(items: readonly T[], cost: (item: T) => number): T {
  let best = items[0], least = Infinity
  for (const item of items) {
    const value = cost(item)
    if (value < least) { least = value; best = item }
  }
  return best
}

/** Where a spot is, seen from the target. */
export type Side = 'left' | 'right' | 'below' | 'above' | 'inside'
/** A spot to act from: his box's top-left (inside the view), the way he faces there and a small cost for a less natural spot. */
export type Station = { at: Pt; face: Face; side: Side; bias: number }
/** `act`: his hand at the target's side, level with its middle; `seat`: sitting by it to watch, his feet level with its bottom. */
export type Approach = 'act' | 'seat'

/**
 * The spots beside `target` Bit can act from, his body just clear of it and his hand toward it: left of it (facing it), right of
 * it (turned round), under it and over it (his hand at its middle, his body toward the room), and for a big target (a panel, a
 * list) its own corners, the only spots that can avoid the rest of the view. Seated, he sits right or left of it, else in its
 * bottom corners. Each spot is kept inside `bounds`, so near an edge some come to lie on the target: weighing them is the
 * caller's (`hides`).
 */
export function stations(target: Rect, bounds: Area, size: number, approach: Approach = 'act'): Station[] {
  const right = target.x + target.width, bottom = target.y + target.height
  const spot = (x: number, y: number, face: Face, side: Side, bias: number): Station => ({ at: inside({ x, y }, bounds, size), face, side, bias })
  const leftX = target.x - size * BODY.right - GAP, rightX = right - size * BODY.left + GAP
  if (approach === 'seat') {
    const y = bottom - size * BODY.bottom
    return [
      spot(rightX, y, -1, 'right', 0),
      spot(leftX, y, 1, 'left', 0.2),
      spot(right - size * BODY.right - GAP * 2, y - GAP * 2, -1, 'inside', 1.4),
      spot(target.x - size * BODY.left + GAP * 2, y - GAP * 2, 1, 'inside', 1.5),
    ]
  }
  const middleX = target.x + target.width / 2, y = target.y + target.height / 2 - size * HAND.y
  // under or over it, his body goes toward the middle of the view
  const face: Face = middleX > bounds.width / 2 ? 1 : -1
  const handX = middleX - size * (face > 0 ? HAND.x : 1 - HAND.x)
  const list = [
    spot(leftX, y, 1, 'left', 0),
    spot(rightX, y, -1, 'right', 0.1),
    spot(handX, bottom + GAP - size * BODY.top, face, 'below', 0.5),
    spot(handX, target.y - GAP - size * BODY.bottom, face, 'above', 0.6),
  ]
  if (target.width >= size * 1.6 && target.height >= size * 1.3) {
    const inLeft = target.x + GAP * 2 - size * BODY.left, inRight = right - GAP * 2 - size * BODY.right
    const inTop = target.y + GAP * 2 - size * BODY.top, inBottom = bottom - GAP * 2 - size * BODY.bottom
    list.push(spot(inLeft, inTop, 1, 'inside', 1.4), spot(inRight, inTop, -1, 'inside', 1.4), spot(inLeft, inBottom, 1, 'inside', 1.5), spot(inRight, inBottom, -1, 'inside', 1.5))
  }
  return list
}

/** Bit at rest in a dock slot: his box and his scale (about his box's middle), his drawing as tall as the slot, standing on its
 * floor, centred across it. */
export function dockFit(slot: Rect, size: number): { at: Pt; scale: number } {
  const scale = clamp((slot.height - 2) / (size * (BODY.bottom - BODY.top)), 0.3, 0.8)
  const middle = size / 2
  // a point p of his box shows at middle + (p - middle)·scale
  const feet = middle + (size * BODY.bottom - middle) * scale
  return { at: { x: slot.x + slot.width / 2 - middle, y: slot.y + slot.height - 1 - feet }, scale }
}

/**
 * Which way Bit's bubbles open (`toward`) and whether they hang below him; in his dock (`dock`) they hang off it: `edge` px from
 * his box's top to their top (below) or from his box's bottom to their bottom (above), their edge `inset` px in from his box's.
 */
export type BubblePlace = { toward: 'left' | 'right'; below: boolean; dock?: { edge: number; inset: number } }

/** The room a few lines of his take, roughly. */
const BUBBLE = { width: 200, height: 60 }

export const samePlace = (a: BubblePlace, b: BubblePlace): boolean =>
  a.toward === b.toward && a.below === b.below && a.dock?.edge === b.dock?.edge && a.dock?.inset === b.dock?.inset

/** The area his bubbles take with him at `at` (away from his dock), roughly. */
export function bubbleBox(at: Pt, size: number, place: BubblePlace): Rect {
  return {
    x: place.toward === 'left' ? at.x + size * 0.3 - BUBBLE.width : at.x + size * 0.7,
    y: place.below ? at.y + size + 4 : at.y - 4 - BUBBLE.height,
    width: BUBBLE.width, height: BUBBLE.height,
  }
}

/** Where his bubbles go with him at `at`: inside the view, off what he acts on (`target`) and the toolbar, and away from the
 * pointer; above him first. */
export function bubbleFor(at: Pt, size: number, bounds: Area, avoid: { target?: Rect | null; bar?: Rect | null; pointer?: Pt | null } = {}): BubblePlace {
  const view = { x: 0, y: 0, width: bounds.width, height: bounds.height }
  const options: { place: BubblePlace; bias: number }[] = [
    { place: { toward: 'left', below: false }, bias: 0 },
    { place: { toward: 'right', below: false }, bias: 0.05 },
    { place: { toward: 'left', below: true }, bias: 0.5 },
    { place: { toward: 'right', below: true }, bias: 0.55 },
  ]
  return cheapest(options, ({ place, bias }) => {
    const box = bubbleBox(at, size, place)
    let cost = bias + 10 * (1 - shareOn(box, view))
    if (avoid.target) cost += 8 * shareOn(box, avoid.target)
    if (avoid.bar) cost += 4 * shareOn(box, avoid.bar)
    const pointer = avoid.pointer
    if (pointer && pointer.x > box.x - 16 && pointer.x < box.x + box.width + 16 && pointer.y > box.y - 16 && pointer.y < box.y + box.height + 16) cost += 5
    return cost
  }).place
}

/** His bubbles in his dock: under its toolbar (else under the slot) when there is room, else over the slot, along the slot's edge
 * toward the middle of the view. */
export function dockBubbles(at: Pt, size: number, slot: Rect, bounds: Area, bar: Rect | null = null): BubblePlace {
  const toward = slot.x + slot.width / 2 > bounds.width / 2 ? 'left' : 'right'
  const inset = Math.max(0, size / 2 - slot.width / 2)
  const floor = Math.max(slot.y + slot.height, bar ? bar.y + bar.height : -Infinity)
  if (floor + 4 + BUBBLE.height <= bounds.height) return { toward, below: true, dock: { edge: floor - at.y + 4, inset } }
  return { toward, below: false, dock: { edge: at.y + size - slot.y + 4, inset } }
}
