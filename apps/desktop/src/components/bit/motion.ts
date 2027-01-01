/** Bit's motion: curved flight paths, body keyframes and sweep patterns (pure math), and whether to move at all. Everything returns
 * Web Animations keyframes over `transform` only, so playing them never touches layout. */
export type Pt = { x: number; y: number }

/** Whether the user asked for reduced motion: Bit then stands still and every change shows at once. */
export function prefersReducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches
}

export const easeInOut = (t: number): number => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
export const distance = (a: Pt, b: Pt): number => Math.hypot(b.x - a.x, b.y - a.y)

/** The control point of a quadratic arc from `from` to `to`, bowed sideways by `bend` of the distance (to the side its sign gives). */
function control(from: Pt, to: Pt, bend: number): Pt {
  const dist = distance(from, to) || 1
  const nx = -(to.y - from.y) / dist, ny = (to.x - from.x) / dist
  return { x: (from.x + to.x) / 2 + nx * dist * bend, y: (from.y + to.y) / 2 + ny * dist * bend }
}
/** The point at `t` (0…1) along the arc through `c`. */
function along(from: Pt, c: Pt, to: Pt, t: number): Pt {
  const u = 1 - t
  return { x: u * u * from.x + 2 * u * t * c.x + t * t * to.x, y: u * u * from.y + 2 * u * t * c.y + t * t * to.y }
}

/** Points along a quadratic arc from `from` to `to` (bowed sideways by `bend` of the distance, to the side given by its sign)
 * with an eased pace, then a short overshoot past `to` and back. Offsets are spread for `KeyframeEffect`. */
export function arcPoints(from: Pt, to: Pt, bend: number): { offset: number; x: number; y: number }[] {
  const dist = distance(from, to) || 1
  const c = control(from, to, bend)
  const settle = Math.min(7, dist * 0.06)
  const ux = (to.x - from.x) / dist, uy = (to.y - from.y) / dist
  const out: { offset: number; x: number; y: number }[] = []
  const steps = 10
  for (let i = 0; i <= steps; i++) out.push({ offset: (i / steps) * 0.88, ...along(from, c, to, easeInOut(i / steps)) })
  out.push({ offset: 0.94, x: to.x + ux * settle, y: to.y + uy * settle })
  out.push({ offset: 1, x: to.x, y: to.y })
  return out
}

/** `arcPoints` as translate keyframes. */
export function arcFrames(from: Pt, to: Pt, bend: number): Keyframe[] {
  return arcPoints(from, to, bend).map((p) => ({ offset: p.offset, transform: `translate(${p.x}px,${p.y}px)` }))
}

/** An arc that settles exactly on `to`, no overshoot (a landing in the dock, where there is no room past it), with an eased pace:
 * slow off the mark while he crouches, fast through the middle, easing into the landing. */
export function landingPoints(from: Pt, to: Pt, bend: number): { offset: number; x: number; y: number }[] {
  const c = control(from, to, bend)
  const steps = 12
  return Array.from({ length: steps + 1 }, (_, i) => ({ offset: i / steps, ...along(from, c, to, easeInOut(i / steps)) }))
}

/** Lean into the direction of travel with squash and stretch at takeoff and landing (for the avatar's inner wrapper). `face` -1
 * (his drawing mirrored) mirrors the lean back, so he always leans the way he goes. */
export function leanFrames(from: Pt, to: Pt, face: 1 | -1 = 1): Keyframe[] {
  const dist = distance(from, to) || 1
  const lean = clamp(((to.x - from.x) / dist) * 14, -14, 14) * Math.min(1, dist / 160) * face
  return [
    { offset: 0, transform: 'rotate(0deg) scale(1,1)' },
    { offset: 0.1, transform: `rotate(${lean * 0.3}deg) scale(.9,1.12)` },
    { offset: 0.45, transform: `rotate(${lean}deg) scale(1,1)` },
    { offset: 0.82, transform: `rotate(${lean * 0.25}deg) scale(1,1)` },
    { offset: 0.92, transform: `rotate(${-lean * 0.12}deg) scale(1.1,.88)` },
    { offset: 1, transform: 'rotate(0deg) scale(1,1)' },
  ]
}

/** The body on a blast off home (for the avatar's inner wrapper): a crouch, a stretch as the thrusters fire, a lean into the
 * flight (mirrored back for `face` -1), and a squash as he lands in the dock. */
export function blastFrames(from: Pt, to: Pt, face: 1 | -1 = 1): Keyframe[] {
  const dist = distance(from, to) || 1
  const lean = clamp(((to.x - from.x) / dist) * 16, -16, 16) * Math.min(1, dist / 140) * face
  return [
    { offset: 0, transform: 'translateY(0) rotate(0deg) scale(1,1)' },
    { offset: 0.07, transform: 'translateY(3px) rotate(0deg) scale(1.14,.84)' },
    { offset: 0.18, transform: `translateY(-3px) rotate(${lean * 0.4}deg) scale(.86,1.16)` },
    { offset: 0.45, transform: `translateY(0) rotate(${lean}deg) scale(1,1)` },
    { offset: 0.84, transform: `translateY(0) rotate(${lean * 0.3}deg) scale(1,1)` },
    { offset: 0.94, transform: 'translateY(1px) rotate(0deg) scale(1.12,.88)' },
    { offset: 1, transform: 'translateY(0) rotate(0deg) scale(1,1)' },
  ]
}

/** A zig-zag sweep over `rect`: `rows` passes, alternating left and right, inset from the edges. */
export function zigzag(rect: { x: number; y: number; width: number; height: number }, rows: number): Pt[] {
  const left = rect.x + rect.width * 0.12, right = rect.x + rect.width * 0.88
  const points: Pt[] = []
  for (let row = 0; row < rows; row++) {
    const y = rect.y + (rect.height * (row + 0.5)) / rows
    const flip = row % 2 === 1
    points.push({ x: flip ? right : left, y }, { x: flip ? left : right, y })
  }
  return points
}

/** A hop with squash on landing: a success. */
export const HOP: Keyframe[] = [
  { transform: 'translateY(0) scale(1,1)' },
  { offset: 0.2, transform: 'translateY(2px) scale(1.08,.9)' },
  { offset: 0.5, transform: 'translateY(-16px) scale(.94,1.1)' },
  { offset: 0.8, transform: 'translateY(0) scale(1.1,.88)' },
  { offset: 0.9, transform: 'translateY(-4px) scale(1,1)' },
  { transform: 'translateY(0) scale(1,1)' },
]
/** A shrug: shoulders up, a tilt each way, a droop. */
export const SHRUG: Keyframe[] = [
  { transform: 'translateY(0) rotate(0deg)' },
  { offset: 0.25, transform: 'translateY(-4px) rotate(-5deg)' },
  { offset: 0.5, transform: 'translateY(-4px) rotate(5deg)' },
  { offset: 0.8, transform: 'translateY(3px) rotate(0deg) scale(1,.95)' },
  { transform: 'translateY(0) rotate(0deg)' },
]
/** The wind-up and slam of a press. */
export const PRESS: Keyframe[] = [
  { transform: 'translateY(0) scale(1,1)' },
  { offset: 0.4, transform: 'translateY(-9px) scale(.95,1.08)' },
  { offset: 0.62, transform: 'translateY(5px) scale(1.08,.9)' },
  { transform: 'translateY(0) scale(1,1)' },
]
/** One hammer swing, repeated while Bit works. */
export const TINKER: Keyframe[] = [
  { transform: 'translate(0,0) rotate(0deg)' },
  { offset: 0.45, transform: 'translate(-2px,-6px) rotate(-6deg)' },
  { offset: 0.62, transform: 'translate(2px,2px) rotate(5deg) scale(1.04,.96)' },
  { transform: 'translate(0,0) rotate(0deg)' },
]
/** A quick squeeze when Bit takes hold. */
export const GRIP: Keyframe[] = [
  { transform: 'scale(1,1)' },
  { offset: 0.5, transform: 'scale(1.1,.9)' },
  { transform: 'scale(1,1)' },
]
/** A wobble of the wrist while twisting. */
export const WOBBLE: Keyframe[] = [
  { transform: 'rotate(0deg)' },
  { offset: 0.25, transform: 'rotate(-6deg)' },
  { offset: 0.75, transform: 'rotate(6deg)' },
  { transform: 'rotate(0deg)' },
]
/** A nod: two slow dips of the head. */
export const NOD: Keyframe[] = [
  { transform: 'translateY(0) rotate(0deg)' },
  { offset: 0.25, transform: 'translateY(3px) rotate(4deg)' },
  { offset: 0.5, transform: 'translateY(0) rotate(0deg)' },
  { offset: 0.75, transform: 'translateY(3px) rotate(4deg)' },
  { transform: 'translateY(0) rotate(0deg)' },
]
/** A flick: wind back, then throw. */
export const TOSS: Keyframe[] = [
  { transform: 'translate(0,0) rotate(0deg)' },
  { offset: 0.35, transform: 'translate(-4px,2px) rotate(-10deg)' },
  { offset: 0.6, transform: 'translate(4px,-4px) rotate(12deg) scale(1.05,.96)' },
  { transform: 'translate(0,0) rotate(0deg)' },
]
/** A slow, thoughtful sway while thinking. */
export const PONDER: Keyframe[] = [
  { transform: 'translate(0,0) rotate(0deg)' },
  { offset: 0.5, transform: 'translate(-2px,-2px) rotate(-4deg)' },
  { transform: 'translate(0,0) rotate(0deg)' },
]
/** Leaning in close to look at something: forward and slightly up, held (play it with `fill: forwards`). */
export const LEAN_IN: Keyframe[] = [
  { transform: 'translateY(0) scale(1,1)' },
  { transform: 'translateY(-4px) scale(1.22,1.22)' },
]
export const LEAN_OUT: Keyframe[] = [
  { transform: 'translateY(-4px) scale(1.22,1.22)' },
  { transform: 'translateY(0) scale(1,1)' },
]
/** A small tap of the foot or finger while thinking. */
export const TAP: Keyframe[] = [
  { transform: 'translateY(0)' },
  { offset: 0.4, transform: 'translateY(2px) rotate(2deg)' },
  { offset: 0.7, transform: 'translateY(-1px)' },
  { transform: 'translateY(0)' },
]
/** The clapperboard held up and given a shake as its stick comes down (at `SNAP`). */
export const CLAP: Keyframe[] = [
  { transform: 'translateY(0) rotate(0deg)' },
  { offset: 0.25, transform: 'translateY(-3px) rotate(-3deg)' },
  { offset: 0.4, transform: 'translateY(1px) rotate(2deg) scale(1.05,.95)' },
  { offset: 0.55, transform: 'translateY(0) rotate(0deg)' },
  { transform: 'translateY(0) rotate(0deg)' },
]
/** The clapstick on its hinge (play it on `.bit-clapstick`, which rests open): opened wide, snapped shut at `SNAP`, a rebound,
 * held shut a moment, then open again. */
export const CLAPSTICK: Keyframe[] = [
  { transform: 'rotate(-22deg)', easing: 'ease-out' },
  { offset: 0.25, transform: 'rotate(-38deg)', easing: 'ease-in' },
  { offset: 0.4, transform: 'rotate(0deg)', easing: 'ease-out' },
  { offset: 0.47, transform: 'rotate(-6deg)', easing: 'ease-in' },
  { offset: 0.54, transform: 'rotate(0deg)' },
  { offset: 0.82, transform: 'rotate(0deg)', easing: 'ease-in-out' },
  { transform: 'rotate(-22deg)' },
]
/** When the clapstick shuts, as a share of the clap. */
export const SNAP = 0.4
/** Calling out: a breath in, leaning back, then forward into the shout with a shiver. */
export const SHOUT: Keyframe[] = [
  { transform: 'translate(0,0) rotate(0deg)' },
  { offset: 0.2, transform: 'translate(-2px,-1px) rotate(-5deg) scale(.97,1.03)' },
  { offset: 0.35, transform: 'translate(2px,0) rotate(4deg) scale(1.04,.97)' },
  { offset: 0.5, transform: 'translate(1px,0) rotate(3deg) scale(1.04,.97)' },
  { offset: 0.65, transform: 'translate(2px,0) rotate(4deg) scale(1.04,.97)' },
  { offset: 0.8, transform: 'translate(1px,0) rotate(3deg)' },
  { transform: 'translate(0,0) rotate(0deg)' },
]
/** A gavel blow, played on the arm: raised up and back, brought down hard at `HIT`, a small rebound. */
export const GAVEL: Keyframe[] = [
  { transform: 'rotate(0deg)', easing: 'ease-out' },
  { offset: 0.42, transform: 'rotate(-120deg)', easing: 'ease-in' },
  { offset: 0.7, transform: 'rotate(22deg)', easing: 'ease-out' },
  { offset: 0.8, transform: 'rotate(12deg)' },
  { transform: 'rotate(0deg)' },
]
/** When the gavel lands, as a share of the blow. */
export const HIT = 0.7
/** The body behind a gavel blow: rising with the wind-up, slamming down with the hit. */
export const STAMP: Keyframe[] = [
  { transform: 'translateY(0) scale(1,1)' },
  { offset: 0.42, transform: 'translateY(-6px) scale(.96,1.06)' },
  { offset: 0.7, transform: 'translateY(3px) scale(1.1,.9)' },
  { offset: 0.85, transform: 'translateY(-1px) scale(1,1)' },
  { transform: 'translateY(0) scale(1,1)' },
]
/** Settling into a seat to watch: lower and a little wider, held (play it with `fill: forwards`). */
export const SIT: Keyframe[] = [
  { transform: 'translateY(0) scale(1,1)' },
  { transform: 'translateY(5px) scale(1.05,.92)' },
]
export const STAND: Keyframe[] = [
  { transform: 'translateY(5px) scale(1.05,.92)' },
  { transform: 'translateY(0) scale(1,1)' },
]
