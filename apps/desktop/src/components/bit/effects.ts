import type { Pt } from './motion'

/** The marks Bit leaves on the view: rings, scan overlays, sparks, puffs, a thruster trail, a carried chip, a clap's burst, sound
 * waves, a stamped verdict, popcorn crumbs, and the squish or nudge of an element it acts on. Elements live in the overlay (none
 * of them takes a click: `pointer-events: none`), are small or brief, and never linger over the view; target elements are
 * animated through the independent `scale`, `rotate` and `translate` properties (never `transform`, which virtualised tiles use
 * for their position) and nothing is left behind: every animation of a target has no fill, and every animation is tracked, so
 * the player cancels it with everything else. */
export type Fx = {
  root: () => HTMLElement | null
  /** a duration scaled by speed and queue pace; 0 when the queue collapses */
  ms: (ms: number) => number
  track: (animation: Animation) => Animation
  /** puts `element` in the overlay and removes it after `lifeMs` or when the player stops */
  own: (element: HTMLElement, lifeMs: number) => void
}

const FLOAT = 'position:absolute;left:0;top:0;pointer-events:none;'

function mount(fx: Fx, css: string, lifeMs: number): HTMLElement | null {
  const root = fx.root()
  if (!root) return null
  const element = document.createElement('div')
  element.style.cssText = FLOAT + css
  fx.own(element, lifeMs)
  return element
}

/** A ring that settles onto `rect`. */
export function ring(fx: Fx, rect: DOMRect, ms: number) {
  const duration = fx.ms(ms)
  if (duration < 16) return
  const element = mount(fx, `left:${rect.x}px;top:${rect.y}px;width:${rect.width}px;height:${rect.height}px;border-radius:8px`, duration + 100)
  if (!element) return
  element.className = 'bit-ring'
  fx.track(element.animate([{ opacity: 0.9, transform: 'scale(1.08)' }, { opacity: 0, transform: 'scale(1)' }], { duration, easing: 'ease-out', fill: 'forwards' }))
}

/** A soft highlight band that sweeps `rows` rows over `rect` in `ms`, with a bright scan line on its leading edge. */
export function scanOverlay(fx: Fx, rect: DOMRect, rows: number, ms: number) {
  const duration = fx.ms(ms)
  if (duration < 16) return
  const element = mount(fx, `left:${rect.x}px;top:${rect.y}px;width:${rect.width}px;height:${rect.height}px;overflow:hidden;border-radius:8px;background:color-mix(in srgb,var(--primary) 6%,transparent)`, duration + 300)
  if (!element) return
  const band = document.createElement('div')
  band.style.cssText = `position:absolute;left:0;right:0;top:0;height:${100 / rows}%;background:linear-gradient(180deg,color-mix(in srgb,var(--primary) 28%,transparent),color-mix(in srgb,var(--primary) 10%,transparent));border-bottom:2px solid var(--primary);will-change:transform`
  element.appendChild(band)
  fx.track(band.animate([{ transform: 'translateY(0)' }, { transform: `translateY(${(rows - 1) * 100}%)` }], { duration, easing: 'ease-in-out', fill: 'forwards' }))
  fx.track(element.animate([{ opacity: 0 }, { opacity: 1, offset: 0.1 }, { opacity: 1, offset: 0.85 }, { opacity: 0 }], { duration: duration + 250, fill: 'forwards' }))
}

/** A burst of small sparks from (x, y). */
export function sparks(fx: Fx, x: number, y: number, count = 5, spread = 20) {
  const duration = fx.ms(460)
  if (duration < 16) return
  for (let i = 0; i < count; i++) {
    const element = mount(fx, 'width:4px;height:4px;border-radius:50%;background:var(--primary)', duration + 50)
    if (!element) return
    const angle = -Math.PI * (0.1 + 0.8 * Math.random()), radius = spread * (0.5 + Math.random() * 0.7)
    const tx = x + Math.cos(angle) * radius, ty = y + Math.sin(angle) * radius
    fx.track(element.animate([{ transform: `translate(${x}px,${y}px) scale(1)`, opacity: 1 }, { transform: `translate(${tx}px,${ty + 8}px) scale(.3)`, opacity: 0 }], { duration, easing: 'ease-out', fill: 'forwards' }))
  }
}

/** A thruster puff at (x, y), drifting opposite (`dx`, `dy`), the direction of travel. */
export function puff(fx: Fx, x: number, y: number, dx: number, dy: number) {
  const duration = fx.ms(380)
  if (duration < 16) return
  const norm = Math.hypot(dx, dy) || 1
  for (let i = 0; i < 2; i++) {
    const element = mount(fx, 'width:9px;height:9px;border-radius:50%;background:var(--muted-foreground)', duration + 50)
    if (!element) return
    const drift = 14 + i * 8
    fx.track(element.animate([
      { transform: `translate(${x - 4}px,${y - 4}px) scale(.4)`, opacity: 0.55 },
      { transform: `translate(${x - 4 - (dx / norm) * drift}px,${y - 4 - (dy / norm) * drift}px) scale(1.5)`, opacity: 0 },
    ], { duration, delay: i * 50, easing: 'ease-out', fill: 'both' }))
  }
}

/** The chip a drag carries, its top-left at (x, y). The caller moves and removes it. */
export function chip(fx: Fx, label: string, x: number, y: number): HTMLElement | null {
  const element = mount(fx, `max-width:10rem;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;padding:2px 8px;border-radius:8px;font-size:11px;background:var(--primary);color:var(--primary-foreground);box-shadow:0 2px 8px rgb(0 0 0/.25);transform:translate(${x}px,${y}px)`, 30000)
  if (element) element.textContent = label
  return element
}

/** Lets the chip go: it hops off Bit's hand (its top-left at `from`) onto the target (its top-left at `to`), bounces there and
 * fades, then is removed. */
export function dropChip(fx: Fx, element: HTMLElement | null, from: Pt, to: Pt) {
  if (!element) return
  const duration = fx.ms(460)
  if (duration < 16) { element.remove(); return }
  const at = (x: number, y: number, scale: string) => `translate(${x}px,${y}px) scale(${scale})`
  const top = Math.min(from.y, to.y) - 14
  const animation = fx.track(element.animate([
    { offset: 0, transform: at(from.x, from.y, '1'), opacity: 1 },
    { offset: 0.3, transform: at((from.x + to.x) / 2, top, '1.05'), opacity: 1 },
    { offset: 0.52, transform: at(to.x, to.y + 3, '1.16,.82'), opacity: 1 },
    { offset: 0.7, transform: at(to.x, to.y - 5, '.96,1.06'), opacity: 1 },
    { offset: 0.86, transform: at(to.x, to.y, '1.03,.97'), opacity: 1 },
    { offset: 1, transform: at(to.x, to.y, '.9'), opacity: 0 },
  ], { duration, easing: 'ease-out', fill: 'forwards' }))
  animation.finished.then(() => element.remove(), () => element.remove())
}

/** The thruster trail of a flight: a puff left at each of `points` (with `at`, the share of the flight when Bit passes it, ms
 * long at normal speed) as he passes, glowing a moment, then shrinking away. Small and quick, never in the way. */
export function trail(fx: Fx, points: readonly (Pt & { at: number })[], ms: number) {
  const duration = fx.ms(ms)
  if (duration < 16 || !points.length) return
  const life = Math.max(120, fx.ms(320))
  points.forEach((point, index) => {
    const share = points.length > 1 ? index / (points.length - 1) : 0
    const size = 6 - share * 3
    const delay = duration * point.at
    const element = mount(fx, `width:${size}px;height:${size}px;margin:${-size / 2}px 0 0 ${-size / 2}px;border-radius:50%;opacity:0;background:${share < 0.35 ? 'var(--primary)' : 'var(--muted-foreground)'}`, delay + life + 50)
    if (!element) return
    fx.track(element.animate([
      { transform: `translate(${point.x}px,${point.y}px) scale(1)`, opacity: 0.6 },
      { transform: `translate(${point.x}px,${point.y + 4}px) scale(.3)`, opacity: 0 },
    ], { duration: life, delay, easing: 'ease-out', fill: 'forwards' }))
  })
}

/** The target gives way under a press: down, a rebound, and back. */
export function squish(fx: Fx, target: HTMLElement, ms: number, delayMs = 0) {
  const duration = fx.ms(ms)
  if (duration < 16) return
  fx.track(target.animate([{ scale: '1' }, { scale: '0.93', offset: 0.35 }, { scale: '1.03', offset: 0.7 }, { scale: '1' }], { duration, delay: fx.ms(delayMs), easing: 'ease-out' }))
}

/** The target is nudged a little, as by a turning wrench. */
export function nudge(fx: Fx, target: HTMLElement, ms: number) {
  const duration = fx.ms(ms)
  if (duration < 16) return
  fx.track(target.animate([
    { rotate: '0deg', translate: '0 0' }, { rotate: '-1.2deg', translate: '-1px 0', offset: 0.25 },
    { rotate: '1.2deg', translate: '1px 0', offset: 0.75 }, { rotate: '0deg', translate: '0 0' },
  ], { duration, easing: 'ease-in-out' }))
}

/** A score badge that pops out of (fromX, fromY), settles on `rect`'s top-left corner, stays a while and fades. */
export function scoreBadge(fx: Fx, rect: DOMRect, fromX: number, fromY: number, label: string, good: boolean) {
  const duration = fx.ms(2800)
  if (duration < 16) return
  const element = mount(fx, `padding:2px 9px;border-radius:999px;font-size:12px;font-weight:700;line-height:1.3;white-space:nowrap;background:${good ? 'var(--primary)' : 'var(--muted)'};color:${good ? 'var(--primary-foreground)' : 'var(--foreground)'};border:1px solid var(--foreground);box-shadow:0 2px 8px rgb(0 0 0/.3)`, duration + 100)
  if (!element) return
  element.textContent = label
  const x = rect.x + 6, y = rect.y + 6
  fx.track(element.animate([
    { transform: `translate(${fromX}px,${fromY}px) scale(.2)`, opacity: 0 },
    { offset: 0.1, transform: `translate(${fromX}px,${fromY}px) scale(1)`, opacity: 1 },
    { offset: 0.2, transform: `translate(${x}px,${y}px) scale(1.25)`, opacity: 1 },
    { offset: 0.26, transform: `translate(${x}px,${y}px) scale(1)`, opacity: 1 },
    { offset: 0.88, transform: `translate(${x}px,${y}px) scale(1)`, opacity: 1 },
    { transform: `translate(${x}px,${y - 6}px) scale(1)`, opacity: 0 },
  ], { duration, easing: 'ease-out', fill: 'forwards' }))
}

/** A rack chip flicked away from (x, y), where it sits centred: it spins off up and to the side, fading, with a whoosh puff. */
export function tossChip(fx: Fx, label: string, x: number, y: number, dir: 1 | -1) {
  const duration = fx.ms(520)
  if (duration < 16) return
  const element = chip(fx, label, x, y)
  if (!element) return
  const left = x - element.offsetWidth / 2, top = y - element.offsetHeight / 2
  fx.track(element.animate([
    { transform: `translate(${left}px,${top}px) rotate(0deg) scale(1)`, opacity: 1 },
    { transform: `translate(${left + dir * 70}px,${top - 46}px) rotate(${dir * 200}deg) scale(.5)`, opacity: 0 },
  ], { duration, easing: 'cubic-bezier(.2,.7,.4,1)', fill: 'forwards' })).finished.then(() => element.remove(), () => element.remove())
  const whoosh = mount(fx, 'width:16px;height:6px;border-radius:50%;background:var(--muted-foreground)', duration + 50)
  if (whoosh) fx.track(whoosh.animate([
    { transform: `translate(${x}px,${y}px) scale(.4)`, opacity: 0.5 },
    { transform: `translate(${x - dir * 14}px,${y + 4}px) scale(2.2,1)`, opacity: 0 },
  ], { duration, easing: 'ease-out', fill: 'both' }))
}

/** A burst of stars at (x, y): the new best. */
export function starBurst(fx: Fx, x: number, y: number, count = 8) {
  const duration = fx.ms(900)
  if (duration < 16) return
  for (let i = 0; i < count; i++) {
    const element = mount(fx, 'font-size:14px;line-height:1;color:var(--primary);text-shadow:0 0 6px var(--primary)', duration + 50)
    if (!element) return
    element.textContent = '\u2605'
    const angle = (i / count) * Math.PI * 2, radius = 34 + (i % 2) * 14
    fx.track(element.animate([
      { transform: `translate(${x}px,${y}px) scale(.2) rotate(0deg)`, opacity: 1 },
      { offset: 0.6, transform: `translate(${x + Math.cos(angle) * radius}px,${y + Math.sin(angle) * radius}px) scale(1.2) rotate(120deg)`, opacity: 1 },
      { transform: `translate(${x + Math.cos(angle) * radius * 1.2}px,${y + Math.sin(angle) * radius * 1.2 + 10}px) scale(.5) rotate(220deg)`, opacity: 0 },
    ], { duration, easing: 'ease-out', fill: 'forwards' }))
  }
}

/** A tiny glowing LoRA chip held up above (x, y): a forged draft. */
export function forgedChip(fx: Fx, label: string, x: number, y: number) {
  const duration = fx.ms(1800)
  if (duration < 16) return
  const element = mount(fx, 'padding:2px 8px;border-radius:8px;font-size:11px;font-weight:600;white-space:nowrap;background:var(--primary);color:var(--primary-foreground);box-shadow:0 0 12px 2px var(--primary)', duration + 100)
  if (!element) return
  element.textContent = label
  fx.track(element.animate([
    { transform: `translate(${x}px,${y}px) scale(.3)`, opacity: 0 },
    { offset: 0.2, transform: `translate(${x}px,${y - 30}px) scale(1.15)`, opacity: 1 },
    { offset: 0.3, transform: `translate(${x}px,${y - 28}px) scale(1)`, opacity: 1 },
    { offset: 0.85, transform: `translate(${x}px,${y - 32}px) scale(1.04)`, opacity: 1 },
    { transform: `translate(${x}px,${y - 40}px) scale(1)`, opacity: 0 },
  ], { duration, easing: 'ease-out', fill: 'forwards' }))
}

/** A camera flash over `rect`: a white flare that pops and fades (opacity only). */
export function flash(fx: Fx, rect: DOMRect, ms: number) {
  const duration = fx.ms(ms)
  if (duration < 16) return
  const element = mount(fx, `left:${rect.x}px;top:${rect.y}px;width:${rect.width}px;height:${rect.height}px;border-radius:8px;background:#fff`, duration + 100)
  if (!element) return
  fx.track(element.animate([{ opacity: 0 }, { opacity: 0.85, offset: 0.2 }, { opacity: 0 }], { duration, easing: 'ease-out', fill: 'forwards' }))
}

/** Short strokes bursting up from (x, y): a clapstick snapping shut. */
export function clapBurst(fx: Fx, x: number, y: number) {
  const duration = fx.ms(380)
  if (duration < 16) return
  for (const angle of [-165, -128, -90, -52, -15]) {
    const element = mount(fx, 'width:9px;height:2.5px;margin-top:-1.25px;border-radius:2px;background:var(--foreground);transform-origin:0 50%', duration + 50)
    if (!element) return
    const rad = (angle * Math.PI) / 180
    fx.track(element.animate([
      { transform: `translate(${x + Math.cos(rad) * 5}px,${y + Math.sin(rad) * 5}px) rotate(${angle}deg) scaleX(.3)`, opacity: 1 },
      { transform: `translate(${x + Math.cos(rad) * 15}px,${y + Math.sin(rad) * 15}px) rotate(${angle}deg) scaleX(1)`, opacity: 0 },
    ], { duration, easing: 'ease-out', fill: 'forwards' }))
  }
}

/** How long a sound wave takes from the megaphone to its target, and the gap between waves, ms at normal speed. */
export const WAVE_MS = 560
const WAVE_GAP_MS = 150

/** Sound waves from a megaphone's bell at `from` to `to`: `count` arcs one after another, growing as they travel and fading as
 * they arrive (the first after `WAVE_MS`). */
export function soundWaves(fx: Fx, from: Pt, to: Pt, count = 3) {
  const duration = fx.ms(WAVE_MS)
  if (duration < 16) return
  const angle = (Math.atan2(to.y - from.y, to.x - from.x) * 180) / Math.PI
  for (let i = 0; i < count; i++) {
    const delay = fx.ms(WAVE_GAP_MS) * i
    const element = mount(fx, 'width:14px;height:26px;margin:-13px 0 0 -7px;border-radius:50%;border:2.5px solid transparent;border-right-color:var(--primary)', duration + delay + 60)
    if (!element) return
    fx.track(element.animate([
      { transform: `translate(${from.x}px,${from.y}px) rotate(${angle}deg) scale(.45)`, opacity: 0 },
      { offset: 0.12, opacity: 0.95 },
      { offset: 0.8, opacity: 0.85 },
      { transform: `translate(${to.x}px,${to.y}px) rotate(${angle}deg) scale(1.5)`, opacity: 0 },
    ], { duration, delay, easing: 'ease-out', fill: 'both' }))
  }
}

/** A verdict stamped onto `rect`: the badge slams down on its top-left corner at a tilt, settles, stays a while and fades. */
export function stampBadge(fx: Fx, rect: DOMRect, label: string, good: boolean) {
  const duration = fx.ms(2800)
  if (duration < 16) return
  const element = mount(fx, `padding:2px 9px;border-radius:6px;font-size:12px;font-weight:800;line-height:1.3;white-space:nowrap;background:${good ? 'var(--primary)' : 'var(--muted)'};color:${good ? 'var(--primary-foreground)' : 'var(--foreground)'};border:2px solid var(--foreground);box-shadow:0 2px 8px rgb(0 0 0/.3)`, duration + 100)
  if (!element) return
  element.textContent = label
  const x = rect.x + 6, y = rect.y + 6
  const at = (dy: number, scale: number) => `translate(${x}px,${y + dy}px) rotate(-6deg) scale(${scale})`
  fx.track(element.animate([
    { transform: `translate(${x}px,${y - 18}px) rotate(-14deg) scale(1.9)`, opacity: 0 },
    { offset: 0.06, transform: at(0, 0.9), opacity: 1 },
    { offset: 0.1, transform: at(0, 1.08), opacity: 1 },
    { offset: 0.14, transform: at(0, 1), opacity: 1 },
    { offset: 0.88, transform: at(0, 1), opacity: 1 },
    { transform: at(-6, 1), opacity: 0 },
  ], { duration, easing: 'ease-out', fill: 'forwards' }))
}

/** A few popcorn crumbs tumbling from (x, y): a munch. */
export function crumbs(fx: Fx, x: number, y: number, count = 4) {
  const duration = fx.ms(620)
  if (duration < 16) return
  for (let i = 0; i < count; i++) {
    const delay = fx.ms(40) * i
    const element = mount(fx, 'width:4px;height:4px;border-radius:50%;background:var(--background);border:1px solid var(--foreground)', duration + delay + 50)
    if (!element) return
    const dx = (Math.random() - 0.5) * 18, fall = 14 + Math.random() * 12
    fx.track(element.animate([
      { transform: `translate(${x}px,${y}px) scale(1)`, opacity: 1 },
      { offset: 0.35, transform: `translate(${x + dx * 0.6}px,${y - 4}px) scale(1)`, opacity: 1 },
      { transform: `translate(${x + dx}px,${y + fall}px) scale(.6)`, opacity: 0 },
    ], { duration, delay, easing: 'ease-in', fill: 'both' }))
  }
}
